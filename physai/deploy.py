"""Edge deployment: ONNX export -> parity check -> INT8 quantisation -> latency vs control budget ->
TensorRT engine (on the Jetson) -> fixed-rate control loop with a safety layer.

The loop talks to an actuator bus. Here the bus is the hardware stand-in; on the robot it is the CAN /
EtherCAT driver with the same read()/write() interface.

    python -m physai.deploy --task reach --run runs/reach_identified_dr
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from .actuator import CONTROL_DT
from .envs import ActuatedEnv
from .rl import DeployPolicy
from .train import evaluate

ART, RES = Path("artifacts"), Path("results")


def export(run, task):
    pol = DeployPolicy(Path(run) / "policy.pt")
    od = pol.mean.shape[0]
    path = ART / f"policy_{task}.onnx"
    torch.onnx.export(pol, torch.zeros(1, od), path, input_names=["obs"], output_names=["action"],
                      dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}}, opset_version=17)
    onnx.checker.check_model(onnx.load(path))
    q8 = path.with_name(path.stem + "_int8.onnx")
    quantize_dynamic(str(path), str(q8), weight_type=QuantType.QInt8)
    return pol, od, path, q8


def session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1          # one core, like the control thread on the Jetson
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def benchmark(pol, od, paths, n=3000):
    obs = (np.random.default_rng(0).standard_normal((n, od)) * 2).astype(np.float32)
    with torch.no_grad():
        ref = pol(torch.tensor(obs)).numpy()
    out = {}
    for name, p in paths.items():
        s = session(p)
        err = float(np.abs(s.run(None, {"obs": obs})[0] - ref).max())
        lat = []
        for k in range(n):
            t = time.perf_counter()
            s.run(None, {"obs": obs[k:k + 1]})
            lat.append(time.perf_counter() - t)
        lat = np.array(lat) * 1e6
        out[name] = dict(max_abs_err_vs_torch=round(err, 6), p50_us=round(float(np.percentile(lat, 50)), 1),
                         p99_us=round(float(np.percentile(lat, 99)), 1), size_kB=round(p.stat().st_size / 1024, 1),
                         budget_used_pct_at_50Hz=round(float(np.percentile(lat, 99)) / (CONTROL_DT * 1e6) * 100, 3))
    return out


def tensorrt_engine(path):
    """FP16 TensorRT engine; only runs where TensorRT is installed (Jetson / x86 with TRT)."""
    try:
        import tensorrt as trt
    except ImportError:
        return f"TensorRT not installed here. On the Jetson: trtexec --onnx={path.name} --fp16 --saveEngine={path.stem}.engine"
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    trt.OnnxParser(net, logger).parse(path.read_bytes())
    cfg = builder.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    prof = builder.create_optimization_profile()
    shape = (1, net.get_input(0).shape[1])
    prof.set_shape("obs", shape, shape, shape)
    cfg.add_optimization_profile(prof)
    engine = path.with_suffix(".engine")
    engine.write_bytes(builder.build_serialized_network(net, cfg))
    return str(engine)


class OrtPolicy:
    def __init__(self, path):
        self.s = session(path)

    def act(self, obs):
        return self.s.run(None, {"obs": obs[None].astype(np.float32)})[0][0]


class SimBus:
    """Actuator bus stand-in: read() gives the latest sensor frame, write() sends joint targets."""

    def __init__(self, task, seed=0):
        self.env = ActuatedEnv(task, hardware=True, seed=seed)
        self.obs, _ = self.env.reset(seed=seed)
        self.info = dict(T_max=25.0)

    def read(self):
        return self.obs, self.info

    def write(self, a):
        self.obs, _, term, trunc, self.info = self.env.step(a)
        return term or trunc


def control_loop(onnx_path, bus, steps=150, T_limit=100.0):
    sess = session(onnx_path)
    period, nxt = CONTROL_DT, time.perf_counter()
    compute, jitter, a_last, faults = [], [], None, 0
    for _ in range(steps):
        obs, info = bus.read()
        t0 = time.perf_counter()
        a = sess.run(None, {"obs": obs[None].astype(np.float32)})[0][0]
        compute.append(time.perf_counter() - t0)
        # safety layer: reject NaN/inf, clamp, hold last command when the motors run too hot
        if not np.all(np.isfinite(a)) or info["T_max"] > T_limit:
            a, faults = (a_last if a_last is not None else np.zeros_like(a)), faults + 1
        a = a_last = np.clip(a, -1, 1)
        if bus.write(a):
            break
        nxt += period
        while time.perf_counter() < nxt:   # fixed-rate loop
            pass
        jitter.append(time.perf_counter() - nxt)
    us = lambda x, q: round(float(np.percentile(np.array(x) * 1e6, q)), 1)
    return dict(steps=len(compute), inference_p99_us=us(compute, 99), loop_jitter_p99_us=us(jitter, 99), safety_events=faults)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="reach")
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    ART.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    pol, od, fp32, int8 = export(a.run, a.task)
    rep = dict(onnx=str(fp32), benchmark=benchmark(pol, od, {"fp32": fp32, "int8": int8}),
               tensorrt=tensorrt_engine(fp32), hardware_loop=control_loop(fp32, SimBus(a.task)),
               closed_loop_on_hardware={k: evaluate(OrtPolicy(p), a.task, hardware=True, episodes=20)
                                        for k, p in (("fp32", fp32), ("int8", int8))})
    (RES / f"deploy_{a.task}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
