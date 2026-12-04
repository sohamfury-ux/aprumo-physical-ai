"""Train, evaluate, run the sim-to-real study, render videos.

python -m physai.train train --task reach --algo sac --actuator identified --dr --steps 60000 --name reach_ours
python -m physai.train eval  --task reach --run runs/reach_ours --hardware
python -m physai.train study --task reach            # evaluates runs/<task>_<variant> in sim and on "hardware"
python -m physai.train video --task reach --run runs/reach_ours --hardware
"""
import argparse
import json
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image

from .envs import ActuatedEnv
from .rl import train_ppo, train_sac, DeployPolicy

# sim-to-real study: what the training simulator knows about the actuators
VARIANTS = {"naive": dict(actuator="ideal", randomize=False),            # perfect torque source
            "nominal": dict(actuator="nominal", randomize=False),        # datasheet actuator model
            "identified_dr": dict(actuator="identified", randomize=True),  # sysid model + domain randomisation
            "actuatornet_dr": dict(actuator="net", randomize=True)}      # learned actuator model + DR


def make_env(task, actuator, randomize, seed):
    return ActuatedEnv(task, actuator, randomize, seed=seed)


def train(task, algo, actuator, randomize, steps, name, seed=0, device="cpu"):
    run = Path("runs") / name
    cfg = dict(total=steps, seed=seed, task=task, actuator=actuator, randomize=randomize, device=device)
    (train_sac if algo == "sac" else train_ppo)(partial(make_env, task, actuator, randomize), run, cfg)
    return run


def rollout(pol, env, seed):
    o, _ = env.reset(seed=seed)
    infos, R, done, term = [], 0.0, False, False
    while not done:
        o, r, term, trunc, info = env.step(pol.act(o))
        R, done = R + r, term or trunc
        infos.append(info)
    return R, infos, term


def evaluate(run, task, actuator="identified", hardware=False, episodes=20, seed=10_000):
    pol = run if hasattr(run, "act") else DeployPolicy(Path(run) / "policy.pt")   # run dir or policy object
    env = ActuatedEnv(task, actuator, randomize=False, hardware=hardware)
    out = dict(ret=[], metric=[], flag=[], power=[], temp=[])
    for ep in range(episodes):
        R, infos, term = rollout(pol, env, seed + ep)
        out["ret"].append(R)
        out["power"].append(np.mean([i["P"] for i in infos]))
        out["temp"].append(infos[-1]["T_max"])
        if task == "reach":
            d = np.mean([i["dist"] for i in infos[-25:]])        # final 0.5 s
            out["metric"].append(d * 100)
            out["flag"].append(d < 0.03)
        else:
            out["metric"].append(np.mean([i["vx"] for i in infos]))
            out["flag"].append(term)
    names = ("final_dist_cm", "success_pct") if task == "reach" else ("speed_mps", "fall_pct")
    return {"return": round(float(np.mean(out["ret"])), 2), names[0]: round(float(np.mean(out["metric"])), 3),
            names[1]: round(100 * float(np.mean(out["flag"])), 1),
            "copper_loss_W": round(float(np.mean(out["power"])), 2), "T_end_max_C": round(float(np.mean(out["temp"])), 1)}


def study(task, variants):
    rows = {}
    for v in variants:
        run = Path("runs") / f"{task}_{v}"
        if not (run / "policy.pt").exists():
            print(f"skip {v}: {run}/policy.pt missing")
            continue
        sim_act = VARIANTS[v]["actuator"]
        rows[v] = dict(sim=evaluate(run, task, sim_act), hardware=evaluate(run, task, hardware=True))
        print(v, json.dumps(rows[v]))
    Path("results").mkdir(exist_ok=True)
    Path(f"results/sim2real_{task}.json").write_text(json.dumps(rows, indent=2))
    key = "final_dist_cm" if task == "reach" else "speed_mps"
    k2 = "success_pct" if task == "reach" else "fall_pct"
    lines = [f"| training simulator | sim {key} | hardware {key} | sim {k2} | hardware {k2} | hardware copper loss [W] |",
             "|---|---|---|---|---|---|"]
    for v, r in rows.items():
        lines.append(f"| {v} | {r['sim'][key]} | {r['hardware'][key]} | {r['sim'][k2]} | {r['hardware'][k2]} | "
                     f"{r['hardware']['copper_loss_W']} |")
    Path(f"results/sim2real_{task}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def video(task, run, hardware=True, out=None, seed=3, episodes=2):
    pol = DeployPolicy(Path(run) / "policy.pt")
    env = ActuatedEnv(task, "identified", hardware=hardware)
    r = mujoco.Renderer(env.m, 240, 320)
    frames = []
    for ep in range(episodes):
        o, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            o, _, te, tr, _ = env.step(pol.act(o))
            done = te or tr
            if env.t % 2 == 0:
                r.update_scene(env.d, camera="cam")
                frames.append(Image.fromarray(r.render()))
    out = out or f"results/{Path(run).name}{'_on_hardware' if hardware else '_sim'}.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=40, loop=0)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "study", "video"])
    ap.add_argument("--task", default="reach", choices=["reach", "run"])
    ap.add_argument("--algo", default="sac", choices=["sac", "ppo"])
    ap.add_argument("--actuator", default="identified", choices=["ideal", "nominal", "identified", "net"])
    ap.add_argument("--dr", action="store_true", help="domain randomisation")
    ap.add_argument("--variant", choices=list(VARIANTS), help="shortcut for --actuator/--dr from the study")
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--name")
    ap.add_argument("--run")
    ap.add_argument("--hardware", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cpu", help="cpu is faster for these small MLPs; cuda for big batches")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.variant:
        a.actuator, a.dr = VARIANTS[a.variant]["actuator"], VARIANTS[a.variant]["randomize"]
        a.name = a.name or f"{a.task}_{a.variant}"
    if a.cmd == "train":
        train(a.task, a.algo, a.actuator, a.dr, a.steps, a.name or f"{a.task}_{a.actuator}", a.seed, a.device)
    elif a.cmd == "eval":
        print(json.dumps(evaluate(a.run, a.task, a.actuator, a.hardware), indent=2))
    elif a.cmd == "study":
        study(a.task, list(VARIANTS))
    else:
        video(a.task, a.run, a.hardware)
