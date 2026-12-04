"""System identification on dyno data -> identified actuator params, learned ActuatorNet, PD auto-tuning.

    python -m physai.sysid
"""
import json
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import least_squares
from scipy.ndimage import minimum_filter1d
from scipy.signal import butter, filtfilt, savgol_filter

from .actuator import Actuator, NetActuator, ActuatorParams, NOMINAL, HARDWARE, PHYS_DT
from .dyno import Dyno, J_LOAD, excitation, step_test

ART, RES, DATA = Path("artifacts"), Path("results"), Path("data")
LAGS = np.array([0, 2, 5, 10, 20])  # ActuatorNet history: 0-40 ms


# ---------------------------------------------------------------- data pipeline
def collect(seed, duration, T0=25.0, amp=1.0, load=6.0):
    """One dyno run on the physical unit (here: the HARDWARE stand-in) -> CSV log."""
    rng = np.random.default_rng(seed)
    q_des, tau_load = excitation(duration, rng, amp, load)
    df = Dyno(Actuator(HARDWARE, 1, rng)).run(q_des, tau_load, T0=T0)
    DATA.mkdir(exist_ok=True)
    df.to_csv(DATA / f"dyno_{seed}.csv", index=False)
    return df


def lowpass(x, fc=10.0, fs=1 / PHYS_DT, order=2):
    b, a = butter(order, fc / (fs / 2))
    return filtfilt(b, a, x)


def kinematics(df):
    """Velocity/acceleration from the quantised encoder (Savitzky-Golay), zero-phase low-passed like every
    other regressor so all signals share the same filter delay/attenuation."""
    v = savgol_filter(df.q.values, 21, 3, deriv=1, delta=PHYS_DT)
    a = savgol_filter(df.q.values, 21, 3, deriv=2, delta=PHYS_DT)
    return lowpass(v), lowpass(a)


# ---------------------------------------------------------------- stage 1: linear least squares (initial guess)
def identify_linear(df, p0=NOMINAL):
    """(J_load + arm) a = k_tau i - b v - Fc sgn(v) + tau_load  ->  linear in [k_tau, arm, b, Fc]."""
    v, a = kinematics(df)
    i, tl = lowpass(df.i.values), lowpass(df.tau_load.values)
    s = np.sign(i)
    no_reversal = minimum_filter1d((s == np.roll(s, 1)).astype(int), 50) > 0   # backlash crossings bias the fit
    m = (np.abs(v) > 0.3) & no_reversal                                        # and so does stick-slip
    A = np.column_stack([i, -a, -v, -np.sign(v)])[m]
    (k_tau, arm, b, fc), *_ = np.linalg.lstsq(A, (J_LOAD * a - tl)[m], rcond=None)
    return replace(p0, kt=k_tau / (p0.gear * p0.eff), rotor_J=max(arm, 1e-4) / p0.gear ** 2,
                   viscous=max(b, 1e-3), coulomb=max(fc, 1e-2))


# ---------------------------------------------------------------- stage 2: nonlinear, simulation matching
NL_KEYS = ("kt", "rotor_J", "viscous", "coulomb", "backlash", "stribeck", "tau_i")


def identify_nonlinear(df, p, seconds=4.0):
    """Replay the dyno run in MuJoCo and fit params so simulated position, current and shaft torque match."""
    seg = df.iloc[: int(seconds / PHYS_DT)]
    dyno = Dyno(Actuator(p, 1, noise=False))

    def resid(x):
        dyno.act.p = replace(p, **dict(zip(NL_KEYS, np.exp(x))))
        dyno.m.dof_armature[0], dyno.m.dof_damping[0], dyno.m.dof_frictionloss[0] = dyno.act.joint_props()
        sim = dyno.run(seg.q_des.values, seg.tau_load.values)
        return np.concatenate([(sim.q - seg.q).values * 50, (sim.i - seg.i).values * 0.2,
                               (sim.tau_shaft - seg.tau_shaft).values * 0.5])

    x0 = np.log([getattr(p, k) for k in NL_KEYS])
    sol = least_squares(resid, x0, bounds=(x0 - 2.5, x0 + 2.5), diff_step=0.03, max_nfev=40)
    return replace(p, **dict(zip(NL_KEYS, np.exp(sol.x))))


def identify_thermal(df, p, k=10):
    """Fit R_th, C_th of the winding model  C dT/dt = i^2 R(T) - (T - T_amb)/R_th  to the temperature log."""
    i2 = df.i.values[: len(df) // k * k].reshape(-1, k).mean(1) ** 2
    T_log, dt = df["T"].values[::k][: len(i2)], PHYS_DT * k

    def resid(x):
        R_th, C_th = np.exp(x)
        T, out = T_log[0], np.empty(len(i2))
        for n, q in enumerate(i2):
            T += dt * (q * p.R * (1 + 3.9e-3 * (T - 25)) - (T - p.T_amb) / R_th) / C_th
            out[n] = T
        return out - T_log

    sol = least_squares(resid, np.log([p.R_th, p.C_th]), diff_step=0.01)
    return replace(p, R_th=float(np.exp(sol.x[0])), C_th=float(np.exp(sol.x[1])))


# ---------------------------------------------------------------- learned actuator model
def net_features(df):
    e, qd = (df.q_des - df.q).values, df.qd.values
    L = LAGS.max()
    X = np.column_stack([c[L - l: len(df) - l] for l in LAGS for c in (e, qd)])  # [e0, qd0, e5, qd5, ...]
    return X, df.tau_shaft.values[L:]


def train_actuator_net(train_dfs, val_df, epochs=300):
    X, y = map(np.concatenate, zip(*[net_features(d) for d in train_dfs]))
    Xv, yv = net_features(val_df)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.Softsign(), nn.Linear(64, 64), nn.Softsign(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, yt = torch.tensor((X - mu) / sd, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)[:, None]
    for ep in range(epochs):
        for idx in torch.randperm(len(Xt)).split(2048):
            loss = ((net(Xt[idx]) - yt[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    with torch.no_grad():
        val = float(torch.sqrt(((net(torch.tensor((Xv - mu) / sd, dtype=torch.float32))[:, 0] - torch.tensor(yv)) ** 2).mean()))
    lin = [m for m in net if isinstance(m, nn.Linear)]
    w = {f"W{k}": l.weight.detach().numpy().T for k, l in enumerate(lin)}
    w.update({f"b{k}": l.bias.detach().numpy() for k, l in enumerate(lin)}, mu=mu, sd=sd, lags=LAGS)
    np.savez(ART / "actuator_net.npz", **w)
    return val


# ---------------------------------------------------------------- self-tuning
def autotune(p, J, amp=0.5, zeta=1.0):
    """Self-tuning: pole-placement PD gains (kp = J wn^2, kd = 2 zeta J wn - b) on the identified plant; pick the
    bandwidth wn that settles fastest without overshoot on the identified digital twin (current limits,
    backlash and friction included), not on the hardware."""
    best = None
    for wn in np.arange(30, 121, 10):
        kp, kd = J * wn ** 2, max(2 * zeta * J * wn - p.viscous, 0.0)
        m = step_metrics(step_test(Dyno(Actuator(replace(p, kp=kp, kd=kd), 1, noise=False)), amp), amp)
        if m["overshoot_pct"] < 1.0 and (best is None or m["settle_ms"] < best[2]):
            best = (kp, kd, m["settle_ms"])
    return best[:2]


def step_metrics(df, amp):
    q = df.q_true.values
    band = np.abs(q - amp) > 0.02 * amp
    settle = (np.where(band)[0].max() + 1) * PHYS_DT if band.any() else 0.0
    return dict(overshoot_pct=round(float(max(q.max() - amp, 0) / amp * 100), 2), settle_ms=round(settle * 1000, 1))


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main():
    for d in (ART, RES, DATA):
        d.mkdir(exist_ok=True)
    print("collecting dyno data ...")
    runs = [collect(s, 40.0, amp=a) for s, a in [(1, 1.0), (2, 0.6), (3, 1.4)]]
    hot = collect(4, 120.0, load=12.0)                  # long high-load run for the thermal model
    val = collect(99, 20.0)                             # held-out validation run

    print("identifying ...")
    p = identify_linear(runs[0])
    p = identify_nonlinear(runs[1], p)
    p = identify_thermal(hot, p)
    (ART / "identified_params.json").write_text(json.dumps(p.to_dict(), indent=2))

    print("training ActuatorNet ...")
    net_rmse = train_actuator_net(runs + [hot], val)

    # replay the validation run in each simulator and compare with the hardware log
    sims = {"nominal (datasheet)": Actuator(NOMINAL, 1, noise=False),
            "identified": Actuator(p, 1, noise=False),
            "ActuatorNet": NetActuator(ART / "actuator_net.npz", 1, noise=False)}
    report = {"param_table": {k: dict(datasheet=getattr(NOMINAL, k), identified=round(getattr(p, k), 6),
                                      ground_truth=getattr(HARDWARE, k))
                              for k in ("kt", "rotor_J", "viscous", "coulomb", "backlash", "stribeck", "tau_i", "R_th", "C_th")},
              "replay": {}, "actuator_net_val_torque_rmse": round(net_rmse, 4)}
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    w = slice(int(2 / PHYS_DT), int(5 / PHYS_DT))
    ax[0].plot(val.t[w], val.q[w], "k", lw=2, label="hardware")
    ax[1].plot(val.t[w], val.tau_shaft[w], "k", lw=2, label="hardware")
    for name, act in sims.items():
        sim = Dyno(act).run(val.q_des.values, val.tau_load.values)
        report["replay"][name] = dict(q_rmse_mrad=round(rmse(sim.q, val.q) * 1e3, 3),
                                      torque_rmse_Nm=round(rmse(sim.tau_shaft, val.tau_shaft), 4))
        ax[0].plot(sim.t[w], sim.q[w], lw=1, label=name)
        ax[1].plot(sim.t[w], sim.tau_shaft[w], lw=1, label=name)
    ax[0].set_ylabel("position [rad]"); ax[1].set_ylabel("shaft torque [Nm]"); ax[1].set_xlabel("t [s]")
    ax[0].legend(); ax[0].set_title("Held-out dyno run: simulator replay vs hardware")
    fig.tight_layout(); fig.savefig(RES / "sysid_replay.png", dpi=120)

    # self-tuning: PD gains from the identified plant vs factory gains
    kp, kd = autotune(p, J_LOAD + p.armature)
    st = {}
    for name, pp in {"factory": HARDWARE, "auto-tuned": replace(HARDWARE, kp=kp, kd=kd)}.items():
        st[name] = dict(kp=round(pp.kp, 2), kd=round(pp.kd, 3),
                        **step_metrics(step_test(Dyno(Actuator(pp, 1, np.random.default_rng(0)))), 0.5))
    report["autotune_step_0p5rad"] = st
    (RES / "sysid_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
