"""Anomaly detection and predictive maintenance from motor current, temperature and vibration.

Fleet run-to-failure data: every unit degrades through one fault mode (bearing wear, winding
degradation, gear wear). At each maintenance interval it runs a 2 s built-in self-test cycle and logs
current, temperature, accelerometer and encoder, plus a DC-injection phase-resistance measurement. Each actuator compares itself with its own
commissioning baseline, so unit-to-unit spread does not look like a fault.

    python -m physai.health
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
from scipy.stats import kurtosis
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, mean_absolute_error, confusion_matrix

from .actuator import Actuator, HARDWARE, PHYS_DT, randomize
from .dyno import Dyno

MODES = ("bearing", "winding", "gear")
HOURS = 50            # hours between self-tests
ART, RES, DATA = Path("artifacts"), Path("results"), Path("data")


def degrade(p, mode, s):
    if mode == "bearing":
        return replace(p, coulomb=p.coulomb * (1 + 1.5 * s), viscous=p.viscous * (1 + 2 * s), vib_bearing=0.3 * s)
    if mode == "winding":
        return replace(p, R=p.R * (1 + 0.8 * s), R_th=p.R_th * (1 + 0.6 * s))
    return replace(p, backlash=p.backlash * (1 + 5 * s), vib_mesh=p.vib_mesh * (1 + 4 * s))


T_TEST = np.arange(int(2.0 / PHYS_DT)) * PHYS_DT
Q_TEST = 0.8 * np.sin(2 * np.pi * 1.5 * T_TEST) + 0.3 * np.sign(np.sin(2 * np.pi * 0.5 * T_TEST))
LOAD_TEST = np.where(T_TEST < 1.0, 4.0, -4.0)


def features(df, r_dc):
    i, T, vib, err = df.i.values, df["T"].values, df.vib.values, (df.q_des - df.q).values
    spec = np.abs(np.fft.rfft(vib * np.hanning(len(vib)))) ** 2
    freqs = np.fft.rfftfreq(len(vib), PHYS_DT)
    edges = np.geomspace(2, 250, 9)
    bands = [np.log(spec[(freqs >= a) & (freqs < b)].sum() + 1e-9) for a, b in zip(edges[:-1], edges[1:])]
    return np.array([np.sqrt(np.mean(i ** 2)), np.mean(np.abs(i)), T[-1] - T[0],
                     np.sqrt(np.mean(vib ** 2)), kurtosis(vib), np.abs(vib).max() / (np.sqrt(np.mean(vib ** 2)) + 1e-9),
                     np.sqrt(np.mean(err ** 2)), np.abs(err).max(),
                     r_dc / (1 + 3.9e-3 * (T[-1] - 25))] + bands)          # phase resistance referred to 25 C


FEATURES = (["i_rms", "i_mean_abs", "T_rise", "vib_rms", "vib_kurtosis", "vib_crest", "track_err_rms",
             "track_err_max", "R_25"] + [f"vib_band{k}" for k in range(8)])


def simulate_fleet(n_units=48, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_units):
        mode, life, k = MODES[u % 3], int(rng.integers(20, 31)), rng.uniform(1.5, 3.0)
        base = replace(randomize(HARDWARE, rng, 0.3), T_amb=rng.uniform(20, 35))
        for t in range(life + 1):
            s = (t / life) ** k
            p = degrade(base, mode, s)
            act = Actuator(p, 1, rng)
            df = Dyno(act).run(Q_TEST, LOAD_TEST, T0=p.T_amb + rng.uniform(0, 15))
            # drive's DC-injection resistance test at standstill (1 % measurement noise)
            r_dc = p.R * (1 + 3.9e-3 * (act.T[0] - 25)) * (1 + 0.01 * rng.standard_normal())
            rows.append(dict(unit=u, mode=mode, t=t, severity=s, rul_h=(life - t) * HOURS, x=features(df, r_dc)))
    return rows


class AE(nn.Module):
    """Autoencoder with the feature scaler baked in: raw features -> reconstruction error (anomaly score)."""

    def __init__(self, n, mu, sd):
        super().__init__()
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(n, 16), nn.ELU(), nn.Linear(16, 4), nn.ELU(), nn.Linear(4, 16), nn.ELU(),
                                 nn.Linear(16, n))

    def forward(self, x):
        z = (x - self.mu) / self.sd
        return ((self.net(z) - z) ** 2).mean(-1)


def main():
    for d in (ART, RES, DATA):
        d.mkdir(exist_ok=True)
    print("simulating fleet run-to-failure ...")
    rows = simulate_fleet()
    unit = np.array([r["unit"] for r in rows])
    X_abs = np.stack([r["x"] for r in rows])
    base = {u: X_abs[unit == u][:3].mean(0) for u in np.unique(unit)}   # commissioning baseline: first 3 tests
    X = X_abs - np.stack([base[u] for u in unit])                         # self-referenced features
    sev = np.array([r["severity"] for r in rows])
    rul = np.array([r["rul_h"] for r in rows])
    mode = np.array([r["mode"] for r in rows])
    y = sev > 0.25
    import pandas as pd
    pd.DataFrame(X, columns=[f"d_{f}" for f in FEATURES]).assign(
        unit=unit, mode=mode, severity=sev, rul_h=rul).to_csv(DATA / "fleet_features.csv", index=False)

    test = unit % 10 >= 7                                                 # 30 % of units held out
    healthy_tr = (~test) & (sev < 0.1)
    mu, sd = X[healthy_tr].mean(0), X[healthy_tr].std(0) + 1e-6

    # --- anomaly detection: autoencoder trained on healthy data only
    torch.manual_seed(0)
    ae = AE(X.shape[1], mu, sd)
    opt = torch.optim.Adam(ae.net.parameters(), 1e-3)
    Xh = torch.tensor(X[healthy_tr], dtype=torch.float32)
    for _ in range(1500):
        loss = ae(Xh).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        score = ae(torch.tensor(X, dtype=torch.float32)).numpy()
    thr = np.percentile(score[healthy_tr], 99)
    pr, rc, f1, _ = precision_recall_fscore_support(y[test], score[test] > thr, average="binary")
    iso = IsolationForest(random_state=0).fit((X[healthy_tr] - mu) / sd)
    iso_auc = roc_auc_score(y[test], -iso.score_samples((X[test] - mu) / sd))
    lead = []                                                             # warning time before failure
    for u in np.unique(unit[test]):
        m = unit == u
        flagged = np.where(score[m] > thr)[0]
        lead.append(rul[m][flagged[0]] if len(flagged) else 0.0)

    # --- predictive maintenance: remaining useful life + fault type
    rul_model = GradientBoostingRegressor(random_state=0).fit(X[~test], rul[~test])
    rul_pred = rul_model.predict(X[test])
    late = sev[test] > 0.25
    clf = RandomForestClassifier(300, random_state=0).fit(X[~test & y], mode[~test & y])
    mode_pred = clf.predict(X[test & y])

    report = dict(
        units=int(len(np.unique(unit))), self_tests=len(rows), held_out_units=int(len(np.unique(unit[test]))),
        anomaly_autoencoder=dict(auroc=round(roc_auc_score(y[test], score[test]), 4), precision=round(pr, 3),
                                 recall=round(rc, 3), f1=round(f1, 3), threshold=float(thr),
                                 mean_warning_before_failure_h=round(float(np.mean(lead)), 1)),
        anomaly_isolation_forest_auroc=round(iso_auc, 4),
        rul_mae_h=round(mean_absolute_error(rul[test], rul_pred), 1),
        rul_mae_h_degraded=round(mean_absolute_error(rul[test][late], rul_pred[late]), 1),
        fault_type_accuracy=round(float(np.mean(mode_pred == mode[test & y])), 4),
        fault_confusion=dict(labels=list(MODES), matrix=confusion_matrix(mode[test & y], mode_pred, labels=list(MODES)).tolist()))
    (RES / "health_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    # --- edge export: anomaly scorer as a self-contained ONNX graph
    torch.onnx.export(ae, torch.zeros(1, X.shape[1]), ART / "health_ae.onnx", input_names=["features"],
                      output_names=["anomaly_score"], dynamic_axes={"features": {0: "n"}}, opset_version=17)
    (ART / "health_ae_meta.json").write_text(json.dumps(dict(threshold=float(thr), features=FEATURES)))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for md in MODES:
        u = unit[test & (mode == md)][0]
        m = unit == u
        ax[0].plot(np.arange(m.sum()) * HOURS, score[m], "o-", label=f"unit {u} ({md})")
    ax[0].axhline(thr, color="k", ls="--", label="threshold")
    ax[0].set_yscale("log"); ax[0].set_xlabel("operating hours"); ax[0].set_ylabel("anomaly score"); ax[0].legend()
    ax[1].scatter(rul[test], rul_pred, s=8, c=sev[test], cmap="viridis")
    ax[1].plot([0, rul.max()], [0, rul.max()], "k--")
    ax[1].set_xlabel("true RUL [h]"); ax[1].set_ylabel("predicted RUL [h]"); ax[1].set_title("RUL (held-out units)")
    fig.tight_layout(); fig.savefig(RES / "health.png", dpi=120)


if __name__ == "__main__":
    main()
