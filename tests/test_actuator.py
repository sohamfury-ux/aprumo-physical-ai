import numpy as np
from dataclasses import replace

from physai.actuator import Actuator, NOMINAL, HARDWARE, PHYS_DT
from physai.dyno import Dyno
from physai.envs import ActuatedEnv


def test_torque_limit():
    a = Actuator(NOMINAL, 1, noise=False)
    for _ in range(200):
        tau = a.step(np.array([100.0]), np.zeros(1), np.zeros(1), mode="torque")
    assert abs(tau[0]) <= NOMINAL.peak_torque + 1e-6


def test_torque_speed_curve():
    """Back-EMF limits torque at high speed."""
    a = Actuator(NOMINAL, 1, noise=False)
    fast = np.array([0.95 * NOMINAL.v_bus / (NOMINAL.kt * NOMINAL.gear)])
    for _ in range(200):
        tau = a.step(np.array([100.0]), np.zeros(1), fast, mode="torque")
    assert tau[0] < 0.4 * NOMINAL.peak_torque


def test_heating_and_derating():
    a = Actuator(NOMINAL, 1, noise=False)
    for _ in range(500):
        a.step(np.array([100.0]), np.zeros(1), np.zeros(1), mode="torque")
    assert a.T[0] > 25.5                                   # full current heats the winding
    a.reset(T0=110.0)
    for _ in range(50):
        tau = a.step(np.array([100.0]), np.zeros(1), np.zeros(1), mode="torque")
    assert tau[0] < 0.5 * NOMINAL.peak_torque              # hot motor is derated


def test_backlash_delays_reversal():
    def lag(p):
        a = Actuator(p, 1, noise=False)
        a.gap[:] = p.backlash / 2
        for k in range(200):
            if a.step(np.array([-2.0]), np.zeros(1), np.zeros(1), mode="torque")[0] < -1.0:
                return k
    assert lag(replace(NOMINAL, backlash=0.02)) > lag(NOMINAL)


def test_dyno_shaft_torque_balances_load():
    df = Dyno(Actuator(HARDWARE, 1, noise=False)).run(np.zeros(1500), np.full(1500, 3.0))
    assert abs(df.tau_shaft.values[-100:].mean() + 3.0) < 0.1


def test_envs_step():
    for task in ("reach", "run"):
        for kw in (dict(actuator="ideal"), dict(actuator="nominal", randomize=True), dict(hardware=True, actuator="nominal")):
            e = ActuatedEnv(task, seed=0, **kw)
            o, r, *_ = e.step(e.action_space.sample())
            assert o.shape == e.observation_space.shape and np.isfinite(r)
