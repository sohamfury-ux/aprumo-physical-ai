"""Single-actuator dyno in MuJoCo: actuator -> torque transducer -> flywheel, with a load motor.

Produces the same logs a real dyno run gives: commanded target, motor-encoder position, velocity,
phase current, winding temperature, accelerometer, shaft torque and load torque.
"""
import mujoco
import numpy as np
import pandas as pd

from .actuator import Actuator, PHYS_DT

J_LOAD = 0.02  # known flywheel inertia [kg m^2]

XML = f"""<mujoco><option timestep="{PHYS_DT}" gravity="0 0 0" integrator="implicitfast"/>
<worldbody><body name="flywheel"><joint name="shaft" type="hinge" axis="0 0 1"/>
<inertial pos="0 0 0" mass="4" diaginertia="0.01 0.01 {J_LOAD}"/></body></worldbody></mujoco>"""


class Dyno:
    def __init__(self, actuator):
        self.m = mujoco.MjModel.from_xml_string(XML)
        self.d = mujoco.MjData(self.m)
        self.act = actuator
        self.m.dof_armature[0], self.m.dof_damping[0], self.m.dof_frictionloss[0] = actuator.joint_props()

    def run(self, q_des, tau_load=None, T0=None, mode="pd"):
        m, d, a = self.m, self.d, self.act
        mujoco.mj_resetData(m, d)
        a.reset(q0=[0.0], T0=T0)
        n = len(q_des)
        tau_load = np.zeros(n) if tau_load is None else tau_load
        cols = ("q", "qd", "i", "T", "vib", "tau_shaft", "q_true")
        log = {k: np.zeros(n) for k in cols}
        for k in range(n):
            tau = a.step(np.array([q_des[k]]), d.qpos[:1].copy(), d.qvel[:1].copy(), PHYS_DT, mode)
            d.qfrc_applied[0] = tau[0] + tau_load[k]
            mujoco.mj_step(m, d)
            s = a.sens
            for c in ("q", "qd", "i", "T", "vib"):
                log[c][k] = s[c][0]
            log["tau_shaft"][k] = J_LOAD * d.qacc[0] - tau_load[k]   # torque-transducer reading
            log["q_true"][k] = d.qpos[0]
        return pd.DataFrame(dict(t=np.arange(n) * PHYS_DT, q_des=q_des, tau_load=tau_load, **log))


def excitation(duration, rng, amp=1.0, load=6.0):
    """Mixed excitation: multisine + random steps + chirp targets, piecewise-constant load torque."""
    t = np.arange(int(duration / PHYS_DT)) * PHYS_DT
    n3 = len(t) // 3
    f = rng.uniform(0.2, 6.0, 8)
    ms = sum(np.sin(2 * np.pi * fi * t + rng.uniform(0, 2 * np.pi)) / (1 + fi) for fi in f)
    steps = piecewise(len(t), rng, 1.5, 50, 600)
    tc = t[:n3]
    chirp = 0.6 * np.sin(2 * np.pi * (0.1 * tc + (8.0 - 0.1) / (2 * tc[-1]) * tc ** 2))
    q_des = amp * np.concatenate([ms[:n3], steps[n3:2 * n3], chirp, np.zeros(len(t) - 3 * n3)])
    return q_des, piecewise(len(t), rng, load, 250, 2500)


def piecewise(n, rng, amp, min_len, max_len):
    k = n // min_len + 1
    return np.repeat(rng.uniform(-amp, amp, k), rng.integers(min_len, max_len, k))[:n]


def step_test(dyno, amp=0.5, duration=1.0):
    q_des = np.full(int(duration / PHYS_DT), amp)
    return dyno.run(q_des)
