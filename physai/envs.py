"""MuJoCo robots driven by the actuator model (Gymnasium API).

    reach  - 2-DOF arm in the vertical plane, random payload, reach a target (manipulation)
    run    - planar 4-actuator legged runner (locomotion)

Policy (50 Hz) sends joint position targets (incremental for reach, absolute for run); firmware PD + actuator model run at 500 Hz.
actuator: 'ideal' (perfect torque source), 'nominal' (datasheet), 'identified' (sysid), 'net' (ActuatorNet)
hardware=True: the stand-in for the real robot (true actuator params, 1-step latency, warm motors).
"""
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from .actuator import Actuator, NetActuator, ActuatorParams, NOMINAL, HARDWARE, PHYS_DT, CONTROL_DT, randomize

ART = Path("artifacts")
DELTA = 0.15   # reach: max joint-target change per 20 ms step [rad]

REACH_XML = f"""<mujoco model="arm"><compiler angle="radian"/><option timestep="{PHYS_DT}" integrator="implicitfast"/>
<asset><texture type="skybox" builtin="gradient" rgb1=".5 .7 .9" rgb2=".1 .1 .2" width="256" height="256"/></asset>
<default><geom contype="0" conaffinity="0"/></default>
<worldbody><light pos="0 -1 1.5"/><camera name="cam" pos="0 -1.6 0" xyaxes="1 0 0 0 0 1"/>
  <geom type="cylinder" fromto="0 .05 0 0 -.05 0" size=".05" rgba=".2 .2 .2 1"/>
  <body name="upper"><joint name="shoulder" type="hinge" axis="0 -1 0" range="-3.1 3.1"/>
    <geom type="capsule" fromto="0 0 0 .3 0 0" size=".03" mass="1.0" rgba=".2 .3 .6 1"/>
    <body name="fore" pos=".3 0 0"><joint name="elbow" type="hinge" axis="0 -1 0" range="-2.6 2.6"/>
      <geom type="capsule" fromto="0 0 0 .25 0 0" size=".025" mass=".6" rgba=".2 .3 .6 1"/>
      <body name="hand" pos=".25 0 0"><geom type="sphere" size=".04" mass=".5" rgba=".8 .3 .2 1"/><site name="ee"/></body>
    </body></body>
  <body name="target" mocap="true"><site name="target" type="sphere" size=".035" rgba="0 .8 0 .8"/></body>
</worldbody></mujoco>"""


def _leg(name, x):
    return f"""<body name="{name}thigh" pos="{x} 0 0"><joint name="{name}hip" type="hinge" axis="0 1 0" range="-1.2 1.2"/>
      <geom type="capsule" fromto="0 0 0 0 0 -.2" size=".035" mass=".6"/>
      <body name="{name}shin" pos="0 0 -.2"><joint name="{name}knee" type="hinge" axis="0 1 0" range="-2.0 0.3"/>
        <geom type="capsule" fromto="0 0 0 0 0 -.2" size=".03" mass=".4"/></body></body>"""


RUN_XML = f"""<mujoco model="runner"><compiler angle="radian"/><option timestep="{PHYS_DT}" integrator="implicitfast"/>
<asset><texture type="skybox" builtin="gradient" rgb1=".5 .7 .9" rgb2=".1 .1 .2" width="256" height="256"/>
<texture name="grid" type="2d" builtin="checker" width="256" height="256" rgb1=".85 .85 .85" rgb2=".65 .65 .65"/>
<material name="grid" texture="grid" texrepeat="100 4"/></asset>
<default><geom contype="1" conaffinity="0" friction="1 .1 .1" rgba=".2 .3 .6 1"/></default>
<worldbody><light pos="0 0 3" dir="0 0 -1" directional="true"/>
  <geom name="floor" type="plane" size="100 2 .1" conaffinity="1" material="grid"/>
  <body name="torso" pos="0 0 .44"><camera name="cam" mode="trackcom" pos="0 -2 .2" xyaxes="1 0 0 0 0 1"/>
    <joint name="rootx" type="slide" axis="1 0 0"/><joint name="rootz" type="slide" axis="0 0 1"/>
    <joint name="rooty" type="hinge" axis="0 1 0"/>
    <geom type="capsule" fromto="-.25 0 0 .25 0 0" size=".05" mass="4"/>
    {_leg("b", -0.25)}{_leg("f", 0.25)}
  </body></worldbody></mujoco>"""

TASKS = dict(reach=(REACH_XML, ["shoulder", "elbow"], 150), run=(RUN_XML, ["bhip", "bknee", "fhip", "fknee"], 500))


def base_params(actuator):
    if actuator == "identified" and (ART / "identified_params.json").exists():
        return ActuatorParams.from_dict(json.loads((ART / "identified_params.json").read_text()))
    if actuator == "identified":
        raise FileNotFoundError("run `python -m physai.sysid` first")
    return NOMINAL


class ActuatedEnv(gym.Env):
    def __init__(self, task="reach", actuator="identified", randomize=False, hardware=False, seed=None):
        xml, joints, self.horizon = TASKS[task]
        self.task, self.kind, self.dr, self.hw = task, actuator, randomize, hardware
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        jid = [self.m.joint(j).id for j in joints]
        self.qadr, self.dadr = self.m.jnt_qposadr[jid], self.m.jnt_dofadr[jid]
        self.lo, self.hi = self.m.jnt_range[jid].T
        self.n = len(jid)
        self.params = HARDWARE if hardware else base_params(actuator)
        self.mass0, self.fric0 = self.m.body_mass.copy(), self.m.geom_friction.copy()
        self.n_sub = int(round(CONTROL_DT / PHYS_DT))
        if task == "reach":
            self.ee = self.m.site("ee").id
        self.rng = np.random.default_rng(seed)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.n,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (len(self.reset(seed=seed)[0]),), np.float32)

    # ------------------------------------------------------------------ episode setup + domain randomisation
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d, r = self.m, self.d, self.rng
        mujoco.mj_resetData(m, d)
        p = randomize(self.params, r) if self.dr else self.params
        m.body_mass[:] = self.mass0 * (r.uniform(0.85, 1.15, m.nbody) if self.dr else 1.0)
        m.geom_friction[:, 0] = self.fric0[:, 0] * (r.uniform(0.6, 1.3) if self.dr else 1.0)
        if self.task == "reach":
            m.body_mass[m.body("hand").id] = r.uniform(0.1, 1.0) if self.dr else 0.5      # payload
            ang, rad = r.uniform(-np.pi, np.pi), r.uniform(0.15, 0.5)
            self.goal = np.array([rad * np.cos(ang), 0, rad * np.sin(ang)])
            d.mocap_pos[0] = self.goal
        if self.kind == "net" and not self.hw:
            self.act = NetActuator(ART / "actuator_net.npz", self.n, r)
        else:
            self.act = Actuator(p, self.n, r, noise=True, ideal=self.kind == "ideal" and not self.hw)
        m.dof_armature[self.dadr], m.dof_damping[self.dadr], m.dof_frictionloss[self.dadr] = self.act.joint_props()
        d.qpos[self.qadr] += r.uniform(-0.1, 0.1, self.n)
        mujoco.mj_forward(m, d)
        T0 = r.uniform(25, 85) if self.dr else (45.0 if self.hw else 25.0)
        self.act.reset(q0=d.qpos[self.qadr], T0=T0)
        self.delay = int(r.integers(0, 2)) if self.dr else int(self.hw)            # control latency [steps]
        self.a_prev = self.a_pending = np.zeros(self.n)
        self.q_des = d.qpos[self.qadr].copy()
        self.t = 0
        return self._obs(), {}

    # ------------------------------------------------------------------ control step
    def step(self, a):
        a = np.clip(np.asarray(a, float), -1, 1)
        a_exec, self.a_pending = (self.a_pending, a) if self.delay else (a, a)
        if self.task == "reach":   # incremental targets: precise holding, no chatter at full current
            self.q_des = np.clip(self.q_des + DELTA * a_exec, self.lo, self.hi)
        else:                      # absolute targets over the joint range (gait)
            self.q_des = self.lo + (a_exec + 1) / 2 * (self.hi - self.lo)
        m, d, loss = self.m, self.d, 0.0
        for _ in range(self.n_sub):
            d.qfrc_applied[self.dadr] = self.act.step(self.q_des, d.qpos[self.qadr], d.qvel[self.dadr])
            mujoco.mj_step(m, d)
            loss += self.act.copper_loss()
        P = loss / self.n_sub                                   # copper loss [W]
        smooth = float(np.sum((a - self.a_prev) ** 2))
        self.a_prev, self.t = a, self.t + 1
        if self.task == "reach":
            dist = float(np.linalg.norm(d.site_xpos[self.ee] - self.goal))
            r, term, info = -dist - 1e-3 * P - 0.02 * smooth, False, dict(dist=dist)
        else:
            vx, z, pitch = d.qvel[0], d.qpos[1] + 0.44, d.qpos[2]
            term = bool(z < 0.2 or abs(pitch) > 1.0)
            r, info = 2.0 * vx + 0.5 - 1e-3 * P - 0.02 * smooth, dict(vx=vx)
        info.update(P=P, T_max=float(self.act.T.max()))
        return self._obs(), r, term, self.t >= self.horizon, info

    def _obs(self):
        s, d = self.act.sens, self.d
        common = [s["q"], 0.1 * s["qd"], s["i"] / 18.0, (s["T"] - 25) / 50, self.a_prev]
        if self.task == "reach":
            tgt = self.goal[[0, 2]]
            ee = d.site_xpos[self.ee][[0, 2]]
            extra = [np.sin(s["q"]), np.cos(s["q"]), tgt, ee - tgt, self.q_des - s["q"]]
        else:   # torso state (IMU + state estimator on the real robot)
            extra = [[d.qpos[1], d.qpos[2], d.qvel[0], d.qvel[1], d.qvel[2]]]
        return np.concatenate(common + extra).astype(np.float32)
