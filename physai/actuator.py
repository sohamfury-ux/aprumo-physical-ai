"""Smart-actuator model: frameless BLDC + FOC current loop + gear reducer (with backlash) + encoder + firmware PD.

Vectorised over n joints. Rotor inertia, viscous and Coulomb friction are handed to MuJoCo as joint
armature / damping / frictionloss (solved implicitly, so they stay stable); everything else is integrated
here at the physics rate: current loop, current + voltage (torque-speed) limits, thermal model with
derating, temperature-dependent R and kt, backlash, Stribeck friction and the sensor models
(motor-side encoder, current, temperature, accelerometer).
"""
from dataclasses import dataclass, asdict, replace, fields
import numpy as np
from numba import njit

PHYS_DT = 0.002      # physics / firmware rate: 500 Hz
CONTROL_DT = 0.02    # policy rate: 50 Hz


@dataclass
class ActuatorParams:
    kt: float = 0.10           # motor torque constant [Nm/A] (= back-EMF constant in SI)
    R: float = 0.50            # phase resistance at 25 C [ohm]
    gear: float = 10.0         # reduction ratio
    eff: float = 0.92          # gearbox efficiency
    rotor_J: float = 4e-5      # rotor inertia [kg m^2]; reflected to the joint as gear^2 * rotor_J
    v_bus: float = 48.0        # DC bus [V]
    i_max: float = 18.0        # drive current limit [A]
    tau_i: float = 4e-4        # closed current-loop time constant [s]
    coulomb: float = 0.30      # output-side Coulomb friction [Nm]
    stribeck: float = 0.10     # extra break-away friction [Nm]
    v_stribeck: float = 0.20   # Stribeck velocity [rad/s]
    viscous: float = 0.04      # viscous friction [Nm s/rad]
    backlash: float = 0.003    # total gear play [rad]
    R_th: float = 1.8          # winding -> ambient thermal resistance [K/W]
    C_th: float = 120.0        # winding thermal capacitance [J/K]
    T_amb: float = 25.0
    T_derate: float = 90.0     # current derating starts [C]
    T_max: float = 120.0       # current limit reaches 0 [C]
    enc_bits: int = 14         # motor-side encoder resolution
    kp: float = 60.0           # firmware position gain [Nm/rad]
    kd: float = 1.5            # firmware damping gain [Nm s/rad]
    vib_mesh: float = 0.02     # gear-mesh vibration [g per Nm]
    vib_bearing: float = 0.0   # bearing-defect vibration amplitude [g] (0 = healthy)
    mesh_teeth: int = 18
    bearing_order: float = 3.57  # bearing outer-race defect frequency / shaft frequency

    @property
    def armature(self):
        return self.rotor_J * self.gear ** 2

    @property
    def k_tau(self):  # current -> output torque
        return self.kt * self.gear * self.eff

    @property
    def peak_torque(self):
        return self.k_tau * self.i_max

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


# Datasheet values: what a naive simulator would use.
NOMINAL = ActuatorParams()

# Stand-in for the physical unit on the dyno / in the robot. Only the dyno and the "hardware" evaluation
# use it; system identification sees nothing but the dyno logs.
HARDWARE = replace(NOMINAL, kt=0.093, rotor_J=5.2e-5, coulomb=0.42, stribeck=0.25, viscous=0.065,
                   backlash=0.006, tau_i=9e-4, R_th=2.3, C_th=95.0)

# Domain-randomisation spread (log-uniform, +-value) around whatever params the simulator uses.
DR_SPREAD = dict(kt=0.08, R=0.15, rotor_J=0.25, coulomb=0.4, stribeck=0.5, viscous=0.4, backlash=0.6,
                 tau_i=0.6, R_th=0.25, C_th=0.25)


def randomize(p, rng, scale=1.0):
    return replace(p, **{k: getattr(p, k) * float(np.exp(rng.uniform(-s * scale, s * scale)))
                         for k, s in DR_SPREAD.items()})


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _kernel(cmd, q, qd, flags, pv, S, dt):
    pd_mode, ideal, noise = flags[0] > 0, flags[1] > 0, flags[2]
    i, T, gap, gap_v, tau_out, sq, sqd, si, sT, svib = S[0], S[1], S[2], S[3], S[4], S[5], S[6], S[7], S[8], S[9]
    (kt0, R0, gear, eff, rotor_J, v_bus, i_max, tau_i, stb, v_stb, backlash, R_th, C_th, T_amb, T_der,
     T_max, res, kp, kd, vib_mesh, vib_bear, teeth, order) = pv
    arm, h, loss = rotor_J * gear * gear, backlash / 2, 0.0
    for j in range(cmd.shape[0]):
        tc = kp * (cmd[j] - sq[j]) - kd * sqd[j] if pd_mode else cmd[j]     # firmware PD on measured state
        if ideal:                                  # perfect torque source: no motor, gearbox or thermal effects
            pk = kt0 * gear * eff * i_max
            tau_out[j] = min(max(tc, -pk), pk)
            i[j] = tau_out[j] / (kt0 * gear * eff)
            loss += i[j] * i[j] * R0
        else:
            kt = kt0 * (1 - 1e-3 * (T[j] - 25.0))              # magnets weaken with temperature
            R = R0 * (1 + 3.9e-3 * (T[j] - 25.0))              # copper resistance rises
            wm = gear * qd[j]                                   # motor speed
            il = i_max * min(max((T_max - T[j]) / (T_max - T_der), 0.0), 1.0)   # thermal derating
            lo = max(-il, (-v_bus - kt * wm) / R)               # bus voltage vs back-EMF -> torque-speed curve
            hi = min(il, (v_bus - kt * wm) / R)
            ir = min(max(tc / (kt * gear * eff), lo), hi)
            i[j] += (ir - i[j]) * (1 - np.exp(-dt / tau_i))     # closed FOC current loop (1st order)
            T[j] += dt * (i[j] * i[j] * R - (T[j] - T_amb) / R_th) / C_th
            loss += i[j] * i[j] * R
            tm = kt * i[j] * gear * eff
            # backlash: torque passes only while the teeth touch; otherwise the rotor crosses the gap
            eng = (gap[j] >= h and tm >= 0) or (gap[j] <= -h and tm <= 0)
            gap_v[j] = 0.0 if eng else gap_v[j] + dt * tm / arm
            gap[j] = min(max(gap[j] + dt * gap_v[j], -h), h)
            if abs(gap[j]) >= h:
                gap_v[j] = 0.0
            strib = stb * np.exp(-(qd[j] / v_stb) ** 2) * np.tanh(qd[j] / 0.05)
            tau_out[j] = (tm if eng else 0.0) - strib
        # sensors: motor-side encoder (sees the gear play, quantised), current, temperature, accelerometer
        qm = q[j] + gap[j]
        sq[j] = np.round(qm / res) * res
        sqd[j] = qd[j] + 0.02 * noise * np.random.randn()
        si[j] = i[j] + 0.05 * noise * np.random.randn()
        sT[j] = np.round(T[j] * 2) / 2
        ang = gear * qm
        svib[j] = (vib_mesh * abs(tau_out[j]) * np.sin(teeth * ang)
                   + vib_bear * np.sin(order * ang) * (1 + 0.5 * np.sin(ang)) + 0.01 * noise * np.random.randn())
    return loss


class Actuator:
    def __init__(self, p=NOMINAL, n=1, rng=None, noise=True, ideal=False):
        self.n, self.ideal, self.noise = n, ideal, noise
        self.rng = rng if rng is not None else np.random.default_rng()
        _seed(int(self.rng.integers(2 ** 31)))
        self._flags = np.array([1.0, float(ideal), float(noise)])
        self._flags_torque = np.array([0.0, float(ideal), float(noise)])
        self.p = p
        self.reset()

    @property
    def p(self):
        return self._p

    @p.setter
    def p(self, p):
        self._p = p
        self.pv = np.array([p.kt, p.R, p.gear, p.eff, p.rotor_J, p.v_bus, p.i_max, p.tau_i, p.stribeck,
                            p.v_stribeck, p.backlash, p.R_th, p.C_th, p.T_amb, p.T_derate, p.T_max,
                            2 * np.pi / 2 ** p.enc_bits / p.gear, p.kp, p.kd, p.vib_mesh, p.vib_bearing,
                            p.mesh_teeth, p.bearing_order], dtype=float)

    def reset(self, q0=None, T0=None):
        self.S = S = np.zeros((10, self.n))       # all state in one array -> cheap JIT call
        self.i, self.T, self.gap, self.gap_v, self.tau_out = S[0], S[1], S[2], S[3], S[4]
        self.sens = dict(q=S[5], qd=S[6], i=S[7], T=S[8], vib=S[9])
        S[1] = S[8] = self.p.T_amb if T0 is None else T0
        if q0 is not None:
            S[5] = q0
        self.loss = 0.0

    def joint_props(self):
        """(armature, damping, frictionloss) for the MuJoCo joint this actuator drives."""
        p = self.p
        return (0.0, 0.0, 0.0) if self.ideal else (p.armature, p.viscous, p.coulomb)

    def copper_loss(self):
        return self.loss

    def step(self, cmd, q, qd, dt=PHYS_DT, mode="pd"):
        """cmd: position target (mode='pd', firmware PD) or torque (mode='torque'). Returns joint torque."""
        flags = self._flags if mode == "pd" else self._flags_torque
        self.loss = _kernel(np.asarray(cmd, float), q, qd, flags, self.pv, self.S, dt)
        return self.tau_out


class NetActuator:
    """Learned actuator model (ActuatorNet, Hwangbo et al. 2019): MLP on a history of position error and
    velocity -> joint torque. Replaces the whole PD + motor + gearbox + friction chain in simulation."""

    def __init__(self, path, n=1, rng=None, noise=True, p=NOMINAL):
        w = np.load(path)
        self.W = [(w[f"W{k}"], w[f"b{k}"]) for k in range(3)]
        self.mu, self.sd, self.lags = w["mu"], w["sd"], w["lags"].astype(int)
        self.p, self.n, self.noise = p, n, noise
        self.rng = rng if rng is not None else np.random.default_rng()
        self.reset()

    def reset(self, q0=None, T0=None):
        z = np.zeros(self.n)
        self.hist = np.zeros((self.lags.max() + 1, 2, self.n))
        self.i, self.tau_out, self.T = z.copy(), z.copy(), np.full(self.n, self.p.T_amb if T0 is None else T0)
        self.sens = dict(q=z.copy() if q0 is None else np.array(q0, float), qd=z.copy(), i=z.copy(),
                         T=self.T.copy(), vib=z.copy())

    def joint_props(self):
        return 0.0, 0.0, 0.0

    def copper_loss(self):
        return float(np.sum(self.i ** 2 * self.p.R))

    def forward(self, x):
        h = (x - self.mu) / self.sd
        for k, (W, b) in enumerate(self.W):
            h = h @ W + b
            if k < 2:
                h = h / (1 + np.abs(h))  # softsign
        return h[..., 0]

    def step(self, cmd, q, qd, dt=PHYS_DT, mode="pd"):
        s = self.sens
        self.hist = np.roll(self.hist, 1, axis=0)
        self.hist[0] = cmd - s["q"], s["qd"]
        x = self.hist[self.lags].transpose(2, 0, 1).reshape(self.n, -1)
        self.tau_out = self.forward(x)
        self.i = self.tau_out / self.p.k_tau
        nz = (lambda sd: sd * self.rng.standard_normal(self.n)) if self.noise else (lambda sd: 0.0)
        res = 2 * np.pi / 2 ** self.p.enc_bits / self.p.gear
        s.update(q=np.round(q / res) * res, qd=qd + nz(0.02), i=self.i + nz(0.05))
        return self.tau_out
