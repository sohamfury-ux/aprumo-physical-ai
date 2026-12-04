# Physical AI for Smart Actuators

An end-to-end physical-AI stack for a robot actuator module (frameless BLDC + gear reducer + encoder + drive):

**actuator model in MuJoCo → system identification from dyno data → learned actuator model → RL (PPO / SAC written from scratch) for manipulation and locomotion → sim-to-real with domain randomisation → current / temperature / vibration health monitoring → ONNX / INT8 / TensorRT edge deployment in a fixed-rate control loop (with a ROS 2 node).**

Every number below comes from the code in this repo (`results/*.json`).

> **About "hardware" in this repo.** I don't have a physical actuator, so `physai/actuator.py` defines `HARDWARE`, a hidden parameter set that stands in for the real unit (different kt, rotor inertia, friction, Stribeck effect, backlash, current-loop lag, thermal constants), plus sensor noise, encoder quantisation, warm motors and one step of control latency. System identification never reads `HARDWARE`: it only sees dyno logs (CSV). Policies are trained in a simulator that does not know `HARDWARE` and are then tested on it. The deployment path (ONNX → bus `read()/write()` → ROS 2 node) is the same one I would use on a real robot; only the bus class changes.

---

## Map: job description → code

| JD requirement | Where |
|---|---|
| Model actuators in simulation (MuJoCo): torque limits, friction, backlash, motor dynamics | [`physai/actuator.py`](physai/actuator.py): FOC current loop, current limit, back-EMF torque–speed curve, thermal model with derating, temperature-dependent R and kt, Coulomb + viscous + Stribeck friction, backlash, rotor inertia (MuJoCo armature), encoder / current / temperature / accelerometer models. Numba-compiled, 500 Hz |
| System identification on dyno data | [`physai/dyno.py`](physai/dyno.py) (MuJoCo dyno with flywheel, load motor, torque transducer), [`physai/sysid.py`](physai/sysid.py): linear least squares, then a nonlinear fit by simulation matching, then a thermal ODE fit |
| RL policies (PPO, SAC) for locomotion and manipulation | [`physai/rl.py`](physai/rl.py) (both written from scratch: GAE, clipping, twin-Q, automatic entropy tuning), [`physai/envs.py`](physai/envs.py) (`reach`: 2-DOF arm with random payload; `run`: planar 4-actuator legged robot) |
| Sim-to-real: domain randomisation + learned actuator models | `randomize()` in `actuator.py` + mass/friction/payload/latency/temperature DR in `envs.py`; ActuatorNet (`NetActuator`, `train_actuator_net`); study in [`physai/train.py`](physai/train.py) |
| Anomaly detection + predictive maintenance on current, temperature, vibration | [`physai/health.py`](physai/health.py): fleet run-to-failure data, autoencoder anomaly detector, RUL regression, fault classifier |
| Edge deployment (ONNX, TensorRT, Jetson) | [`physai/deploy.py`](physai/deploy.py): ONNX export, parity check, INT8 quantisation, latency vs 50 Hz budget, TensorRT FP16 engine builder, real-time loop with safety layer; [`ros2/policy_node.py`](ros2/policy_node.py) |
| Actuators that tune and monitor themselves | `autotune()` in `sysid.py` (PD gains from the identified twin); self-test + self-referenced health features in `health.py` |
| Experiment tracking, data pipelines | `Logger` in `rl.py` (TensorBoard + `metrics.jsonl` + `config.json` per run); dyno CSV → identification → `artifacts/`; fleet features CSV |
| Python, PyTorch, Linux, Git, GPUs | all code; `pytest` tests; `Makefile`; `--device cuda` trains on GPU (these small MLPs run faster on CPU, which is the default) |

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests                      # actuator physics + env smoke tests

python -m physai.sysid                         # dyno data -> identified params, ActuatorNet, auto-tuned gains
python -m physai.health                        # anomaly detection / RUL / fault type

# sim-to-real study (manipulation, SAC): one run per training simulator
for v in naive nominal identified_dr actuatornet_dr; do
  python -m physai.train train --task reach --algo sac --variant $v --steps 100000
done
# locomotion (PPO)
for v in naive identified_dr; do
  python -m physai.train train --task run --algo ppo --variant $v --steps 1000000
done
python -m physai.train study --task reach      # evaluate every run in its own sim and on the hardware stand-in
python -m physai.train study --task run

python -m physai.deploy --task reach --run runs/reach_identified_dr
python -m physai.train video --task reach --run runs/reach_identified_dr --hardware
tensorboard --logdir runs
```

Or on Linux: `make all` (see [`Makefile`](Makefile)).

Results below are from one run on a laptop CPU (12 threads). Locomotion PPO (1.5 M steps) takes about 17 min per run; reach SAC (100k steps) about 55 min for 4 runs in parallel.

---

## 1. Actuator model

`Actuator.step()` runs at 500 Hz inside every simulator in this repo (robots, dyno, fleet):

```
policy (50 Hz) ── q_target ──► firmware PD (on measured state) ──► FOC current loop (1st order, tau_i)
   │ current limit ∩ voltage limit (bus V − back-EMF → torque–speed curve) ∩ thermal derating (90→120 °C)
   ▼
kt(T)·i·N·η ──► backlash (rotor crosses the gap, no torque passes) ──► − Stribeck ──► joint
                MuJoCo joint: armature = J_rotor·N², damping = viscous, frictionloss = Coulomb  (implicit, stable)
thermal:  C dT/dt = i²R(T) − (T − T_amb)/R_th          sensors: motor-side 14-bit encoder (sees the play),
                                                        current, temperature (0.5 °C), accelerometer (gear mesh + bearing)
```

It is compiled with Numba (6 µs per call for 4 joints), so a 4-actuator robot steps at about 1,500–2,000 env-steps/s per process.

## 2. System identification (dyno → simulator)

`physai/dyno.py` is a MuJoCo test bench: actuator → torque transducer → 0.02 kg·m² flywheel, with a load motor. It logs CSVs the way a real dyno does. I collected 4 runs (multisine, random steps and chirp position targets with random load torque, plus a 120 s high-load run for the thermal model), and held out 1 run for validation.

1. **Linear least squares** on `(J_load + J_arm)·a = k_τ·i − b·v − F_c·sgn(v) + τ_load`. All signals go through the same zero-phase filter, and samples near current reversals (backlash) and at low speed (stick-slip) are masked out. This gives the initial guess.
2. **Nonlinear fit by simulation matching**: replay the logged run in MuJoCo and fit kt, rotor inertia, viscous friction, Coulomb friction, backlash, Stribeck friction and current-loop lag so that simulated position, current and shaft torque match the log (`scipy.optimize.least_squares`).
3. **Thermal model**: fit R_th and C_th by integrating the winding ODE against the temperature log.

| parameter | datasheet | identified | hardware (hidden) |
|---|---|---|---|
| kt [Nm/A] | 0.100 | **0.0928** | 0.093 |
| viscous [Nm·s/rad] | 0.040 | **0.0666** | 0.065 |
| Coulomb [Nm] | 0.30 | **0.411** | 0.42 |
| Stribeck [Nm] | 0.10 | **0.235** | 0.25 |
| backlash [mrad] | 3.0 | **5.78** | 6.0 |
| current-loop τ [ms] | 0.40 | **1.13** | 0.90 |
| R_th [K/W] | 1.8 | **2.47** | 2.3 |
| C_th [J/K] | 120 | **93.9** | 95 |
| rotor inertia [kg·m²] | 4.0e-5 | 4.0e-5 | 5.2e-5 (not identifiable from this excitation) |

**Replaying the held-out dyno run** (same targets and load, compared with the hardware log):

| simulator | position RMSE [mrad] | shaft-torque RMSE [Nm] |
|---|---|---|
| datasheet model | 25.6 | 1.41 |
| **identified model** | **2.2** (11.6× lower) | **0.22** (6.3× lower) |
| ActuatorNet (learned, Hwangbo et al. 2019) | 34.5 | 1.52 |

![sysid](results/sysid_replay.png)

**ActuatorNet** is an MLP that maps a 40 ms history of position error and velocity to torque. Its one-step torque RMSE on held-out data is 0.42 Nm, but in closed-loop replay its errors accumulate, and it does worse than the identified physics model. Here the physics model has the right structure, so it wins. A learned model is the fallback when the physics model can't capture an effect.

**Self-tuning.** `autotune()` places the PD poles on the identified inertia and damping. It picks the bandwidth that settles fastest without overshoot on the identified digital twin, including current limits, backlash and friction. Checked on the hardware stand-in with a 0.5 rad step:

| gains | kp | kd | overshoot | 2 % settling time |
|---|---|---|---|---|
| factory | 60 | 1.5 | 2.8 % | 242 ms |
| **auto-tuned on the identified twin** | 290 | 5.2 | **0 %** | **68 ms** |

## 3. RL + sim-to-real

Both robots are MuJoCo models driven by the actuator model. The policy runs at 50 Hz and sends joint position targets to the firmware PD:

* **`reach`** (manipulation): 2-DOF arm in the vertical plane under gravity, with a random payload of 0.1–1.0 kg on the end effector and a random target. Actions are incremental joint targets. **SAC.**
* **`run`** (locomotion): planar legged robot with 4 actuators (hip and knee ×2), absolute joint targets. **PPO.**

Rewards are written with the actuators in mind: task term − 1e-3 × copper loss [W] (keeps motors cool) − 0.02 × ‖Δaction‖² (avoids chatter that wears the gearbox). Observations contain only what the robot can measure: motor-encoder position (including backlash), velocity, phase current, winding temperature, previous action, and task/IMU state.

**Domain randomisation** (per episode, around the *identified* parameters): kt ±8 %, R ±15 %, rotor inertia ±25 %, Coulomb/viscous ±40 %, Stribeck ±50 %, backlash ±60 %, current-loop lag ±60 %, thermal ±25 % (log-uniform); link masses ±15 %, payload, ground friction 0.6–1.3×, start temperature 25–85 °C, 0–1 step of control latency.

**Study.** Each policy is trained in a different simulator, then tested in its own simulator and on the hardware stand-in (20 episodes each, `results/sim2real_*.json`):

**Locomotion (PPO, 1.5 M steps):**

| training simulator | speed in own sim [m/s] | speed on hardware [m/s] | falls on hardware |
|---|---|---|---|
| naive: perfect torque source | 5.94 | **0.17** | **100 %** |
| identified actuator + DR | 3.41 | **2.50** | **5 %** |

The naive policy exploits torque that real actuators can't deliver (no current or voltage limit, no backlash, no friction), and it falls every time on hardware. The policy trained on the identified model with randomisation keeps 73 % of its sim speed.

| naive policy on hardware | identified + DR policy on hardware |
|---|---|
| ![](results/run_naive_on_hardware.gif) | ![](results/run_identified_dr_on_hardware.gif) |

**Manipulation (SAC):**


SAC, 100k steps per variant (launched with a 150k budget and stopped at the 100k checkpoint for time). Final distance = mean over the last 0.5 s of the episode; success = final distance < 3 cm.

| training simulator | final dist. in own sim | final dist. on hardware | success on hardware | copper loss on hardware |
|---|---|---|---|---|
| naive: perfect torque source | 6.8 cm | 8.3 cm | 0 % | **52.6 W** |
| nominal: datasheet actuator | **5.3 cm** | **30.7 cm** | 0 % | 22.9 W |
| identified actuator + DR | 8.2 cm | **8.5 cm** | 10 % | **17.6 W** |
| ActuatorNet + DR | 8.3 cm | **8.7 cm** | 15 % | **17.2 W** |

* The policy trained on the datasheet model looks best in its own simulator, but on hardware it is 6× worse: it relies on friction and backlash values that are wrong.
* The naive policy fights torque, current and backlash limits that it never saw in training. On hardware it needs 3× the copper loss of the DR policies (more heat, earlier derating) and never succeeds.
* Both domain-randomised policies lose under 0.5 cm between sim and hardware, and use the least energy.
* Absolute precision is limited by training budget: the SAC learning curves are still rising at 100k steps (about 55 min for 4 runs in parallel on a laptop CPU). More steps are the next step, not a change of method.

| naive policy on hardware | identified + DR policy on hardware |
|---|---|
| ![](results/reach_naive_on_hardware.gif) | ![](results/reach_identified_dr_on_hardware.gif) |

## 4. Health monitoring: anomaly detection + predictive maintenance

Fleet simulation: 48 actuators with unit-to-unit spread (±30 % around the hardware parameters, ambient 20–35 °C). Each unit degrades through one fault mode until failure (20–30 intervals of 50 h):

* **bearing wear**: friction ↑ and a bearing-defect vibration line (3.57× shaft order, amplitude modulated)
* **winding degradation**: phase resistance ↑ and cooling ↓
* **gear wear**: backlash ↑ and gear-mesh vibration ↑

At each interval the actuator runs a **built-in 2 s self-test** (fixed trajectory + load), plus the drive's DC-injection resistance test. Features: current RMS, temperature rise, vibration RMS / kurtosis / crest factor, 8 log-spaced vibration band energies, tracking error, and phase resistance referred to 25 °C. Each feature is **referenced to the actuator's own commissioning baseline**, so normal unit-to-unit spread doesn't look like a fault. Evaluation is on 13 held-out units:

| model | result |
|---|---|
| Autoencoder anomaly detector (trained on healthy data only) | **AUROC 0.994**, recall 1.00, precision 0.78, F1 0.88 |
| Isolation Forest baseline | AUROC 0.847 |
| Warning time: first alarm before failure | **754 h** on average |
| Remaining-useful-life regression (gradient boosting) | MAE **101 h** overall, **68 h** once degraded (lifetimes 1000–1500 h) |
| Fault-type classifier (random forest) | **100 %** (bearing / winding / gear) |

![health](results/health.png)

The anomaly scorer (feature scaling + autoencoder) is exported as one ONNX graph (`artifacts/health_ae.onnx`), so it can run on the actuator's edge computer.

## 5. Edge deployment

`python -m physai.deploy` exports the policy with observation normalisation baked in (one self-contained ONNX graph), checks it against PyTorch, quantises it to INT8, measures single-thread latency against the 20 ms control period, builds an FP16 TensorRT engine when TensorRT is present (Jetson), and runs a fixed-rate 50 Hz loop against the actuator bus with a safety layer (NaN/inf rejection, clamping, hold-last-command over 100 °C). Locomotion policy (`results/deploy_run.json`):

| | ONNX FP32 | ONNX INT8 (dynamic) |
|---|---|---|
| model size | 81 kB | 26 kB |
| latency p50 / p99, 1 CPU thread | 40 / 100 µs | 53 / 97 µs |
| share of the 20 ms control period (p99) | 0.5 % | 0.5 % |
| max action error vs PyTorch (random inputs) | 1e-6 | 0.12 |
| **closed loop on hardware** (20 episodes): speed / falls | 2.50 m/s / 15 % | 2.45 m/s / 10 % |

* Fixed-rate 50 Hz loop over the bus: p99 jitter 44 µs, no safety events.
* For this tiny MLP, INT8 is 3× smaller but not faster: quantise/dequantise overhead cancels the gain. Its action error doesn't hurt closed-loop performance; the reach policy also matches FP32 (8.3 vs 8.5 cm).
* On a Jetson I would use the FP16 TensorRT engine.
* Fall rates vary between 5 and 15 % across evaluations of the same policy. Locomotion is chaotic: a 1e-6 numeric difference changes which episodes fall.

On a Jetson the same ONNX file goes through `trtexec --onnx=policy_run.onnx --fp16`. [`ros2/policy_node.py`](ros2/policy_node.py) runs the policy in ROS 2: it subscribes to `/joint_states` and temperatures and publishes joint targets at 50 Hz.

## Repository layout

```
physai/actuator.py   actuator physics + sensors (Numba), DR, ActuatorNet runtime
physai/dyno.py       MuJoCo dyno + excitation design
physai/sysid.py      identification, ActuatorNet training, PD auto-tuning
physai/envs.py       MuJoCo robots (reach, run) driven by the actuator model
physai/rl.py         PPO, SAC, experiment logger, deployable policy module
physai/train.py      train / eval / sim-to-real study / videos
physai/health.py     fleet run-to-failure, anomaly detection, RUL, fault type, ONNX export
physai/deploy.py     ONNX, INT8, latency, TensorRT, real-time loop
ros2/policy_node.py  ROS 2 node
tests/               pytest: torque limit, torque-speed curve, thermal derating, backlash, dyno, envs
artifacts/           identified params, ActuatorNet weights, ONNX models
results/             reports (json), figures, videos
runs/                checkpoints, TensorBoard logs, metrics.jsonl, config.json
```

## Limitations / next steps on real hardware

* "Hardware" here is a hidden-parameter simulator. On a real dyno, `Dyno.run` is replaced by the bench driver and the rest of the pipeline stays the same.
* Rotor inertia wasn't identifiable from this excitation. Next: higher-frequency excitation at low load, or a free-spin coast-down test.
* ActuatorNet loses to the physics model in closed loop. Next: train it on multi-step rollouts, or use it only as a residual on top of the physics model.
* Planar robots keep training on a laptop CPU short. The actuator model and env API carry over directly to 3D MuJoCo / Isaac Lab robots.
