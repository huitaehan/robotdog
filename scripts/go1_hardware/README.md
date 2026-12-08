# Go1 Edu hardware baseline and MJLab handoff

## Known-good Walk These Ways setup

The Git tag `go1-wtw-validated` pins commit `942ee3b`, the last stock-policy
GameSir setup verified on the physical Go1. The December 6, 2026 powered run
used `wtw_stock.npz`, stayed in `POLICY` for 43.26 seconds, logged a yaw command
of −0.484 rad/s, and reached `DONE` after operator fold-down. The runner exited
with status 0. That trace records requests and joint feedback. Measure body
translation or yaw separately when evaluating physical tracking.

| Setting | Working setup |
| --- | --- |
| SDK order | FR, FL, RR, RL, with hip, thigh, calf per leg |
| Standing targets, rad | FR `(−0.10, 0.80, −1.50)`, FL `(+0.10, 0.80, −1.50)`, RR `(−0.10, 1.00, −1.50)`, RL `(+0.10, 1.00, −1.50)` |
| Folded reference, rad | `(0.0, 1.15, −2.70)` per leg |
| Stand PD gains | Kp 40, Kd 1.0 |
| Policy PD gains | Kp 20, Kd 0.5 |
| Policy cadence | Monotonic 20 ms deadlines on the Pi, with about 2 ms bridge ticks |
| Bridge position bounds, rad | Hip `[−0.863, 0.863]`, thigh `[−0.686, 4.501]`, calf `[−2.818, −0.888]` |
| Protective limits | Policy tilt 25°, 50 ms runner-command watchdog, 100 ms bridge feedback watchdog |
| GameSir | A starts or rearms, LB enables motion, left stick translates, right stick X turns, B requests fold-down |
| Full-stick command caps | Forward 0.35 m/s, backward and sideways 0.30 m/s, yaw 0.50 rad/s |
| Input gate | Standard browser gamepad mapping, 0.15 axis deadband, 250 ms freshness, neutral rearm on focus loss |

The stock policy's network order is FL, FR, RL, RR with each leg grouped.
`wtw_policy.py` contains the exact SDK permutation, 70-element observation,
30-frame history, 3 Hz gait clock, and target scaling of 0.125 rad for hips and
0.25 rad for thighs and calves. Its exporter checks the upstream TorchScript
hashes and verifies NumPy output parity. The Pi's `policy_meta.json` comes from
the earlier Isaac policy and uses a third joint order. The launcher uses its
named mapping to cross-check the standing pose and policy timestep.

The powered launcher builds a temporary continuous bridge from the Pi's
`lowlevel_bridge.cpp`, verifies the deployment shell layout, stops the Sport
supervisor before taking control, and restores it after bridge exit. The
continuous runner retains the latest 30,000 state samples. The separate
`go1_gamepad.py --live` path drives Unitree Sport and uses the same browser port.
Close it before starting the Walk These Ways or MJLab launcher.

The Windows PowerShell tunnel keeps the Pi's local gamepad listener accessible
to the Windows browser at `http://127.0.0.1:8765`.

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 pi@192.168.123.161
```

### Archive the Pi installation from WSL

The Git tag preserves the workstation code. The Pi installation also contains
the local bridge, runner, controller handoff scripts, and stock weight bundle.
Save these to a private local archive while the robot is idle.

```bash
go1_archive="$HOME/go1-wtw-validated-$(date +%Y%m%d-%H%M%S).tar.gz"
ssh pi@192.168.123.161 'tar -C /home/pi -czf - \
  go1-deploy/deploy go1-deploy/runner.py go1-deploy/policy_meta.json \
  go1-deploy/lowlevel_bridge.cpp go1-deploy/lowlevel_bridge \
  go1-deploy/run_floor_walk_test.sh go1-deploy/resume_controllers.py \
  go1-deploy/wtw_stock.npz go1-deploy/go1_gamepad.py \
  go1-deploy/wtw_policy.py go1-deploy/wtw_dry_run.py \
  go1-deploy/wtw_gamepad_dry.py go1-deploy/wtw_powered_stand.py \
  go1-keyboard/pause-controllers.py' > "$go1_archive" && tar -tzf "$go1_archive"
```

The Pi SDK is installed under `/home/pi/Unitree/sdk/unitree_legged_sdk`.
Record its version or library checksum with the backup. The verified state
archive was `floor_stand_test_20261206-202833.npz` in `~/go1-deploy`.

## Train the MJLab Go1 hardware profile

Use `Mjlab-Velocity-Flat-Unitree-Go1-Hardware` on the training machine. The
hardware actor uses body gyro, projected gravity, relative joint positions,
joint velocities, previous actions, and the body-frame velocity command. Its
45 inputs are available from the Pi feedback and joystick path. The critic can
use simulated base velocity and contacts during training. The profile matches
the table's stance, gains, target bounds, command caps, and 50 Hz policy step.

```bash
uv run train Mjlab-Velocity-Flat-Unitree-Go1-Hardware \
  --env.scene.num-envs 4096 --agent.run-name go1-hardware-walk
```

The velocity runner exports an ONNX actor alongside the checkpoints under
`logs/rsl_rl/go1_hardware_velocity/`. Keep the chosen `model_*.pt`, its matching
ONNX export, and the run's `params/` directory together. The ONNX file in a run
directory is updated on each save. Confirm the selected checkpoint in MJLab
play before choosing its export for the Go1.

```bash
uv run play Mjlab-Velocity-Flat-Unitree-Go1-Hardware \
  --checkpoint-file /path/to/selected/model_10000.pt
```

### Fine-tune on slopes

`Mjlab-Velocity-Slope-Unitree-Go1-Hardware` mixes flat tiles with uphill and
downhill pyramid slopes at nominal angles from 3° to 30°. Robots start on
small level platforms. The slope actor uses the same 45 inputs and SDK
targets as the flat hardware actor, so it can resume from a flat checkpoint
and use the same Pi bundle converter. The actor can use IMU and joint feedback
as it moves from the platform onto the slope.

The slope simulator randomizes foot sliding friction from 0.70 to 1.50 and
uses a 45° body-tilt fall cutoff so the Go1 can lean with the ramp. The Pi's
deployed controller still trips at 25° of body tilt. Ramp angle and robot
body tilt are measured separately. Physical use needs its own validation.

After finding a flat checkpoint that walks steadily in simulation, resume it
in the slope task. For example, in Colab for a flat run named `colab-walk-debug`:

```bash
WANDB_MODE=disabled uv run --no-sync train \
  Mjlab-Velocity-Slope-Unitree-Go1-Hardware \
  --gpu-ids '[0]' --env.scene.num-envs 256 --agent.max-iterations 300 \
  --agent.save-interval 50 --agent.run-name colab-go1-slope30 \
  --agent.upload-model False --agent.resume True \
  --agent.load-run '.*_colab-walk-debug$' --agent.load-checkpoint 'model_[0-9]+[.]pt$'
```

The run and checkpoint selectors are regexes. Change them to match the
specific flat run and checkpoint you evaluated. The iteration count is
additional training from the selected checkpoint. For fresh slope training,
omit the three resume and checkpoint selector flags.

The slope viewer has two nominal 30° ramps. With two environments, environment
0 starts at the bottom and environment 1 starts at the top. In each, use
**Twist → Enable** and `lin_vel_x = 0.20` to test forward climbing or descending.
Load the same checkpoint with the flat hardware task to compare its flat gait.
Both tasks store runs under `logs/rsl_rl/go1_hardware_velocity/` with distinct
run names.

```bash
uv run play Mjlab-Velocity-Slope-Unitree-Go1-Hardware \
  --checkpoint-file /path/to/selected-slope-run/model_600.pt \
  --num-envs 2 --viewer viser
```

### Pack and validate an actor before powering the robot

On the training machine, substitute the selected ONNX path. The packer checks
the profile metadata and verifies the NumPy actor against ONNX Runtime before
writing the bundle. It records the source ONNX SHA-256. The Pi uses NumPy for
inference with the packed file.

```bash
OPENBLAS_NUM_THREADS=1 uv run python scripts/go1_hardware/mjlab_go1_policy.py \
  --export /path/to/selected-run.onnx --weights mjlab_go1.npz
```

From WSL, copy the verified bundle and the launcher files to the Pi. Keep the
stock weights under their existing name for rollback.

```bash
scp mjlab_go1.npz scripts/go1_hardware/{mjlab_go1_policy,wtw_policy,wtw_dry_run,wtw_powered_stand,wtw_gamepad_dry,go1_gamepad}.py \
  pi@192.168.123.161:~/go1-deploy/
```

In the Pi SSH window, check NumPy inference timing, then exercise the simulated
bridge and state machine. The synthetic benchmark checks the compute budget.
The simulated bridge checks the runner path. Use MJLab play to evaluate gait
quality and physical trials to measure transfer performance.

```bash
cd ~/go1-deploy
OPENBLAS_NUM_THREADS=1 python3 mjlab_go1_policy.py --weights mjlab_go1.npz
python3 wtw_dry_run.py --mjlab-weights mjlab_go1.npz
```

After those checks and review of the trained gait, the existing powered
launcher accepts the same explicit bundle path. Start with the zero-velocity
stand. For the subsequent steering session, reconnect the Windows PowerShell
tunnel and open `http://127.0.0.1:8765`.

```bash
sudo python3 wtw_powered_stand.py --run --mjlab-weights mjlab_go1.npz
```

Once the candidate stands and folds on command, start joystick steering in a
separate launch.

```bash
sudo python3 wtw_powered_stand.py --run --gamepad --mjlab-weights mjlab_go1.npz
```

The known-good rollback command selects the stock actor and the same joystick
controls.

```bash
sudo python3 wtw_powered_stand.py --run --gamepad
```

The `archive/` directory saves the original motor-free browser and button-gate
prototypes as source text. The current launchers implement the supported path.
