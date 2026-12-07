"""Run a Go1 policy on the Pi with simulated feedback."""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# Keep the Pi runner's preflight, state machine, output guards, and logging.
# Substitute the policy constructor only in the temporary runner process.
RUNNER = """
import inspect
import json
import runpy
import sys
import textwrap
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, sys.argv[1])
from deploy import fsm, policy_np
from wtw_policy import WalkTheseWaysPolicy

class TimedPolicy(WalkTheseWaysPolicy):
    def __init__(self, weights):
        super().__init__(weights)
        self.starts = []
        self.latency_ms = []

    def act(self, obs):
        start = time.monotonic()
        result = super().act(obs)
        self.starts.append(start)
        self.latency_ms.append((time.monotonic() - start) * 1000)
        return result

policy = TimedPolicy("wtw_stock.npz")
meta = json.loads(Path("policy_meta.json").read_text())
stand = np.asarray(meta["default_joint_pos_isaac"])[meta["sdk_to_isaac"]]
np.testing.assert_allclose(stand, policy.q0_sdk, atol=1e-6)
if not np.isclose(meta["policy_dt"], policy.policy_dt):
    raise SystemExit("Policy timestep differs from the Pi runner configuration.")

def use_wtw(weights, meta_path):
    print("Using stock Walk These Ways policy (wtw_stock.npz).", flush=True)
    return policy

def use_wall_clock_scheduler():
    source = textwrap.dedent(inspect.getsource(fsm.Fsm.step))
    edits = (
        ("            self.tick = 0\\n            self._go",
         "            self.tick = 0\\n            self.policy_deadline = None\\n            self._go"),
        ("        if self.tick % c.decim == 0:",
         "        import time\\n"
         "        now = time.monotonic()\\n"
         "        deadline = self.policy_deadline\\n"
         "        if deadline is None or now >= deadline:\\n"
         "            period = self.policy.policy_dt\\n"
         "            if deadline is None or now - deadline >= period:\\n"
         "                self.policy_deadline = now + period\\n"
         "            else:\\n"
         "                self.policy_deadline = max(deadline + period, now + 0.75 * period)"),
    )
    for before, after in edits:
        if source.count(before) != 1:
            raise SystemExit("Unrecognized Pi FSM scheduler; no test commands were sent.")
        source = source.replace(before, after)
    compiled = {}
    exec(compile(source, inspect.getfile(fsm.Fsm.step), "exec"), vars(fsm), compiled)
    fsm.Fsm.step = compiled["step"]
    print("Using monotonic 20 ms policy deadlines (dry run only).", flush=True)

use_wall_clock_scheduler()
policy_np.NumpyPolicy = use_wtw
policy_name = "Walk These Ways"
gamepad = None
if sys.argv[2] == "gamepad":
    from wtw_gamepad_dry import GamepadSteering
    gamepad = GamepadSteering(policy_name=policy_name)
    gamepad.start()
sys.argv = ["runner.py", "--test", "floor_walk", "--weights", "wtw_stock.npz"]
try:
    if gamepad is not None:
        gamepad.wait_for_arm()
        print("GameSir armed; ready to start dry bridge.", flush=True)
        if sys.stdin.readline().strip() != "start":
            raise SystemExit("Dry bridge startup did not complete.")
    runpy.run_path("runner.py", run_name="__main__")
finally:
    if gamepad is not None:
        gamepad.close()
    gaps = np.diff(policy.starts) * 1000
    for label, samples in (
        ("Actual policy call intervals", gaps),
        ("Actual policy inference", policy.latency_ms),
    ):
        if len(samples):
            p50, p99 = np.percentile(samples, [50, 99])
            over_budget = np.count_nonzero(np.asarray(samples) > 20)
            print(f"{label} ms: p50={p50:.2f}, p99={p99:.2f}, "
                  f"max={max(samples):.2f}, over 20 ms={over_budget}/{len(samples)}")
"""


def wait_for_dry_bridge(bridge, log_path):
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and bridge.poll() is None:
        if "start bridge dry=1 " in log_path.read_text(errors="replace"):
            return
        time.sleep(0.02)
    raise SystemExit("Bridge did not confirm dry-run mode. Runner was never started.")


def runner_source(mjlab_weights=None):
    if mjlab_weights is None:
        return RUNNER
    return RUNNER.replace(
        "from wtw_policy import WalkTheseWaysPolicy",
        "from mjlab_go1_policy import MjlabGo1Policy as WalkTheseWaysPolicy",
    ).replace(
        "Using stock Walk These Ways policy (wtw_stock.npz).", "Using MJLab Go1 hardware policy."
    ).replace(
        'policy_name = "Walk These Ways"', 'policy_name = "MJLab Go1"',
    ).replace('"wtw_stock.npz"', repr(str(mjlab_weights)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamepad", action="store_true", help="use browser steering over SSH")
    parser.add_argument("--mjlab-weights", type=Path, help="NumPy bundle for an MJLab Go1 actor")
    args = parser.parse_args()
    mjlab_weights = args.mjlab_weights.resolve() if args.mjlab_weights else None
    os.chdir(Path.home() / "go1-deploy")
    for name in ("lowlevel_bridge.cpp", "runner.py", mjlab_weights or "wtw_stock.npz"):
        if not Path(name).is_file():
            raise SystemExit(f"Missing {Path.cwd() / name}")

    env = os.environ.copy()
    sdk = str(Path.home() / "Unitree/sdk/unitree_legged_sdk/lib")
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (sdk, env.get("LD_LIBRARY_PATH")) if value
    )
    env["OPENBLAS_NUM_THREADS"] = "1"
    print("Starting simulated Go1 bridge. No motor traffic.", flush=True)

    with tempfile.TemporaryDirectory(prefix="go1-wtw-build-") as build:
        executable = build_dry_bridge(Path(build), Path(sdk).parent, env)
        result, sent_go, phases, archive, timings = run_simulation(
            executable, env, args.gamepad, mjlab_weights,
        )

    if archive:
        report_timing(Path(archive))
    for timing in timings:
        print(timing)
    if result != 0 or not sent_go:
        raise SystemExit(f"Dry run incomplete. Runner exit={result}, sent go={sent_go}.")
    if "ABORTED" in phases or "DONE" not in phases:
        raise SystemExit("Dry run did not complete. Phases: " + " -> ".join(phases))
    policy = "MJLab Go1" if mjlab_weights else "Walk These Ways"
    print(f"PASS: {policy} runner reached DONE with simulated feedback.")


def build_dry_bridge(directory, sdk, env):
    source = Path("lowlevel_bridge.cpp").read_text()
    edits = {
        'bool dry = argc >= 2 && std::string(argv[1]) == "--dry-run";': "bool dry = true;",
        'bool run = argc >= 3 && std::string(argv[1]) == "--run";': "bool run = false;",
        "double max_s = dry ? 30.0 :": "double max_s = dry ? 60.0 :",
    }
    for before, after in edits.items():
        if source.count(before) != 1:
            raise SystemExit("Unexpected bridge source. No bridge or runner was started.")
        source = source.replace(before, after)
    copied_source = directory / "lowlevel_bridge_dry.cpp"
    copied_source.write_text(source)
    executable = directory / "lowlevel_bridge_dry"
    print("Building a temporary dry-only bridge with a 60-second limit.", flush=True)
    subprocess.run(
        ["g++", "-std=c++11", "-O2", "-Wall", f"-I{sdk / 'include'}",
         str(copied_source), f"-L{sdk / 'lib'}", "-lunitree_legged_sdk_arm64",
         "-lpthread", "-o", str(executable)],
        env=env, check=True,
    )
    return executable


def start_runner(env, gamepad, mjlab_weights=None):
    script_dir = str(Path(__file__).resolve().parent)
    return subprocess.Popen(
        [sys.executable, "-u", "-c", runner_source(mjlab_weights), script_dir,
         "gamepad" if gamepad else "scripted"],
        env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True,
    )


def run_simulation(executable, env, gamepad, mjlab_weights=None):
    runner = None
    bridge = None
    with tempfile.NamedTemporaryFile(prefix="go1-wtw-bridge-", suffix=".log", delete=False) as log:
        log_path = Path(log.name)
        print(f"Bridge log: {log_path}", flush=True)
        try:
            if gamepad:
                runner = start_runner(env, gamepad, mjlab_weights)
                while True:
                    line = runner.stdout.readline()
                    if not line:
                        raise SystemExit("GameSir setup did not complete. No bridge started.")
                    print(line, end="", flush=True)
                    if line.strip() == "GameSir armed; ready to start dry bridge.":
                        break

            bridge = subprocess.Popen(
                [str(executable), "--dry-run", "--no-stdin"],
                env=env, stdout=log, stderr=subprocess.STDOUT,
            )
            wait_for_dry_bridge(bridge, log_path)
            if runner is None:
                runner = start_runner(env, gamepad, mjlab_weights)
            else:
                runner.stdin.write("start\n")
                runner.stdin.flush()
            return run_trial(bridge, runner, gamepad)
        finally:
            if runner is not None:
                runner.stdin.close()
                runner.stdout.close()
                if runner.poll() is None:
                    runner.terminate()
                    runner.wait(timeout=5)
            if bridge is not None:
                if bridge.poll() is None:
                    bridge.terminate()
                bridge.wait(timeout=5)
                print("Bridge final lines:")
                print("\n".join(log_path.read_text(errors="replace").splitlines()[-10:]))


def report_timing(archive):
    with np.load(archive, allow_pickle=False) as data:
        elapsed = np.diff(data["t"]) * 1000
        loop = data["loop_ms"]
        phases = data["phase"]
    if len(elapsed) == 0:
        return
    # Report gaps at the policy phase, where inference actually runs.
    for label, samples in (
        ("Policy-phase feedback gaps", elapsed[phases[1:] == "POLICY"]),
        ("Policy-phase runner work", loop[phases == "POLICY"]),
    ):
        if len(samples):
            p50, p99 = np.percentile(samples, [50, 99])
            print(f"{label} ms: p50={p50:.2f}, p99={p99:.2f}, max={samples.max():.2f}")



def run_trial(bridge, runner, gamepad):
    sent_go = False
    sent_quit = False
    phases = []
    archive = None
    timings = []
    steering_checked = False
    for line in runner.stdout:
        if line.startswith("Actual policy "):
            timings.append(line.strip())
            continue
        print(line, end="", flush=True)
        match = re.match(r"^\[\s*[\d.]+\] phase (\w+)\s+FSM ", line)
        if match:
            phase = match.group(1)
            phases.append(phase)
            if phase == "DONE" and not sent_quit:
                # The runner accepts q after folding. Avoid waiting in
                # the terminal phase while still monitoring telemetry.
                runner.stdin.write("q\n")
                runner.stdin.flush()
                sent_quit = True
        if line.startswith("PASS: GameSir steering and return to zero"):
            steering_checked = True
        if line.startswith("wrote "):
            archive = line[len("wrote "):].strip()
        if "preflight OK" in line and not sent_go and bridge.poll() is None:
            runner.stdin.write("go\n")
            runner.stdin.flush()
            sent_go = True
    status = runner.wait()
    if status == 0 and gamepad and not steering_checked:
        status = 1
        print("GameSir check incomplete: forward/turn input followed by zero was not observed.")
    return status, sent_go, phases, archive, timings


if __name__ == "__main__":
    main()
