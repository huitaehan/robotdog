"""Run the Pi's scripted floor walk with Walk These Ways and simulated feedback."""

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


# Keep the Pi runner's preflight, state machine, output guards, and logging.
# Substitute the policy constructor only in the temporary runner process.
RUNNER = """
import json
import runpy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, sys.argv[1])
from deploy import policy_np
from wtw_policy import WalkTheseWaysPolicy

policy = WalkTheseWaysPolicy("wtw_stock.npz")
meta = json.loads(Path("policy_meta.json").read_text())
stand = np.asarray(meta["default_joint_pos_isaac"])[meta["sdk_to_isaac"]]
np.testing.assert_allclose(stand, policy.q0_sdk, atol=1e-6)
if not np.isclose(meta["policy_dt"], policy.policy_dt):
    raise SystemExit("Policy timestep differs from the Pi runner configuration.")

def use_wtw(weights, meta_path):
    print("Using stock Walk These Ways policy (wtw_stock.npz).", flush=True)
    return policy

policy_np.NumpyPolicy = use_wtw
sys.argv = ["runner.py", "--test", "floor_walk", "--weights", "wtw_stock.npz"]
runpy.run_path("runner.py", run_name="__main__")
"""


def wait_for_dry_bridge(bridge, log_path):
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and bridge.poll() is None:
        if "start bridge dry=1 " in log_path.read_text(errors="replace"):
            return
        time.sleep(0.02)
    raise SystemExit("Bridge did not confirm dry-run mode. Runner was never started.")


def main():
    os.chdir(Path.home() / "go1-deploy")
    for name in ("lowlevel_bridge", "runner.py", "wtw_stock.npz"):
        if not Path(name).is_file():
            raise SystemExit(f"Missing {Path.cwd() / name}")

    env = os.environ.copy()
    sdk = str(Path.home() / "Unitree/sdk/unitree_legged_sdk/lib")
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (sdk, env.get("LD_LIBRARY_PATH")) if value
    )
    env["OPENBLAS_NUM_THREADS"] = "1"
    print("Starting simulated Go1 bridge. No motor traffic.", flush=True)

    with tempfile.NamedTemporaryFile(prefix="go1-wtw-bridge-", suffix=".log", delete=False) as log:
        log_path = Path(log.name)
        print(f"Bridge log: {log_path}", flush=True)
        bridge = subprocess.Popen(
            ["./lowlevel_bridge", "--dry-run", "--no-stdin"],
            env=env, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            wait_for_dry_bridge(bridge, log_path)
            result, sent_go, phases = run_trial(bridge, env)
        finally:
            if bridge.poll() is None:
                bridge.terminate()
            bridge.wait(timeout=5)
            print("Bridge final lines:")
            print("\n".join(log_path.read_text(errors="replace").splitlines()[-10:]))

    if result != 0 or not sent_go:
        raise SystemExit(f"Dry run incomplete. Runner exit={result}, sent go={sent_go}.")
    if "ABORTED" in phases or "DONE" not in phases:
        raise SystemExit("Dry run did not complete. Phases: " + " -> ".join(phases))
    print("PASS: Walk These Ways runner reached DONE with simulated feedback.")


def run_trial(bridge, env):
    script_dir = str(Path(__file__).resolve().parent)
    runner = subprocess.Popen(
        [sys.executable, "-u", "-c", RUNNER, script_dir],
        env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True,
    )
    sent_go = False
    phases = []
    try:
        for line in runner.stdout:
            print(line, end="", flush=True)
            match = re.match(r"^\[\s*[\d.]+\] phase (\w+)\s+FSM ", line)
            if match:
                phases.append(match.group(1))
            if "preflight OK" in line and not sent_go and bridge.poll() is None:
                runner.stdin.write("go\n")
                runner.stdin.flush()
                sent_go = True
        return runner.wait(), sent_go, phases
    finally:
        runner.stdin.close()
        runner.stdout.close()
        if runner.poll() is None:
            runner.terminate()
            runner.wait(timeout=5)


if __name__ == "__main__":
    main()
