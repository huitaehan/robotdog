"""Run a zero-velocity Walk These Ways stand on the Pi's existing bridge."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from wtw_dry_run import RUNNER


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise SystemExit(f"Unexpected Pi deployment script near {before!r}. No test started.")
    return source.replace(before, after, 1)


def prepare_stand(script, directory):
    runner = replace_once(RUNNER, '"--test", "floor_walk"', '"--test", "floor_stand"')
    runner = replace_once(
        runner,
        '    def act(self, obs):',
        '''    def build_obs(self, gyro, quat, cmd, q, dq):
        if np.any(np.asarray(cmd) != 0):
            raise RuntimeError("Powered stand requires a zero velocity command.")
        return super().build_obs(gyro, quat, cmd, q, dq)

    def act(self, obs):''',
    )
    runner = replace_once(
        runner,
        "Using monotonic 20 ms policy deadlines (dry run only).",
        "Using monotonic 20 ms policy deadlines for the powered stand.",
    )
    runner = replace_once(
        runner,
        "use_wall_clock_scheduler()\npolicy_np.NumpyPolicy = use_wtw",
        """use_wall_clock_scheduler()
from deploy import runner_core
original_stand = runner_core.FloorStandTest

def zero_velocity_stand(policy, pose):
    return original_stand(policy, pose, commands=(((0.0, 0.0, 0.0), 3.0),))

runner_core.FloorStandTest = zero_velocity_stand
policy_np.NumpyPolicy = use_wtw""",
    )
    runner_command = " ".join(
        shlex.quote(part)
        for part in (sys.executable, "-u", "-c", runner, str(directory), "scripted")
    )
    script = replace_once(
        script,
        "python3 runner.py --test floor_walk --meta policy_meta.json --weights policy_weights.npz",
        "OPENBLAS_NUM_THREADS=1 " + runner_command,
    )
    script = replace_once(script, '[ -f ./policy_weights.npz ]', '[ -f ./wtw_stock.npz ]')
    script = replace_once(script, "policy_weights.npz missing", "wtw_stock.npz missing")
    script = replace_confirmation(script)
    script = replace_once(
        script,
        'echo "The robot will STAND UP, the learned POLICY stands 3 s, WALKS FORWARD at most 1 m (0.35 m/s, 2.8 s), stands 3 s,"',
        'echo "The robot will STAND UP and run Walk These Ways briefly with zero requested velocity."',
    )
    script = replace_once(
        script,
        'echo "runner finished"',
        'status=$?\necho "Walk These Ways stand runner exit: $status"\nexit "$status"',
    )
    return script


def replace_confirmation(script):
    script = replace_once(
        script, 'read -r -p "Type LYING CLEAR WALK to continue: " ans',
        'read -r -p "Type LYING CLEAR STAND to continue: " ans',
    )
    return replace_once(
        script, 'if [ "$ans" != "LYING CLEAR WALK" ]; then',
        'if [ "$ans" != "LYING CLEAR STAND" ]; then',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="offer the operator prompt for a powered stand")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    original = directory / "run_floor_walk_test.sh"
    for name in ("lowlevel_bridge", "runner.py", "policy_meta.json", "wtw_stock.npz"):
        if not (directory / name).is_file():
            raise SystemExit(f"Missing {directory / name}. No test started.")
    script = prepare_stand(original.read_text(), directory)
    subprocess.run(["bash", "-n", "-c", script], check=True)
    if not args.run:
        print("PASS: local deployment script matches the powered-stand wrapper. No robot traffic.")
        return
    if os.geteuid() != 0 or not sys.stdin.isatty():
        raise SystemExit("Run with sudo in an interactive Pi SSH terminal.")
    raise SystemExit(subprocess.call(["bash", "-c", script, str(original)]))


if __name__ == "__main__":
    main()
