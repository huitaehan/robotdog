"""Run a powered stand or continuous GameSir steering through the Pi bridge."""

import argparse
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from wtw_dry_run import runner_source

PI_SDK = Path("/home/pi/Unitree/sdk/unitree_legged_sdk")


class ReadyPrompt:
    """Keep the manual go prompt visible while the runner waits in READY."""

    def __init__(self, stream, use_gamepad=False):
        self.use_gamepad = use_gamepad
        self.stream = stream
        self.pending = ""
        self.phase = None
        self.last_prompt = 0.0

    def write(self, value):
        self.pending += value
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            phase = re.match(r"^\[\s*[\d.]+\] phase (\w+)\s+FSM ", line)
            if phase:
                self.phase = phase.group(1)
            if self.phase == "READY" and line.startswith("  q ") and "problems:" not in line:
                now = time.monotonic()
                if now - self.last_prompt >= 5:
                    self.stream.write(self.ready_instruction() + "\n")
                    self.last_prompt = now
            else:
                if "preflight OK" in line:
                    if self.use_gamepad:
                        line = "Preflight OK. " + self.ready_instruction()
                    self.last_prompt = time.monotonic()
                self.stream.write(line + "\n")
        return len(value)

    def ready_instruction(self):
        if self.use_gamepad:
            return "READY: In the Windows browser, center the sticks, release LB, and press A."
        return "READY: Type go and press Enter in this Pi window."

    def flush(self):
        self.stream.flush()


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise SystemExit(f"Unexpected Pi deployment script near {before!r}. No test started.")
    return source.replace(before, after, 1)


def continuous_runner_source(source):
    source = replace_once(
        source, "log = {k: [] for k in (", "log = {k: deque(maxlen=30000) for k in (",
    )
    source = replace_once(
        source,
        "log_phase, log_state = [], []",
        "log_phase, log_state = deque(maxlen=30000), deque(maxlen=30000)",
    )
    return replace_once(source, "if quit_ok:", 'if quit_ok or test.phase == "ABORTED":')


def continuous_bridge_source(source):
    source = replace_once(
        source,
        '  if (!dry && process_running("Legged_sport"))',
        '  if (run && std::strcmp(argv[2], "continuous") == 0) max_s = HUGE_VAL;\n'
        '  if (!dry && process_running("Legged_sport"))',
    )
    source = replace_once(
        source,
        "  std::vector<double> periods;",
        "  std::vector<double> periods;\n  periods.reserve(30000);",
    )
    return replace_once(
        source,
        "    periods.push_back(tn - t_prev); t_prev = tn;",
        "    if (periods.size() < 30000) periods.push_back(tn - t_prev);\n"
        "    else periods[k % 30000] = tn - t_prev;\n"
        "    t_prev = tn;",
    )


def build_continuous_bridge(source, directory):
    copied = directory / "lowlevel_bridge.cpp"
    copied.write_text(source)
    binary = directory / "lowlevel_bridge"
    print("Building the continuous Go1 bridge from the Pi source.", flush=True)
    subprocess.run(
        ["g++", "-std=c++11", "-O2", "-Wall", f"-I{PI_SDK / 'include'}", str(copied),
         f"-L{PI_SDK / 'lib'}", "-lunitree_legged_sdk_arm64", "-lpthread", "-o", str(binary)],
        check=True,
    )
    return binary


def prepare_stand(script, directory, gamepad=False, mjlab_weights=None):
    runner = replace_once(
        runner_source(mjlab_weights), '"--test", "floor_walk"', '"--test", "floor_stand"',
    )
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
    runner = replace_once(
        runner,
        '    runpy.run_path("runner.py", run_name="__main__")',
        """    from wtw_powered_stand import ReadyPrompt
    original_stdout = sys.stdout
    prompt = ReadyPrompt(original_stdout)
    sys.stdout = prompt
    try:
        runpy.run_path("runner.py", run_name="__main__")
    finally:
        sys.stdout = original_stdout
    if prompt.phase != "DONE":
        raise SystemExit(f"Powered stand incomplete. Last phase: {prompt.phase}.")
""".rstrip(),
    )
    if gamepad:
        drive_source = continuous_runner_source((directory / "runner.py").read_text())
        compile(drive_source, str(directory / "runner.py"), "exec")
        runner = replace_once(runner, "import inspect\n", "from collections import deque\nimport inspect\n")
        runner = replace_once(runner, "self.starts = []", "self.starts = deque(maxlen=3000)")
        runner = replace_once(runner, "self.latency_ms = []", "self.latency_ms = deque(maxlen=3000)")
        runner = replace_once(
            runner,
            'runpy.run_path("runner.py", run_name="__main__")',
            f'exec(compile({drive_source!r}, "runner.py", "exec"),\n'
            '             {"__name__": "__main__", "__file__": str(Path("runner.py").resolve()),\n'
            '              "deque": deque})',
        )
        runner = replace_once(
            runner,
            "commands=(((0.0, 0.0, 0.0), 3.0),))",
            'commands=(((0.0, 0.0, 0.0), float("inf")),))',
        )
        runner = replace_once(
            runner,
            'if np.any(np.asarray(cmd) != 0):',
            """if not (
            -POWERED_BACKWARD_LIMIT <= cmd[0] <= POWERED_FORWARD_LIMIT
            and abs(cmd[1]) <= POWERED_LATERAL_LIMIT
            and (cmd[0] == 0 or cmd[1] == 0)
            and abs(cmd[2]) <= POWERED_YAW_LIMIT
        ):""",
        )
        runner = replace_once(
            runner,
            "Powered stand requires a zero velocity command.",
            "Powered GameSir steering requires bounded translation and yaw commands.",
        )
        runner = replace_once(
            runner,
            "from wtw_gamepad_dry import GamepadSteering",
            "from wtw_gamepad_dry import (\n"
            "        GamepadSteering, POWERED_BACKWARD_LIMIT, POWERED_FORWARD_LIMIT,\n"
            "        POWERED_LATERAL_LIMIT, POWERED_YAW_LIMIT,\n"
            "    )",
        )
        runner = replace_once(
            runner,
            "gamepad = GamepadSteering(policy_name=policy_name)",
            "gamepad = GamepadSteering(powered=True, policy_name=policy_name)",
        )
        runner = replace_once(
            runner,
            """    if gamepad is not None:
        gamepad.wait_for_arm()
        print("GameSir armed; ready to start dry bridge.", flush=True)
        if sys.stdin.readline().strip() != "start":
            raise SystemExit("Dry bridge startup did not complete.")
""",
            "",
        )

        runner = replace_once(
            runner, "ReadyPrompt(original_stdout)", "ReadyPrompt(original_stdout, use_gamepad=True)",
        )
    runner_command = " ".join(
        shlex.quote(part)
        for part in (sys.executable, "-u", "-c", runner, str(directory), "gamepad" if gamepad else "scripted")
    )
    script = replace_once(
        script,
        "python3 runner.py --test floor_walk --meta policy_meta.json --weights policy_weights.npz",
        "OPENBLAS_NUM_THREADS=1 " + runner_command,
    )
    weights = str(mjlab_weights) if mjlab_weights else "./wtw_stock.npz"
    script = replace_once(script, '[ -f ./policy_weights.npz ]', f'[ -f {shlex.quote(weights)} ]')
    script = replace_once(script, "policy_weights.npz missing", "Selected Go1 policy is missing")
    script = replace_confirmation(script, "LYING CLEAR GAMEPAD" if gamepad else "LYING CLEAR STAND")
    script = add_sport_handoff(script)
    policy_name = "MJLab Go1" if mjlab_weights else "Walk These Ways"
    script = replace_once(
        script,
        'echo "The robot will STAND UP, the learned POLICY stands 3 s, WALKS FORWARD at most 1 m (0.35 m/s, 2.8 s), stands 3 s,"',
        (f'echo "The robot will STAND UP and run {policy_name} with continuous GameSir steering."'
         if gamepad else f'echo "The robot will STAND UP and run {policy_name} with zero requested velocity."'),
    )
    if gamepad:
        script = script.replace("2 m clear IN FRONT, 1 m clear elsewhere", "3 m clear on all sides")
        script = script.replace('[ -x ./lowlevel_bridge ]', '[ -x "$WTW_DRIVE_BRIDGE" ]')
        script = replace_once(
            script, "./lowlevel_bridge --run 180", '"$WTW_DRIVE_BRIDGE" --run continuous',
        )
    script = replace_once(
        script,
        'echo "runner finished"',
        f'status=$?\necho "{policy_name} stand runner exit: $status"\nexit "$status"',
    )
    return script


def add_sport_handoff(script):
    start = 'if pgrep -x Legged_sport >/dev/null; then'
    end = 'LOG=bridge_walk_'
    if script.count(start) != 1 or script.count(end) != 1:
        raise SystemExit("Unexpected Sport handoff in Pi script. No test started.")
    first, last = script.index(start), script.index(end)
    if first >= last:
        raise SystemExit("Unexpected Sport handoff order. No test started.")
    # Install cleanup before touching either controller. The earlier operator prompt
    # and process checks still run before this block.
    handoff = r'''BR=""
KEEPER_DIR=""
PAUSED_CONTROLLERS=0

sport_keeper_running() {
  ps -C keep_sport_aliv -o stat= | awk '$1 !~ /^[ZX]/ { live=1 } END { exit !live }'
}

remember_keeper_dir() {
  local directory
  directory=$(readlink -f "/proc/$1/cwd") || return 1
  [ -x "$directory/keep_sport_alive.sh" ] || return 1
  if [ -n "$KEEPER_DIR" ] && [ "$KEEPER_DIR" != "$directory" ]; then
    echo "REFUSED: Sport supervisors use different installations"
    return 1
  fi
  KEEPER_DIR="$directory"
}

cleanup() {
  if [ -n "$BR" ] && kill -0 "$BR" 2>/dev/null; then
    kill -TERM "$BR"
    wait "$BR"
    echo "bridge exit code $?"
  fi
  if pgrep -x lowlevel_bridge >/dev/null; then
    echo "Low-level bridge still present. Sport supervisor left disabled."
    return
  fi
  if [ "$PAUSED_CONTROLLERS" -eq 1 ]; then
    python3 /home/pi/go1-deploy/resume_controllers.py
  fi
  if [ -n "$KEEPER_DIR" ] && ! sport_keeper_running; then
    keeper_log=$(mktemp /tmp/go1-sport-supervisor.XXXXXX.log) || return
    (cd "$KEEPER_DIR" && exec nohup ./keep_sport_alive.sh) </dev/null >>"$keeper_log" 2>&1 &
    echo "Restarted Sport supervisor after bridge exit (log $keeper_log)."
  fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

mapfile -t keepers < <(pgrep -x keep_sport_aliv)
live_keepers=()
for candidate in "${keepers[@]}"; do
  status=$(ps -o stat= -p "$candidate") || continue
  if [[ "$status" == Z* || "$status" == X* ]]; then
    echo "Exited Sport supervisor: PID $candidate ($status)."
    parent=$(awk '/^PPid:/ {print $2}' "/proc/$candidate/status" 2>/dev/null)
    if [ -n "$parent" ] &&
       [ "$(cat "/proc/$parent/comm" 2>/dev/null)" = "sudo" ] &&
       grep -zEq '(^|/)keep_sport_alive\.sh$' "/proc/$parent/cmdline"; then
      if ! remember_keeper_dir "$parent"; then
        echo "REFUSED: cannot recover the Sport supervisor directory"
        exit 2
      fi
      if [[ "$(ps -o stat= -p "$parent")" == T* ]]; then
        kill -CONT "$parent" || exit 2
        echo "Resumed verified sudo parent to reap PID $candidate."
      fi
    fi
    continue
  fi

  if ! grep -zEq '(^|/)keep_sport_alive\.sh$' "/proc/$candidate/cmdline" ||
     ! remember_keeper_dir "$candidate"; then
    echo "REFUSED: unable to verify live Sport supervisor PID $candidate"
    exit 2
  fi
  if [[ "$status" == T* ]]; then
    echo "REFUSED: live Sport supervisor PID $candidate is already stopped"
    exit 2
  fi
  echo "Live Sport supervisor: PID $candidate ($status)."
  live_keepers+=("$candidate")
done

for candidate in "${live_keepers[@]}"; do
  # Check the command again before signaling a PID from the earlier snapshot.
  if grep -zEq '(^|/)keep_sport_alive\.sh$' "/proc/$candidate/cmdline"; then
    kill -TERM "$candidate" || exit 2
  fi
done
for attempt in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
  if ! sport_keeper_running; then break; fi
  sleep 0.2
done
if sport_keeper_running; then
  echo "REFUSED: a live Sport supervisor is still present"
  ps -C keep_sport_aliv -o pid=,ppid=,stat=,args=
  exit 2
fi
echo "No live Sport supervisor remains."

if pgrep -x Legged_sport >/dev/null; then
  echo "Stopping Legged_sport."
  for signal in INT TERM KILL; do
    if ! pgrep -x Legged_sport >/dev/null; then break; fi
    pkill -"$signal" -x Legged_sport
    for attempt in 1 2 3 4 5 6 7 8 9 10; do
      if ! pgrep -x Legged_sport >/dev/null; then break; fi
      sleep 0.2
    done
  done
fi
if pgrep -x Legged_sport >/dev/null; then
  echo "REFUSED: Legged_sport did not exit"
  exit 2
fi
PAUSED_CONTROLLERS=1
python3 /home/pi/go1-keyboard/pause-controllers.py || exit 2
'''
    return script[:first] + handoff + script[last:]


def replace_confirmation(script, phrase):
    script = replace_once(
        script, 'read -r -p "Type LYING CLEAR WALK to continue: " ans',
        f'read -r -p "Type {phrase} to continue: " ans',
    )
    return replace_once(
        script, 'if [ "$ans" != "LYING CLEAR WALK" ]; then',
        f'if [ "$ans" != "{phrase}" ]; then',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="offer the operator prompt for a powered stand")
    parser.add_argument("--gamepad", action="store_true", help="enable continuous steering and turning")
    parser.add_argument("--mjlab-weights", type=Path, help="NumPy bundle for an MJLab Go1 actor")
    args = parser.parse_args()
    mjlab_weights = args.mjlab_weights.resolve() if args.mjlab_weights else None
    directory = Path(__file__).resolve().parent
    original = directory / "run_floor_walk_test.sh"
    bridge_name = "lowlevel_bridge.cpp" if args.gamepad else "lowlevel_bridge"
    for name in (bridge_name, "runner.py", "policy_meta.json", mjlab_weights or "wtw_stock.npz"):
        if not (directory / name).is_file():
            raise SystemExit(f"Missing {directory / name}. No test started.")
    if args.gamepad:
        for name in ("go1_gamepad.py", "wtw_gamepad_dry.py"):
            if not (directory / name).is_file():
                raise SystemExit(f"Missing {directory / name}. No test started.")
    if mjlab_weights:
        from mjlab_go1_policy import MjlabGo1Policy

        MjlabGo1Policy(mjlab_weights)
    script = prepare_stand(original.read_text(), directory, args.gamepad, mjlab_weights)
    subprocess.run(["bash", "-n", "-c", script], check=True)
    bridge_source = (
        continuous_bridge_source((directory / bridge_name).read_text()) if args.gamepad else None
    )
    if not args.run:
        print("PASS: local deployment script matches the powered-stand wrapper. No robot traffic.")
        return
    if os.geteuid() != 0 or not sys.stdin.isatty():
        raise SystemExit("Run with sudo in an interactive Pi SSH terminal.")
    cmd = ["bash", "-c", script, str(original)]
    if bridge_source is None:
        raise SystemExit(subprocess.call(cmd))
    with TemporaryDirectory(prefix="go1-wtw-") as temporary:
        bridge = build_continuous_bridge(bridge_source, Path(temporary))
        raise SystemExit(subprocess.call(cmd, env={**os.environ, "WTW_DRIVE_BRIDGE": str(bridge)}))


if __name__ == "__main__":
    main()
