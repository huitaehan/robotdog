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
    script = add_sport_handoff(script)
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
KEEPER=""
KEEPER_START=""
KEEPER_DIR=""
PAUSED_CONTROLLERS=0

keeper_matches() {
  [ -n "$KEEPER" ] &&
    [ "$(awk '{print $22}' "/proc/$KEEPER/stat" 2>/dev/null)" = "$KEEPER_START" ]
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
  if [ -n "$KEEPER_DIR" ] && ! pgrep -x keep_sport_aliv >/dev/null; then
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
if [ "${#keepers[@]}" -gt 1 ]; then
  echo "REFUSED: multiple Sport supervisors found"
  exit 2
fi
if [ "${#keepers[@]}" -eq 1 ]; then
  candidate="${keepers[0]}"
  status=$(ps -o stat= -p "$candidate") || exit 2
  if [[ "$status" == Z* ]]; then
    parent=$(awk '/^PPid:/ {print $2}' "/proc/$candidate/status") || exit 2
    if [ "$(cat "/proc/$parent/comm" 2>/dev/null)" != "sudo" ] ||
       ! grep -zEq '(^|/)keep_sport_alive\.sh$' "/proc/$parent/cmdline"; then
      echo "REFUSED: unable to identify the exited supervisor's sudo parent"
      exit 2
    fi
    KEEPER_DIR=$(readlink -f "/proc/$parent/cwd") || exit 2
    [ -x "$KEEPER_DIR/keep_sport_alive.sh" ] || exit 2
    if [[ "$(ps -o stat= -p "$parent")" == T* ]]; then
      kill -CONT "$parent" || exit 2
      echo "Resumed verified sudo parent so it can reap the exited Sport supervisor."
    fi
  else
    if ! grep -zEq '(^|/)keep_sport_alive\.sh$' "/proc/$candidate/cmdline"; then
      echo "REFUSED: unable to identify Sport supervisor"
      exit 2
    fi
    if [[ "$status" == T* ]]; then
      echo "REFUSED: Sport supervisor already paused"
      exit 2
    fi
    KEEPER_START=$(awk '{print $22}' "/proc/$candidate/stat") || exit 2
    KEEPER="$candidate"
    KEEPER_DIR=$(readlink -f "/proc/$candidate/cwd") || exit 2
    [ -x "$KEEPER_DIR/keep_sport_alive.sh" ] || exit 2
    keeper_matches && kill -TERM "$KEEPER" || exit 2
  fi

  for attempt in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
    if ! pgrep -x keep_sport_aliv >/dev/null; then break; fi
    sleep 0.2
  done
  if pgrep -x keep_sport_aliv >/dev/null; then
    echo "REFUSED: Sport supervisor still present"
    ps -C keep_sport_aliv -o pid=,ppid=,stat=,args=
    exit 2
  fi
  echo "Sport supervisor has exited."
fi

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
