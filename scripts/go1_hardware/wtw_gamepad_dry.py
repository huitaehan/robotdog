"""Feed browser GameSir input into the Pi runner or check the input by itself."""

from __future__ import annotations

import time
from http.server import HTTPServer
from threading import Thread
from typing import NamedTuple

import go1_gamepad

POWERED_FORWARD_LIMIT = 0.35
POWERED_BACKWARD_LIMIT = 0.30
POWERED_LATERAL_LIMIT = 0.30
POWERED_YAW_LIMIT = 0.50
INPUT_TIMEOUT_SECONDS = 0.25
ZERO_VELOCITY = (0.0, 0.0, 0.0)


class SteeringSample(NamedTuple):
    timestamp: float
    armed: bool
    velocity: tuple[float, float, float]
    lb: bool
    centered: bool


def with_stick_readout(page):
    return page.replace(
        b"await response.text();",
        rb'await response.text() + "\nLB: " + (button(4) ? "pressed" : "released")'
        b' + " | Stick forward: " + axes[0].toFixed(2)'
        b' + " | Stick left: " + axes[1].toFixed(2)'
        b' + " | Stick turn left: " + axes[2].toFixed(2);',
    )


class BrowserSteering(go1_gamepad.SteeringInput):
    def __init__(self, powered):
        super().__init__()
        self.powered = powered
        self.latest = SteeringSample(0.0, False, ZERO_VELOCITY, False, True)
        self.arm_count = 0
        self.stop_count = 0

    def update(self, packet, now):
        was_armed = self.latest.armed
        focused, a, b, lb, forward, lateral, yaw = packet
        centered = (forward, lateral, yaw) == ZERO_VELOCITY
        neutral_a_edge = (
            focused and a and not b and not lb and not self.previous_a and centered
        )
        result = super().update(packet, now)
        if self.powered:
            armed = result[0]
            vx, vy, wz = ZERO_VELOCITY
            if armed and lb:
                if abs(forward) >= abs(lateral):
                    limit = (
                        POWERED_FORWARD_LIMIT if forward >= 0 else POWERED_BACKWARD_LIMIT
                    )
                    vx = forward * limit
                else:
                    vy = lateral * POWERED_LATERAL_LIMIT
                wz = yaw * POWERED_YAW_LIMIT
            result = (armed, vx, vy, wz)
        self.latest = SteeringSample(now, result[0], result[1:], lb, centered)
        if result[0] and neutral_a_edge:
            self.arm_count += 1
        if focused and b:
            self.stop_count += 1
        if self.powered and result[0] != was_armed:
            if result[0]:
                print("GameSir armed. Keep the browser focused.", flush=True)
            else:
                print("GameSir disarmed. Focus the browser and press A again.", flush=True)
        return result

    def velocity(self):
        sample = self.latest
        if time.monotonic() - sample.timestamp >= INPUT_TIMEOUT_SECONDS:
            return ZERO_VELOCITY
        return sample.velocity


class GamepadSteering:
    def __init__(self, powered=False, policy_name="Walk These Ways"):
        self.powered = powered
        self.policy_name = policy_name
        self.input = BrowserSteering(powered)
        self.saw_motion = False
        self.saw_zero = False
        self.session_finished = False
        self.neutral_seen = False
        self.server = HTTPServer(("127.0.0.1", 8765), go1_gamepad.Handler)
        self.server.steering = self.input
        self.server.transport = None
        self.server.steering_label = f"{policy_name.upper()} | " if powered else "DRY RUN | "
        self.thread = Thread(target=self.server.serve_forever, daemon=True)

    def start(self):
        from deploy import runner_core

        go1_gamepad.PAGE = go1_gamepad.PAGE.replace(
            b"press A to request stand.", b"press A to arm steering.",
        ).replace(
            b"Wait for the robot to stand.", b"Wait for POLICY in the Pi terminal.",
        )
        trial_name = "FloorStandTest" if self.powered else "FloorWalkTest"
        original = getattr(runner_core, trial_name)
        if self.powered:
            go1_gamepad.PAGE = go1_gamepad.PAGE.replace(
                b"Wait for POLICY in the Pi terminal. Hold LB to steer,",
                b"When Pi phase is READY, center the sticks, release LB, and press A "
                b"once to start the stand. In POLICY, hold LB and use the left "
                b"stick to move and the right stick left or right to turn.",
            ).replace(
                b"release LB to stop walking.", b"Release LB to pause.",
            ).replace(
                b"B disarms.", b"Press B to end the session and lie down.",
            )
            go1_gamepad.PAGE = with_stick_readout(go1_gamepad.PAGE)

        def steerable_trial(*args, **kwargs):
            trial = original(*args, **kwargs)
            step = trial.fsm.step

            if self.powered:
                self.use_browser_start(trial)

            def steering_step(*state, **extra):
                if trial.phase == "POLICY":
                    if self.powered:
                        velocity = self.travel_velocity(time.monotonic())
                    else:
                        velocity = self.input.velocity()
                    trial.fsm.set_cmd(velocity)
                    if any(velocity) and not self.saw_motion:
                        self.saw_motion = True
                        print(f"GameSir reached {self.policy_name}: {velocity}", flush=True)
                    elif self.saw_motion and not self.saw_zero and not any(velocity):
                        self.saw_zero = True
                        print("PASS: GameSir steering and return to zero.", flush=True)
                return step(*state, **extra)

            trial.fsm.step = steering_step
            return trial

        setattr(runner_core, trial_name, steerable_trial)
        self.thread.start()
        mode = "Powered test" if self.powered else "Dry-run"
        print(f"{mode} GameSir page ready on Pi port 8765.", flush=True)

    def travel_velocity(self, now):
        if self.session_finished:
            return ZERO_VELOCITY
        sample = self.input.latest
        if not sample.armed or now - sample.timestamp >= INPUT_TIMEOUT_SECONDS:
            self.neutral_seen = False
        elif sample.centered and not sample.lb and not self.neutral_seen:
            self.neutral_seen = True
            print(
                "GameSir ready. Hold LB to drive. Release LB to pause. B ends the session.",
                flush=True,
            )
        return sample.velocity if self.neutral_seen else ZERO_VELOCITY

    def finish_session(self):
        self.session_finished = True
        self.server.steering_label = f"{self.policy_name.upper()} | Travel session ended | "
        print("GameSir travel session ended. Requested velocity is zero.", flush=True)

    def use_browser_start(self, trial):
        step = trial.step
        operator = trial.operator
        ready_arm_count = self.input.arm_count
        stop_count_at_start = self.input.stop_count
        self.server.steering_phase = trial.phase

        def terminal_operator(command):
            if command == "go":
                print("Use A in the focused GameSir browser when it shows READY.", flush=True)
                return
            if command in ("lie", "damp") and not self.session_finished:
                self.finish_session()
                trial.fsm.set_cmd(ZERO_VELOCITY)
            operator(command)

        def browser_step(*args, **kwargs):
            nonlocal ready_arm_count, stop_count_at_start
            if trial.phase == "READY" and self.input.arm_count > ready_arm_count:
                ready_arm_count = self.input.arm_count
                sample = self.input.latest
                if (
                    sample.armed and sample.centered and not sample.lb
                    and time.monotonic() - sample.timestamp < INPUT_TIMEOUT_SECONDS
                ):
                    print("GameSir A accepted: starting powered stand.", flush=True)
                    stop_count_at_start = self.input.stop_count
                    operator("go")
            if (
                trial.phase in ("STANDING", "HOLDING", "POLICY")
                and not self.session_finished and self.input.stop_count > stop_count_at_start
            ):
                terminal_operator("lie")
            result = step(*args, **kwargs)
            if trial.phase != self.server.steering_phase:
                ready_arm_count = self.input.arm_count
                self.server.steering_phase = trial.phase
            return result

        trial.operator = terminal_operator
        trial.step = browser_step

    def wait_for_arm(self):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            sample = self.input.latest
            if (
                sample.armed and sample.centered and not sample.lb
                and time.monotonic() - sample.timestamp < INPUT_TIMEOUT_SECONDS
            ):
                return
            time.sleep(0.025)
        raise SystemExit("GameSir was not armed within two minutes. No bridge started.")

    def close(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()


class InputCheck(BrowserSteering):
    """Report sustained travel input through the powered browser input gate."""

    def __init__(self):
        super().__init__(powered=True)
        self.motion_since = None
        self.peak = 0.0
        self.peak_yaw = 0.0

    def update(self, packet, now):
        self.report_timeout(now)
        result = super().update(packet, now)
        _, vx, vy, wz = result
        if vx or vy or wz:
            if self.motion_since is None:
                self.motion_since = now
            self.peak = max(self.peak, abs(vx), abs(vy))
            self.peak_yaw = max(self.peak_yaw, abs(wz))
        elif self.motion_since is not None:
            focused, _, b, lb, forward, lateral, yaw = packet
            if not focused:
                reason = "browser lost focus or gamepad disconnected"
            elif b:
                reason = "B disarmed steering"
            elif not lb:
                reason = "LB reported released"
            else:
                reason = (
                    f"sticks returned to neutral (forward={forward:+.2f}, left={lateral:+.2f}, "
                    f"turn={yaw:+.2f})"
                )
            self.finish(now, reason)
        return result

    def report_timeout(self, now):
        if self.motion_since is not None:
            deadline = self.latest.timestamp + INPUT_TIMEOUT_SECONDS
            if now >= deadline:
                self.finish(deadline, "browser packet gap reached 250 ms")

    def finish(self, now, reason):
        if self.motion_since is not None:
            duration = now - self.motion_since
            print(
                f"Input held {duration:.2f} s. Peak travel {self.peak:.3f} m/s, "
                f"peak yaw {self.peak_yaw:.3f} rad/s. "
                f"Ended because {reason}.",
                flush=True,
            )
            self.motion_since = None
            self.peak = 0.0
            self.peak_yaw = 0.0


def main():
    paragraph_start = go1_gamepad.PAGE.index(b"<p>")
    paragraph_end = go1_gamepad.PAGE.index(b"</p>") + len(b"</p>")
    page = (
        go1_gamepad.PAGE[:paragraph_start]
        + b"<p>Input check only. Click here, center the sticks, and press A to arm. "
        b"Hold LB and try the left stick to move or the right stick to turn. "
        b"Read the Pi terminal to see what ended the command.</p>"
        b"<p>Raw axes show both sticks before filtering. Axes 0 and 1 are left X/Y, "
        b"and axes 2 and 3 are right X/Y. The terminal reports travel and turn requests.</p>"
        + go1_gamepad.PAGE[paragraph_end:]
    )
    go1_gamepad.PAGE = with_stick_readout(page).replace(
        b"await response.text()",
        b'(await response.text()).replace("Stand requested", "Armed")',
    ).replace(
        b"axes[2].toFixed(2);",
        rb'axes[2].toFixed(2) + "\nRaw axes: " + (pad ? '
        b'Array.from(pad.axes, (value, i) => `${i}=${value.toFixed(3)}`).join("  ") '
        b': "waiting for a standard gamepad");',
    )
    steering = InputCheck()
    with HTTPServer(("127.0.0.1", 8765), go1_gamepad.Handler) as server:
        server.steering = steering
        server.transport = None
        server.steering_label = "INPUT CHECK | NO MOTOR TRAFFIC | "
        server.timeout = 0.05
        print("Input check ready on Pi port 8765. No motor traffic.", flush=True)
        try:
            while True:
                server.handle_request()
                steering.report_timeout(time.monotonic())
        except KeyboardInterrupt:
            steering.finish(time.monotonic(), "the input check was stopped")


if __name__ == "__main__":
    main()
