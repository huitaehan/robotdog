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
POWERED_MOVE_SECONDS = 2.0
POWERED_MOVE_COUNT = 3
POWERED_TRAVEL_WINDOW_SECONDS = 4.0
POWERED_START_SECONDS = 8.0
POWERED_RESTART_SECONDS = 4.0
POWERED_SESSION_SECONDS = 20.0
POWERED_POLICY_SECONDS = POWERED_SESSION_SECONDS + 0.5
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
        b' + " | Stick left: " + axes[1].toFixed(2);',
    )


class BrowserSteering(go1_gamepad.SteeringInput):
    def __init__(self, powered):
        super().__init__()
        self.powered = powered
        self.latest = SteeringSample(0.0, False, ZERO_VELOCITY, False, True)
        self.arm_count = 0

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
            vx, vy = 0.0, 0.0
            if armed and lb:
                if abs(forward) >= abs(lateral):
                    limit = (
                        POWERED_FORWARD_LIMIT if forward >= 0 else POWERED_BACKWARD_LIMIT
                    )
                    vx = forward * limit
                else:
                    vy = lateral * POWERED_LATERAL_LIMIT
            result = (armed, vx, vy, 0.0)
        self.latest = SteeringSample(now, result[0], result[1:], lb, centered)
        if result[0] and neutral_a_edge:
            self.arm_count += 1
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
    def __init__(self, powered=False):
        self.powered = powered
        self.input = BrowserSteering(powered)
        self.saw_motion = False
        self.saw_zero = False
        self.session_deadline = None
        self.session_finished = False
        self.travel_start_deadline = None
        self.travel_deadline = None
        self.moves_started = 0
        self.neutral_seen = False
        self.last_motion_tick = None
        self.move_seconds = 0.0
        self.move_peak_speed = 0.0
        self.server = HTTPServer(("127.0.0.1", 8765), go1_gamepad.Handler)
        self.server.steering = self.input
        self.server.transport = None
        self.server.steering_label = "WALK THESE WAYS | " if powered else "DRY RUN | "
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
                b"stick to move forward, backward, left, or right.",
            ).replace(
                b"release LB to stop walking.",
                b"Release LB to stop. Before each move, center the sticks and release "
                b"LB, then hold LB and move the left stick again.",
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
                        velocity = self.limit_travel_window(time.monotonic())
                    else:
                        velocity = self.input.velocity()
                    trial.fsm.set_cmd(velocity)
                    if any(velocity) and not self.saw_motion:
                        self.saw_motion = True
                        print(f"GameSir reached Walk These Ways: {velocity}", flush=True)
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

    def limit_travel_window(self, now):
        if self.session_finished:
            return ZERO_VELOCITY
        if self.session_deadline is None:
            self.session_deadline = now + POWERED_SESSION_SECONDS
            self.travel_start_deadline = now + POWERED_START_SECONDS
            print(
                f"GameSir steering ready. Up to {POWERED_MOVE_COUNT} moves in this stand. "
                f"Center the sticks and release LB, then start within {POWERED_START_SECONDS:g} s.",
                flush=True,
            )
        # Charge the preceding interval only when we applied a motion request.
        if self.last_motion_tick is not None:
            self.move_seconds += now - self.last_motion_tick
            self.last_motion_tick = None

        sample = self.input.latest
        armed = sample.armed and now - sample.timestamp < INPUT_TIMEOUT_SECONDS
        neutral = armed and not sample.lb and sample.centered
        if self.travel_deadline is not None:
            if (
                now >= min(self.travel_deadline, self.session_deadline)
                or self.move_seconds >= POWERED_MOVE_SECONDS
                or not (armed and sample.lb)
            ):
                self.finish_move(now, neutral)
                return ZERO_VELOCITY
        else:
            if now >= min(self.travel_start_deadline, self.session_deadline):
                self.finish_session()
                return ZERO_VELOCITY
            if not armed:
                self.neutral_seen = False
            elif neutral and not self.neutral_seen:
                self.neutral_seen = True
                self.server.steering_label = (
                    f"WALK THESE WAYS | Move {self.moves_started + 1}/{POWERED_MOVE_COUNT} ready | "
                )
            if not self.neutral_seen or not any(sample.velocity):
                return ZERO_VELOCITY
            self.moves_started += 1
            self.travel_deadline = now + POWERED_TRAVEL_WINDOW_SECONDS
            self.server.steering_label = (
                f"WALK THESE WAYS | Move {self.moves_started}/{POWERED_MOVE_COUNT} active | "
            )
            print(f"GameSir move {self.moves_started}/{POWERED_MOVE_COUNT} started.", flush=True)

        if any(sample.velocity):
            self.last_motion_tick = now
            vx, vy, _ = sample.velocity
            self.move_peak_speed = max(self.move_peak_speed, abs(vx), abs(vy))
        return sample.velocity

    def finish_move(self, now, neutral):
        print(
            f"GameSir move {self.moves_started}/{POWERED_MOVE_COUNT} ended. "
            f"Motion requested for {self.move_seconds:.2f} s, peak {self.move_peak_speed:.3f} m/s.",
            flush=True,
        )
        self.travel_deadline = None
        self.move_seconds = 0.0
        self.move_peak_speed = 0.0
        if self.moves_started >= POWERED_MOVE_COUNT or now >= self.session_deadline:
            self.finish_session()
            return
        self.travel_start_deadline = now + POWERED_RESTART_SECONDS
        self.neutral_seen = neutral
        self.server.steering_label = (
            "WALK THESE WAYS | Next move ready | " if neutral
            else "WALK THESE WAYS | Release LB and center the sticks | "
        )
        print(
            "For another move, release LB and center the sticks, then start within "
            f"{POWERED_RESTART_SECONDS:g} s.",
            flush=True,
        )

    def finish_session(self):
        self.session_finished = True
        self.server.steering_label = "WALK THESE WAYS | Travel session ended | "
        print("GameSir travel session ended. Requested velocity is zero.", flush=True)

    def use_browser_start(self, trial):
        step = trial.step
        operator = trial.operator
        ready_arm_count = self.input.arm_count
        requested_lie = False
        self.server.steering_phase = trial.phase

        def terminal_operator(command):
            nonlocal requested_lie
            if command == "go":
                print("Use A in the focused GameSir browser when it shows READY.", flush=True)
                return
            if command == "lie" and trial.phase == "POLICY":
                requested_lie = True
                if not self.session_finished:
                    self.finish_session()
            operator(command)

        def browser_step(*args, **kwargs):
            nonlocal ready_arm_count, requested_lie
            if trial.phase == "READY" and self.input.arm_count > ready_arm_count:
                ready_arm_count = self.input.arm_count
                sample = self.input.latest
                if (
                    sample.armed and sample.centered and not sample.lb
                    and time.monotonic() - sample.timestamp < INPUT_TIMEOUT_SECONDS
                ):
                    print("GameSir A accepted: starting powered stand.", flush=True)
                    operator("go")
            if trial.phase == "POLICY" and self.session_finished and not requested_lie:
                requested_lie = True
                operator("lie")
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

    def update(self, packet, now):
        self.report_timeout(now)
        result = super().update(packet, now)
        speed = max(abs(result[1]), abs(result[2]))
        if speed > 0:
            if self.motion_since is None:
                self.motion_since = now
            self.peak = max(self.peak, speed)
        elif self.motion_since is not None:
            focused, _, b, lb, forward, lateral, _ = packet
            if not focused:
                reason = "browser lost focus or gamepad disconnected"
            elif b:
                reason = "B disarmed steering"
            elif not lb:
                reason = "LB reported released"
            else:
                reason = (
                    f"stick returned to neutral (forward={forward:+.2f}, left={lateral:+.2f})"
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
                f"Travel input held {duration:.2f} s, peak {self.peak:.3f} m/s. "
                f"Ended because {reason}.",
                flush=True,
            )
            self.motion_since = None
            self.peak = 0.0


def main():
    paragraph_start = go1_gamepad.PAGE.index(b"<p>")
    paragraph_end = go1_gamepad.PAGE.index(b"</p>") + len(b"</p>")
    page = (
        go1_gamepad.PAGE[:paragraph_start]
        + b"<p>Input check only. Click here, center the sticks, and press A to arm. "
        b"Hold LB and move the left stick for five seconds, then release LB. "
        b"Read the Pi terminal to see what ended the command.</p>"
        b"<p>Raw axes show both sticks before filtering. Axes 0 and 1 are left X/Y, "
        b"and axes 2 and 3 are right X/Y. The terminal reports travel requests.</p>"
        + go1_gamepad.PAGE[paragraph_end:]
    )
    go1_gamepad.PAGE = with_stick_readout(page).replace(
        b"await response.text()",
        b'(await response.text()).replace("Stand requested", "Armed")',
    ).replace(
        b"axes[1].toFixed(2);",
        rb'axes[1].toFixed(2) + "\nRaw axes: " + (pad ? '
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
