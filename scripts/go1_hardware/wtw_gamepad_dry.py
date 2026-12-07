"""Feed browser GameSir input into the Pi runner or check the input by itself."""

import time
from http.server import HTTPServer
from threading import Thread

import go1_gamepad

POWERED_FORWARD_LIMIT = 0.35
POWERED_FORWARD_SECONDS = 2.0
POWERED_TRAVEL_WINDOW_SECONDS = 4.0
POWERED_START_SECONDS = 8.0
POWERED_POLICY_SECONDS = POWERED_START_SECONDS + POWERED_TRAVEL_WINDOW_SECONDS + 0.5
INPUT_TIMEOUT_SECONDS = 0.25


def with_stick_readout(page):
    return page.replace(
        b"await response.text();",
        rb'await response.text() + "\nLB: " + (button(4) ? "pressed" : "released")'
        b' + " | Left stick forward: " + axes[0].toFixed(2);',
    )


class BrowserSteering(go1_gamepad.SteeringInput):
    def __init__(self, powered):
        super().__init__()
        self.powered = powered
        self.latest = (0.0, False, (0.0, 0.0, 0.0))
        self.arm_count = 0

    def update(self, packet, now):
        was_armed = self.latest[1]
        focused, a, b, lb, forward, lateral, yaw = packet
        neutral_a_edge = (
            focused and a and not b and not lb and not self.previous_a
            and (forward, lateral, yaw) == (0, 0, 0)
        )
        result = super().update(packet, now)
        if self.powered:
            armed, gated_forward, _, _ = result
            velocity = POWERED_FORWARD_LIMIT * forward if gated_forward > 0 else 0.0
            result = (armed, velocity, 0.0, 0.0)
        self.latest = (now, result[0], result[1:])
        if result[0] and neutral_a_edge:
            self.arm_count += 1
        if self.powered and result[0] != was_armed:
            if result[0]:
                print("GameSir armed. Keep the browser focused.", flush=True)
            else:
                print("GameSir disarmed. Focus the browser and press A again.", flush=True)
        return result

    def velocity(self):
        timestamp, _, velocity = self.latest
        if time.monotonic() - timestamp >= INPUT_TIMEOUT_SECONDS:
            return (0.0, 0.0, 0.0)
        return velocity


class GamepadSteering:
    def __init__(self, powered=False):
        self.powered = powered
        self.input = BrowserSteering(powered)
        self.saw_motion = False
        self.saw_zero = False
        self.forward_start_deadline = None
        self.forward_deadline = None
        self.last_forward_tick = None
        self.forward_seconds = 0.0
        self.peak_forward = 0.0
        self.forward_window_expired = False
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
                b"once to start the stand. In POLICY, hold LB and push the left "
                b"stick forward,",
            ).replace(
                b"release LB to stop walking.",
                b"release LB to stop walking. If you held LB before POLICY, "
                b"release and press it again.",
            )
            go1_gamepad.PAGE = with_stick_readout(go1_gamepad.PAGE)

        def steerable_trial(*args, **kwargs):
            trial = original(*args, **kwargs)
            step = trial.fsm.step

            ready = not self.powered
            if self.powered:
                self.use_browser_start(trial)

            def steering_step(*state, **extra):
                nonlocal ready
                if trial.phase == "POLICY":
                    velocity = self.input.velocity()
                    if not any(velocity):
                        ready = True
                    if not ready:
                        velocity = (0.0, 0.0, 0.0)
                    if self.powered:
                        velocity = self.limit_forward_window(velocity, time.monotonic())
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

    def limit_forward_window(self, velocity, now):
        if self.forward_start_deadline is None:
            self.forward_start_deadline = now + POWERED_START_SECONDS
            print(
                f"GameSir steering ready. You have {POWERED_START_SECONDS:g} seconds "
                "to hold LB and push the left stick forward. "
                f"Full stick requests {POWERED_FORWARD_LIMIT:.2f} m/s for up to "
                f"{POWERED_FORWARD_SECONDS:g} seconds of forward input.",
                flush=True,
            )
        # Charge the preceding interval only when we applied a forward request.
        if self.last_forward_tick is not None:
            self.forward_seconds += now - self.last_forward_tick
            self.last_forward_tick = None
        deadline = self.forward_deadline or self.forward_start_deadline
        if now >= deadline or self.forward_seconds >= POWERED_FORWARD_SECONDS:
            if not self.forward_window_expired:
                self.forward_window_expired = True
                self.server.steering_label = "WALK THESE WAYS | Forward window ended | "
                if self.forward_deadline is None:
                    print("GameSir timed out waiting for a forward command.", flush=True)
                else:
                    print(
                        "GameSir forward window ended. Requested velocity is zero. "
                        f"Forward requested for {self.forward_seconds:.2f} s, "
                        f"peak {self.peak_forward:.3f} m/s.",
                        flush=True,
                    )
            return (0.0, 0.0, 0.0)
        if velocity[0] > 0:
            if self.forward_deadline is None:
                self.forward_deadline = now + POWERED_TRAVEL_WINDOW_SECONDS
            self.last_forward_tick = now
            self.peak_forward = max(self.peak_forward, velocity[0])
        return velocity

    def use_browser_start(self, trial):
        step = trial.step
        operator = trial.operator
        ready_arm_count = self.input.arm_count
        self.server.steering_phase = trial.phase

        def terminal_operator(command):
            if command == "go":
                print("Use A in the focused GameSir browser when it shows READY.", flush=True)
            else:
                operator(command)

        def browser_step(*args, **kwargs):
            nonlocal ready_arm_count
            if trial.phase == "READY" and self.input.arm_count > ready_arm_count:
                ready_arm_count = self.input.arm_count
                timestamp, armed, velocity = self.input.latest
                if (
                    armed and not any(velocity)
                    and time.monotonic() - timestamp < INPUT_TIMEOUT_SECONDS
                ):
                    print("GameSir A accepted: starting powered stand.", flush=True)
                    operator("go")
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
            timestamp, armed, velocity = self.input.latest
            if (
                armed and not any(velocity)
                and time.monotonic() - timestamp < INPUT_TIMEOUT_SECONDS
            ):
                return
            time.sleep(0.025)
        raise SystemExit("GameSir was not armed within two minutes. No bridge started.")

    def close(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()


class InputCheck(BrowserSteering):
    """Report sustained forward input through the powered browser input gate."""

    def __init__(self):
        super().__init__(powered=True)
        self.forward_since = None
        self.peak = 0.0

    def update(self, packet, now):
        self.report_timeout(now)
        result = super().update(packet, now)
        if result[1] > 0:
            if self.forward_since is None:
                self.forward_since = now
            self.peak = max(self.peak, result[1])
        elif self.forward_since is not None:
            focused, _, b, lb, forward, _, _ = packet
            if not focused:
                reason = "browser lost focus or gamepad disconnected"
            elif b:
                reason = "B disarmed steering"
            elif not lb:
                reason = "LB reported released"
            else:
                reason = f"stick stopped requesting forward (axis={forward:+.2f})"
            self.finish(now, reason)
        return result

    def report_timeout(self, now):
        if self.forward_since is not None:
            deadline = self.latest[0] + INPUT_TIMEOUT_SECONDS
            if now >= deadline:
                self.finish(deadline, "browser packet gap reached 250 ms")

    def finish(self, now, reason):
        if self.forward_since is not None:
            duration = now - self.forward_since
            print(
                f"Forward input held {duration:.2f} s, peak {self.peak:.3f} m/s. "
                f"Ended because {reason}.",
                flush=True,
            )
            self.forward_since = None
            self.peak = 0.0


def main():
    paragraph_start = go1_gamepad.PAGE.index(b"<p>")
    paragraph_end = go1_gamepad.PAGE.index(b"</p>") + len(b"</p>")
    page = (
        go1_gamepad.PAGE[:paragraph_start]
        + b"<p>Input check only. Click here, center the sticks, and press A to arm. "
        b"Hold LB and push the left stick fully forward for five seconds, then release LB. "
        b"Read the Pi terminal to see what ended the command.</p>"
        b"<p>Raw axes show both sticks before filtering. Axes 0 and 1 are left X/Y, "
        b"and axes 2 and 3 are right X/Y. The terminal reports forward requests.</p>"
        + go1_gamepad.PAGE[paragraph_end:]
    )
    go1_gamepad.PAGE = with_stick_readout(page).replace(
        b"await response.text()",
        b'(await response.text()).replace("Stand requested", "Armed")',
    ).replace(
        b"axes[0].toFixed(2);",
        rb'axes[0].toFixed(2) + "\nRaw axes: " + (pad ? '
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
