"""Feed browser GameSir input into the Pi runner."""

import time
from http.server import HTTPServer
from threading import Thread

import go1_gamepad

POWERED_FORWARD_LIMIT = 0.20
POWERED_FORWARD_SECONDS = 2.5
POWERED_START_SECONDS = 8.0
POWERED_POLICY_SECONDS = POWERED_START_SECONDS + POWERED_FORWARD_SECONDS + 0.5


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
        if time.monotonic() - timestamp >= 0.25:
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
            ).replace(
                b"await response.text();",
                rb'await response.text() + "\nLB: " + (button(4) ? "pressed" : "released")'
                b' + " | Left stick forward: " + axes[0].toFixed(2);',
            )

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
                "to hold LB and push the left stick forward.",
                flush=True,
            )
        deadline = self.forward_deadline or self.forward_start_deadline
        if now >= deadline:
            if not self.forward_window_expired:
                self.forward_window_expired = True
                self.server.steering_label = "WALK THESE WAYS | Forward window ended | "
                if self.forward_deadline is None:
                    print("GameSir timed out waiting for a forward command.", flush=True)
                else:
                    print(
                        "GameSir forward window ended. Requested velocity is zero.",
                        flush=True,
                    )
            return (0.0, 0.0, 0.0)
        if self.forward_deadline is None and velocity[0] > 0:
            self.forward_deadline = now + POWERED_FORWARD_SECONDS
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
                if armed and not any(velocity) and time.monotonic() - timestamp < 0.25:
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
            if armed and not any(velocity) and time.monotonic() - timestamp < 0.25:
                return
            time.sleep(0.025)
        raise SystemExit("GameSir was not armed within two minutes. No bridge started.")

    def close(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()
