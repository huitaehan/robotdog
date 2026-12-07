"""Feed browser GameSir input into the Pi runner."""

from http.server import HTTPServer
from threading import Thread
import time

import go1_gamepad


class BrowserSteering(go1_gamepad.SteeringInput):
    def __init__(self, powered):
        super().__init__()
        self.powered = powered
        self.latest = (0.0, False, (0.0, 0.0, 0.0))

    def update(self, packet, now):
        was_armed = self.latest[1]
        result = super().update(packet, now)
        if self.powered:
            armed, forward, _, _ = result
            result = (armed, min(0.12, max(0.0, forward)), 0.0, 0.0)
        self.latest = (now, result[0], result[1:])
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
        self.server = HTTPServer(("127.0.0.1", 8765), go1_gamepad.Handler)
        self.server.steering = self.input
        self.server.transport = None
        self.server.steering_label = "POWERED TEST | " if powered else "DRY RUN | "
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
                b"Wait for POLICY in the Pi terminal.",
                b"After typing go on the Pi, return here and press A to re-arm. "
                b"Keep LB released and sticks centered until the Pi reaches POLICY.",
            )

        def steerable_trial(*args, **kwargs):
            trial = original(*args, **kwargs)
            step = trial.fsm.step

            ready = not self.powered
            policy_phase = None

            def steering_step(*state, **extra):
                nonlocal ready, policy_phase
                if self.powered and trial.phase != policy_phase:
                    policy_phase = trial.phase
                    self.server.steering_phase = policy_phase
                if trial.phase == "POLICY":
                    velocity = self.input.velocity()
                    if not any(velocity):
                        ready = True
                    if not ready:
                        velocity = (0.0, 0.0, 0.0)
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
