"""Feed browser GameSir input into a simulated Pi floor walk."""

from http.server import HTTPServer
from threading import Thread
import time

import go1_gamepad


class BrowserSteering(go1_gamepad.SteeringInput):
    def __init__(self):
        super().__init__()
        self.latest = (0.0, False, (0.0, 0.0, 0.0))

    def update(self, packet, now):
        result = super().update(packet, now)
        self.latest = (now, result[0], result[1:])
        return result

    def velocity(self):
        timestamp, _, velocity = self.latest
        if time.monotonic() - timestamp >= 0.25:
            return (0.0, 0.0, 0.0)
        return velocity


class GamepadSteering:
    def __init__(self):
        self.input = BrowserSteering()
        self.saw_motion = False
        self.saw_zero = False
        self.server = HTTPServer(("127.0.0.1", 8765), go1_gamepad.Handler)
        self.server.steering = self.input
        self.server.transport = None
        self.thread = Thread(target=self.server.serve_forever, daemon=True)

    def start(self):
        from deploy import runner_core

        go1_gamepad.PAGE = go1_gamepad.PAGE.replace(
            b"press A to request stand.", b"press A to arm simulated steering.",
        ).replace(
            b"Wait for the robot to stand.", b"Wait for POLICY in the Pi terminal.",
        )
        original = runner_core.FloorWalkTest

        def floor_walk(*args, **kwargs):
            trial = original(*args, **kwargs)
            step = trial.fsm.step

            def simulated_step(*state, **extra):
                if trial.phase == "POLICY":
                    velocity = self.input.velocity()
                    trial.fsm.set_cmd(velocity)
                    if any(velocity) and not self.saw_motion:
                        self.saw_motion = True
                        print(f"GameSir reached Walk These Ways: {velocity}", flush=True)
                    elif self.saw_motion and not self.saw_zero and not any(velocity):
                        self.saw_zero = True
                        print("PASS: GameSir steering and return to zero.", flush=True)
                return step(*state, **extra)

            trial.fsm.step = simulated_step
            return trial

        runner_core.FloorWalkTest = floor_walk
        self.thread.start()
        print("Dry-run GameSir page ready on Pi port 8765.", flush=True)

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
