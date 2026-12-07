"""Read a wired GameSir in a Windows browser and steer the Go1 Edu from WSL."""

import argparse
import json
import math
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import struct
import subprocess
import time


PAGE = b"""<!doctype html>
<meta charset="utf-8">
<title>Go1 Gamepad</title>
<h1>Go1 Gamepad</h1>
<p>Click here, center the sticks, and press A to request stand.
Wait for the robot to stand. Hold LB to steer, release LB to stop walking.
B disarms. Use the physical emergency button if the robot fails to stop.</p>
<pre id="status">Waiting for a gamepad</pre>
<script>
const status = document.querySelector("#status");
const deadband = value => Math.abs(value) < 0.15 ? 0 : value;
async function sample() {
  try {
    const pad = Array.from(navigator.getGamepads()).find(p => p?.mapping === "standard");
    const focused = !!pad && document.hasFocus() && !document.hidden;
    const button = index => focused && !!pad.buttons[index]?.pressed;
    const axes = focused ? [
      -deadband(pad.axes[1]), -deadband(pad.axes[0]), -deadband(pad.axes[2])
    ] : [0, 0, 0];
    const response = await fetch("/input", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify([focused, button(0), button(1), button(4), ...axes]),
      signal: AbortSignal.timeout(200),
    });
    if (!response.ok) throw Error("Input rejected");
    status.textContent = (pad?.id || "Waiting for a standard gamepad") +
      "\\n" + await response.text();
  } catch {
    status.textContent = "Input unavailable";
  } finally {
    setTimeout(sample, 50);
  }
}
sample();
</script>
"""


class SteeringInput:
    def __init__(self):
        self.armed = False
        self.previous_a = True
        self.last_sample = None

    def update(self, packet, now):
        focused, a, b, lb, forward, lateral, yaw = packet
        if self.last_sample is None or now - self.last_sample >= 0.25:
            self.armed = False
            self.previous_a = True
        self.last_sample = now
        if not focused or b:
            self.armed = False
        elif a and not self.previous_a and not lb and (forward, lateral, yaw) == (0, 0, 0):
            self.armed = True
        self.previous_a = a or not focused or b
        if self.armed and lb:
            return self.armed, 0.15 * forward, 0.10 * lateral, 0.25 * yaw
        return self.armed, 0.0, 0.0, 0.0


class Handler(BaseHTTPRequestHandler):
    def allowed_host(self):
        return self.headers.get("Host") in {"localhost:8765", "127.0.0.1:8765"}

    def do_GET(self):
        if self.path != "/" or not self.allowed_host():
            self.send_error(404)
            return
        self.respond(PAGE, "text/html; charset=utf-8")

    def do_POST(self):
        if (
            self.path != "/input"
            or not self.allowed_host()
            or self.headers.get("Origin") != f"http://{self.headers.get('Host')}"
            or self.headers.get("Content-Type") != "application/json"
        ):
            self.send_error(403)
            return
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length <= 256:
                raise ValueError()
            packet = json.loads(self.rfile.read(length))
            if not isinstance(packet, list) or len(packet) != 7:
                raise ValueError()
            if any(type(value) is not bool for value in packet[:4]):
                raise ValueError()
            if any(
                type(value) not in (int, float) or not -1 <= value <= 1
                or not math.isfinite(value)
                for value in packet[4:]
            ):
                raise ValueError()
        except (TypeError, ValueError, TimeoutError):
            self.send_error(400)
            return

        armed, forward, lateral, yaw = self.server.steering.update(packet, time.monotonic())
        try:
            if self.server.transport is not None:
                os.write(self.server.transport.stdin.fileno(), struct.pack("=ffff", armed, forward, lateral, yaw))
        except (BrokenPipeError, BlockingIOError):
            self.server.steering.armed = False
            self.send_error(503, "Transport unavailable")
            return

        state = "Stand requested" if armed else "Disarmed"
        if self.server.transport is None:
            state = getattr(self.server, "steering_label", "DRY RUN | ") + state
        phase = getattr(self.server, "steering_phase", None)
        if phase:
            state += f" | Pi phase: {phase}"
        self.respond(
            f"{state} | forward={forward:+.2f} lateral={lateral:+.2f} yaw={yaw:+.2f}".encode(),
            "text/plain; charset=utf-8",
        )

    def setup(self):
        super().setup()
        self.connection.settimeout(0.2)

    def respond(self, body, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, metavar="TRANSPORT", help="path to the compiled Go1 transport")
    parser.add_argument("--robot-ip", default="192.168.123.161", help="Go1 sport-mode IP")
    args = parser.parse_args()

    with HTTPServer(("127.0.0.1", 8765), Handler) as server:
        server.steering = SteeringInput()
        server.transport = None
        if args.live:
            server.transport = subprocess.Popen(
                [str(args.live.resolve()), args.robot_ip], stdin=subprocess.PIPE
            )
            os.set_blocking(server.transport.stdin.fileno(), False)

        print("Open http://localhost:8765 in your Windows browser.", flush=True)
        print("LIVE | A can command the robot to stand." if args.live else "DRY RUN | No robot traffic.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if server.transport is not None:
                server.transport.stdin.close()
                server.transport.wait(timeout=3)


if __name__ == "__main__":
    main()
