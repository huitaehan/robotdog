"""NumPy inference for the stock Walk These Ways Go1 checkpoint."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np


# Upstream policy order: FL, FR, RL, RR. Pi SDK order: FR, FL, RR, RL.
SDK_SWAP = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
NETWORKS = (
    ("adaptation_module_latest.jit", (2100, 256, 128, 2),
     "f0adb113954058a37d2596282f041a3bb128365558ecf64405bbc1353d5dc1b0"),
    ("body_latest.jit", (2102, 512, 256, 128, 12),
     "6c14b59ca28550a012de3bf5d21fc7d6aa6b6d38eab4dc31e172519f12a19ece"),
)


def load_layers(data, name, sizes):
    layers = []
    for i, (inputs, outputs) in enumerate(zip(sizes, sizes[1:])):
        weight, bias = data[f"{name}_{i}_w"], data[f"{name}_{i}_b"]
        if weight.shape != (outputs, inputs) or bias.shape != (outputs,):
            raise ValueError("Unexpected network dimensions")
        layers.append((weight.astype(np.float32), bias.astype(np.float32)))
    return layers


def mlp(x, layers):
    for i, (weight, bias) in enumerate(layers):
        x = weight @ x + bias
        if i < len(layers) - 1:
            negative = x < 0
            x[negative] = np.expm1(x[negative])
    return x


class WalkTheseWaysPolicy:
    def __init__(self, weights):
        with np.load(weights, allow_pickle=False) as data:
            self.adapt, self.body = [
                load_layers(data, name, sizes) for name, sizes, _ in NETWORKS
            ]
        self.q0 = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5,
                            0.1, 1.0, -1.5, -0.1, 1.0, -1.5], dtype=np.float32)
        self.q0_sdk = self.q0[SDK_SWAP]
        self.kp_sdk = np.full(12, 20.0)
        self.kd_sdk = np.full(12, 0.5)
        self.policy_dt = 0.02
        self.reset()

    def reset(self):
        self.history = np.zeros((30, 70), dtype=np.float32)
        self.last_action = np.zeros(12, dtype=np.float32)
        self.previous_action = self.last_action.copy()
        self.phase = 0.0

    def build_obs(self, gyro_b, quat_wxyz, cmd, q_sdk, dq_sdk):
        # This checkpoint observes projected gravity rather than raw gyro.
        quaternion = np.asarray(quat_wxyz, dtype=np.float64)
        norm = np.linalg.norm(quaternion)
        if not np.isfinite(norm) or norm < 1e-6:
            raise ValueError("Invalid IMU quaternion")
        w, x, y, z = quaternion / norm
        gravity = [2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x*x + y*y) - 1]
        vx, vy, yaw = cmd
        commands = [2 * vx, 2 * vy, 0.25 * yaw, 0, 3.0, 0.5, 0, 0,
                    0.5, 0.08 * 0.15, 0, 0, 0.33, 0.40, 0]
        clock = np.sin(2 * np.pi * (self.phase + np.array([0.5, 0, 0, 0.5])))
        obs = np.concatenate((
            gravity, commands, np.asarray(q_sdk)[SDK_SWAP] - self.q0,
            0.05 * np.asarray(dq_sdk)[SDK_SWAP], self.last_action,
            self.previous_action, clock,
        )).astype(np.float32)
        if obs.shape != (70,) or not np.isfinite(obs).all():
            raise ValueError("Invalid Walk These Ways observation")
        return obs

    def act(self, obs):
        self.history[:-1] = self.history[1:]
        self.history[-1] = obs
        history = self.history.reshape(-1)
        action = mlp(np.concatenate((history, mlp(history, self.adapt))), self.body)
        if not np.isfinite(action).all():
            raise ValueError("Non-finite policy action")
        self.previous_action = self.last_action
        self.last_action = np.clip(action, -10, 10)
        delta = 0.25 * self.last_action
        delta[::3] *= 0.5
        self.phase = (self.phase + self.policy_dt * 3.0) % 1.0
        return (self.q0 + delta)[SDK_SWAP]


def export(checkpoints, destination):
    import torch

    data = {}
    models = []
    for name, sizes, digest in NETWORKS:
        path = checkpoints / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path} does not match the stock checkpoint")
        model = torch.jit.load(str(path), map_location="cpu").eval()
        models.append(model)
        params = model.state_dict()
        for i in range(len(sizes) - 1):
            data[f"{name}_{i}_w"] = params[f"{2*i}.weight"].numpy()
            data[f"{name}_{i}_b"] = params[f"{2*i}.bias"].numpy()

    rng = np.random.default_rng(13)
    adapt, body = models
    layers = [load_layers(data, name, sizes) for name, sizes, _ in NETWORKS]
    with torch.inference_mode():
        for _ in range(24):
            history = rng.normal(0, 0.5, 2100).astype(np.float32)
            tensor = torch.from_numpy(history)
            reference = body(torch.cat((tensor, adapt(tensor)))).numpy()
            actual = mlp(np.concatenate((history, mlp(history, layers[0]))), layers[1])
            np.testing.assert_allclose(actual, reference, rtol=2e-4, atol=2e-5)
    np.savez_compressed(destination, **data)
    print("Exported both networks and verified NumPy against TorchScript.")


def check(weights):
    policy = WalkTheseWaysPolicy(weights)
    durations = []
    for command in ((0, 0, 0), (0.15, 0, 0), (0, 0, 0.25)):
        policy.reset()
        for _ in range(60):
            start = time.monotonic()
            obs = policy.build_obs(np.zeros(3), (1, 0, 0, 0), command,
                                   policy.q0_sdk, np.zeros(12))
            q_target = policy.act(obs)
            assert q_target.shape == (12,) and np.isfinite(q_target).all()
            durations.append((time.monotonic() - start) * 1000)
    print("PASS: 180 policy steps with synthetic feedback. No robot traffic.")
    print("Inference ms: p50 %.2f, p99 %.2f, max %.2f" %
          (*np.percentile(durations, [50, 99]), max(durations)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, metavar="CHECKPOINT_DIR")
    parser.add_argument("--weights", type=Path, default=Path("wtw_stock.npz"))
    args = parser.parse_args()
    if args.export is not None:
        export(args.export, args.weights)
    check(args.weights)


if __name__ == "__main__":
    main()
