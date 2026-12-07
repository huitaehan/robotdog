"""Pack and check an MJLab Go1 hardware actor for NumPy inference on the Pi."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from wtw_policy import load_layers, mlp

HARDWARE_PROFILES = {
  "Mjlab-Velocity-Flat-Unitree-Go1-Hardware",
  "Mjlab-Velocity-Slope-Unitree-Go1-Hardware",
}
LAYERS = (45, 512, 256, 128, 12)
OBSERVATIONS = (
  "base_ang_vel",
  "projected_gravity",
  "joint_pos",
  "joint_vel",
  "actions",
  "command",
)
SDK_JOINTS = tuple(
  f"{leg}_{joint}_joint"
  for leg in ("FR", "FL", "RR", "RL")
  for joint in ("hip", "thigh", "calf")
)
SDK_STANCE = np.array(
  [-0.1, 0.8, -1.5, 0.1, 0.8, -1.5, -0.1, 1.0, -1.5, 0.1, 1.0, -1.5]
)
SDK_LIMITS = np.array([[-0.863, 0.863], [-0.686, 4.501], [-2.818, -0.888]] * 4)


def metadata_array(meta, name, shape):
  if len(shape) == 2:
    values = [row.split(";") for row in meta[name].split(",")]
  else:
    values = meta[name].split(",")
  result = np.asarray(values, dtype=np.float32)
  if result.shape != shape or np.isnan(result).any():
    raise ValueError(f"Unexpected {name} in the Go1 policy metadata")
  return result


def joint_order(meta, field):
  names = tuple(meta[field].split(","))
  if len(names) != len(SDK_JOINTS) or set(names) != set(SDK_JOINTS):
    raise ValueError(f"{field} must contain each of the 12 Go1 joints exactly once")
  return names


class MjlabGo1Policy:
  """Build the trained 45-vector and emit position targets in SDK order."""

  def __init__(self, weights):
    with np.load(weights, allow_pickle=False) as bundle:
      self.layers = load_layers(bundle, "actor", LAYERS)
      self.mean = bundle["mean"]
      self.divisor = bundle["divisor"]
      self.sha256 = str(bundle["onnx_sha256"].item())
      meta = json.loads(bundle["metadata"].item())
    if not all(np.isfinite(x).all() for layer in self.layers for x in layer):
      raise ValueError("Non-finite actor weights")
    if (
      self.mean.shape != (45,)
      or self.divisor.shape != (45,)
      or not np.isfinite(self.mean).all()
      or not np.isfinite(self.divisor).all()
      or np.any(self.divisor <= 0)
    ):
      raise ValueError("Invalid actor normalization")
    self.policy_dt = float(meta["policy_dt"])
    if meta["go1_hardware_profile"] not in HARDWARE_PROFILES or not np.isclose(
      self.policy_dt, 0.02
    ):
      raise ValueError("Expected a supported 50 Hz Go1 hardware profile")
    if (
      tuple(meta["observation_names"].split(",")) != OBSERVATIONS
      or meta["command_names"] != "twist"
    ):
      raise ValueError("Unexpected ordered Go1 actor observations or command type")
    terms = (len(OBSERVATIONS),)
    np.testing.assert_array_equal(
      metadata_array(meta, "observation_terms_scale", terms), 1.0
    )
    np.testing.assert_array_equal(
      metadata_array(meta, "observation_terms_history_length", terms), 0.0
    )
    np.testing.assert_array_equal(
      metadata_array(meta, "observation_terms_clip", (len(OBSERVATIONS), 2)),
      np.tile([-np.inf, np.inf], (len(OBSERVATIONS), 1)),
    )

    observation_joints = joint_order(meta, "joint_names")
    action_joints = joint_order(meta, "action_joint_names")
    self.obs_from_sdk = [SDK_JOINTS.index(name) for name in observation_joints]
    self.sdk_from_action = [action_joints.index(name) for name in SDK_JOINTS]
    sdk_from_obs = [observation_joints.index(name) for name in SDK_JOINTS]
    self.default_obs = metadata_array(meta, "default_joint_pos", (12,))
    self.q0_sdk = self.default_obs[sdk_from_obs]
    self.kp_sdk = metadata_array(meta, "joint_stiffness", (12,))[sdk_from_obs]
    self.kd_sdk = metadata_array(meta, "joint_damping", (12,))[sdk_from_obs]
    self.offset = metadata_array(meta, "action_offset", (12,))
    self.scale = metadata_array(meta, "action_scale", (12,))
    self.limits = metadata_array(meta, "action_target_clip", (12, 2))
    # The existing Pi runner uses the validated standing pose and policy gains.
    np.testing.assert_allclose(self.q0_sdk, SDK_STANCE, atol=1e-6)
    np.testing.assert_allclose(self.kp_sdk, 20.0, atol=1e-6)
    np.testing.assert_allclose(self.kd_sdk, 0.5, atol=1e-6)
    np.testing.assert_allclose(self.offset[self.sdk_from_action], SDK_STANCE, atol=1e-6)
    np.testing.assert_allclose(
      self.scale[self.sdk_from_action], [0.125, 0.25, 0.25] * 4
    )
    np.testing.assert_allclose(self.limits[self.sdk_from_action], SDK_LIMITS, atol=1e-6)
    self.reset()

  def reset(self):
    self.last_action = np.zeros(12, dtype=np.float32)

  def build_obs(self, gyro_b, quat_wxyz, cmd, q_sdk, dq_sdk):
    quaternion = np.asarray(quat_wxyz, dtype=np.float64)
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or norm < 1e-6:
      raise ValueError("Invalid Go1 IMU quaternion")
    w, x, y, z = quaternion / norm
    gravity = [2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1]
    observation = np.concatenate(
      (
        gyro_b,
        gravity,
        np.asarray(q_sdk)[self.obs_from_sdk] - self.default_obs,
        np.asarray(dq_sdk)[self.obs_from_sdk],
        self.last_action,
        cmd,
      )
    ).astype(np.float32)
    if observation.shape != (45,) or not np.isfinite(observation).all():
      raise ValueError("Invalid Go1 actor observation")
    return observation

  def act(self, observation):
    action = mlp((observation - self.mean) / self.divisor, self.layers)
    if not np.isfinite(action).all():
      raise ValueError("Non-finite Go1 actor output")
    self.last_action = action
    targets = np.clip(
      self.offset + self.scale * action, self.limits[:, 0], self.limits[:, 1]
    )
    return targets[self.sdk_from_action]


def export(onnx_path, output):
  import onnx
  import onnxruntime as ort

  model = onnx.load(onnx_path)
  graph = model.graph
  sequence = ["Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm"]
  if [node.op_type for node in graph.node] != sequence:
    raise ValueError("Expected the hardware profile's normalized ELU actor")
  tensors = {
    tensor.name: onnx.numpy_helper.to_array(tensor) for tensor in graph.initializer
  }
  meta = {entry.key: entry.value for entry in model.metadata_props}
  data = {
    "mean": tensors[graph.node[0].input[1]].reshape(-1),
    "divisor": tensors[graph.node[1].input[1]].reshape(-1),
    "metadata": json.dumps(meta),
    "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
  }
  for i, node in enumerate(n for n in graph.node if n.op_type == "Gemm"):
    data[f"actor_{i}_w"] = tensors[node.input[1]]
    data[f"actor_{i}_b"] = tensors[node.input[2]]

  # Check the supported decoder against the real exported model before saving.
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = 1
  session = ort.InferenceSession(
    str(onnx_path), opts, providers=["CPUExecutionProvider"]
  )
  layers = load_layers(data, "actor", LAYERS)
  for obs in np.random.default_rng(13).normal(0, 0.5, (64, 45)).astype(np.float32):
    reference = session.run(None, {graph.input[0].name: obs[None, :]})[0][0]
    actual = mlp((obs - data["mean"]) / data["divisor"], layers)
    np.testing.assert_allclose(actual, reference, rtol=2e-4, atol=2e-5)

  # Do not replace a saved deployment bundle if the new export fails validation.
  with TemporaryDirectory(dir=output.parent) as directory:
    temporary = Path(directory) / "mjlab_go1.npz"
    np.savez_compressed(temporary, **data)
    MjlabGo1Policy(temporary)
    temporary.replace(output)
  print(f"Saved {output}. NumPy actor agrees with ONNX Runtime.")


def check(weights):
  policy = MjlabGo1Policy(weights)
  timings = []
  for command in ((0, 0, 0), (0.35, 0, 0), (0, -0.30, 0), (0, 0, 0.50)):
    policy.reset()
    for _ in range(75):
      start = time.monotonic()
      obs = policy.build_obs(
        np.zeros(3), (1, 0, 0, 0), command, policy.q0_sdk, np.zeros(12)
      )
      targets = policy.act(obs)
      timings.append((time.monotonic() - start) * 1000)
      if targets.shape != (12,) or not np.isfinite(targets).all():
        raise ValueError("Invalid Go1 joint targets")
  print(
    f"PASS: 300 synthetic policy steps. No robot traffic. ONNX SHA-256 {policy.sha256}"
  )
  print(
    "Inference ms: p50 %.2f, p99 %.2f, max %.2f"
    % (*np.percentile(timings, [50, 99]), max(timings))
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--export", type=Path, metavar="ACTOR.onnx")
  parser.add_argument("--weights", type=Path, default=Path("mjlab_go1.npz"))
  args = parser.parse_args()
  if args.export:
    export(args.export, args.weights)
  check(args.weights)


if __name__ == "__main__":
  main()
