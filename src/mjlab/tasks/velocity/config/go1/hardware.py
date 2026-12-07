"""Flat-floor training and export for the Go1 Edu low-level bridge."""

import math
from dataclasses import replace

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import unitree_go1_flat_env_cfg

GO1_HARDWARE_TASK = "Mjlab-Velocity-Flat-Unitree-Go1-Hardware"


def unitree_go1_hardware_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go1_flat_env_cfg(play=play)
  # The Pi bridge supplies body gyro, quaternion and joint feedback. The critic
  # can still use the simulator's measured base velocity during training.
  del cfg.observations["actor"].terms["base_lin_vel"]

  robot = cfg.scene.entities["robot"]
  robot.init_state = replace(
    robot.init_state,
    pos=(0.0, 0.0, 0.32),
    joint_pos={
      ".*R_hip_joint": -0.1,
      ".*L_hip_joint": 0.1,
      "F[RL]_thigh_joint": 0.8,
      "R[RL]_thigh_joint": 1.0,
      ".*_calf_joint": -1.5,
    },
  )
  articulation = robot.articulation
  assert articulation is not None
  actuators = []
  for actuator in articulation.actuators:
    assert isinstance(actuator, BuiltinPositionActuatorCfg)
    actuators.append(replace(actuator, stiffness=20.0, damping=0.5))
  robot.articulation = replace(articulation, actuators=tuple(actuators))

  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.scale = {".*_hip_joint": 0.125, ".*_(thigh|calf)_joint": 0.25}
  action.clip = {
    ".*_hip_joint": (-0.863, 0.863),
    ".*_thigh_joint": (-0.686, 4.501),
    ".*_calf_joint": (-2.818, -0.888),
  }

  command = cfg.commands["twist"]
  assert isinstance(command, UniformVelocityCommandCfg)
  command.heading_command = False
  command.rel_heading_envs = 0.0
  command.rel_world_envs = 0.0
  command.ranges.heading = None
  command.ranges.lin_vel_x = (-0.30, 0.35)
  command.ranges.lin_vel_y = (-0.30, 0.30)
  command.ranges.ang_vel_z = (-0.50, 0.50)
  cfg.curriculum.pop("command_vel", None)
  cfg.terminations["fell_over"].params["limit_angle"] = math.radians(25.0)
  return cfg


class Go1HardwareOnPolicyRunner(VelocityOnPolicyRunner):
  """Export the actuator order and limits alongside the standard actor metadata."""

  def get_export_metadata(self, run_name: str) -> dict[str, list | str | float]:
    metadata = super().get_export_metadata(run_name)
    env = self.env.unwrapped
    action = env.action_manager.get_term("joint_pos")
    assert isinstance(action, JointPositionAction)
    metadata.update(
      go1_hardware_profile=GO1_HARDWARE_TASK,
      policy_dt=env.step_dt,
      action_joint_names=list(action.target_names),
      action_offset=action.offset[0].cpu().tolist(),  # ty: ignore[not-subscriptable]
      action_target_clip=action._clip[0].cpu().tolist(),
    )
    return metadata
