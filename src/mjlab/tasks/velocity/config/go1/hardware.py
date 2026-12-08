"""Training and export for the Go1 Edu low-level bridge."""

import math
from dataclasses import replace

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers import TerminationTermCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.terminations import terrain_edge_reached
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab.terrains import SubTerrainCfg, TerrainGeneratorCfg
from mjlab.terrains.config import flat, hf_pyramid_slope, hf_pyramid_slope_inv

from .env_cfgs import unitree_go1_flat_env_cfg

GO1_HARDWARE_TASK = "Mjlab-Velocity-Flat-Unitree-Go1-Hardware"
GO1_SLOPE_HARDWARE_TASK = "Mjlab-Velocity-Slope-Unitree-Go1-Hardware"
MAX_SLOPE_ANGLE_DEG = 30.0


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


def unitree_go1_slope_hardware_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Train on flat ground and slopes up to 30 degrees with the hardware actor."""
  cfg = unitree_go1_hardware_env_cfg(play=play)
  terrain = cfg.scene.terrain
  assert terrain is not None
  terrain.terrain_type = "generator"
  max_grade = math.tan(math.radians(MAX_SLOPE_ANGLE_DEG))
  ramp_geometry = {
    "platform_width": 1.2,
    "horizontal_scale": 0.05,
    "vertical_scale": 0.001,
  }
  sub_terrains: dict[str, SubTerrainCfg]
  if play:
    # Separate repeatable tests with level starting platforms at either end.
    sub_terrains = {
      "uphill": hf_pyramid_slope_inv(
        slope_range=(max_grade, max_grade), **ramp_geometry
      ),
      "downhill": hf_pyramid_slope(slope_range=(max_grade, max_grade), **ramp_geometry),
    }
    cfg.events.pop("randomize_terrain", None)
  else:
    grade_range = (math.tan(math.radians(3.0)), max_grade)
    sub_terrains = {
      "flat": flat(proportion=0.25),
      "uphill": hf_pyramid_slope_inv(
        proportion=0.375, slope_range=grade_range, **ramp_geometry
      ),
      "downhill": hf_pyramid_slope(
        proportion=0.375, slope_range=grade_range, **ramp_geometry
      ),
    }
  # Use ordered rows to guarantee coverage of the configured slope grades.
  # All rows are eligible for spawning, including at the start of training.
  terrain.terrain_generator = TerrainGeneratorCfg(
    size=(6.0, 6.0),
    curriculum=True,
    num_rows=1 if play else 6,
    sub_terrains=sub_terrains,
  )
  cfg.sim.mujoco.iterations = 20
  cfg.sim.mujoco.ls_iterations = 40
  # Keep traction above tan(30°) even at the low end of randomization.
  cfg.events["foot_friction_slide"].params["ranges"] = (0.70, 1.50)
  # A trunk that pitches with the ramp must not immediately end the episode.
  cfg.terminations["fell_over"].params["limit_angle"] = math.radians(
    MAX_SLOPE_ANGLE_DEG + 15.0
  )
  pose_range = cfg.events["reset_base"].params["pose_range"]
  pose_range.update(x=(-0.1, 0.1), y=(-0.1, 0.1))
  # Reset before the outer edge of the patch, where neighboring tiles can meet.
  cfg.terminations["terrain_edge"] = TerminationTermCfg(
    func=terrain_edge_reached, time_out=True, params={"threshold_fraction": 0.8}
  )
  return cfg


class Go1HardwareOnPolicyRunner(VelocityOnPolicyRunner):
  """Export the actuator order and limits alongside the standard actor metadata."""

  hardware_profile = GO1_HARDWARE_TASK

  def get_export_metadata(self, run_name: str) -> dict[str, list | str | float]:
    metadata = super().get_export_metadata(run_name)
    env = self.env.unwrapped
    action = env.action_manager.get_term("joint_pos")
    assert isinstance(action, JointPositionAction)
    metadata.update(
      go1_hardware_profile=self.hardware_profile,
      policy_dt=env.step_dt,
      action_joint_names=list(action.target_names),
      action_offset=action.offset[0].cpu().tolist(),  # ty: ignore[not-subscriptable]
      action_target_clip=action._clip[0].cpu().tolist(),
    )
    return metadata


class Go1SlopeHardwareOnPolicyRunner(Go1HardwareOnPolicyRunner):
  hardware_profile = GO1_SLOPE_HARDWARE_TASK
