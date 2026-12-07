from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_go1_flat_env_cfg,
  unitree_go1_rough_env_cfg,
)
from .hardware import (
  GO1_HARDWARE_TASK,
  GO1_SLOPE_HARDWARE_TASK,
  Go1HardwareOnPolicyRunner,
  Go1SlopeHardwareOnPolicyRunner,
  unitree_go1_hardware_env_cfg,
  unitree_go1_slope_hardware_env_cfg,
)
from .rl_cfg import unitree_go1_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-Unitree-Go1",
  env_cfg=unitree_go1_rough_env_cfg(),
  play_env_cfg=unitree_go1_rough_env_cfg(play=True),
  rl_cfg=unitree_go1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Unitree-Go1",
  env_cfg=unitree_go1_flat_env_cfg(),
  play_env_cfg=unitree_go1_flat_env_cfg(play=True),
  rl_cfg=unitree_go1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

hardware_rl_cfg = unitree_go1_ppo_runner_cfg()
hardware_rl_cfg.experiment_name = "go1_hardware_velocity"
register_mjlab_task(
  task_id=GO1_HARDWARE_TASK,
  env_cfg=unitree_go1_hardware_env_cfg(),
  play_env_cfg=unitree_go1_hardware_env_cfg(play=True),
  rl_cfg=hardware_rl_cfg,
  runner_cls=Go1HardwareOnPolicyRunner,
)

# Keep both hardware profiles in the same experiment so slope runs can resume
# from a selected flat checkpoint using the normal MJLab resume flags.
register_mjlab_task(
  task_id=GO1_SLOPE_HARDWARE_TASK,
  env_cfg=unitree_go1_slope_hardware_env_cfg(),
  play_env_cfg=unitree_go1_slope_hardware_env_cfg(play=True),
  rl_cfg=hardware_rl_cfg,
  runner_cls=Go1SlopeHardwareOnPolicyRunner,
)
