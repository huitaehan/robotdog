"""Tests for go1_constants.py."""

import math
import re

import mujoco
import numpy as np
import pytest

from mjlab.asset_zoo.robots.unitree_go1 import go1_constants
from mjlab.entity import Entity
from mjlab.tasks.velocity.config.go1.hardware import (
  unitree_go1_hardware_env_cfg,
  unitree_go1_slope_hardware_env_cfg,
)
from mjlab.terrains import HfPyramidSlopedTerrainCfg
from mjlab.utils.string import resolve_expr


@pytest.fixture(scope="module")
def go1_entity() -> Entity:
  return Entity(go1_constants.get_go1_robot_cfg())


@pytest.fixture(scope="module")
def go1_model(go1_entity: Entity) -> mujoco.MjModel:
  return go1_entity.spec.compile()


# fmt: off
@pytest.mark.parametrize(
  "actuator_config,stiffness,damping",
  [
    (go1_constants.GO1_HIP_ACTUATOR_CFG, go1_constants.STIFFNESS_HIP, go1_constants.DAMPING_HIP),
    (go1_constants.GO1_KNEE_ACTUATOR_CFG, go1_constants.STIFFNESS_KNEE, go1_constants.DAMPING_KNEE),
  ],
)
# fmt: on
def test_actuator_parameters(go1_model, actuator_config, stiffness, damping):
  for i in range(go1_model.nu):
    actuator = go1_model.actuator(i)
    actuator_name = actuator.name
    matches = any(
      re.match(pattern, actuator_name) for pattern in actuator_config.target_names_expr
    )
    if matches:
      assert actuator.gainprm[0] == stiffness
      assert actuator.biasprm[1] == -stiffness
      assert actuator.biasprm[2] == -damping
      assert actuator.forcerange[0] == -actuator_config.effort_limit
      assert actuator.forcerange[1] == actuator_config.effort_limit


def test_keyframe_joint_positions(go1_entity, go1_model) -> None:
  """Test that keyframe joint positions match the configuration."""
  key = go1_model.key("init_state")
  expected_joint_pos = go1_constants.INIT_STATE.joint_pos
  assert expected_joint_pos is not None
  expected_values = resolve_expr(expected_joint_pos, go1_entity.joint_names, 0.0)
  for joint_name, expected_value in zip(
    go1_entity.joint_names, expected_values, strict=True
  ):
    joint = go1_model.joint(joint_name)
    qpos_idx = joint.qposadr[0]
    actual_value = key.qpos[qpos_idx]
    np.testing.assert_allclose(
      actual_value,
      expected_value,
      rtol=1e-5,
      err_msg=f"Joint {joint_name} position mismatch: "
      f"expected {expected_value}, got {actual_value}",
    )


def test_foot_collision_geoms(go1_model) -> None:
  """Foot collision geoms should have specific properties."""
  foot_pattern = r"^[FR][LR]_foot_collision$"
  for i in range(go1_model.ngeom):
    geom = go1_model.geom(i)
    if re.match(foot_pattern, geom.name):
      assert geom.condim == 6
      assert geom.priority == 1
      assert geom.friction[0] == 1.0


def test_all_collision_geoms_enabled(go1_model) -> None:
  """Every *_collision geom, including numbered ones, must stay collidable.

  The go1 XML numbers its secondary collision capsules (FR_thigh_collision1,
  ...), which a pattern anchored at "_collision" would silently drop, letting
  disable_other_geoms zero their contype. Guard against that regression with
  an oracle independent of the config's own regex resolution.
  """
  collision_geoms = [
    go1_model.geom(i)
    for i in range(go1_model.ngeom)
    if "_collision" in go1_model.geom(i).name
  ]
  assert len(collision_geoms) == 30
  for geom in collision_geoms:
    assert geom.contype == 1, f"{geom.name} lost its contype"
    assert geom.conaffinity == 1, f"{geom.name} lost its conaffinity"


def test_collision_geom_count(go1_model) -> None:
  """Go1 should have 4 foot collision geoms."""
  foot_pattern = r"^[FR][LR]_foot_collision$"
  foot_geoms = [
    g.name for g in [go1_model.geom(i) for i in range(go1_model.ngeom)]
    if re.match(foot_pattern, g.name)
  ]
  assert len(foot_geoms) == 4


def test_go1_entity_creation(go1_entity) -> None:
  """Test basic Go1 entity properties."""
  assert go1_entity.num_actuators == 12
  assert go1_entity.num_joints == 12
  assert go1_entity.is_actuated
  assert not go1_entity.is_fixed_base


def test_go1_hardware_profile_matches_pi_stand_and_feedback() -> None:
  cfg = unitree_go1_hardware_env_cfg()
  assert "base_lin_vel" not in cfg.observations["actor"].terms
  assert "base_lin_vel" in cfg.observations["critic"].terms
  assert cfg.sim.mujoco.timestep * cfg.decimation == pytest.approx(0.02)

  model = Entity(cfg.scene.entities["robot"]).spec.compile()
  qpos = model.key("init_state").qpos
  # Read by joint name so this also catches a swapped or inverted hip sign.
  for leg, target in {
    "FR": (-0.1, 0.8, -1.5),
    "FL": (+0.1, 0.8, -1.5),
    "RR": (-0.1, 1.0, -1.5),
    "RL": (+0.1, 1.0, -1.5),
  }.items():
    addresses = [
      model.joint(f"{leg}_{joint}_joint").qposadr[0] for joint in ("hip", "thigh", "calf")
    ]
    np.testing.assert_allclose(qpos[addresses], target, atol=1e-6)
  np.testing.assert_allclose(model.actuator_gainprm[:, 0], 20.0)
  np.testing.assert_allclose(model.actuator_biasprm[:, 2], -0.5)


def test_go1_slope_profile_keeps_the_flat_checkpoint_interface() -> None:
  flat = unitree_go1_hardware_env_cfg()
  slope = unitree_go1_slope_hardware_env_cfg()
  for group in ("actor", "critic"):
    assert tuple(flat.observations[group].terms) == tuple(slope.observations[group].terms)
  assert flat.actions["joint_pos"] == slope.actions["joint_pos"]

  terrain = slope.scene.terrain
  assert terrain is not None
  assert terrain.terrain_generator is not None
  tiles = terrain.terrain_generator.sub_terrains
  assert set(tiles) == {"flat", "uphill", "downhill"}
  uphill, downhill = tiles["uphill"], tiles["downhill"]
  assert isinstance(uphill, HfPyramidSlopedTerrainCfg) and uphill.inverted
  assert isinstance(downhill, HfPyramidSlopedTerrainCfg) and not downhill.inverted
  for ramp in (uphill, downhill):
    assert tuple(math.degrees(math.atan(grade)) for grade in ramp.slope_range) == pytest.approx(
      (3.0, 30.0)
    )
  assert flat.terminations["fell_over"].params["limit_angle"] == pytest.approx(math.radians(25))
  assert slope.terminations["fell_over"].params["limit_angle"] == pytest.approx(math.radians(45))

  play_terrain = unitree_go1_slope_hardware_env_cfg(play=True).scene.terrain
  assert play_terrain is not None
  assert play_terrain.terrain_generator is not None
  assert tuple(play_terrain.terrain_generator.sub_terrains) == ("uphill", "downhill")
  for ramp in play_terrain.terrain_generator.sub_terrains.values():
    assert isinstance(ramp, HfPyramidSlopedTerrainCfg)
    assert ramp.slope_range == pytest.approx((math.tan(math.radians(30)),) * 2)
