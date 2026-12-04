import mujoco

from mjlab.scripts.play import PlayConfig, run_play
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, register_mjlab_task

BASE_TASK = "Mjlab-Velocity-Flat-Unitree-Go1"
SLALOM_TASK = "Robotdog-Slalom-Preview"


def add_slalom_markers(spec: mujoco.MjSpec) -> None:
    positions = [(1.0, 0.35), (2.0, -0.35), (3.0, 0.35)]
    for index, (x, y) in enumerate(positions, start=1):
        spec.worldbody.add_geom(
            name=f"slalom_marker_{index}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[x, y, 0.15],
            size=[0.06, 0.15, 0.0],
            rgba=[1.0, 0.4, 0.05, 1.0],
            contype=0,
            conaffinity=0,
        )
    
waypoints = [(1.0, -0.35), (2.0, 0.35), (3.0, -0.35), (4.0, 0.0)]
    for index, (x, y) in enumerate(waypoints, start=1):
        spec.worldbody.add_geom(
            name=f"slalom_waypoint_{index}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[x, y, 0.015],
            size=[0.09, 0.015, 0.0],
            rgba=[0.1, 0.8, 0.2, 1.0],
            contype=0,
            conaffinity=0,
        )

if __name__ == "__main__":
    env_cfg = load_env_cfg(BASE_TASK)
    play_env_cfg = load_env_cfg(BASE_TASK, play=True)
    env_cfg.scene.spec_fn = add_slalom_markers
    play_env_cfg.scene.spec_fn = add_slalom_markers

    register_mjlab_task(
        task_id=SLALOM_TASK,
        env_cfg=env_cfg,
        play_env_cfg=play_env_cfg,
        rl_cfg=load_rl_cfg(BASE_TASK),
    )
    run_play(SLALOM_TASK, PlayConfig(agent="zero", num_envs=1, viewer="viser"))
