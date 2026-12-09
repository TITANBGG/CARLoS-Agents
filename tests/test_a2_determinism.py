import concurrent.futures
import os
import random

import numpy as np
import pytest
from stable_baselines3 import DDPG, PPO, SAC

from rlagent.carlos_gym_env import CarlosGymEnv

DEV_SEEDS = [0, 1, 2, 3, 4]


def get_obstacle_signature(env: CarlosGymEnv) -> tuple[tuple[float, float, float], ...]:
    return tuple(
        (float(obs.position[0]), float(obs.position[1]), float(obs.radius))
        for obs in env.environment.obstacles
    )


def get_vehicle_state(env: CarlosGymEnv) -> tuple[float, float, float, float]:
    return (
        float(env.vehicle.center_point.x),
        float(env.vehicle.center_point.y),
        float(env.vehicle.heading),
        float(env.vehicle.speed_mph),
    )


def rollout_trajectory(ckpt_path: str, algo_cls, seed: int) -> list[dict]:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    env = CarlosGymEnv(seed=seed)
    model = algo_cls.load(ckpt_path, device="cpu")
    obs, _ = env.reset(seed=seed)
    traj = [{"step": 0, "obs": obs.tolist(), "vehicle": get_vehicle_state(env)}]
    terminated = False
    truncated = False
    step_idx = 0
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        step_idx += 1
        traj.append(
            {
                "step": step_idx,
                "action": np.asarray(action, dtype=np.float32).tolist(),
                "obs": obs.tolist(),
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "terminal_event": info.get("terminal_event"),
                "safety_margin": float(info.get("safety_margin")),
                "vehicle": get_vehicle_state(env),
            }
        )
    env.close()
    return traj


def _mp_worker(args):
    ckpt_path, algo_name, seed = args
    cls_map = {"PPO": PPO, "SAC": SAC, "DDPG": DDPG}
    return seed, rollout_trajectory(ckpt_path, cls_map[algo_name], seed)


@pytest.mark.parametrize("seed", DEV_SEEDS)
def test_a2_1_same_seed_identical_obstacles(seed):
    env_a = CarlosGymEnv(seed=seed)
    sig_a = get_obstacle_signature(env_a)
    env_a.close()

    env_b = CarlosGymEnv(seed=seed)
    sig_b = get_obstacle_signature(env_b)
    env_b.close()

    assert len(sig_a) == 6
    assert sig_a == sig_b


def test_a2_2_unique_layouts_across_100_seeds():
    # Use seeds 0..99 so locked test seeds 100..104 are untouched.
    seeds = list(range(0, 100))
    signatures = []
    for seed in seeds:
        env = CarlosGymEnv(seed=seed)
        signatures.append(get_obstacle_signature(env))
        env.close()

    unique_count = len(set(signatures))
    assert unique_count == 100, f"Expected 100 unique layouts across seeds 0..99, got {unique_count}"


@pytest.mark.parametrize(
    "algo_cls,ckpt_path",
    [
        (PPO, "ppo_carlos_agent_Stage3_Hard.zip"),
        (SAC, "sac_carlos_agent_Stage3_Hard.zip"),
        (DDPG, "ddpg_carlos_agent_Stage3_Hard.zip"),
    ],
)
def test_a2_3_checkpoint_trajectory_determinism(algo_cls, ckpt_path):
    for seed in [0, 1]:
        traj_1 = rollout_trajectory(ckpt_path, algo_cls, seed)
        traj_2 = rollout_trajectory(ckpt_path, algo_cls, seed)
        assert len(traj_1) == len(traj_2)
        assert traj_1 == traj_2


def test_a2_4_reset_seed_changes_spawn_not_obstacles():
    env = CarlosGymEnv(seed=0)
    init_obstacles = get_obstacle_signature(env)

    obs1_a, _ = env.reset(seed=1)
    veh1_a = get_vehicle_state(env)
    obstacles_after_reset1 = get_obstacle_signature(env)

    obs2, _ = env.reset(seed=2)
    veh2 = get_vehicle_state(env)
    obstacles_after_reset2 = get_obstacle_signature(env)

    obs1_b, _ = env.reset(seed=1)
    veh1_b = get_vehicle_state(env)

    env.close()

    # Obstacles are placed once in __init__ and never changed by reset(seed)
    assert obstacles_after_reset1 == init_obstacles
    assert obstacles_after_reset2 == init_obstacles

    # Spawn state changes across seeds and repeats identically for the same reset seed
    assert veh1_a != veh2
    assert veh1_a == veh1_b
    assert np.array_equal(obs1_a, obs1_b)


def test_a2_5_global_rng_side_effect_between_envs():
    # Baseline: env1 created and immediately reset without explicit seed
    env1_solo = CarlosGymEnv(seed=0)
    obs_solo, _ = env1_solo.reset(seed=None)
    veh_solo = get_vehicle_state(env1_solo)
    obstacles_solo = get_obstacle_signature(env1_solo)
    env1_solo.close()

    # Interference: env2 created between env1.__init__ and env1.reset(seed=None)
    env1_pair = CarlosGymEnv(seed=0)
    env2_pair = CarlosGymEnv(seed=1)

    obstacles_pair = get_obstacle_signature(env1_pair)
    obs_pair_unseeded, _ = env1_pair.reset(seed=None)
    veh_pair_unseeded = get_vehicle_state(env1_pair)

    # Explicit reset(seed=0) restores deterministic spawn despite env2
    obs_pair_seeded_a, _ = env1_pair.reset(seed=0)
    veh_pair_seeded_a = get_vehicle_state(env1_pair)

    env1_solo_seeded = CarlosGymEnv(seed=0)
    obs_solo_seeded_b, _ = env1_solo_seeded.reset(seed=0)
    veh_solo_seeded_b = get_vehicle_state(env1_solo_seeded)

    env1_pair.close()
    env2_pair.close()
    env1_solo_seeded.close()

    # env1 obstacles stay intact, but unseeded reset() leaks global RNG from env2
    assert obstacles_pair == obstacles_solo
    assert veh_pair_unseeded != veh_solo
    assert not np.array_equal(obs_pair_unseeded, obs_solo)

    # Passing explicit seed=0 to reset() avoids the cross-env init leak
    assert veh_pair_seeded_a == veh_solo_seeded_b
    assert np.array_equal(obs_pair_seeded_a, obs_solo_seeded_b)


def test_a2_6_single_process_vs_multiprocess_parity():
    ckpt = "ppo_carlos_agent_Stage3_Hard.zip"
    single_results = {
        seed: rollout_trajectory(ckpt, PPO, seed) for seed in DEV_SEEDS
    }

    ctx = concurrent.futures.ProcessPoolExecutor(max_workers=4)
    try:
        tasks = [(ckpt, "PPO", seed) for seed in DEV_SEEDS]
        mp_results = dict(ctx.map(_mp_worker, tasks))
    finally:
        ctx.shutdown()

    for seed in DEV_SEEDS:
        assert single_results[seed] == mp_results[seed]
