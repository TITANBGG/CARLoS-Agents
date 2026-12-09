import concurrent.futures
import csv
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone

import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3 import DDPG, PPO, SAC

from rlagent.carlos_gym_env import CarlosGymEnv
from tests.test_a2_determinism import (
    DEV_SEEDS,
    get_obstacle_signature,
    get_vehicle_state,
    rollout_trajectory,
    _mp_worker,
)


def hash_obj(obj) -> str:
    payload = json.dumps(obj, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def get_git_info():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    return {"commit": commit, "branch": branch, "dirty": dirty}


def main():
    os.makedirs("results", exist_ok=True)
    git_info = get_git_info()
    config = {
        "phase": "A2_determinism_and_correctness",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info,
        "dev_seeds": DEV_SEEDS,
        "unique_layout_seeds_range": "0..99 (100 seeds; locked test seeds 100..104 excluded)",
        "deterministic": True,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "stable_baselines3": sb3.__version__,
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
        },
    }
    with open("results/a2_determinism_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    rows = []

    # 1. Same seed twice -> obstacles
    for seed in DEV_SEEDS:
        e1 = CarlosGymEnv(seed=seed)
        s1 = get_obstacle_signature(e1)
        e1.close()
        e2 = CarlosGymEnv(seed=seed)
        s2 = get_obstacle_signature(e2)
        e2.close()
        rows.append({
            "git_commit": git_info["commit"],
            "test_id": "A2_1_same_seed_obstacles",
            "subject": f"seed={seed}",
            "match_or_pass": s1 == s2,
            "metric_name": "obstacle_hash_match",
            "metric_value": f"{hash_obj(s1)}=={hash_obj(s2)}",
            "notes": "Obstacles identical for repeated __init__(seed)",
        })

    # 2. 100 seeds unique layouts (0..99)
    sigs = []
    for seed in range(0, 100):
        e = CarlosGymEnv(seed=seed)
        sigs.append(get_obstacle_signature(e))
        e.close()
    unique_count = len(set(sigs))
    rows.append({
        "git_commit": git_info["commit"],
        "test_id": "A2_2_100_seeds_unique_layouts",
        "subject": "seeds=0..99",
        "match_or_pass": unique_count == 100,
        "metric_name": "unique_layout_count",
        "metric_value": str(unique_count),
        "notes": "Distinct obstacle configurations across 100 seeds (0..99)",
    })

    # 3. Trajectory determinism
    for algo_name, algo_cls, ckpt in [
        ("PPO", PPO, "ppo_carlos_agent_Stage3_Hard.zip"),
        ("SAC", SAC, "sac_carlos_agent_Stage3_Hard.zip"),
        ("DDPG", DDPG, "ddpg_carlos_agent_Stage3_Hard.zip"),
    ]:
        for seed in [0, 1]:
            t1 = rollout_trajectory(ckpt, algo_cls, seed)
            t2 = rollout_trajectory(ckpt, algo_cls, seed)
            rows.append({
                "git_commit": git_info["commit"],
                "test_id": "A2_3_trajectory_determinism",
                "subject": f"{algo_name}_Hard_seed={seed}",
                "match_or_pass": t1 == t2,
                "metric_name": "steps_and_hash",
                "metric_value": f"steps={len(t1)-1},h1={hash_obj(t1)},h2={hash_obj(t2)}",
                "notes": "Step-by-step exact trajectory equality",
            })

    # 4. reset(seed) obstacles vs initial vehicle state
    env = CarlosGymEnv(seed=0)
    obs_init = get_obstacle_signature(env)
    env.reset(seed=1)
    veh_s1_a = get_vehicle_state(env)
    obs_r1 = get_obstacle_signature(env)
    env.reset(seed=2)
    veh_s2 = get_vehicle_state(env)
    obs_r2 = get_obstacle_signature(env)
    env.reset(seed=1)
    veh_s1_b = get_vehicle_state(env)
    env.close()
    rows.append({
        "git_commit": git_info["commit"],
        "test_id": "A2_4_reset_seed_scope",
        "subject": "init_seed=0,reset_seeds=[1,2,1]",
        "match_or_pass": (obs_init == obs_r1 == obs_r2) and (veh_s1_a != veh_s2) and (veh_s1_a == veh_s1_b),
        "metric_name": "obstacles_unchanged_spawn_changes",
        "metric_value": f"obs_same={obs_init == obs_r1 == obs_r2};spawn_diff={veh_s1_a != veh_s2};spawn_repeat={veh_s1_a == veh_s1_b}",
        "notes": "reset(seed) only changes initial vehicle pose/speed; obstacles remain fixed from __init__",
    })

    # 5. Global RNG side effect
    e_solo = CarlosGymEnv(seed=0)
    e_solo.reset(seed=None)
    veh_solo = get_vehicle_state(e_solo)
    obs_solo = get_obstacle_signature(e_solo)
    e_solo.close()

    e_p1 = CarlosGymEnv(seed=0)
    e_p2 = CarlosGymEnv(seed=1)
    obs_pair = get_obstacle_signature(e_p1)
    e_p1.reset(seed=None)
    veh_pair = get_vehicle_state(e_p1)
    e_p1.close()
    e_p2.close()
    rows.append({
        "git_commit": git_info["commit"],
        "test_id": "A2_5_global_rng_side_effect",
        "subject": "env1(seed=0)+env2(seed=1)",
        "match_or_pass": (obs_pair == obs_solo) and (veh_pair != veh_solo),
        "metric_name": "cross_env_leak",
        "metric_value": f"obstacles_unchanged={obs_pair == obs_solo};unseeded_reset_changed={veh_pair != veh_solo}",
        "notes": "Global random/np.random mutation in env2.__init__ leaks into env1.reset(seed=None)",
    })

    # 6. Single vs multiprocess
    ckpt = "ppo_carlos_agent_Stage3_Hard.zip"
    single = {s: rollout_trajectory(ckpt, PPO, s) for s in DEV_SEEDS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        mp = dict(ex.map(_mp_worker, [(ckpt, "PPO", s) for s in DEV_SEEDS]))
    for s in DEV_SEEDS:
        rows.append({
            "git_commit": git_info["commit"],
            "test_id": "A2_6_single_vs_multiprocess",
            "subject": f"PPO_Hard_seed={s}",
            "match_or_pass": single[s] == mp[s],
            "metric_name": "trajectory_hash_match",
            "metric_value": f"{hash_obj(single[s])}=={hash_obj(mp[s])}",
            "notes": "Single process vs 4-worker ProcessPoolExecutor parity",
        })

    with open("results/a2_determinism.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(f"{r['test_id']} | {r['subject']} | pass={r['match_or_pass']} | {r['metric_value']}")


if __name__ == "__main__":
    main()
