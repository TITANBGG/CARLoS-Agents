import csv
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone

import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3 import DDPG, PPO, SAC

from rlagent.carlos_gym_env import CarlosGymEnv

DEV_SEEDS = [0, 1, 2, 3, 4]
MODELS_HARD = [
    ("PPO", "ppo_carlos_agent_Stage3_Hard.zip", PPO),
    ("SAC", "sac_carlos_agent_Stage3_Hard.zip", SAC),
    ("DDPG", "ddpg_carlos_agent_Stage3_Hard.zip", DDPG),
]


def get_git_info():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    return {"commit": commit, "branch": branch, "dirty": dirty}


def run_episode(model, env, seed: int, max_steps: int = 200, obs_noise_std: float = 0.0, noise_rng=None):
    env.max_steps = max_steps
    obs, _ = env.reset(seed=seed)
    terminated = False
    truncated = False
    steps = 0
    total_reward = 0.0
    speeds = [float(env.vehicle.speed_mph)]
    last_info = {}

    while not (terminated or truncated):
        eval_obs = obs
        if obs_noise_std > 0.0 and noise_rng is not None:
            eval_obs = np.clip(
                obs + noise_rng.normal(0.0, obs_noise_std, size=obs.shape).astype(np.float32),
                0.0,
                120.0,
            )
        action, _ = model.predict(eval_obs, deterministic=True)
        obs, reward, terminated, truncated, last_info = env.step(action)
        steps += 1
        total_reward += float(reward)
        speeds.append(float(env.vehicle.speed_mph))

    success = bool(truncated and not terminated)
    return {
        "success": success,
        "terminal_event": "success" if success else str(last_info.get("terminal_event")),
        "steps": steps,
        "total_reward": round(total_reward, 4),
        "mean_speed_mph": round(float(np.mean(speeds)), 3),
        "final_safety_margin": round(float(last_info.get("safety_margin", 0.0)), 4),
    }


def main():
    os.makedirs("results", exist_ok=True)
    git_info = get_git_info()
    config = {
        "phase": "A6_edge_cases_and_stress_tests",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info,
        "dev_seeds": DEV_SEEDS,
        "extreme_obs_counts": [0, 15, 20],
        "narrow_lane_widths_ft": [8, 6, 4],
        "spawn_overlap_trials_per_obs_count": 200,
        "long_episode_max_steps": 600,
        "noise_stds_ft": [0.0, 0.5, 1.0, 2.0, 5.0],
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "stable_baselines3": sb3.__version__,
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
        },
    }
    with open("results/a6_stress_tests_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    loaded_models = {algo: cls.load(ckpt, device="cpu") for algo, ckpt, cls in MODELS_HARD}
    rows = []

    # 1. Extreme obstacle counts (0, 15, 20) at lane_width=12 ft
    print("[1/4] Testing extreme obstacle counts (0, 15, 20)...")
    for n_obs in config["extreme_obs_counts"]:
        for algo, model in loaded_models.items():
            for seed in DEV_SEEDS:
                env = CarlosGymEnv(seed=seed, lane_width_ft=12, num_obstacles=n_obs)
                res = run_episode(model, env, seed=seed, max_steps=200)
                env.close()
                rows.append({
                    "git_commit": git_info["commit"],
                    "test_group": "A6_1_extreme_obstacles",
                    "algorithm": algo,
                    "lane_width_ft": 12,
                    "num_obstacles": n_obs,
                    "seed": seed,
                    "max_steps": 200,
                    "noise_std_ft": 0.0,
                    **res,
                    "notes": f"n_obs={n_obs}",
                })

    # 2. Narrow lanes (<10 ft: 8, 6, 4 ft) at num_obstacles=6 (and 0)
    print("[2/4] Testing narrow lanes (<10 ft: 8, 6, 4)...")
    for lw in config["narrow_lane_widths_ft"]:
        for n_obs in [0, 6]:
            for algo, model in loaded_models.items():
                for seed in DEV_SEEDS:
                    env = CarlosGymEnv(seed=seed, lane_width_ft=lw, num_obstacles=n_obs)
                    res = run_episode(model, env, seed=seed, max_steps=200)
                    env.close()
                    rows.append({
                        "git_commit": git_info["commit"],
                        "test_group": "A6_2_narrow_lanes",
                        "algorithm": algo,
                        "lane_width_ft": lw,
                        "num_obstacles": n_obs,
                        "seed": seed,
                        "max_steps": 200,
                        "noise_std_ft": 0.0,
                        **res,
                        "notes": f"lane_width={lw}ft,n_obs={n_obs}",
                    })

    # 3. Initial spawn vs obstacle collision check (at reset before step 1, and on step 1)
    print("[3/4] Testing initial spawn collision overlap...")
    for n_obs in [4, 6, 10, 20]:
        step0_overlaps = 0
        step1_collisions = 0
        trials = config["spawn_overlap_trials_per_obs_count"]
        # Use dev seed 0..4 envs (40 resets each = 200 resets per n_obs)
        for s_idx in range(trials):
            env_seed = DEV_SEEDS[s_idx % len(DEV_SEEDS)]
            reset_seed = 1000 + s_idx  # outside locked 100..104
            env = CarlosGymEnv(seed=env_seed, lane_width_ft=12, num_obstacles=n_obs)
            env.reset(seed=reset_seed)
            if env.sim.check_collision_with_obstacles():
                step0_overlaps += 1
            _, _, term, _, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
            if info.get("collision"):
                step1_collisions += 1
            env.close()
        rows.append({
            "git_commit": git_info["commit"],
            "test_group": "A6_3_spawn_collision",
            "algorithm": "NONE",
            "lane_width_ft": 12,
            "num_obstacles": n_obs,
            "seed": -1,
            "max_steps": 1,
            "noise_std_ft": 0.0,
            "success": step0_overlaps == 0,
            "terminal_event": f"step0_overlaps={step0_overlaps}/{trials};step1_cols={step1_collisions}/{trials}",
            "steps": 0,
            "total_reward": 0.0,
            "mean_speed_mph": 0.0,
            "final_safety_margin": 0.0,
            "notes": f"step0_pct={100.0*step0_overlaps/trials:.2f}%,step1_pct={100.0*step1_collisions/trials:.2f}%",
        })

    # 4. Long episodes (max_steps=600) on 14ft with 0 obstacles and 4 obstacles
    print("[4/4] Testing 600-step long episodes and observation noise...")
    for n_obs in [0, 4]:
        for algo, model in loaded_models.items():
            for seed in DEV_SEEDS:
                env = CarlosGymEnv(seed=seed, lane_width_ft=14, num_obstacles=n_obs)
                res = run_episode(model, env, seed=seed, max_steps=600)
                env.close()
                rows.append({
                    "git_commit": git_info["commit"],
                    "test_group": "A6_4_long_episode_600",
                    "algorithm": algo,
                    "lane_width_ft": 14,
                    "num_obstacles": n_obs,
                    "seed": seed,
                    "max_steps": 600,
                    "noise_std_ft": 0.0,
                    **res,
                    "notes": f"600_step_check_lw14_obs{n_obs}",
                })

    # 5. Observation noise sensitivity (12ft, 0 and 6 obstacles)
    for n_obs in [0, 6]:
        for std in config["noise_stds_ft"]:
            for algo, model in loaded_models.items():
                for seed in DEV_SEEDS:
                    rng = np.random.default_rng(10_000 + seed)
                    env = CarlosGymEnv(seed=seed, lane_width_ft=12, num_obstacles=n_obs)
                    res = run_episode(model, env, seed=seed, max_steps=200, obs_noise_std=std, noise_rng=rng)
                    env.close()
                    rows.append({
                        "git_commit": git_info["commit"],
                        "test_group": "A6_5_obs_noise",
                        "algorithm": algo,
                        "lane_width_ft": 12,
                        "num_obstacles": n_obs,
                        "seed": seed,
                        "max_steps": 200,
                        "noise_std_ft": std,
                        **res,
                        "notes": f"gaussian_noise_std={std}",
                    })

    with open("results/a6_stress_tests.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Print summary by group
    print("\n=== A6 SUMMARY ===")
    for tg in ["A6_1_extreme_obstacles", "A6_2_narrow_lanes", "A6_4_long_episode_600", "A6_5_obs_noise"]:
        sub = [r for r in rows if r["test_group"] == tg]
        print(f"--- {tg} ({len(sub)} runs) ---")
        if tg == "A6_1_extreme_obstacles":
            for n_obs in config["extreme_obs_counts"]:
                for algo, _, _ in MODELS_HARD:
                    g = [r for r in sub if r["num_obstacles"] == n_obs and r["algorithm"] == algo]
                    print(f"  obs={n_obs:2d} | {algo:4s} | succ={sum(r['success'] for r in g)}/{len(g)} | mean_steps={np.mean([r['steps'] for r in g]):5.1f} | events={[r['terminal_event'] for r in g]}")
        elif tg == "A6_2_narrow_lanes":
            for lw in config["narrow_lane_widths_ft"]:
                for n_obs in [0, 6]:
                    g = [r for r in sub if r["lane_width_ft"] == lw and r["num_obstacles"] == n_obs]
                    print(f"  lw={lw}ft obs={n_obs} | succ={sum(r['success'] for r in g)}/{len(g)} | mean_steps={np.mean([r['steps'] for r in g]):5.1f} | max_steps={max(r['steps'] for r in g)}")
        elif tg == "A6_4_long_episode_600":
            for n_obs in [0, 4]:
                for algo, _, _ in MODELS_HARD:
                    g = [r for r in sub if r["num_obstacles"] == n_obs and r["algorithm"] == algo]
                    print(f"  lw=14 obs={n_obs} | {algo:4s} | succ={sum(r['success'] for r in g)}/{len(g)} | mean_steps={np.mean([r['steps'] for r in g]):5.1f} | max_steps={max(r['steps'] for r in g)}")
        elif tg == "A6_5_obs_noise":
            for n_obs in [0, 6]:
                for std in config["noise_stds_ft"]:
                    g = [r for r in sub if r["num_obstacles"] == n_obs and r["noise_std_ft"] == std]
                    print(f"  obs={n_obs} noise={std:3.1f}ft | succ={sum(r['success'] for r in g)}/{len(g)} | mean_steps={np.mean([r['steps'] for r in g]):5.1f}")
    for r in rows:
        if r["test_group"] == "A6_3_spawn_collision":
            print(f"A6_3 spawn overlap | obs={r['num_obstacles']:2d} | {r['terminal_event']} | {r['notes']}")


if __name__ == "__main__":
    main()
