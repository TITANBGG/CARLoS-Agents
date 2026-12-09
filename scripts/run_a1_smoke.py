import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3 import DDPG, PPO, SAC

from rlagent.carlos_gym_env import CarlosGymEnv

CHECKPOINTS = [
    ("PPO", "Stage1_Easy", "ppo_carlos_agent_Stage1_Easy.zip", PPO),
    ("PPO", "Stage2_Medium", "ppo_carlos_agent_Stage2_Medium.zip", PPO),
    ("PPO", "Stage3_Hard", "ppo_carlos_agent_Stage3_Hard.zip", PPO),
    ("PPO", "Final", "ppo_carlos_agent.zip", PPO),
    ("SAC", "Stage1_Easy", "sac_carlos_agent_Stage1_Easy.zip", SAC),
    ("SAC", "Stage2_Medium", "sac_carlos_agent_Stage2_Medium.zip", SAC),
    ("SAC", "Stage3_Hard", "sac_carlos_agent_Stage3_Hard.zip", SAC),
    ("SAC", "Final", "sac_carlos_agent.zip", SAC),
    ("DDPG", "Stage1_Easy", "ddpg_carlos_agent_Stage1_Easy.zip", DDPG),
    ("DDPG", "Stage2_Medium", "ddpg_carlos_agent_Stage2_Medium.zip", DDPG),
    ("DDPG", "Stage3_Hard", "ddpg_carlos_agent_Stage3_Hard.zip", DDPG),
    ("DDPG", "Final", "ddpg_carlos_agent.zip", DDPG),
]


def get_git_info():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    return {"commit": commit, "branch": branch, "dirty": dirty}


def main():
    os.makedirs("results", exist_ok=True)
    seed = 0
    lane_width_ft = 12
    num_obstacles = 6
    deterministic = True
    git_info = get_git_info()

    config = {
        "phase": "A1_smoke_test",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info,
        "seed": seed,
        "lane_width_ft": lane_width_ft,
        "num_obstacles": num_obstacles,
        "deterministic": deterministic,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "stable_baselines3": sb3.__version__,
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
            "mplbackend": os.environ.get("MPLBACKEND"),
            "sdl_videodriver": os.environ.get("SDL_VIDEODRIVER"),
        },
        "checkpoints": [c[2] for c in CHECKPOINTS],
    }

    with open("results/a1_smoke_test_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    rows = []
    for algo, stage, ckpt_path, cls in CHECKPOINTS:
        row = {
            "git_commit": git_info["commit"],
            "seed": seed,
            "lane_width_ft": lane_width_ft,
            "num_obstacles": num_obstacles,
            "algorithm": algo,
            "stage": stage,
            "checkpoint": ckpt_path,
            "load_ok": False,
            "episode_ok": False,
            "steps": 0,
            "total_reward": 0.0,
            "terminal_event": "",
            "terminated": False,
            "truncated": False,
            "final_in_lane": None,
            "final_in_motion": None,
            "final_collision": None,
            "final_safety_margin": None,
            "duration_sec": 0.0,
            "error": "",
        }
        t0 = time.perf_counter()
        try:
            env = CarlosGymEnv(seed=seed, lane_width_ft=lane_width_ft, num_obstacles=num_obstacles)
            model = cls.load(ckpt_path, device="cpu")
            row["load_ok"] = True

            obs, _ = env.reset(seed=seed)
            terminated = False
            truncated = False
            total_reward = 0.0
            steps = 0
            last_info = {}

            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, last_info = env.step(action)
                total_reward += float(reward)
                steps += 1

            row["episode_ok"] = True
            row["steps"] = steps
            row["total_reward"] = round(total_reward, 6)
            row["terminal_event"] = str(last_info.get("terminal_event"))
            row["terminated"] = bool(terminated)
            row["truncated"] = bool(truncated)
            row["final_in_lane"] = bool(last_info.get("in_lane"))
            row["final_in_motion"] = bool(last_info.get("in_motion"))
            row["final_collision"] = bool(last_info.get("collision"))
            row["final_safety_margin"] = round(float(last_info.get("safety_margin", 0.0)), 6)
            env.close()
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["duration_sec"] = round(time.perf_counter() - t0, 4)
        rows.append(row)
        print(
            f"{algo:4s} | {stage:13s} | load={row['load_ok']} | ep={row['episode_ok']} | "
            f"steps={row['steps']:3d} | reward={row['total_reward']:8.3f} | "
            f"event={row['terminal_event']:14s} | {row['duration_sec']:.3f}s | err={row['error']}"
        )

    fieldnames = list(rows[0].keys())
    with open("results/a1_smoke_test.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
