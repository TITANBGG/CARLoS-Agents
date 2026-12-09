import concurrent.futures
import csv
import json
import os
import platform
import re
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3 import DDPG, PPO, SAC

from rlagent.carlos_gym_env import CarlosGymEnv

LANE_WIDTHS = [10, 11, 12, 13, 14]
OBS_COUNTS = [4, 5, 6, 7, 8, 9, 10]
DEV_SEEDS = [0, 1, 2, 3, 4]

CHECKPOINTS = [
    ("PPO", "Stage1_Easy", "ppo_carlos_agent_Stage1_Easy.zip"),
    ("PPO", "Stage2_Medium", "ppo_carlos_agent_Stage2_Medium.zip"),
    ("PPO", "Stage3_Hard", "ppo_carlos_agent_Stage3_Hard.zip"),
    ("SAC", "Stage1_Easy", "sac_carlos_agent_Stage1_Easy.zip"),
    ("SAC", "Stage2_Medium", "sac_carlos_agent_Stage2_Medium.zip"),
    ("SAC", "Stage3_Hard", "sac_carlos_agent_Stage3_Hard.zip"),
    ("DDPG", "Stage1_Easy", "ddpg_carlos_agent_Stage1_Easy.zip"),
    ("DDPG", "Stage2_Medium", "ddpg_carlos_agent_Stage2_Medium.zip"),
    ("DDPG", "Stage3_Hard", "ddpg_carlos_agent_Stage3_Hard.zip"),
]

CLS_MAP = {"PPO": PPO, "SAC": SAC, "DDPG": DDPG}


def get_git_info():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    return {"commit": commit, "branch": branch, "dirty": dirty}


def _eval_task(args):
    algo, stage, ckpt, seed, git_commit = args
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    torch.set_num_threads(1)

    model = CLS_MAP[algo].load(ckpt, device="cpu")
    task_rows = []
    for lw in LANE_WIDTHS:
        for n_obs in OBS_COUNTS:
            t0 = time.perf_counter()
            env = CarlosGymEnv(seed=seed, lane_width_ft=lw, num_obstacles=n_obs)
            obs, _ = env.reset(seed=seed)

            terminated = False
            truncated = False
            steps = 0
            total_reward = 0.0
            speeds = [float(env.vehicle.speed_mph)]
            margins = []
            last_info = {}

            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, last_info = env.step(action)
                steps += 1
                total_reward += float(reward)
                speeds.append(float(env.vehicle.speed_mph))
                margins.append(float(last_info.get("safety_margin", 0.0)))

            dt_sec = time.perf_counter() - t0
            event = str(last_info.get("terminal_event"))
            success = bool(truncated and not terminated)
            task_rows.append({
                "git_commit": git_commit,
                "algorithm": algo,
                "stage": stage,
                "checkpoint": ckpt,
                "lane_width_ft": lw,
                "num_obstacles": n_obs,
                "seed": seed,
                "success": success,
                "terminal_event": "success" if success else event,
                "steps": steps,
                "total_reward": round(total_reward, 6),
                "mean_speed_mph": round(float(np.mean(speeds)), 4),
                "min_speed_mph": round(float(np.min(speeds)), 4),
                "max_speed_mph": round(float(np.max(speeds)), 4),
                "mean_safety_margin": round(float(np.mean(margins)) if margins else 0.0, 6),
                "min_safety_margin": round(float(np.min(margins)) if margins else 0.0, 6),
                "duration_sec": round(dt_sec, 4),
            })
            env.close()
    return task_rows


def parse_repo_testing_result(filepath: str) -> dict[tuple[int, int], dict]:
    pattern = re.compile(
        r"(\d+)ft\s*/\s*(\d+)\s+obstacles\s+"
        r"([\d.]+)\s*±\s*([\d.]+)\s+"
        r"([\d.]+)\s*±\s*([\d.]+)\s+"
        r"([\d.]+)\s*±\s*([\d.]+)"
    )
    out = {}
    if not os.path.exists(filepath):
        return out
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                lw, n_obs = int(m.group(1)), int(m.group(2))
                out[(lw, n_obs)] = {
                    "repo_lvr_pct": float(m.group(3)),
                    "repo_col_pct": float(m.group(5)),
                    "repo_succ_pct": float(m.group(7)),
                }
    return out


def plot_heatmaps(summary_rows, value_key, title, out_path, vmin, vmax, cmap, fmt):
    algos = ["PPO", "SAC", "DDPG"]
    stages = ["Stage1_Easy", "Stage2_Medium", "Stage3_Hard"]
    lookup = {
        (r["algorithm"], r["stage"], int(r["lane_width_ft"]), int(r["num_obstacles"])): r[value_key]
        for r in summary_rows
    }

    fig, axes = plt.subplots(3, 3, figsize=(15, 11), sharex=True, sharey=True)
    for i, algo in enumerate(algos):
        for j, stage in enumerate(stages):
            ax = axes[i, j]
            mat = np.zeros((len(LANE_WIDTHS), len(OBS_COUNTS)), dtype=float)
            for r_idx, lw in enumerate(LANE_WIDTHS):
                for c_idx, n_obs in enumerate(OBS_COUNTS):
                    mat[r_idx, c_idx] = lookup[(algo, stage, lw, n_obs)]

            im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", origin="lower")
            ax.set_title(f"{algo} — {stage}", fontsize=11, fontweight="bold")
            ax.set_xticks(range(len(OBS_COUNTS)))
            ax.set_xticklabels(OBS_COUNTS)
            ax.set_yticks(range(len(LANE_WIDTHS)))
            ax.set_yticklabels([f"{w} ft" for w in LANE_WIDTHS])

            mid = (vmin + vmax) / 2.0
            for r_idx in range(len(LANE_WIDTHS)):
                for c_idx in range(len(OBS_COUNTS)):
                    val = mat[r_idx, c_idx]
                    txt_color = "white" if (val < mid if "RdYlGn" in cmap else val > mid) else "black"
                    ax.text(c_idx, r_idx, format(val, fmt), ha="center", va="center", fontsize=8, color=txt_color)

            if i == 2:
                ax.set_xlabel("Number of Obstacles")
            if j == 0:
                ax.set_ylabel("Lane Width")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
    cbar.set_label(value_key)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs("results", exist_ok=True)
    git_info = get_git_info()
    config = {
        "phase": "A5_boundary_map",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info,
        "lane_widths_ft": LANE_WIDTHS,
        "num_obstacles": OBS_COUNTS,
        "dev_seeds": DEV_SEEDS,
        "checkpoints": [c[2] for c in CHECKPOINTS],
        "total_episodes": len(CHECKPOINTS) * len(LANE_WIDTHS) * len(OBS_COUNTS) * len(DEV_SEEDS),
        "deterministic": True,
        "workers": 8,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "stable_baselines3": sb3.__version__,
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
        },
    }
    with open("results/a5_boundary_map_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    tasks = [
        (algo, stage, ckpt, seed, git_info["commit"])
        for algo, stage, ckpt in CHECKPOINTS
        for seed in DEV_SEEDS
    ]

    t_start = time.perf_counter()
    all_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for idx, task_rows in enumerate(ex.map(_eval_task, tasks), 1):
            all_rows.extend(task_rows)
            if idx % 9 == 0 or idx == len(tasks):
                elapsed = time.perf_counter() - t_start
                print(f"Completed {idx}/{len(tasks)} tasks ({len(all_rows)} episodes) in {elapsed:.1f}s")

    all_rows.sort(key=lambda r: (r["algorithm"], r["stage"], r["lane_width_ft"], r["num_obstacles"], r["seed"]))

    with open("results/a5_boundary_episodes.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    # Aggregate per (algorithm, stage, lane_width_ft, num_obstacles)
    grouped = defaultdict(list)
    for r in all_rows:
        grouped[(r["algorithm"], r["stage"], r["lane_width_ft"], r["num_obstacles"])].append(r)

    summary_rows = []
    for (algo, stage, lw, n_obs), grp in sorted(grouped.items()):
        n = len(grp)
        succ_cnt = sum(1 for x in grp if x["success"])
        col_cnt = sum(1 for x in grp if x["terminal_event"] == "collision")
        lv_cnt = sum(1 for x in grp if x["terminal_event"] == "lane_violation")
        stop_cnt = sum(1 for x in grp if x["terminal_event"] == "stopped")
        summary_rows.append({
            "git_commit": git_info["commit"],
            "algorithm": algo,
            "stage": stage,
            "lane_width_ft": lw,
            "num_obstacles": n_obs,
            "n_episodes": n,
            "success_rate_pct": round(100.0 * succ_cnt / n, 2),
            "collision_rate_pct": round(100.0 * col_cnt / n, 2),
            "lane_violation_rate_pct": round(100.0 * lv_cnt / n, 2),
            "stopped_rate_pct": round(100.0 * stop_cnt / n, 2),
            "mean_steps": round(float(np.mean([x["steps"] for x in grp])), 2),
            "mean_speed_mph": round(float(np.mean([x["mean_speed_mph"] for x in grp])), 2),
            "mean_reward": round(float(np.mean([x["total_reward"] for x in grp])), 3),
            "pass_50pct": (100.0 * succ_cnt / n) >= 50.0,
        })

    with open("results/a5_boundary_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Agent-level comparison table (overall across 35 configs * 5 seeds = 175 episodes each)
    by_agent = defaultdict(list)
    for r in all_rows:
        by_agent[(r["algorithm"], r["stage"], r["checkpoint"])].append(r)

    agent_rows = []
    for (algo, stage, ckpt), grp in sorted(by_agent.items()):
        n = len(grp)
        succ_cnt = sum(1 for x in grp if x["success"])
        col_cnt = sum(1 for x in grp if x["terminal_event"] == "collision")
        lv_cnt = sum(1 for x in grp if x["terminal_event"] == "lane_violation")
        stop_cnt = sum(1 for x in grp if x["terminal_event"] == "stopped")
        agent_rows.append({
            "git_commit": git_info["commit"],
            "algorithm": algo,
            "stage": stage,
            "checkpoint": ckpt,
            "n_episodes": n,
            "success_rate_pct": round(100.0 * succ_cnt / n, 2),
            "collision_rate_pct": round(100.0 * col_cnt / n, 2),
            "lane_violation_rate_pct": round(100.0 * lv_cnt / n, 2),
            "stopped_rate_pct": round(100.0 * stop_cnt / n, 2),
            "mean_steps": round(float(np.mean([x["steps"] for x in grp])), 2),
            "median_steps": round(float(np.median([x["steps"] for x in grp])), 2),
            "max_steps_reached": int(np.max([x["steps"] for x in grp])),
            "mean_speed_mph": round(float(np.mean([x["mean_speed_mph"] for x in grp])), 2),
            "mean_reward": round(float(np.mean([x["total_reward"] for x in grp])), 3),
        })

    with open("results/a5_agent_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(agent_rows[0].keys()))
        writer.writeheader()
        writer.writerows(agent_rows)

    # Compare Stage3_Hard against repo *_testing_result files
    repo_files = {
        "PPO": "ppo_testing_result",
        "SAC": "sac_testing_result",
        "DDPG": "ddpg_testing_result",
    }
    comp_rows = []
    sum_lookup = {
        (r["algorithm"], r["stage"], r["lane_width_ft"], r["num_obstacles"]): r
        for r in summary_rows
    }
    for algo, rfile in repo_files.items():
        repo_data = parse_repo_testing_result(rfile)
        for (lw, n_obs), rvals in sorted(repo_data.items()):
            ours = sum_lookup[(algo, "Stage3_Hard", lw, n_obs)]
            comp_rows.append({
                "git_commit": git_info["commit"],
                "algorithm": algo,
                "lane_width_ft": lw,
                "num_obstacles": n_obs,
                "a5_dev_succ_pct": ours["success_rate_pct"],
                "repo_succ_pct": rvals["repo_succ_pct"],
                "a5_dev_lvr_pct": ours["lane_violation_rate_pct"],
                "repo_lvr_pct": rvals["repo_lvr_pct"],
                "a5_dev_col_pct": ours["collision_rate_pct"],
                "repo_col_pct": rvals["repo_col_pct"],
                "a5_dev_mean_steps": ours["mean_steps"],
            })

    with open("results/a5_repo_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comp_rows)

    plot_heatmaps(
        summary_rows,
        "success_rate_pct",
        "A5 Boundary Map — Success Rate (%) across Dev Seeds 0–4",
        "results/a5_success_heatmaps.png",
        vmin=0.0,
        vmax=100.0,
        cmap="RdYlGn",
        fmt=".0f",
    )
    plot_heatmaps(
        summary_rows,
        "mean_steps",
        "A5 Boundary Map — Mean Survival Steps (max 200) across Dev Seeds 0–4",
        "results/a5_mean_steps_heatmaps.png",
        vmin=0.0,
        vmax=200.0,
        cmap="viridis",
        fmt=".1f",
    )

    print("\n=== AGENT COMPARISON (175 episodes each) ===")
    for ar in agent_rows:
        print(
            f"{ar['algorithm']:4s} | {ar['stage']:13s} | succ={ar['success_rate_pct']:5.2f}% | "
            f"lvr={ar['lane_violation_rate_pct']:5.2f}% | col={ar['collision_rate_pct']:5.2f}% | "
            f"mean_steps={ar['mean_steps']:6.2f} | max_steps={ar['max_steps_reached']:3d}"
        )


if __name__ == "__main__":
    main()
