import concurrent.futures
import cProfile
import csv
import io
import json
import os
import platform
import pstats
import subprocess
import time
from datetime import datetime, timezone

import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rlagent.carlos_gym_env import CarlosGymEnv

DEV_SEEDS = [0, 1, 2, 3, 4]


def get_git_info():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    return {"commit": commit, "branch": branch, "dirty": dirty}


def bench_single_worker(policy_kind: str, target_steps: int = 500):
    t_init_0 = time.perf_counter()
    env = CarlosGymEnv(seed=0, lane_width_ft=12, num_obstacles=6)
    init_sec = time.perf_counter() - t_init_0

    model = None
    load_sec = 0.0
    if policy_kind == "ppo":
        t_load_0 = time.perf_counter()
        model = PPO.load("ppo_carlos_agent_Stage3_Hard.zip", device="cpu")
        load_sec = time.perf_counter() - t_load_0

    # Warmup
    obs, _ = env.reset(seed=0)
    if model is not None:
        model.predict(obs, deterministic=True)
    env.step(np.array([0.0, 1.0], dtype=np.float32))

    # Measure episode durations across dev seeds 0..4
    ep_durations = []
    ep_steps = []
    reset_times = []
    for s in DEV_SEEDS:
        tr0 = time.perf_counter()
        obs, _ = env.reset(seed=s)
        reset_times.append(time.perf_counter() - tr0)
        te0 = time.perf_counter()
        done = False
        steps = 0
        while not done:
            if model is None:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(action)
            steps += 1
            done = term or trunc
        ep_durations.append(time.perf_counter() - te0)
        ep_steps.append(steps)

    # Measure steady-state steps/sec over fixed target_steps
    seed_idx = 0
    obs, _ = env.reset(seed=DEV_SEEDS[seed_idx])
    t0 = time.perf_counter()
    for _ in range(target_steps):
        if model is None:
            action = env.action_space.sample()
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(action)
        if term or trunc:
            seed_idx = (seed_idx + 1) % len(DEV_SEEDS)
            obs, _ = env.reset(seed=DEV_SEEDS[seed_idx])
    total_sec = time.perf_counter() - t0
    env.close()

    return {
        "policy": policy_kind,
        "init_sec": init_sec,
        "load_sec": load_sec,
        "mean_reset_ms": (sum(reset_times) / len(reset_times)) * 1000.0,
        "dev_ep_total_steps": sum(ep_steps),
        "dev_ep_mean_steps": sum(ep_steps) / len(ep_steps),
        "dev_ep_mean_sec": sum(ep_durations) / len(ep_durations),
        "target_steps": target_steps,
        "steady_sec": total_sec,
        "steps_per_sec": target_steps / total_sec,
        "ms_per_step": (total_sec / target_steps) * 1000.0,
    }


def run_profiling(num_steps: int = 500):
    env = CarlosGymEnv(seed=0, lane_width_ft=12, num_obstacles=6)
    model = PPO.load("ppo_carlos_agent_Stage3_Hard.zip", device="cpu")
    obs, _ = env.reset(seed=0)
    # Warmup
    action, _ = model.predict(obs, deterministic=True)
    env.step(action)

    profiler = cProfile.Profile()
    profiler.enable()
    seed_idx = 0
    obs, _ = env.reset(seed=DEV_SEEDS[seed_idx])
    for _ in range(num_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(action)
        if term or trunc:
            seed_idx = (seed_idx + 1) % len(DEV_SEEDS)
            obs, _ = env.reset(seed=DEV_SEEDS[seed_idx])
    profiler.disable()
    env.close()

    stats = pstats.Stats(profiler)
    total_time = stats.total_tt
    entries = []
    for func_key, (_, nc, tt, ct, _) in stats.stats.items():
        filename, lineno, funcname = func_key
        entries.append({
            "function": f"{os.path.basename(filename)}:{lineno}:{funcname}",
            "full_path": filename,
            "ncalls": nc,
            "tottime_sec": tt,
            "cumtime_sec": ct,
            "tottime_pct": (tt / total_time * 100.0) if total_time > 0 else 0.0,
            "cumtime_pct": (ct / total_time * 100.0) if total_time > 0 else 0.0,
        })

    entries.sort(key=lambda x: x["cumtime_sec"], reverse=True)
    return total_time, entries[:40]


def _scaling_worker(args):
    task_id, steps_per_task = args
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    torch.set_num_threads(1)
    seed = DEV_SEEDS[task_id % len(DEV_SEEDS)]
    env = CarlosGymEnv(seed=seed, lane_width_ft=12, num_obstacles=6)
    model = PPO.load("ppo_carlos_agent_Stage3_Hard.zip", device="cpu")
    obs, _ = env.reset(seed=seed)
    for _ in range(steps_per_task):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(action)
        if term or trunc:
            obs, _ = env.reset(seed=seed)
    env.close()
    return steps_per_task


def bench_scaling(worker_counts=(1, 2, 4, 8), num_tasks=16, steps_per_task=100):
    results = []
    baseline_sec = None
    total_steps = num_tasks * steps_per_task
    for w in worker_counts:
        t0 = time.perf_counter()
        if w == 1:
            for tid in range(num_tasks):
                _scaling_worker((tid, steps_per_task))
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=w) as ex:
                list(ex.map(_scaling_worker, [(tid, steps_per_task) for tid in range(num_tasks)]))
        elapsed = time.perf_counter() - t0
        if baseline_sec is None:
            baseline_sec = elapsed
        results.append({
            "workers": w,
            "num_tasks": num_tasks,
            "steps_per_task": steps_per_task,
            "total_steps": total_steps,
            "wall_sec": elapsed,
            "steps_per_sec": total_steps / elapsed,
            "speedup_vs_1": baseline_sec / elapsed,
        })
    return results


def _make_env_seed0():
    return CarlosGymEnv(seed=0, lane_width_ft=12, num_obstacles=6)


def bench_ppo_train_step(n_steps=2048, n_envs=1):
    vec_cls = DummyVecEnv if n_envs == 1 else SubprocVecEnv
    env = make_vec_env(_make_env_seed0, n_envs=n_envs, vec_env_cls=vec_cls)
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=n_steps // n_envs,
        batch_size=128,
        n_epochs=10,
        policy_kwargs=dict(net_arch=[128, 128]),
        device="cpu",
        verbose=0,
    )
    t0 = time.perf_counter()
    model.learn(total_timesteps=n_steps)
    elapsed = time.perf_counter() - t0
    env.close()
    return {
        "n_envs": n_envs,
        "vec_cls": vec_cls.__name__,
        "timesteps": n_steps,
        "wall_sec": elapsed,
        "steps_per_sec": n_steps / elapsed,
    }


def main():
    os.makedirs("results", exist_ok=True)
    git_info = get_git_info()

    config = {
        "phase": "A4_performance_and_cost",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info,
        "dev_seeds": DEV_SEEDS,
        "hardware": {
            "cpu_count_logical": os.cpu_count(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "stable_baselines3": sb3.__version__,
        },
        "steady_bench_steps": 500,
        "profile_steps": 500,
        "scaling_workers": [1, 2, 4, 8],
        "scaling_tasks": 16,
        "scaling_steps_per_task": 100,
        "ppo_train_microbench_steps": 2048,
    }
    with open("results/a4_performance_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("[1/4] Benchmarking single-worker random vs PPO...")
    rand_res = bench_single_worker("random", target_steps=500)
    ppo_res = bench_single_worker("ppo", target_steps=500)

    print("[2/4] Running cProfile for 500 PPO steps...")
    prof_total, prof_entries = run_profiling(num_steps=500)
    with open("results/a4_profile_breakdown.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(prof_entries[0].keys()))
        writer.writeheader()
        writer.writerows(prof_entries)

    print("[3/4] Benchmarking 1/2/4/8-worker scaling...")
    scaling_res = bench_scaling(worker_counts=(1, 2, 4, 8), num_tasks=16, steps_per_task=100)

    print("[4/4] Benchmarking PPO training (2048 steps, 1 env vs 4 SubprocVecEnv)...")
    train_1 = bench_ppo_train_step(n_steps=2048, n_envs=1)
    train_4 = bench_ppo_train_step(n_steps=2048, n_envs=4)

    # Save main performance CSV
    rows = []
    for res in [rand_res, ppo_res]:
        rows.append({
            "git_commit": git_info["commit"],
            "category": "single_worker_throughput",
            "label": res["policy"],
            "workers": 1,
            "steps": res["target_steps"],
            "wall_sec": round(res["steady_sec"], 4),
            "steps_per_sec": round(res["steps_per_sec"], 3),
            "ms_per_step": round(res["ms_per_step"], 3),
            "extra": f"init_s={res['init_sec']:.3f},load_s={res['load_sec']:.3f},dev_ep_mean_s={res['dev_ep_mean_sec']:.3f},dev_ep_mean_steps={res['dev_ep_mean_steps']:.1f}",
        })

    for sr in scaling_res:
        rows.append({
            "git_commit": git_info["commit"],
            "category": "multi_worker_scaling",
            "label": f"workers_{sr['workers']}",
            "workers": sr["workers"],
            "steps": sr["total_steps"],
            "wall_sec": round(sr["wall_sec"], 4),
            "steps_per_sec": round(sr["steps_per_sec"], 3),
            "ms_per_step": round((sr["wall_sec"] / sr["total_steps"]) * 1000.0, 3),
            "extra": f"speedup={sr['speedup_vs_1']:.2f}x",
        })

    for tr in [train_1, train_4]:
        rows.append({
            "git_commit": git_info["commit"],
            "category": "ppo_train_microbench",
            "label": f"{tr['vec_cls']}_n{tr['n_envs']}",
            "workers": tr["n_envs"],
            "steps": tr["timesteps"],
            "wall_sec": round(tr["wall_sec"], 4),
            "steps_per_sec": round(tr["steps_per_sec"], 3),
            "ms_per_step": round((tr["wall_sec"] / tr["timesteps"]) * 1000.0, 3),
            "extra": "n_epochs=10,batch=128,net=[128,128]",
        })

    # Cost extrapolations
    best_eval_sps = max(sr["steps_per_sec"] for sr in scaling_res)
    best_eval_w = max(scaling_res, key=lambda x: x["steps_per_sec"])["workers"]
    single_eval_sps = ppo_res["steps_per_sec"]
    best_train_sps = max(train_1["steps_per_sec"], train_4["steps_per_sec"])
    best_train_label = train_4["vec_cls"] if train_4["steps_per_sec"] >= train_1["steps_per_sec"] else train_1["vec_cls"]

    cost_scenarios = [
        ("grid_1050_200steps_1worker", 1, 1050 * 200, single_eval_sps),
        (f"grid_1050_200steps_{best_eval_w}workers", best_eval_w, 1050 * 200, best_eval_sps),
        ("grid_1050_600steps_1worker", 1, 1050 * 600, single_eval_sps),
        (f"grid_1050_600steps_{best_eval_w}workers", best_eval_w, 1050 * 600, best_eval_sps),
        ("a5_35x5x9_worst200steps_1worker", 1, 35 * 5 * 9 * 200, single_eval_sps),
        (f"a5_35x5x9_worst200steps_{best_eval_w}workers", best_eval_w, 35 * 5 * 9 * 200, best_eval_sps),
        ("finetune_350k_1env", 1, 350_000, train_1["steps_per_sec"]),
        ("finetune_350k_4envs", 4, 350_000, train_4["steps_per_sec"]),
    ]
    for label, w, total_steps, sps in cost_scenarios:
        est_sec = total_steps / sps
        rows.append({
            "git_commit": git_info["commit"],
            "category": "cost_estimate",
            "label": label,
            "workers": w,
            "steps": total_steps,
            "wall_sec": round(est_sec, 2),
            "steps_per_sec": round(sps, 3),
            "ms_per_step": round(1000.0 / sps, 3),
            "extra": f"est_min={est_sec/60.0:.2f},est_hr={est_sec/3600.0:.2f}",
        })

    with open("results/a4_performance.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nProfile total time (500 steps): {prof_total:.3f}s")
    for r in rows:
        print(f"{r['category']:25s} | {r['label']:32s} | sps={r['steps_per_sec']:7.2f} | wall={r['wall_sec']:8.2f}s | {r['extra']}")


if __name__ == "__main__":
    main()
