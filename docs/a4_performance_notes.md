# Phase A4 — Performance, Profiling, and Cost Estimation

## Scope & Execution
- **Script:** `scripts/run_a4_performance.py`
- **Raw outputs:** `results/a4_performance.csv`, `results/a4_profile_breakdown.csv`, `results/a4_performance_config.json`
- **Git commit hash recorded:** `124064356c472f897d5344b9db68f90cf023e141`
- **Hardware:** 16 logical CPU cores (Intel i7-11800H), CPU inference/training (`torch==2.10.0`).

## 1. Single-Worker Throughput (`CarlosGymEnv(seed=0..4, lane_width_ft=12, num_obstacles=6)`)
| Policy | Steady Throughput | ms / step | Dev-Seed Episode Mean | Note |
|---|---:|---:|---:|---|
| Random | `35.80 steps/s` | `27.94 ms` | `0.368 s` (`14.0` steps) | Env init `0.006 s` |
| PPO (`Stage3_Hard`, det.) | `29.80 steps/s` | `33.55 ms` | `1.113 s` (`36.0` steps) | Model load `1.594 s` |

- At `29.80–35.80 steps/s`, a full `200`-step episode takes **`~5.6–6.7 s`**, and a `600`-step episode takes **`~16.8–20.1 s`** (exceeding the paper's "<1 s/episode" figure; only short early-failing episodes complete near `1 s`).

## 2. `cProfile` Bottleneck Breakdown (`500` PPO steps, `54.345 s` total)
- **Sensor raycasting (`SensorArray.sense` -> `line_segment_intersection`):** **`97.89%` (`53.20 s`)** of total runtime (`1,015` calls to `sense()` for `500` steps -> `12,180,000` `line_segment_intersection` calls and `36.6M` `Point` instantiations).
  - Every `CarlosGymEnv.step()` triggers `SensorArray.sense()` **twice**: once inside `SimulationRL.sim_step_rl()` (`get_state()`) before the physics update, and a second time inside `CarlosGymEnv._get_observation()`.
  - Each `sense()` call checks `12` rays against `500` left-edge and `500` right-edge spline segments in pure Python (`Point.__sub__` `46.8%` cumtime, `Point.__init__` `19.1%` tottime, `cross` `8.1%` tottime).
- **`PPO.predict` (PyTorch policy):** `0.75%` (`0.407 s`)
- **`calculate_safety_margin`:** `0.53%` (`0.287 s`)
- **`Environment.point_in_lane`:** `0.31%` (`0.168 s`)
- **`Vehicle.update_position`:** `0.21%` (`0.112 s`)

## 3. Multi-Worker Scaling (`16` tasks × `100` steps = `1,600` steps)
| Workers | Wall Time | Throughput | Speedup vs 1 |
|---:|---:|---:|---:|
| 1 | `44.36 s` | `36.07 steps/s` | `1.00x` |
| 2 | `32.30 s` | `49.53 steps/s` | `1.37x` |
| 4 | `21.56 s` | `74.22 steps/s` | `2.06x` |
| 8 | `18.36 s` | `87.13 steps/s` | `2.42x` |

- Scaling saturates beyond `4–8` workers on this laptop CPU because of worker spawn / `PPO.load` overhead and shared physical cores (`8` physical / `16` logical). Note that for long sweeps where models are loaded once per worker, multi-worker throughput will be slightly higher than this per-task-load benchmark.

## 4. PPO Training Micro-Benchmark & Cost Estimates
- **PPO training (`2,048` steps, `batch=128`, `n_epochs=10`, `net=[128,128]`):**
  - `DummyVecEnv (n=1)`: `33.85 steps/s` (`60.50 s`)
  - `SubprocVecEnv (n=4)`: `101.86 steps/s` (`20.11 s`, `3.01x` speedup)

| Workload | Worst-Case Steps | Est. Time (1 worker) | Est. Time (Parallel) |
|---|---:|---:|---:|
| Paper grid (`1,050` scenarios × `200` steps, 1 agent) | `210,000` | `117.4 min` (`1.96 hr`) | `40.2 min` (`8` workers) |
| Paper grid (`1,050` scenarios × `600` steps, 1 agent) | `630,000` | `352.3 min` (`5.87 hr`) | `120.5 min` (`8` workers) |
| Phase A5 (`35 × 5 × 9 = 1,575` eps, worst-case `200` steps) | `315,000` | `176.2 min` (`2.94 hr`) | `60.3 min` (`8` workers)* |
| PPO Fine-tune (`350,000` steps) | `350,000` | `172.3 min` (`2.87 hr`) | `57.3 min` (`SubprocVecEnv n=4`) |

*\*Note: Phase A5 episodes that fail early (<200 steps) will complete proportionally faster than the worst-case 200-step upper bound.*
