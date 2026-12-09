# CARLoS-Agents System Characterization Report (Phases A1–A7)

**Date:** December 9, 2026  
**Repository:** `AkbasLab/CARLoS-Agents` (fork: `TITANBGG/CARLoS-Agents`, branch: `characterization-tests`)  
**Base Commit:** `900ec30c824d06f519610af60613b3676fd6179d` (`conference paper`)  
**Characterization Suite Commit:** `b84179c4b80260196700a8b6dd248f45806baaae`  
**Seed Protocol:** Development seeds `0–4` (`0–99` for layout uniqueness); locked evaluation seeds `100–104` were excluded from all characterization tests.

---

## Executive Summary

We systematically evaluated the public `CARLoS-Agents` repository across setup and compatibility (A1), determinism and RNG isolation (A2), simulator physics and sensor boundaries (A3), runtime performance and scaling (A4), pre-trained checkpoint boundary maps (A5), edge-case stress tests (A6), and the `sembas_api.py` socket interface (A7).

Four main findings emerge from these observations:
1. **Substantial divergence between the public repository and the paper specification:** `CarlosGymEnv` uses a 12-dimensional observation vector (ray distances up to `120 ft`, exceeding `observation_space.high = 100`), has no speed dimension or braking action, caps episodes at `200` steps rather than `600`, places obstacles once in `__init__` via global `random.seed`, and contains neither `AnchoredPPO` nor the paper's grid evaluator.
2. **Critical simulator and sensor-model behaviors affecting experiments:** Sensor rays intersect lane boundaries only and do not detect obstacles (`env.obstacles`); discrete-time collision checking (`dt = 0.1 s`) exhibits tunneling above `34.1–54.6 mph` depending on obstacle radius; and `Vehicle.mph2_to_fps2` scales `acceleration_mph2 = 20.0` to `0.008148 ft/s²`, yielding only `0.111 mph` speed change over `200` full-throttle steps.
3. **Pre-trained checkpoints achieve `0.00%` pass rate on development seeds (`0–4`) and `0.33%–6.00%` in repo logs:** Across `1,575` episodes (`9` checkpoints × `35` grid conditions × `5` dev seeds), none completed `200` steps—and even with `0` obstacles, `Stage3_Hard` agents failed `15/15` episodes via `lane_violation` within `56–58` mean steps.
4. **Pure-Python raycasting dominates runtime (`97.89%`):** `SensorArray.sense()` is invoked twice per `env.step()`, creating `~36.6M` `Point` instances per `500` steps and limiting single-worker throughput to `29.8–35.8 steps/s` (`~6.7 s` per full `200`-step episode, `~20.1 s` per `600`-step episode).

---

## 1. Repository vs. Paper Differences (Verified)

| Aspect | Paper Specification | Public Repo (`rlagent/carlos_gym_env.py` & `src/`) |
|---|---|---|
| Observation | 13D: 12 normalized rays (`/300 ft`) + speed (`/75 mph`) | 12D: 12 unnormalized rays (`120 ft` max), no speed; `observation_space.high = 100.0` |
| Action space | Steering `±π/4`, throttle/brake `[-1, 1]` | Steering `±π/4`, throttle `[0, 1]` (no braking, no drag) |
| Target speed | Scenario dimension (`10–68 mph`) | Absent; vehicle spawns at `10–75 mph` (`sim_random_reset`) and changes `< 0.12 mph` per episode |
| Episode length | `600` steps | `200` steps |
| Stopping rule | Unspecified | Terminates (`stopped`) iff `speed_mph == 0.0` |
| Obstacle placement | Seed formula (Eq. 1) | Placed once in `__init__` via global `random.seed` (`lon` `0.15–0.85`, `lat ±1.5 ft`, `r ∈ [0.5, 2.0] ft`) |
| Scenario space | `5 × 7 × 30 = 1,050` | Lane width and obstacle count only; no speed axis |
| Track layout | Unspecified | Single closed-loop layout (`src/layouts/train_path.txt`) |
| Checkpoints & code | `2.5M`-step PPO baseline, `AnchoredPPO`, grid evaluator | PPO/SAC/DDPG (`300K`-step curriculum checkpoints: Easy/Medium/Hard); no `AnchoredPPO` |

---

## 2. Phase-by-Phase Findings

### A1. Environment Setup, Compatibility & Smoke Test
- **Checkpoint Python/SB3 bytecode sensitivity:** Checkpoint `system_info.txt` metadata shows they were saved under **Python `3.13.9`**, **`stable-baselines3==2.7.1`**, **`torch==2.10.0+cpu`**, **`numpy==2.4.3`**, **`cloudpickle==3.1.2`**, and **`gymnasium==1.2.3`**. Loading them natively under Python `3.11.15` caused a Windows Access Violation (`-1073741819`) inside `cloudpickle` while deserializing `lr_schedule` bytecode (`custom_objects` bypassed this for inference, and rebuilding `.venv` on Python `3.13.9` with pinned checkpoint versions resolved native loading).
- **Headless execution:** `src/layout_utils.py:3` imported `from tkinter import filedialog` unconditionally, raising `ModuleNotFoundError` when `tkinter` was unavailable (`sys.modules['tkinter'] = None`). Moving the import into the `file_path is None` / `filename is None` branches enabled headless execution under `MPLBACKEND=Agg` and `SDL_VIDEODRIVER=dummy`.
- **Existing tests:** `src/test_*.py` ran `23 passed, 4 failed` (all 4 failures in `src/test_app.py` due to missing legacy layout paths and `Point + float`). `rlagent/test_env.py` exited `0`. Our new characterization test suite (`tests/`) passes **`20 / 20`**.
- **Smoke test (`results/a1_smoke_test.csv`):** All `12/12` checkpoints (`9` stage + `3` final) loaded and completed 1 episode on `seed=0` (`40–44` steps, all ending in `lane_violation`, rewards `54.0–60.0`; `Stage3_Hard` and `Final` matched identically per algorithm).

### A2. Determinism & RNG Isolation (`tests/test_a2_determinism.py`, 12/12 passed)
- **Obstacle reproducibility & uniqueness:** Repeated `CarlosGymEnv(seed=s)` for `s ∈ [0..4]` yields identical obstacle coordinates and radii; across `100` seeds (`0..99`), `100 / 100` unique layouts were observed.
- **Rollout & multiprocess parity:** `PPO`, `SAC`, and `DDPG` (`Stage3_Hard`, `deterministic=True`) produce bit-for-bit identical trajectories across repeated single-process runs and `4`-worker `ProcessPoolExecutor` runs.
- **`reset(seed)` scope & global RNG leak:** `reset(seed)` alters only the initial vehicle spawn (`longitude, latitude, heading offset, speed`) while leaving obstacles fixed from `__init__`. Because `__init__` and `reset()` mutate global `random` and `np.random`, instantiating `env2 = CarlosGymEnv(seed=1)` between `env1.__init__` and `env1.reset(seed=None)` alters `env1`'s spawn state unless an explicit seed is passed to `env1.reset(seed=...)`.

### A3. Simulator Physics & Sensor Boundaries (`tests/test_a3_physics_sensors.py`, 5/5 passed)
- **Sensor rays (`A3.1`):**
  - `SensorArray.sense()` queries `get_lane_detection(sensor, env.lane)` only—**`env.obstacles` is never checked**, leaving obstacles invisible to the RL observation vector.
  - `np.linspace(+π, -π, 12)` places `ray[0]` (`+π`) and `ray[11]` (`-π`) at the same backward angle, producing `11` unique ray directions with `obs[0] == obs[11]`.
  - Lane-edge ray distances match `min((W/2)/|sin θ|, 120.0)` geometrically; out-of-range returns `120.0`, exceeding `observation_space.high = 100.0`.
- **Collision tunneling (`A3.2`):** `Vehicle` has no `.radius` attribute (`SimulationRL` defaults to `2.0 ft`, ignoring `15 × 6 ft` `VehicleBody`). Discrete endpoint checks (`dt = 0.1 s`) miss obstacles when step displacement `dx > 2·(2.0 + r_obs)`:
  - `r_obs = 0.5 ft` (`34.09 mph` threshold): `1.00` hit rate up to `34 mph`, dropping to `0.97` (`35 mph`), `0.85` (`40 mph`), `0.69` (`50 mph`), `0.45` (`75 mph`), `0.35` (`100 mph`), `0.27` (`125 mph`), `0.23` (`150 mph`).
  - `r_obs = 1.0 ft` (`40.91 mph` threshold): `1.00` up to `40 mph`, `0.81` (`50 mph`), `0.55` (`75 mph`), `0.41` (`100 mph`), `0.27` (`150 mph`).
  - `r_obs = 2.0 ft` (`54.55 mph` threshold): `1.00` up to `50 mph`, `0.73` (`75 mph`), `0.55` (`100 mph`), `0.43` (`125 mph`), `0.37` (`150 mph`).
- **Lane consistency (`A3.3`):** Straight-lane `point_in_lane` flips at `|y| = W/2`; on `train_path.txt` curves, `0` sign mismatches occurred against `calculate_safety_margin`, with a max unsigned margin discrepancy of `0.01152 ft` and occasional `"SEGMENT = 0"` warnings at the closed-loop seam.
- **Speed dynamics & stopping (`A3.4–A3.5`):** Because `action_space.low[1] = 0.0` and `acceleration_mph2 = 20.0` is converted by `5280 / 3600²` (`0.008148 ft/s²`), speed never decreases and rises by only `0.111111 mph` over `200` full-throttle steps (cannot reach `150 mph` from `[10, 75] mph`, though speeds near `150 mph` clip cleanly at `150.0`). `in_motion` switches from `True` to `False` exclusively at `speed_mph == 0.0`.

### A4. Performance, Profiling & Cost Estimates (`results/a4_performance.csv`, `results/a4_profile_breakdown.csv`)
- **Single-worker speed:** Random policy `35.80 steps/s` (`27.94 ms/step`); PPO `29.80 steps/s` (`33.55 ms/step`). A full `200`-step episode takes `~6.7 s` (`~20.1 s` for `600` steps), vs. the paper's `<1 s/episode` figure.
- **`cProfile` (`500` PPO steps, `54.345 s`):** **`97.89%` (`53.20 s`)** is spent in `SensorArray.sense` -> `line_segment_intersection` (called **twice** per `env.step()`: once in `sim_step_rl`'s `get_state()`, once in `_get_observation()`, allocating `36.6M` `Point` objects). `PPO.predict` uses `0.75%`, `calculate_safety_margin` `0.53%`, `point_in_lane` `0.31%`, and `Vehicle.update_position` `0.21%`.
- **Multi-worker scaling (`1,600` steps):** `1` worker: `36.07 steps/s` (`1.00x`) → `2`: `49.53` (`1.37x`) → `4`: `74.22` (`2.06x`) → `8`: `87.13` (`2.42x`).
- **PPO training (`2,048`-step microbenchmark):** `DummyVecEnv (n=1)` `33.85 steps/s` → `SubprocVecEnv (n=4)` `101.86 steps/s` (`3.01x`).

| Workload | Worst-Case Steps | Est. Time (1 worker) | Est. Time (Parallel) |
|---|---:|---:|---:|
| Paper grid (`1,050` scenarios × `200` steps, 1 agent) | `210,000` | `117.4 min` (`1.96 hr`) | `40.2 min` (`8` workers) |
| Paper grid (`1,050` scenarios × `600` steps, 1 agent) | `630,000` | `352.3 min` (`5.87 hr`) | `120.5 min` (`8` workers) |
| PPO Fine-tune (`350,000` steps) | `350,000` | `172.3 min` (`2.87 hr`) | `57.3 min` (`SubprocVecEnv n=4`) |

### A5. Pre-trained Agent Boundary Map (`1,575` episodes, `389.3 s`)
Evaluated `9` checkpoints (`PPO`, `SAC`, `DDPG` × `Stage1_Easy`, `Stage2_Medium`, `Stage3_Hard`) across `5` lane widths (`10–14 ft`) × `7` obstacle counts (`4–10`) × `5` dev seeds (`0–4`):

| Algorithm | Stage | Success % | Lane Violation % | Collision % | Mean Steps | Max Steps | Mean Speed (mph) |
|---|---|---:|---:|---:|---:|---:|---:|
| PPO | Stage1_Easy | 0.00% | 37.14% | 62.86% | 20.45 | 86 | 27.65 |
| PPO | Stage2_Medium | 0.00% | 48.00% | 52.00% | 24.55 | 102 | 27.65 |
| PPO | Stage3_Hard | 0.00% | 50.29% | 49.71% | 25.73 | 102 | 27.65 |
| SAC | Stage1_Easy | 0.00% | 48.57% | 51.43% | 35.03 | 109 | 27.66 |
| SAC | Stage2_Medium | 0.00% | 72.57% | 27.43% | 23.09 | 98 | 27.65 |
| SAC | Stage3_Hard | 0.00% | 65.71% | 34.29% | 40.73 | 103 | 27.66 |
| DDPG | Stage1_Easy | 0.00% | 48.00% | 52.00% | 28.06 | 160 | 27.66 |
| DDPG | Stage2_Medium | 0.00% | 58.86% | 41.14% | 35.91 | 160 | 27.66 |
| DDPG | Stage3_Hard | 0.00% | 61.71% | 38.29% | 38.61 | 163 | 27.66 |

- **Pass/fail boundary & repo comparison:** No cell reached `>= 50%` pass rate (`0 / 1,575` successes). The repo's own `*_testing_result` logs (`100` random spawns × `3` seeds `[42, 68, 101]`) similarly show low success (`PPO 0.67%–6.00%`, `SAC 0.33%–2.33%`, `DDPG 0.67%–5.33%`).
- **Curriculum forgetting:** `SAC` exhibited a sharp drop in `Stage2_Medium` (`35.03 -> 23.09` mean steps; `lane_violation` `48.57% -> 72.57%`) before recovering to `40.73` in `Stage3_Hard`. `DDPG` improved overall (`max_steps = 163`) but degraded on `10 ft` narrow lanes between `Stage2` and `Stage3` (`54.6 -> 34.8` at `4` obstacles).

![Success Rate Heatmaps](../results/a5_success_heatmaps.png)
![Mean Survival Steps Heatmaps](../results/a5_mean_steps_heatmaps.png)

### A6. Edge Cases & Stress Tests (`results/a6_stress_tests.csv`)
- **`0` obstacles (`12 ft`):** `Stage3_Hard` `PPO`, `SAC`, and `DDPG` still failed `5/5` episodes via `lane_violation` (`56.4`, `55.8`, `57.6` mean steps), showing that baseline failure stems from closed-loop lane-following instability even without obstacles.
- **`>10` obstacles (`15`, `20`):** Mean survival drops to `8.2` (`PPO`), `18.8` (`SAC`), and `23.2` (`DDPG`) steps at `20` obstacles.
- **Narrow lanes (`8, 6, 4 ft`):** Runs without error even below vehicle width (`6 ft`) because `point_in_lane` checks `center_point` only; `0`-obstacle mean steps fall `42.0 -> 32.5 -> 21.1`.
- **Initial spawn overlap (`200` resets/condition):** Step-0 spawn overlaps an obstacle in `2.00%` (`4` and `6` obs), `4.00%` (`10` obs), and `10.50%` (`20` obs) of resets.
- **`600`-step episodes (`14 ft`, `0` & `4` obs):** `0/30` runs reached step `200` (`max = 161`).
- **Sensor noise (`σ = 0 -> 5 ft`):** Mean steps dropped by `38%` (`0` obs: `56.6 -> 35.1`) and `62%` (`6` obs: `45.3 -> 17.3`).

### A7. SEMBAS Socket Protocol (`docs/a7_sembas_protocol.md`, `tests/test_a7_sembas_api.py` 3/3 passed)
- `src/sembas_api.py` implements a TCP client on `127.0.0.1:2000` (`!q` handshake -> `"OK\n"`, host-endian `{ndim}d` `float64` request, `1`-byte boolean response). It is unused in both repositories, and the SEMBAS server binary is absent; mock server tests verified handshake, error handling, and end-to-end `CarlosGymEnv` evaluation.

---

## 3. Decision Point & Recommendations (Section 4)

Based on the decision matrix in the study plan:
1. **Repo diverges strongly from the paper + Physics/Sensor observations exist:**
   - Before running `AnchoredPPO` or `EWC` continual-learning comparisons, clarify with the advisor whether a newer codebase (13D normalized observation with speed axis, `600`-step horizon, obstacle-aware sensors, `AnchoredPPO`, and `2.5M`-step baseline) is available.
   - If not, create an alignment branch to fix: (a) obstacle ray-casting & `13D` normalized observation space, (b) `mph2_to_fps2` / `[-1, 1]` throttle-brake dynamics, (c) swept-segment collision checking, (d) vectorized raycasting (eliminating the `97.89%` bottleneck and duplicate `sense()` call—critical for reducing `1,050`-grid and `350K` fine-tuning times from hours to minutes), and (e) per-env isolated RNG + spawn-overlap rejection.
2. **Pre-trained agents are too weak (`0%` on dev seeds, `<6%` in repo logs):**
   - Fine-tuning / EWC experiments are not yet meaningful on top of the public `300K`-step checkpoints; a reliable baseline must first be trained on the aligned environment.
3. **Compute cost:**
   - Current single-run `350K` fine-tuning takes `~57 min` (`SubprocVecEnv n=4`), and a `600`-step `1,050`-scenario grid takes `~2 hr` (`8` workers). Vectorizing `sensor_detection.py` is high-leverage before large sweeps, alongside requesting lab compute if multi-seed `2.5M`-step runs are needed.
