# Phase A2 — Accuracy and Determinism Findings

## Scope & Execution
- **Test suite:** `tests/test_a2_determinism.py` (`pytest` -> **12 passed**)
- **Runner & raw outputs:** `scripts/run_a2_determinism.py` -> `results/a2_determinism.csv` & `results/a2_determinism_config.json`
- **Git commit hash recorded:** `7223cf8d90a5ec39434b2b590bc5dadfc49a99b1`
- **Seeds used:** Development seeds `0–4` and `0–99` for the 100-seed uniqueness check (locked evaluation seeds `100–104` were not used).

## Key Observations
1. **Obstacle placement reproducibility (`A2_1`):** Calling `CarlosGymEnv(seed=s)` twice for each `s in [0..4]` produces identical obstacle coordinates and radii (`6` obstacles each).
2. **Layout uniqueness across 100 seeds (`A2_2`):** Across seeds `0..99`, `100 / 100` distinct obstacle layouts were observed (no collisions).
3. **Checkpoint rollout determinism (`A2_3`):** For `PPO`, `SAC`, and `DDPG` (`Stage3_Hard`) on seeds `0` and `1` with `deterministic=True`, repeated rollouts produced bit-for-bit identical observations, actions, rewards, termination flags, and vehicle states at every step.
4. **Scope of `reset(seed)` (`A2_4`):** Obstacles are generated once inside `CarlosGymEnv.__init__` and remain unchanged across `reset(seed=...)` calls. `reset(seed)` re-seeds global `random` and `np.random` and calls `sim_random_reset()`, changing only the vehicle's initial `(longitude, latitude, dir_angle_offset, speed_mph)`.
   - *Additional observation from `src/simulation.py`:* `sim_random_reset()` does not call `reset_sim_status()`, whereas `CarlosGymEnv.reset()` explicitly resets `self.current_step = 0` and uses its own step-level flags.
5. **Global RNG cross-environment side effect (`A2_5`):** Because `CarlosGymEnv.__init__` and `reset()` mutate global `random` and `np.random` rather than using an isolated per-instance RNG:
   - Creating `env2 = CarlosGymEnv(seed=1)` after `env1 = CarlosGymEnv(seed=0)` does **not** alter `env1`'s already-placed obstacles,
   - **However**, calling `env1.reset(seed=None)` afterwards produces a different spawn state and trajectory than `env1.reset(seed=None)` called without `env2` in between.
   - Passing an explicit seed (`env1.reset(seed=0)`) restores identical spawn state and avoids the leak.
6. **Single-process vs. multi-process parity (`A2_6`):** Running `PPO` (`Stage3_Hard`, `deterministic=True`) on seeds `0..4` sequentially in a single process vs. across `4` worker processes (`ProcessPoolExecutor`) produced identical step-by-step trajectory hashes for all 5 seeds.
