# Phase A6 — Edge Cases and Stress Tests

## Scope & Execution
- **Script:** `scripts/run_a6_stress_tests.py` (`315` episodes + `800` spawn-overlap trials)
- **Agents tested:** `Stage3_Hard` checkpoints (`PPO`, `SAC`, `DDPG`), `deterministic=True`, dev seeds `0–4`
- **Git commit hash recorded:** `d4c7bc26751ded394fbd8669df347e68c644d42d`
- **Outputs:** `results/a6_stress_tests.csv`, `results/a6_stress_tests_config.json`

## Key Findings

### A6.1 Extreme Obstacle Counts (`0, 15, 20` at `lane_width = 12 ft`)
- **`0` obstacles:** All 3 agents failed **`5/5`** episodes via `lane_violation` (`PPO` `56.4`, `SAC` `55.8`, `DDPG` `57.6` mean steps). This indicates pre-trained agents fail primarily due to lane-following instability on the closed-loop track even without obstacles.
- **`15` & `20` obstacles:** Mean survival drops sharply (`PPO` `26.8 -> 8.2`, `SAC` `47.6 -> 18.8`, `DDPG` `51.2 -> 23.2` steps), with collisions dominating at `20` obstacles.

### A6.2 Narrow Lanes (`<10 ft`: `8, 6, 4 ft`)
- Simulator continues running even when `lane_width_ft < 6 ft` (the vehicle body width in `VehicleBody` is `6.0 ft`, because `point_in_lane` checks only `center_point`).
- With `0` obstacles, mean steps fall monotonically as lane narrows (`8 ft`: `42.0`, `6 ft`: `32.5`, `4 ft`: `21.1`); with `6` obstacles, `24.5 -> 18.0 -> 11.1` steps (`0` successes).

### A6.3 Initial Spawn vs. Obstacle Overlap (`200` trials per obstacle count)
- Because `sim_random_reset()` samples `longitude in [0, 1]` and obstacles sit in `[0.15, 0.85]`, initial spawn overlaps an obstacle before step 1:
  - `4` obstacles: **`4/200` (`2.00%`)** at step 0 (`3/200` = `1.50%` collide on step 1)
  - `6` obstacles: **`4/200` (`2.00%`)** at step 0 (`2/200` = `1.00%` collide on step 1)
  - `10` obstacles: **`8/200` (`4.00%`)** at step 0 (`6/200` = `3.00%` collide on step 1)
  - `20` obstacles: **`21/200` (`10.50%`)** at step 0 (`12/200` = `6.00%` collide on step 1)
- Step-1 collision count is lower than step-0 overlap because `reset()` does not run collision checks and a single step can move the vehicle center outside the overlap circle.

### A6.4 Long Episodes (`max_steps = 600` at `lane_width = 14 ft`, `0` & `4` obstacles)
- **No checkpoint reached step `200`** (`0/30` successes; max steps: `PPO=103`, `SAC=102`, `DDPG=161` on `0` obstacles). Post-200-step behavior cannot be evaluated with the current pre-trained checkpoints because none survive past step `161`.

### A6.5 Observation Noise (`Gaussian std = 0.0, 0.5, 1.0, 2.0, 5.0 ft` at `12 ft`)
- **`0` obstacles:** Mean steps drop from `56.6` (`0.0 ft`) to `46.1` (`0.5 ft`), `48.2` (`1.0 ft`), `40.9` (`2.0 ft`), and `35.1` (`5.0 ft`, `-38%`).
- **`6` obstacles:** Mean steps drop from `45.3` (`0.0 ft`) to `35.3` (`0.5 ft`), `23.0` (`1.0 ft`), `18.4` (`2.0 ft`), and `17.3` (`5.0 ft`, `-62%`).
