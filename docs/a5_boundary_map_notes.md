# Phase A5 — Pre-trained Agent Boundary Map

## Scope & Execution
- **Script:** `scripts/run_a5_boundary_map.py` (`8` parallel workers, `389.3 s` wall time)
- **Grid:** `5` lane widths (`10, 11, 12, 13, 14 ft`) × `7` obstacle counts (`4..10`) = `35` configurations
- **Seeds:** Development seeds `0–4` (`5` episodes per configuration; locked test seeds `100–104` not used)
- **Checkpoints:** `9` (`PPO`, `SAC`, `DDPG` × `Stage1_Easy`, `Stage2_Medium`, `Stage3_Hard`) -> **`1,575` episodes total**
- **Git commit hash recorded:** `3a4413e56c3d6e10b4370d87fdf70e4007583f32`
- **Outputs:**
  - Raw episodes: `results/a5_boundary_episodes.csv`
  - Grid summary: `results/a5_boundary_summary.csv`
  - Agent comparison: `results/a5_agent_comparison.csv`
  - Repo comparison: `results/a5_repo_comparison.csv`
  - Config: `results/a5_boundary_map_config.json`
  - Heatmaps: `results/a5_success_heatmaps.png`, `results/a5_mean_steps_heatmaps.png`

## 1. Agent Comparison Summary (`175` episodes per checkpoint)
| Algorithm | Stage | Success % | Lane Violation % | Collision % | Stopped % | Mean Steps | Median Steps | Max Steps | Mean Speed (mph) | Mean Reward |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO | Stage1_Easy | 0.00% | 37.14% | 62.86% | 0.00% | 20.45 | 9.0 | 86 | 27.65 | 21.220 |
| PPO | Stage2_Medium | 0.00% | 48.00% | 52.00% | 0.00% | 24.55 | 13.0 | 102 | 27.65 | 27.963 |
| PPO | Stage3_Hard | 0.00% | 50.29% | 49.71% | 0.00% | 25.73 | 13.0 | 102 | 27.65 | 29.854 |
| SAC | Stage1_Easy | 0.00% | 48.57% | 51.43% | 0.00% | 35.03 | 29.0 | 109 | 27.66 | 43.714 |
| SAC | Stage2_Medium | 0.00% | 72.57% | 27.43% | 0.00% | 23.09 | 7.0 | 98 | 27.65 | 27.120 |
| SAC | Stage3_Hard | 0.00% | 65.71% | 34.29% | 0.00% | 40.73 | 37.0 | 103 | 27.66 | 53.211 |
| DDPG | Stage1_Easy | 0.00% | 48.00% | 52.00% | 0.00% | 28.06 | 14.0 | 160 | 27.66 | 33.234 |
| DDPG | Stage2_Medium | 0.00% | 58.86% | 41.14% | 0.00% | 35.91 | 34.0 | 160 | 27.66 | 45.600 |
| DDPG | Stage3_Hard | 0.00% | 61.71% | 38.29% | 0.00% | 38.61 | 37.0 | 163 | 27.66 | 49.803 |

## 2. Key Findings
1. **No operational pass region (`0 / 1,575` successes):** None of the 9 checkpoints completed `200` steps on any of the `35` configurations across dev seeds `0–4`. Mean speed stayed nearly constant at `27.65–27.66 mph` across all agents (consistent with A3.4).
2. **Comparison with repo `*_testing_result`:**
   - The repo logs (`ppo_testing_result`, `sac_testing_result`, `ddpg_testing_result`) evaluated `16` conditions (`[10, 11, 12, 14] ft × [4, 6, 8, 10] obs`) with `100` random spawns × `3` seeds (`[42, 68, 101]`), reporting `0.67%–6.00%` (PPO), `0.33%–2.33%` (SAC), and `0.67%–5.33%` (DDPG) success.
   - Observing `0/5` successes per condition on dev seeds `0–4` is consistent with a baseline success probability in the `1%–5%` range (where only rare random spawns survive all `200` steps).
3. **Curriculum progression & forgetting observations:**
   - **SAC** showed a sharp mid-curriculum dip at `Stage2_Medium` (`35.03` -> `23.09` mean steps; `lane_violation` jumped from `48.57%` to `72.57%`) before recovering to `40.73` in `Stage3_Hard`.
   - **DDPG** improved overall (`28.06` -> `35.91` -> `38.61` mean steps, reaching `79.4` mean steps on `14 ft / 4 obs` and `max_steps=163`), yet regressed on `10 ft` narrow lanes in `Stage3_Hard` (e.g., `10 ft / 4 obs`: `54.6` in `Stage2` -> `34.8` in `Stage3`).
   - **PPO** improved monotonically (`20.45` -> `24.55` -> `25.73` mean steps) without mid-stage collapse, though with the lowest survival overall.
   - Across all agents, survival drops sharply as obstacle count rises from `4` to `10` (because sensors do not detect obstacles, per A3.1).
