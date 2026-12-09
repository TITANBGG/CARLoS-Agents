# Phase A1 — Setup Notes and Known Observations

## 1. Repository & Environment Metadata
- **Upstream repository:** `https://github.com/AkbasLab/CARLoS-Agents`
- **Fork repository (`origin`):** `https://github.com/TITANBGG/CARLoS-Agents`
- **Working branch:** `characterization-tests`
- **Base commit hash:** `900ec30c824d06f519610af60613b3676fd6179d` (`conference paper`)
- **Virtual environment (`.venv`):** Python `3.13.9` (managed via `uv`), verified with `pip check` (`No broken requirements found.`).
- **Installed core versions (aligned with checkpoint `system_info.txt`):**
  - `stable-baselines3==2.7.1`
  - `torch==2.10.0` (CPU)
  - `numpy==2.4.3`
  - `gymnasium==1.2.3`
  - `cloudpickle==3.1.2`
  - `matplotlib==3.11.2`, `pygame==2.6.1`, `scipy==1.18.1`, `tensorboard==2.22.0`, `pytest==9.2.0`

## 2. Observations & Known Issues

### 2.1 Unpinned `requirements.txt` and Cross-Python Checkpoint Bytecode Sensitivity
- `requirements.txt` lists 8 unpinned packages (`matplotlib`, `numpy`, `torch`, `pygame`, `scipy`, `gymnasium`, `stable-baselines3`, `tensorboard`) and does not include `pytest`.
- Inspecting `system_info.txt` inside the saved checkpoint `.zip` archives showed they were saved under **Python 3.13.9**, **Stable-Baselines3 2.7.1**, **PyTorch 2.10.0+cpu**, **NumPy 2.4.3**, **Cloudpickle 3.1.2**, and **Gymnasium 1.2.3**.
- When tested in a clean **Python 3.11.15** `.venv`, calling `PPO.load(...)` natively raised a Windows Access Violation (`-1073741819` / `0xC0000005`) while `cloudpickle` deserialized and invoked the saved `lr_schedule` bytecode (`schedule` in `ppo_training.py`).
- Passing `custom_objects={'learning_rate': 0.0, 'lr_schedule': lambda _: 0.0, 'clip_range': lambda _: 0.2}` bypassed the crash for inference in Python 3.11.15, and rebuilding `.venv` on **Python 3.13.9** with the pinned checkpoint versions allowed all checkpoints to load natively without `custom_objects`.

### 2.2 Headless Execution & `src/layout_utils.py` Patch
- **Unpatched observation:** Importing `CarlosGymEnv` triggers `from src.layout_utils import load_lane_from_file`, where `src/layout_utils.py:3` had an unconditional `from tkinter import filedialog`. Blocking `tkinter` (`sys.modules['tkinter'] = None`) raised `ModuleNotFoundError: import of tkinter halted`.
- **Applied patch (`src/layout_utils.py`):** Moved `from tkinter import filedialog` into the `if file_path is None:` / `if filename is None:` branches inside `load_lane_from_file`, `save_layout_to_file`, `save_vehicle_setup`, and `load_vehicle_setup_from_file`.
- **Headless verification:** Verified `CarlosGymEnv(seed=0)` reset and step succeed with `sys.modules['tkinter'] = None`, `MPLBACKEND=Agg`, and `SDL_VIDEODRIVER=dummy`.

### 2.3 Existing Repository Tests (`src/test_*.py` and `rlagent/test_env.py`)
- **`pytest` on `src/test_*.py` (`MPLBACKEND=Agg`, `SDL_VIDEODRIVER=dummy`, `PYTHONPATH=.`):** **23 passed, 4 failed** (in both Python 3.11.15 and Python 3.13.9).
  - Passing suites: `test_environment.py` (5/5), `test_sensors.py` (3/3), `test_simulation.py` (6/6), `test_vehicle.py` (5/5), `test_vehicle_placement.py` (2/2), and 2 tests in `test_app.py`.
  - All 4 failures are in `src/test_app.py`:
    - `test_init_lane`, `test_init_environment`, `test_graphics`: `FileNotFoundError` for `./layouts/train_straight_layout_0.txt` and `./layouts/train_layout_4.txt` (not present in `CARLoS-Agents/src/layouts/`).
    - `test_sensor`: `AttributeError: 'float' object has no attribute 'x'` when adding `Point` and `float`.
- **`rlagent/test_env.py`:** Exited with code `0` under `MPLBACKEND=Agg` and `SDL_VIDEODRIVER=dummy`.
  - Emits Gymnasium `Box` precision warnings (`float64` -> `float32`), matplotlib non-interactive backend warning on `plt.pause(0.001)`, and NumPy 2.x `DeprecationWarning` on `Point.__array__` missing a `copy` argument.
  - Observed sensor readings reaching `120.0` while `observation_space` upper bound is `100.0`.

### 2.4 Checkpoint Smoke Test (`results/a1_smoke_test.csv`)
- Script: `scripts/run_a1_smoke.py`
- Config (`results/a1_smoke_test_config.json`): `seed=0`, `lane_width_ft=12`, `num_obstacles=6`, `deterministic=True`, 1 episode per checkpoint across 9 stage checkpoints + 3 final checkpoints (12 total).
- **Result:** All **12/12** checkpoints loaded natively and completed 1 episode without errors:
  - **PPO:** Stage1_Easy (44 steps, reward `60.0`), Stage2_Medium (43 steps, `58.5`), Stage3_Hard (43 steps, `58.5`), Final (43 steps, `58.5`) — all terminated via `lane_violation`.
  - **SAC:** Stage1_Easy (44 steps, reward `60.0`), Stage2_Medium (43 steps, `58.5`), Stage3_Hard (42 steps, `57.0`), Final (42 steps, `57.0`) — all terminated via `lane_violation`.
  - **DDPG:** Stage1_Easy (44 steps, reward `60.0`), Stage2_Medium (40 steps, `54.0`), Stage3_Hard (42 steps, `57.0`), Final (42 steps, `57.0`) — all terminated via `lane_violation`.
- `Stage3_Hard` and `Final` produced identical step counts, rewards, and final safety margins for each algorithm on `seed=0`.
- Warm episode duration was ~`1.32s–1.71s` for `40–44` steps (~`33–40 ms/step`, including `calculate_safety_margin` per step; initial cold run for PPO Stage1_Easy took `12.63s`).
