# Phase A3 — Simulator Physics and Sensor Boundaries

## Scope & Execution
- **Test suite:** `tests/test_a3_physics_sensors.py` (`pytest` -> **5 passed**)
- **Runner & raw outputs:** `scripts/run_a3_physics_sensors.py` -> `results/a3_physics_sensors.csv` & `results/a3_physics_sensors_config.json`
- **Git commit hash recorded:** `294f26c88a2e878d279d0b3524a18081312cef26`

## Key Observations

### A3.1 Sensor Geometry, Range, and Obstacle Visibility
- **Ray layout:** `SensorArray(num_sensors=12, sensor_length=120.0, sensor_angle_spread=2*pi)` generates offsets via `np.linspace(+pi, -pi, 12)`. Because `+pi` and `-pi` point in the exact same backward direction, `obs[0]` and `obs[11]` are duplicates (`11` distinct ray directions).
- **Geometric accuracy:** On a straight `12.0 ft` lane, ray intersections match `min((W / 2) / |sin(theta)|, 120.0)` (e.g., `ray[5]` and `ray[6]` at `±pi/11` hit at `21.2968 ft`).
- **Out-of-range vs `observation_space`:** Out-of-range rays return `120.0`, which exceeds `CarlosGymEnv.observation_space.high = 100.0`.
- **Obstacle blindness:** `SensorArray.sense()` calls `get_lane_detection(sensor=sensor, lane=env.lane)` and never checks `env.obstacles`. Placing an obstacle (`r = 2.0 ft`) directly ahead of the vehicle at `(220, 0)` does not alter any sensor reading.

### A3.2 Collision Tunneling Threshold
- `Vehicle` has no `.radius` attribute (`VehicleBody` is `15 × 6 ft`), so `SimulationRL.check_collision_with_obstacles()` falls back to `vehicle_radius = getattr(self.vehicle, 'radius', 2.0)`.
- Collision is checked only at discrete step endpoints (`dt = 0.1 s`), with no swept-segment check. Whenever step displacement `dx = speed_fps * 0.1` exceeds the combined collision diameter `2 * (2.0 + obs_radius)`, tunneling occurs across sub-step phases:
  - **`obs_radius = 0.5 ft` (`diameter = 5.0 ft`, theoretical onset `34.09 mph`):**
    - `10–34 mph` (`dx <= 4.99 ft`): `1.00` hit rate
    - `35 mph` (`dx = 5.13 ft`): `0.97` hit rate (tunneling begins)
    - `40 mph`: `0.85` | `50 mph`: `0.69` | `75 mph`: `0.45` | `100 mph`: `0.35` | `125 mph`: `0.27` | `150 mph`: `0.23`
  - **`obs_radius = 1.0 ft` (`diameter = 6.0 ft`, theoretical onset `40.91 mph`):** `1.00` up to `40 mph`; `0.81` at `50 mph`; `0.55` at `75 mph`; `0.41` at `100 mph`; `0.27` at `150 mph`.
  - **`obs_radius = 2.0 ft` (`diameter = 8.0 ft`, theoretical onset `54.55 mph`):** `1.00` up to `50 mph`; `0.73` at `75 mph`; `0.55` at `100 mph`; `0.43` at `125 mph`; `0.37` at `150 mph`.
- Direct `sim_step_rl((0.0, 0.0))` check at `100 mph` confirmed `sim._collision is False` after stepping completely over an obstacle of radius `0.5 ft`.

### A3.3 Lane Violation & `safety_margin` Consistency
- On a straight `12.0 ft` lane, `point_in_lane` transitions cleanly at `|y| = 6.0 ft` (`numpy.bool_`).
- On `train_path.txt` closed-loop curves (`scale` `0.95` to `1.05` of half-width):
  - `sign_mismatches = 0` between `point_in_lane` and `calculate_safety_margin`.
  - Maximum discrepancy between `|safety_margin|` (vertex distance to `left_edge`/`right_edge`) and `|W/2 - center_dist|` (centerline segment distance) was `0.01152 ft`.
  - Closed-loop `train_path.txt` duplicates `center_line[0] == center_line[-1]`, occasionally triggering `"SEGMENT = 0"` warnings in `Environment.determine_distance()` when evaluating points near the seam.

### A3.4 Speed Dynamics & `150 mph` Bound
- `action_space.low[1] = 0.0` (no braking, no aerodynamic drag), so speed never decreases during an episode.
- `max_acceleration_mph2 = 20.0` is converted via `Vehicle.mph2_to_fps2` (`5280 / 3600^2`), giving only `0.008148 fps^2` (`~0.000556 mph/step`). Over `200` steps at full throttle (`1.0`) from `25.0 mph`, total speed gain is `0.111111 mph`.
- Speed clips cleanly at `150.0 mph` when initialized near `150 mph`, but cannot reach `150 mph` from `[10, 75] mph` within an episode.

### A3.5 Stopping Condition
- `vehicle_in_motion` checks `self.vehicle.speed_mph > 0.0` (`1e-5 mph` -> `in_motion=True`; `0.0 mph` -> `in_motion=False`, `terminated=True`, `terminal_event='stopped'`).
