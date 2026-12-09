import csv
import json
import math
import os
import platform
import subprocess
from datetime import datetime, timezone

import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
import torch

from rlagent.carlos_gym_env import CarlosGymEnv
from src.obstacle import Obstacle
from src.point import Point
from tests.test_a3_physics_sensors import _check_tunneling_hit_rate, make_straight_sim


def get_git_info():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    return {"commit": commit, "branch": branch, "dirty": dirty}


def main():
    os.makedirs("results", exist_ok=True)
    git_info = get_git_info()
    config = {
        "phase": "A3_physics_and_sensor_limits",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info,
        "tunneling_speeds_mph": [10, 20, 30, 32, 34, 35, 40, 50, 75, 100, 125, 150],
        "tunneling_radii_ft": [0.5, 1.0, 2.0],
        "tunneling_phases": 100,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "stable_baselines3": sb3.__version__,
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
        },
    }
    with open("results/a3_physics_sensors_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    rows = []

    # A3.1 Sensor rays & obstacle blindness
    sim, env, _, vehicle, sensor_array = make_straight_sim(lane_width=12.0, length=1000.0)
    vehicle.vehicle_setup(center_point=Point(200.0, 0.0), heading=0.0, speed_mph=25.0)
    env.add_obstacle(Obstacle(position=(220.0, 0.0), radius=2.0))
    _, dists = sensor_array.sense(env, vehicle)
    rows.append({
        "git_commit": git_info["commit"],
        "test_id": "A3_1_sensor_obstacle_detection",
        "condition": "obs_at_(220,0)_r=2.0_ray_forward",
        "value": f"ray0={dists[0]:.4f},ray5={dists[5]:.4f},ray6={dists[6]:.4f},ray11={dists[11]:.4f}",
        "notes": "Rays intersect lane edges only (ignore obstacles); out-of-range=120.0 (>obs_space.high=100.0); ray0==ray11 at +-pi",
    })

    # A3.2 Tunneling sweep
    for obs_r in config["tunneling_radii_ft"]:
        for spd in config["tunneling_speeds_mph"]:
            hit_rate, dx = _check_tunneling_hit_rate(float(spd), obs_radius=float(obs_r), n_phases=100)
            rows.append({
                "git_commit": git_info["commit"],
                "test_id": "A3_2_collision_tunneling",
                "condition": f"speed_mph={spd},obs_radius_ft={obs_r}",
                "value": f"hit_rate={hit_rate:.2f},step_dx_ft={dx:.4f},combined_diameter_ft={2*(2.0+obs_r):.2f}",
                "notes": "100 sub-step phases; vehicle radius defaults to 2.0 ft",
            })

    # A3.3 Lane boundary & safety_margin consistency on train_path.txt curves
    gym_env = CarlosGymEnv(seed=0, lane_width_ft=12.0)
    mismatches = []
    max_margin_diff = 0.0
    for idx in range(0, len(gym_env.lane.center_line) - 1, 5):
        c_pt = gym_env.lane.center_line[idx]
        l_pt = gym_env.lane.left_edge[idx]
        vx, vy = l_pt.x - c_pt.x, l_pt.y - c_pt.y
        for scale in [0.95, 0.99, 1.0, 1.01, 1.05]:
            pt = Point(c_pt.x + scale * vx, c_pt.y + scale * vy)
            in_lane = gym_env.environment.point_in_lane(pt)
            margin = gym_env.calculate_safety_margin((pt.x, pt.y), in_lane=in_lane)
            c_dist, _, _ = gym_env.environment.point_position_in_lane(pt)
            # Expected edge margin from centerline distance
            expected_unsigned = abs((gym_env.lane.lane_width / 2.0) - abs(c_dist))
            max_margin_diff = max(max_margin_diff, abs(abs(margin) - expected_unsigned))
            if (in_lane and margin < 0) or ((not in_lane) and margin > 0):
                mismatches.append((idx, scale, in_lane, margin))
    gym_env.close()
    rows.append({
        "git_commit": git_info["commit"],
        "test_id": "A3_3_lane_boundary_consistency",
        "condition": "train_path_curves_scale_[0.95..1.05]",
        "value": f"sign_mismatches={len(mismatches)},max_abs_margin_diff_ft={max_margin_diff:.5f}",
        "notes": "Compares point_in_lane (centerline segment dist) vs vertex-based calculate_safety_margin",
    })

    # A3.4 Speed dynamics
    gym_env = CarlosGymEnv(seed=0)
    gym_env.reset(seed=0)
    gym_env.vehicle.speed_fps = gym_env.vehicle.mph_to_fps(25.0)
    for _ in range(200):
        gym_env.step(np.array([0.0, 1.0], dtype=np.float32))
    gain_200 = gym_env.vehicle.speed_mph - 25.0
    gym_env.close()
    rows.append({
        "git_commit": git_info["commit"],
        "test_id": "A3_4_speed_dynamics",
        "condition": "throttle=1.0_for_200_steps_from_25mph",
        "value": f"speed_gain_mph={gain_200:.6f}",
        "notes": "acceleration_mph2=20.0 uses mph2_to_fps2 (5280/3600^2)=0.008148 fps^2; no braking or drag",
    })

    # A3.5 Stopping threshold
    gym_env = CarlosGymEnv(seed=0)
    for spd in [1.0, 0.01, 1e-5, 0.0]:
        gym_env.reset(seed=0)
        gym_env.vehicle.speed_fps = gym_env.vehicle.mph_to_fps(spd)
        _, _, term, _, info = gym_env.step(np.array([0.0, 0.0], dtype=np.float32))
        rows.append({
            "git_commit": git_info["commit"],
            "test_id": "A3_5_stopping_threshold",
            "condition": f"speed_mph={spd}",
            "value": f"in_motion={info['in_motion']},terminated={term},event={info['terminal_event']}",
            "notes": "Exact threshold is speed_mph > 0.0",
        })
    gym_env.close()

    with open("results/a3_physics_sensors.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(f"{r['test_id']} | {r['condition']} | {r['value']}")


if __name__ == "__main__":
    main()
