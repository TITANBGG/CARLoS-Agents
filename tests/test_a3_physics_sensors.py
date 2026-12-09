import math
import numpy as np
import pytest

from rlagent.carlos_gym_env import CarlosGymEnv
from rlagent.simulationrl import SimulationRL
from src.environment import Environment
from src.lane import Lane
from src.obstacle import Obstacle
from src.point import Point
from src.presentation_agent import PresentationAgent
from src.sensor_array import SensorArray
from src.vehicle import Vehicle


def make_straight_sim(lane_width=12.0, length=2000.0, num_sensors=12, sensor_length=120.0):
    lane = Lane([Point(0.0, 0.0), Point(length, 0.0)], lane_width=lane_width, closed_loop=False)
    env = Environment(lane)
    vehicle = Vehicle()
    sensor_array = SensorArray(
        num_sensors=num_sensors,
        sensor_length=sensor_length,
        sensor_angle_spread=2 * np.pi,
    )
    agent = PresentationAgent(sensor_array)
    sim = SimulationRL(vehicle=vehicle, environment=env, agent=agent)
    return sim, env, lane, vehicle, sensor_array


def test_a3_1_sensor_geometry_angles_range_and_obstacles():
    sim, env, lane, vehicle, sensor_array = make_straight_sim(lane_width=12.0, length=1000.0)
    vehicle.vehicle_setup(center_point=Point(200.0, 0.0), heading=0.0, speed_mph=25.0)

    # Check sensor angle spread: linspace(+pi, -pi, 12) makes index 0 and 11 redundant (-pi == +pi)
    expected_angles = np.linspace(np.pi, -np.pi, 12)
    actual_angles = np.array([s.angle_offset for s in sensor_array.sensors])
    assert np.allclose(actual_angles, expected_angles)

    # Place an obstacle directly ahead at (220, 0) with radius 2.0
    env.add_obstacle(Obstacle(position=(220.0, 0.0), radius=2.0))
    _, distances = sensor_array.sense(env, vehicle)

    # Index 0 (+pi) and 11 (-pi) both point backward along centerline -> out of range -> 120.0
    assert math.isclose(distances[0], 120.0, rel_tol=1e-6)
    assert math.isclose(distances[11], 120.0, rel_tol=1e-6)
    assert math.isclose(distances[0], distances[11], rel_tol=1e-9)

    # Confirm geometric ray-to-lane-edge intersection distances for every ray
    half_w = 6.0
    for angle, dist in zip(actual_angles, distances):
        sin_a = abs(math.sin(angle))
        if sin_a < 1e-12:
            expected_d = 120.0
        else:
            expected_d = min(half_w / sin_a, 120.0)
        assert math.isclose(dist, expected_d, abs_tol=1e-4), (
            f"Angle {angle:.4f}: expected {expected_d:.4f}, got {dist:.4f}"
        )

    # Confirm sensor readings (120.0) exceed CarlosGymEnv.observation_space.high (100.0)
    gym_env = CarlosGymEnv(seed=0)
    assert float(gym_env.observation_space.high[0]) == 100.0
    gym_env.close()


def _check_tunneling_hit_rate(speed_mph: float, obs_radius: float, n_phases: int = 100) -> tuple[float, float]:
    """Return (hit_rate_across_phases, step_displacement_ft) for head-on small obstacle."""
    step_dx_ft = speed_mph * (5280.0 / 3600.0) * 0.1
    sim, env, _, vehicle, _ = make_straight_sim(lane_width=20.0, length=600.0)
    env.add_obstacle(Obstacle(position=(300.0, 0.0), radius=obs_radius))
    start_x = 300.0 - max(1.5 * step_dx_ft, obs_radius + 3.0)
    hits = 0
    for p in range(n_phases):
        phase_offset = (p / n_phases) * max(step_dx_ft, 1e-6)
        obs_x = 300.0 + phase_offset
        env.obstacles[0] = Obstacle(position=(obs_x, 0.0), radius=obs_radius)
        vehicle.vehicle_setup(center_point=Point(start_x, 0.0), heading=0.0, speed_mph=speed_mph)
        sim.reset_sim_status()
        sim._collision = False

        collided = False
        for _ in range(25):
            # Identical physics + collision check as sim_step_rl without redundant raycasting
            vehicle.update_position(0.0, 0.0, sim.dt)
            if sim.check_collision_with_obstacles():
                collided = True
                break
            if vehicle.center_point.x > obs_x + obs_radius + 3.0:
                break
        if collided:
            hits += 1
    return hits / n_phases, step_dx_ft


def test_a3_2_collision_tunneling_threshold():
    # Vehicle has no .radius attribute; SimulationRL defaults to 2.0 ft
    v = Vehicle()
    assert not hasattr(v, "radius")

    # Direct full-API (sim_step_rl) tunneling demonstration at 100 mph (step_dx = 14.67 ft)
    sim, env, _, vehicle, _ = make_straight_sim(lane_width=20.0, length=600.0)
    obs_x = 207.33
    env.add_obstacle(Obstacle(position=(obs_x, 0.0), radius=0.5))
    vehicle.vehicle_setup(center_point=Point(200.0, 0.0), heading=0.0, speed_mph=100.0)
    sim.reset_sim_status()
    sim.sim_step_rl((0.0, 0.0))
    assert 200.0 < obs_x < vehicle.center_point.x
    assert sim._collision is False

    # For obs_radius=0.5 ft, combined radius = 2.5 ft (chord diameter = 5.0 ft).
    # At dt=0.1s, step_dx > 5.0 ft happens above 50.0 fps = 34.0909 mph.
    rate_30, dx_30 = _check_tunneling_hit_rate(30.0, obs_radius=0.5)
    rate_35, dx_35 = _check_tunneling_hit_rate(35.0, obs_radius=0.5)
    rate_75, dx_75 = _check_tunneling_hit_rate(75.0, obs_radius=0.5)
    rate_150, dx_150 = _check_tunneling_hit_rate(150.0, obs_radius=0.5)

    assert dx_30 < 5.0 and rate_30 == 1.0
    assert dx_35 > 5.0 and rate_35 < 1.0
    assert rate_75 < 0.5
    assert rate_150 < 0.25 and dx_150 > 20.0


def test_a3_3_lane_boundary_in_lane_and_safety_margin():
    # Straight lane: width = 12.0 -> half-width = 6.0
    sim, env, lane, vehicle, _ = make_straight_sim(lane_width=12.0, length=500.0)
    gym_env = CarlosGymEnv(seed=0, lane_width_ft=12.0)

    # Check straight-lane boundary consistency
    for y_val, expected_in_lane in [(0.0, True), (5.99, True), (6.0, True), (6.01, False), (-6.01, False)]:
        pt = Point(250.0, y_val)
        in_lane = bool(env.point_in_lane(pt))
        assert in_lane == expected_in_lane, f"y={y_val}: expected {expected_in_lane}, got {in_lane}"

    # Check CarlosGymEnv safety_margin sign vs in_lane on curved track
    for idx in range(0, len(gym_env.lane.center_line) - 1, 25):
        c_pt = gym_env.lane.center_line[idx]
        l_pt = gym_env.lane.left_edge[idx]
        # Inside just inside edge (90% of half-width) vs outside (110% of half-width)
        vec_x, vec_y = l_pt.x - c_pt.x, l_pt.y - c_pt.y
        for scale in [0.0, 0.9, 1.1]:
            test_pt = Point(c_pt.x + scale * vec_x, c_pt.y + scale * vec_y)
            in_lane = gym_env.environment.point_in_lane(test_pt)
            margin = gym_env.calculate_safety_margin((test_pt.x, test_pt.y), in_lane=in_lane)
            if in_lane:
                assert margin >= 0.0
            else:
                assert margin <= 0.0
    gym_env.close()


def test_a3_4_speed_dynamics_no_braking_and_150mph_cap():
    env = CarlosGymEnv(seed=0)
    env.reset(seed=0)
    # Force deterministic starting speed 25.0 mph
    env.vehicle.speed_fps = env.vehicle.mph_to_fps(25.0)
    init_speed = env.vehicle.speed_mph

    # Action space has no negative throttle (no braking)
    assert float(env.action_space.low[1]) == 0.0

    # Even with 0.0 throttle, speed does not decay
    for _ in range(20):
        env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert math.isclose(env.vehicle.speed_mph, init_speed, abs_tol=1e-9)

    # With full throttle (1.0 -> acceleration_mph2=20.0 -> 0.008148 fps^2),
    # 200 steps increases speed by only ~0.111 mph (cannot reach 150 mph from 25 mph)
    env.vehicle.speed_fps = env.vehicle.mph_to_fps(25.0)
    for _ in range(200):
        env.sim.sim_step_rl((0.0, 20.0))
    speed_gain_200 = env.vehicle.speed_mph - 25.0
    assert 0.10 < speed_gain_200 < 0.12

    # When starting near 150 mph, speed caps at 150.0 mph
    env.vehicle.speed_fps = env.vehicle.mph_to_fps(149.99)
    for _ in range(50):
        env.sim.sim_step_rl((0.0, 20.0))
    assert math.isclose(env.vehicle.speed_mph, 150.0, abs_tol=1e-6)
    env.close()


def test_a3_5_stopping_condition_threshold():
    env = CarlosGymEnv(seed=0)
    env.reset(seed=0)

    # Positive tiny speed is still considered in_motion=True
    env.vehicle.speed_fps = env.vehicle.mph_to_fps(1e-5)
    _, _, terminated_tiny, _, info_tiny = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert bool(info_tiny["in_motion"]) is True

    # Exact 0.0 mph triggers in_motion=False -> terminal_event == 'stopped'
    env.reset(seed=0)
    env.vehicle.speed_fps = 0.0
    _, _, terminated_zero, _, info_zero = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert bool(info_zero["in_motion"]) is False
    assert bool(terminated_zero) is True
    assert info_zero["terminal_event"] == "stopped"
    env.close()
