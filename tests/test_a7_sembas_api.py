import socket
import struct
import threading
import pytest
import torch
from stable_baselines3 import PPO

from rlagent.carlos_gym_env import CarlosGymEnv
from src import sembas_api


def _start_mock_server(handler_fn):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 2000))
    srv.listen(1)

    result = {}

    def _serve():
        conn, addr = srv.accept()
        try:
            handler_fn(conn, result)
        finally:
            conn.close()
            srv.close()

    th = threading.Thread(target=_serve, daemon=True)
    th.start()
    return th, result


def test_a7_1_handshake_and_roundtrip_with_mock_server():
    scenarios = [
        (12.0, 4.0, 25.0),
        (10.0, 8.0, 50.0),
    ]

    def server_handler(conn, res):
        raw_ndim = conn.recv(8)
        (ndim,) = struct.unpack("!q", raw_ndim)
        res["ndim"] = ndim
        conn.sendall(b"OK\n")

        responses = []
        for sc in scenarios:
            conn.sendall(struct.pack(f"{ndim}d", *sc))
            resp_byte = conn.recv(1)
            responses.append(bool(int.from_bytes(resp_byte, byteorder="big")))
        res["responses"] = responses

    th, res = _start_mock_server(server_handler)
    client = sembas_api.setup_socket(ndim=3, fail_on_refuse=True)
    received = []
    try:
        for expected_cls in [True, False]:
            t = sembas_api.receive_request(client, ndim=3)
            assert isinstance(t, torch.Tensor)
            assert t.shape == (3,)
            received.append(t.tolist())
            sembas_api.send_response(client, expected_cls)
    finally:
        client.close()
    th.join(timeout=5.0)

    assert res["ndim"] == 3
    assert received == [list(s) for s in scenarios]
    assert res["responses"] == [True, False]


def test_a7_2_invalid_ndim_raises_exception():
    def server_handler(conn, res):
        raw_ndim = conn.recv(8)
        (res["ndim"],) = struct.unpack("!q", raw_ndim)
        conn.sendall(b"ERR\n")

    th, res = _start_mock_server(server_handler)
    with pytest.raises(Exception, match="Invalid number of dimensions"):
        sembas_api.setup_socket(ndim=99, fail_on_refuse=True)
    th.join(timeout=5.0)
    assert res["ndim"] == 99


def test_a7_3_end_to_end_carlos_eval_over_mock_sembas():
    scenario = (12.0, 4.0)  # (lane_width_ft, num_obstacles)

    def server_handler(conn, res):
        (ndim,) = struct.unpack("!q", conn.recv(8))
        conn.sendall(b"OK\n")
        conn.sendall(struct.pack(f"{ndim}d", *scenario))
        res["cls"] = bool(int.from_bytes(conn.recv(1), byteorder="big"))

    th, res = _start_mock_server(server_handler)
    client = sembas_api.setup_socket(ndim=2, fail_on_refuse=True)
    try:
        params = sembas_api.receive_request(client, ndim=2)
        lw, n_obs = float(params[0].item()), int(round(params[1].item()))
        env = CarlosGymEnv(seed=0, lane_width_ft=lw, num_obstacles=n_obs)
        model = PPO.load("ppo_carlos_agent_Stage3_Hard.zip", device="cpu")
        obs, _ = env.reset(seed=0)
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
        passed = bool(truncated and not terminated)
        env.close()
        sembas_api.send_response(client, passed)
    finally:
        client.close()
    th.join(timeout=10.0)
    assert res["cls"] is False
