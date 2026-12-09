import csv
import json
import os
import platform
import socket
import struct
import subprocess
import threading
from datetime import datetime, timezone

import torch
from stable_baselines3 import PPO

from rlagent.carlos_gym_env import CarlosGymEnv
from src import sembas_api


def get_git_info():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    return {"commit": commit, "branch": branch, "dirty": dirty}


def main():
    os.makedirs("results", exist_ok=True)
    git_info = get_git_info()
    scenarios = [
        (12.0, 4.0, 25.0),
        (14.0, 6.0, 35.0),
    ]
    config = {
        "phase": "A7_sembas_mock_integration",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info,
        "host": "127.0.0.1",
        "port": 2000,
        "ndim": 3,
        "scenarios": scenarios,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
    }
    with open("results/a7_sembas_mock_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 2000))
    srv.listen(1)

    server_log = {"ndim": None, "responses": []}

    def _serve():
        conn, _ = srv.accept()
        try:
            (ndim,) = struct.unpack("!q", conn.recv(8))
            server_log["ndim"] = ndim
            conn.sendall(b"OK\n")
            for sc in scenarios:
                conn.sendall(struct.pack(f"{ndim}d", *sc))
                cls = bool(int.from_bytes(conn.recv(1), byteorder="big"))
                server_log["responses"].append(cls)
        finally:
            conn.close()
            srv.close()

    th = threading.Thread(target=_serve, daemon=True)
    th.start()

    rows = []
    model = PPO.load("ppo_carlos_agent_Stage3_Hard.zip", device="cpu")
    client = sembas_api.setup_socket(ndim=3, fail_on_refuse=True)
    try:
        for idx in range(len(scenarios)):
            vec = sembas_api.receive_request(client, ndim=3)
            lw = float(vec[0].item())
            n_obs = int(round(vec[1].item()))
            spd = float(vec[2].item())
            env = CarlosGymEnv(seed=0, lane_width_ft=lw, num_obstacles=n_obs)
            obs, _ = env.reset(seed=0)
            env.vehicle.speed_fps = env.vehicle.mph_to_fps(spd)
            terminated = truncated = False
            steps = 0
            last_info = {}
            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, last_info = env.step(action)
                steps += 1
            passed = bool(truncated and not terminated)
            env.close()
            sembas_api.send_response(client, passed)
            rows.append({
                "git_commit": git_info["commit"],
                "scenario_idx": idx,
                "lane_width_ft": lw,
                "num_obstacles": n_obs,
                "speed_mph": spd,
                "steps": steps,
                "passed_sent": passed,
                "terminal_event": "success" if passed else str(last_info.get("terminal_event")),
            })
    finally:
        client.close()
    th.join(timeout=10.0)

    for i, r in enumerate(rows):
        r["server_received_cls"] = server_log["responses"][i]
        r["server_ndim"] = server_log["ndim"]

    with open("results/a7_sembas_mock.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
