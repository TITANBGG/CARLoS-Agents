# Phase A7 — `sembas_api.py` Socket Protocol Documentation

## 1. Source Status
- `src/sembas_api.py` is present in both `AkbasLab/CARLoS-Agents` and `AkbasLab/SEMBAS-RL` (functionally identical; `SEMBAS-RL` includes two extra docstrings).
- Neither repository currently imports or calls `sembas_api.py`, and the SEMBAS server executable is not included in either repository.

## 2. Wire Protocol Specification
- **Transport:** TCP (`AF_INET`, `SOCK_STREAM`), hardcoded endpoint `127.0.0.1:2000`.
- **Connection retry (`wait_until_open`):** Retries up to `max_attempts=10` every `0.1 s` (~`1 s` total) with a bare `except:` block.
- **Handshake (`setup_socket(ndim, fail_on_refuse=False)`):**
  1. Client sends `ndim` as an **8-byte big-endian signed 64-bit integer** (`struct.pack("!q", ndim)`).
  2. Server responds with UTF-8 `"OK\n"`. Any other payload raises `Exception("Invalid number of dimensions?")` and closes the socket.
- **Scenario Request (`receive_request(client, ndim)`):**
  - Server sends `ndim * 8` bytes representing `ndim` IEEE-754 `float64` values (`struct.unpack(f"{ndim}d", data)`).
  - Client returns `torch.tensor(...)` of shape `(ndim,)`.
- **Classification Response (`send_response(client, cls: bool)`):**
  - Client sends `1` byte (`b"\x01"` for `True` / pass, `b"\x00"` for `False` / fail) via `int(cls).to_bytes(1, byteorder="big")`.

## 3. Protocol Caveats Observed in Code
1. **Endianness asymmetry:** The handshake uses network/big-endian (`"!q"`), whereas `receive_request` uses native host endianness (`f"{ndim}d"` without `"!"` or `"<"`/`">"`), assuming the SEMBAS server shares host endianness (little-endian on x86/Windows).
2. **Single-`recv` assumption:** `receive_request` calls `client.recv(ndim * 8)` once instead of looping until `ndim * 8` bytes arrive; partial TCP reads for large `ndim` would raise `struct.error`.
3. **Hardcoded host/port:** `("127.0.0.1", 2000)` is hardcoded in both `wait_until_open` and `setup_socket` (no host/port parameters).

## 4. Mock Server Verification (`tests/test_a7_sembas_api.py`, `scripts/run_a7_sembas_mock.py`)
- Verified handshake (`ndim=3`, `"OK\n"`), invalid dimension rejection (`"ERR\n"`), `float64` tensor unpacking, `1`-byte boolean responses, and end-to-end `CarlosGymEnv` + `PPO_Stage3_Hard` rollout evaluation over the mock TCP loop (`results/a7_sembas_mock.csv`).
