"""End-to-end closed-loop WebSocket + Viser + Playground UI acceptance tests."""

from __future__ import annotations

import asyncio
import io
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import msgpack
import numpy as np
import pytest
import websockets
from PIL import Image

from g1_ora.adapters.galbot_g1_sim import GalbotG1SimStation
from g1_ora.kinematics.frame_align import rotmat_to_rot6d
from g1_ora.kinematics.ik_7dof import G1_HOME_LOW_Q16, G1_HOME_Q16, LOW_LEG_Q, q16_to_q14

REPO_ROOT = Path(__file__).resolve().parents[1]
ORA_ROOT = REPO_ROOT / "Ora"
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
STATION_SCRIPT = REPO_ROOT / "scripts" / "run_g1_station.py"
PLAYGROUND_SCRIPT = REPO_ROOT / "scripts" / "run_companion_playground.sh"


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _nd(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a)
    return {
        "__ndarray__": True,
        "data": a.tobytes(),
        "dtype": a.dtype.str,
        "shape": list(a.shape),
    }


def _from_nd(m: dict) -> np.ndarray:
    return np.frombuffer(m["data"], dtype=np.dtype(m["dtype"])).reshape(m["shape"])


def _rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _terminate_process(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5.0)


def _http_get(url: str, timeout: float = 15.0) -> tuple[int, bytes]:
    deadline = time.monotonic() + timeout
    last_exc: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                return int(resp.status), resp.read()
        except Exception as exc:
            last_exc = exc
            time.sleep(0.1)
    raise AssertionError(f"HTTP GET {url} failed before timeout: {last_exc}")


async def _recv_reply(ws, req_id: int, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Timed out waiting for reply id={req_id}")
        raw = await asyncio.wait_for(ws.recv(), timeout=rem)
        msg = msgpack.unpackb(raw)
        if msg.get("type") == "reply" and msg.get("id") == req_id:
            return msg


async def _recv_type(ws, msg_type: str, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Timed out waiting for message type={msg_type}")
        raw = await asyncio.wait_for(ws.recv(), timeout=rem)
        msg = msgpack.unpackb(raw)
        if msg.get("type") == msg_type:
            return msg


async def _run_ws_closed_loop(ws_port: int, viser_port: int) -> None:
    url = f"ws://127.0.0.1:{ws_port}"
    async with websockets.connect(url, max_size=None, compression=None) as ws:
        # 1. station_hello handshake (station_server may push initial 'fault' status concurrently)
        hello = await _recv_type(ws, "station_hello", timeout=15.0)
        assert hello["type"] == "station_hello"
        assert hello["state_dim"] == 20
        assert hello["preset"] == "real"
        assert hello["sim_clock"] == "lockstep"
        assert hello["sim_clocks"] == ["lockstep", "realtime"]
        assert hello["view_port"] == viser_port
        shapes = [c["shape"] for c in hello["cameras"]]
        assert shapes == [[540, 960, 3], [360, 640, 3], [360, 640, 3]]
        assert hello["fault"]["held"] is False

        # 2. capture (raw uint8 RGB arrays + state float32[20] + q float32[14])
        await ws.send(msgpack.packb({"type": "capture", "id": 1, "quality": 0}))
        cap0 = await _recv_reply(ws, 1)
        assert "error" not in cap0, cap0.get("error")
        assert cap0["shapes"] == [[540, 960, 3], [360, 640, 3], [360, 640, 3]]
        imgs0 = [_from_nd(im) for im in cap0["images"]]
        for im, exp_shape in zip(imgs0, [(540, 960, 3), (360, 640, 3), (360, 640, 3)]):
            assert im.dtype == np.uint8
            assert im.shape == exp_shape
            assert float(np.std(im)) > 5.0

        state0 = _from_nd(cap0["state"])
        q0 = _from_nd(cap0["q"])
        assert state0.dtype == np.float32 and state0.shape == (20,) and np.all(np.isfinite(state0))
        assert q0.dtype == np.float32 and q0.shape == (14,) and np.all(np.isfinite(q0))

        # 3. views / frames (JPEG-encoded renders from all 3 cameras)
        await ws.send(msgpack.packb({"type": "frames", "id": 2, "quality": 85}))
        frm = await _recv_reply(ws, 2)
        assert "error" not in frm, frm.get("error")
        assert frm["shapes"] == [[540, 960, 3], [360, 640, 3], [360, 640, 3]]
        assert len(frm["images"]) == 3
        for jpeg_bytes, (h, w, c) in zip(frm["images"], frm["shapes"]):
            decoded = np.asarray(Image.open(io.BytesIO(jpeg_bytes)).convert("RGB"), dtype=np.uint8)
            assert decoded.shape == (h, w, c)
            assert float(np.std(decoded)) > 5.0

        # 4. Execute multi-chunk (5, 20) REL_EEF_ROT6D action sequence
        # Chunk 1: translate left/right TCPs + rotate + close grippers
        d_left_1 = np.array([0.030, -0.020, -0.030], dtype=np.float64)
        d_right_1 = np.array([0.020, 0.020, -0.025], dtype=np.float64)
        chunk1 = np.zeros((5, 20), dtype=np.float32)
        for k in range(5):
            frac = (k + 1) / 5.0
            chunk1[k, 0:3] = (frac * d_left_1).astype(np.float32)
            chunk1[k, 3:9] = rotmat_to_rot6d(_rot_z(0.06 * frac)).astype(np.float32)
            chunk1[k, 9] = np.float32(0.8 * frac)
            chunk1[k, 10:13] = (frac * d_right_1).astype(np.float32)
            chunk1[k, 13:19] = rotmat_to_rot6d(_rot_z(-0.05 * frac)).astype(np.float32)
            chunk1[k, 19] = np.float32(0.7 * frac)

        await ws.send(
            msgpack.packb(
                {
                    "type": "execute",
                    "id": 3,
                    "actions": _nd(chunk1),
                    "speed": 1.0,
                    "capture": 0,
                }
            )
        )
        ex1 = await _recv_reply(ws, 3, timeout=30.0)
        assert "error" not in ex1, ex1.get("error")
        state1 = _from_nd(ex1["state"])
        q1 = _from_nd(ex1["q"])
        assert np.all(np.isfinite(state1))
        assert np.all(np.isfinite(q1))
        assert ex1["timing"]["max_pos_err_m"] < 5e-3
        assert ex1["timing"]["max_rot_err_rad"] < 5e-2
        assert ex1["exec_metrics"]["faults"] == 0
        assert "red_block_in_tray" in ex1["exec_metrics"]
        assert "red_block_z_above_table_m" in ex1["exec_metrics"]
        assert "stalls" in ex1["exec_metrics"]
        assert "stall_s" in ex1["exec_metrics"]

        # Verify TCP moved in commanded world direction and grippers closed
        disp_l1 = state1[0:3] - state0[0:3]
        disp_r1 = state1[10:13] - state0[10:13]
        assert np.dot(disp_l1, d_left_1) > 0.0
        assert np.dot(disp_r1, d_right_1) > 0.0
        assert np.linalg.norm(disp_l1 - d_left_1) < 0.020
        assert np.linalg.norm(disp_r1 - d_right_1) < 0.020
        assert q1[6] > q0[6] + 0.20 and q1[13] > q0[13] + 0.20

        # Chunk 2: move further + open grippers back
        d_left_2 = np.array([0.020, 0.015, 0.020], dtype=np.float64)
        d_right_2 = np.array([0.015, -0.015, 0.020], dtype=np.float64)
        chunk2 = np.zeros((5, 20), dtype=np.float32)
        for k in range(5):
            frac = (k + 1) / 5.0
            chunk2[k, 0:3] = (frac * d_left_2).astype(np.float32)
            chunk2[k, 3:9] = rotmat_to_rot6d(_rot_z(-0.04 * frac)).astype(np.float32)
            chunk2[k, 9] = np.float32(0.0)
            chunk2[k, 10:13] = (frac * d_right_2).astype(np.float32)
            chunk2[k, 13:19] = rotmat_to_rot6d(_rot_z(0.04 * frac)).astype(np.float32)
            chunk2[k, 19] = np.float32(0.0)

        await ws.send(
            msgpack.packb(
                {
                    "type": "execute",
                    "id": 4,
                    "actions": _nd(chunk2),
                    "speed": 1.0,
                    "capture": 0,
                }
            )
        )
        ex2 = await _recv_reply(ws, 4, timeout=30.0)
        assert "error" not in ex2, ex2.get("error")
        state2 = _from_nd(ex2["state"])
        q2 = _from_nd(ex2["q"])
        assert np.all(np.isfinite(state2))
        assert np.all(np.isfinite(q2))
        assert ex2["timing"]["max_pos_err_m"] < 5e-3
        assert ex2["timing"]["max_rot_err_rad"] < 5e-2
        assert ex2["exec_metrics"]["faults"] == 0

        disp_l2 = state2[0:3] - state1[0:3]
        disp_r2 = state2[10:13] - state1[10:13]
        assert np.dot(disp_l2, d_left_2) > 0.0
        assert np.dot(disp_r2, d_right_2) > 0.0
        assert q2[6] < q1[6] - 0.10 and q2[13] < q1[13] - 0.10

        # 5. home()
        await ws.send(msgpack.packb({"type": "home", "id": 5, "speed": 1.0}))
        hm = await _recv_reply(ws, 5, timeout=30.0)
        assert "error" not in hm, hm.get("error")
        q_home = _from_nd(hm["q"])
        assert np.all(np.isfinite(q_home))
        np.testing.assert_allclose(q_home, q16_to_q14(G1_HOME_Q16), atol=0.05)

        # 6. reset()
        await ws.send(msgpack.packb({"type": "reset", "id": 6, "seed": 7}))
        rst = await _recv_reply(ws, 6, timeout=30.0)
        assert "error" not in rst, rst.get("error")
        assert rst["seed"] == 7
        q_rst = _from_nd(rst["q"])
        assert q_rst.shape == (14,) and np.all(np.isfinite(q_rst))
        np.testing.assert_allclose(q_rst, q16_to_q14(G1_HOME_Q16), atol=0.05)


def test_upstream_ora_repo_clean() -> None:
    res = subprocess.run(
        ["git", "-C", str(ORA_ROOT), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == "", f"Ora repo has modifications:\n{res.stdout}"


def test_station_e2e_closed_loop_viser_and_playground() -> None:
    ws_port = _free_tcp_port()
    viser_port = _free_tcp_port()
    playground_port = _free_tcp_port()

    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    env["PYTHONPATH"] = f"{ORA_ROOT}:{REPO_ROOT}"

    station_proc: subprocess.Popen | None = None
    playground_proc: subprocess.Popen | None = None
    try:
        station_proc = subprocess.Popen(
            [
                str(VENV_PYTHON),
                str(STATION_SCRIPT),
                "--station-adapter",
                "galbot_g1_sim",
                "--host",
                "127.0.0.1",
                "--port",
                str(ws_port),
                "--view-port",
                str(viser_port),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

        # Wait for STATION_READY on stdout
        assert station_proc.stdout is not None
        ready_line = ""
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            if station_proc.poll() is not None:
                rem = station_proc.stdout.read()
                raise AssertionError(f"Station exited prematurely ({station_proc.returncode}): {ready_line}\n{rem}")
            line = station_proc.stdout.readline()
            if line:
                ready_line += line
                if "STATION_READY" in line:
                    break
        else:
            raise AssertionError(f"Timed out waiting for STATION_READY. Output:\n{ready_line}")

        # Verify Viser serves HTTP 200 on /
        v_status, v_body = _http_get(f"http://127.0.0.1:{viser_port}/")
        assert v_status == 200
        assert b"<head>" in v_body

        # Closed-loop WebSocket verification
        asyncio.run(_run_ws_closed_loop(ws_port, viser_port))

        # Launch Playground Web UI briefly against our ephemeral station & viser ports
        playground_proc = subprocess.Popen(
            [
                str(PLAYGROUND_SCRIPT),
                "--station",
                f"ws://127.0.0.1:{ws_port}",
                "--view-port",
                str(viser_port),
                "--host",
                "127.0.0.1",
                "--port",
                str(playground_port),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

        pg_status, pg_body = _http_get(f"http://127.0.0.1:{playground_port}/", timeout=20.0)
        assert pg_status == 200
        assert b"<html" in pg_body.lower()

        cfg_status, cfg_body = _http_get(f"http://127.0.0.1:{playground_port}/api/config", timeout=10.0)
        assert cfg_status == 200
        cfg = json.loads(cfg_body.decode("utf-8"))
        assert isinstance(cfg, dict)
        assert len(cfg.get("models", [])) >= 1
    finally:
        _terminate_process(playground_proc)
        _terminate_process(station_proc)


def _make_small_chunk(dx_l: float, dx_r: float, horizon: int = 5) -> np.ndarray:
    chunk = np.zeros((horizon, 20), dtype=np.float32)
    eye6 = rotmat_to_rot6d(np.eye(3, dtype=np.float64)).astype(np.float32)
    for k in range(horizon):
        frac = (k + 1) / float(horizon)
        chunk[k, 0] = np.float32(dx_l * frac)
        chunk[k, 3:9] = eye6
        chunk[k, 10] = np.float32(dx_r * frac)
        chunk[k, 13:19] = eye6
    return chunk


def test_lockstep_stall_drain_and_presets() -> None:
    station = GalbotG1SimStation(seed=0, view=False)
    try:
        desc = station.describe()
        assert desc["sim_clock"] == "lockstep"
        assert desc["sim_clocks"] == ["lockstep", "realtime"]
        for key in ("stalls", "stall_s", "red_block_in_tray", "red_block_z_above_table_m"):
            assert key in station.metrics
        assert isinstance(station.metrics["red_block_in_tray"], bool)
        assert np.isfinite(station.metrics["red_block_z_above_table_m"])
        assert station.underflows == 0

        # Capture populates anchor20 needed by submit().
        station.capture()

        # Submit chunk 1 with lookahead=True and delay chunk 2 by 0.5 s while stalled.
        chunk1 = _make_small_chunk(0.015, 0.015, horizon=5)
        chunk2 = _make_small_chunk(0.010, -0.010, horizon=5)
        job1 = station.submit(chunk1, speed=1.0, lookahead=True)

        deadline = time.monotonic() + 3.0
        while station.stalls < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert station.stalls >= 1, f"Expected lockstep stall waiting for chunk 2 (metrics={station.metrics})"
        sim_time_at_stall = float(station.metrics["sim_time_s"])

        # Delay chunk 2 by 0.5 s: physics clock stays frozen and underflows remain 0.
        time.sleep(0.5)
        assert float(station.metrics["sim_time_s"]) == sim_time_at_stall
        assert station.stalls >= 1
        assert station.stall_s > 0.1
        assert station.underflows == 0

        # Submit delayed chunk 2: chunk 1 connects with zero underflows.
        job2 = station.submit(chunk2, speed=1.0, lookahead=True)
        m1 = job1.done.result(timeout=5.0)
        assert m1["faults"] == 0
        assert m1["underflows"] == 0
        assert m1["stalls"] >= 1
        assert m1["stall_s"] > 0.1

        # Wait until chunk 2 reaches its own gate==2 stall, still with 0 underflows.
        deadline2 = time.monotonic() + 2.0
        while station.stalls < 2 and time.monotonic() < deadline2:
            time.sleep(0.01)
        assert station.stalls >= 2, f"Expected chunk 2 lockstep stall (metrics={station.metrics})"
        assert station.underflows == 0

        # drain() clears lookahead so the last chunk finishes cleanly without stalling forever.
        station.drain()
        m2 = job2.done.result(timeout=5.0)
        assert m2["faults"] == 0

        # Switch presets between realtime and lockstep cleanly.
        d_rt = station.set_preset("real", "realtime")
        assert d_rt["sim_clock"] == "realtime"
        assert d_rt["sim_clocks"] == ["lockstep", "realtime"]
        assert station.rt is True

        d_ls = station.set_preset("real", "lockstep")
        assert d_ls["sim_clock"] == "lockstep"
        assert station.rt is False

        d_rst = station.reset(seed=2)
        assert d_rst["sim_clock"] == "lockstep"
        assert station.stalls == 0
        assert station.stall_s == 0.0
        assert station.underflows == 0
        assert station.metrics["stalls"] == 0
        assert station.metrics["stall_s"] == 0.0
    finally:
        station.close()


def test_leg_profile_low_and_wrist_tilt() -> None:
    st_low = GalbotG1SimStation(seed=0, view=False, leg_profile="low", wrist_tilt_deg=0.0)
    st_tilt = GalbotG1SimStation(seed=0, view=False, leg_profile="low", wrist_tilt_deg=12.0)
    try:
        np.testing.assert_allclose(st_low.leg_q, LOW_LEG_Q, atol=1e-9)
        np.testing.assert_allclose(st_low.joints(), q16_to_q14(G1_HOME_LOW_Q16), atol=0.05)
        assert st_low.wrist_tilt_deg == 0.0
        assert st_tilt.wrist_tilt_deg == 12.0

        # Compare wrist camera optical look axis (-Z column of cam_xmat) in world frame.
        import mujoco

        with st_low.lock:
            mujoco.mj_forward(st_low.model, st_low.data)
            looks0 = {
                cam_name: -st_low.data.cam_xmat[
                    mujoco.mj_name2id(st_low.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
                ]
                .reshape(3, 3)[:, 2]
                .copy()
                for cam_name in ("left_wrist", "right_wrist")
            }
        with st_tilt.lock:
            mujoco.mj_forward(st_tilt.model, st_tilt.data)
            looks1 = {
                cam_name: -st_tilt.data.cam_xmat[
                    mujoco.mj_name2id(st_tilt.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
                ]
                .reshape(3, 3)[:, 2]
                .copy()
                for cam_name in ("left_wrist", "right_wrist")
            }
        for cam_name in ("left_wrist", "right_wrist"):
            look0, look1 = looks0[cam_name], looks1[cam_name]
            assert look1[2] < look0[2] - 0.05, f"{cam_name} did not tilt downward: {look0} -> {look1}"

        cap = st_tilt.capture()
        assert len(cap["images"]) == 3
        for key in ("red_block_in_tray", "red_block_z_above_table_m"):
            assert key in cap["metrics"]
    finally:
        st_tilt.close()
        st_low.close()


def test_run_g1_station_cli_defaults() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_g1_station", STATION_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    args = mod.parse_args([])
    assert args.sim_clock == "lockstep"
    assert args.leg_profile == "raised"
    assert args.wrist_tilt_deg == 0.0

    args2 = mod.parse_args(["--sim-clock", "realtime", "--leg-profile", "low", "--wrist-tilt-deg", "12.5"])
    assert args2.sim_clock == "realtime"
    assert args2.leg_profile == "low"
    assert args2.wrist_tilt_deg == 12.5
