#!/usr/bin/env python3
"""PC-side TM01 -> embosa_ws_bridge -> HPU galbot_sdk teleop bridge (default --dry-run).

Modes:
  --inspect <seconds>  Connect to ws://127.0.0.1:10900 & :10800, decode and summarize
                       live TM01 buttons, axes, and master arm joint keys, then exit.
  (default --dry-run)  Stream live TM01 inputs through Tm01Mapper and print planned
                       commands without sending any motion RPCs.
  --execute            Forward rate-limited commands to hpu_teleop_daemon.py over TCP.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import websockets  # noqa: E402

from g1_ora.teleop.tm01_codec import (  # noqa: E402
    MAX_SPEED_HARD_CAP,
    Tm01Mapper,
    decode_ws_envelope,
)


def _parse_tcp_url(url: str) -> tuple[str, int]:
    cleaned = url.strip()
    if cleaned.startswith("tcp://"):
        cleaned = cleaned[6:]
    host, _, port_s = cleaned.rpartition(":")
    if not host or not port_s:
        raise ValueError(f"Invalid HPU teleop URL {url!r} (expected tcp://host:port)")
    return host, int(port_s)


class _TcpJsonClient:
    def __init__(self, url: str, timeout_s: float = 2.0) -> None:
        host, port = _parse_tcp_url(url)
        self._sock = socket.create_connection((host, port), timeout=timeout_s)
        self._sock.settimeout(timeout_s)
        self._buf = b""

    def call(self, req: Dict[str, Any]) -> Dict[str, Any]:
        self._sock.sendall((json.dumps(req) + "\n").encode("utf-8"))
        while b"\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("HPU teleop daemon closed connection")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return json.loads(line.decode("utf-8"))

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass


async def _run_inspect(joy_url: str, sensor_url: str, seconds: float) -> int:
    joy_count = 0
    states_count = 0
    sensor_count = 0
    btn_last: Dict[str, int] = {}
    axis_min: Dict[str, float] = {}
    axis_max: Dict[str, float] = {}
    axis_last: Dict[str, float] = {}
    sensor_last: Dict[str, Dict[str, Any]] = {}
    raw_topics: Dict[str, int] = {}
    deadline = time.monotonic() + max(0.5, float(seconds))

    async def _consume(url: str) -> None:
        nonlocal joy_count, states_count, sensor_count
        while time.monotonic() < deadline:
            try:
                async with websockets.connect(url, max_size=None) as ws:
                    while time.monotonic() < deadline:
                        rem = max(0.05, deadline - time.monotonic())
                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=rem)
                        except asyncio.TimeoutError:
                            break
                        if not isinstance(msg, str):
                            raw_topics["<binary>"] = raw_topics.get("<binary>", 0) + 1
                            continue
                        env = decode_ws_envelope(msg)
                        if env is None:
                            continue
                        topic = env["topic"]
                        raw_topics[topic] = raw_topics.get(topic, 0) + 1
                        if env["kind"] == "joy":
                            if topic.endswith("/states"):
                                states_count += 1
                            else:
                                joy_count += 1
                                p = env["payload"]
                                btn_last.update(p["buttons"])
                                for k, v in p["axes"].items():
                                    fv = float(v)
                                    axis_last[k] = fv
                                    axis_min[k] = fv if k not in axis_min else min(axis_min[k], fv)
                                    axis_max[k] = fv if k not in axis_max else max(axis_max[k], fv)
                        elif env["kind"] == "sensor":
                            sensor_count += 1
                            sensor_last.update(env["payload"])
            except Exception as exc:
                raw_topics[f"<err:{url}>"] = raw_topics.get(f"<err:{url}>", 0) + 1
                print(f"[inspect] {url} reconnect ({exc})", flush=True)
                await asyncio.sleep(0.25)

    await asyncio.gather(_consume(joy_url), _consume(sensor_url))

    summary = {
        "duration_s": round(float(seconds), 2),
        "topic_counts": raw_topics,
        "joy_count": joy_count,
        "states_count": states_count,
        "sensor_count": sensor_count,
        "button_count": len(btn_last),
        "buttons": btn_last,
        "axes_last": {k: round(v, 4) for k, v in axis_last.items()},
        "axes_min": {k: round(v, 4) for k, v in axis_min.items()},
        "axes_max": {k: round(v, 4) for k, v in axis_max.items()},
        "sensor_groups": {
            k: {
                "names": v["names"],
                "positions": [round(float(x), 4) for x in v["positions"]],
            }
            for k, v in sensor_last.items()
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0 if (joy_count > 0 or sensor_count > 0) else 1


def _extract_arm(sensor: Dict[str, Dict[str, Any]], key: str) -> Optional[List[float]]:
    grp = sensor.get(key)
    if not grp:
        return None
    pos = grp.get("positions") or []
    return [float(x) for x in pos[:7]] if len(pos) >= 7 else None


async def _run_bridge(args: argparse.Namespace) -> int:
    execute = bool(args.execute)
    max_speed = float(args.max_speed)
    if max_speed <= 0.0 or max_speed > MAX_SPEED_HARD_CAP + 1e-12:
        print(f"[ERROR] --max-speed must be in (0, {MAX_SPEED_HARD_CAP:.2f}] rad/s", file=sys.stderr)
        return 2

    tcp_client: Optional[_TcpJsonClient] = None
    init_leg = (0.069, 0.233, 0.165, 0.0, 0.0)
    init_head = (0.0, 0.45)
    init_l = None
    init_r = None

    if execute:
        tcp_client = _TcpJsonClient(args.hpu_teleop_url)
        st_resp = tcp_client.call({"op": "get_state"})
        if not st_resp.get("ok"):
            raise RuntimeError(f"Failed get_state from HPU teleop daemon: {st_resp}")
        st = st_resp["state"]
        init_leg = tuple(st["leg"])
        init_head = tuple(st["head"])
        init_l = list(st["left_arm"])
        init_r = list(st["right_arm"])

    mapper = Tm01Mapper(
        initial_leg=init_leg,
        initial_head=init_head,
        initial_left_arm=init_l,
        initial_right_arm=init_r,
        max_speed_rad_s=max_speed,
        enable_chassis=bool(args.enable_chassis),
    )

    latest_axes: Dict[str, float] = {}
    button_queue: List[Dict[str, int]] = []
    latest_sensor: Dict[str, Dict[str, Any]] = {}
    has_joy = False
    last_joy_rx_s = 0.0
    tm01_connected = True
    calibrated_sticks = False
    prev_estop = False
    chassis_moving = False
    last_warn_s = 0.0
    stop_event = asyncio.Event()

    def _check_rpc(label: str, resp: Dict[str, Any]) -> None:
        if not resp.get("ok"):
            print(f"[tm01] RPC ERROR ({label}): {resp}", flush=True)
            return
        st = str(resp.get("status", ""))
        st_u = st.upper()
        if any(tok in st_u for tok in ("FAIL", "ERROR", "TIMEOUT")):
            print(f"[tm01] RPC STATUS WARNING ({label}): {resp}", flush=True)

    async def _listen(url: str, kind: str) -> None:
        nonlocal has_joy, last_joy_rx_s, tm01_connected
        while not stop_event.is_set():
            try:
                async with websockets.connect(url, max_size=None) as ws:
                    async for msg in ws:
                        if not isinstance(msg, str):
                            continue
                        env = decode_ws_envelope(msg)
                        if env is None:
                            continue
                        if kind == "joy" and env["kind"] == "joy":
                            payload = env["payload"]
                            if env["topic"].endswith("/states"):
                                btns = payload.get("buttons") or {}
                                if "TeleopDeviceConnection" in btns:
                                    conn_val = int(btns["TeleopDeviceConnection"])
                                    now_conn = conn_val >= 1
                                    if now_conn != tm01_connected:
                                        print(
                                            f"[tm01] TeleopDeviceConnection={conn_val} "
                                            f"({'CONNECTED' if now_conn else 'DISCONNECTED'})",
                                            flush=True,
                                        )
                                    tm01_connected = now_conn
                            else:
                                has_joy = True
                                last_joy_rx_s = time.monotonic()
                                axes = payload.get("axes") or {}
                                if axes:
                                    for k, v in axes.items():
                                        latest_axes[k] = float(v)
                                btns = payload.get("buttons") or {}
                                if btns:
                                    button_queue.append({str(k): int(v) for k, v in btns.items()})
                        elif kind == "sensor" and env["kind"] == "sensor":
                            latest_sensor.update(env["payload"])
            except Exception as exc:
                print(f"[tm01] {kind} ws reconnect: {exc}", flush=True)
                await asyncio.sleep(0.3)

    t1 = asyncio.create_task(_listen(args.joy_url, "joy"))
    t2 = asyncio.create_task(_listen(args.sensor_url, "sensor"))
    period = 1.0 / max(5.0, float(args.rate_hz))
    last_t = time.monotonic()
    last_print = 0.0
    print(
        f"TM01_BRIDGE_READY mode={'execute' if execute else 'dry-run'} "
        f"max_speed={max_speed:.3f} chassis={bool(args.enable_chassis)}",
        flush=True,
    )
    try:
        while True:
            now = time.monotonic()
            dt = now - last_t
            last_t = now
            stale = has_joy and (now - last_joy_rx_s) > 0.5
            if not tm01_connected or stale:
                mapper.lock_arms()
                button_queue.clear()
                if execute and tcp_client is not None:
                    if chassis_moving:
                        _check_rpc("stop_base", tcp_client.call({"op": "stop_base"}))
                        chassis_moving = False
                    resp = tcp_client.call({"op": "heartbeat"})
                    _check_rpc("heartbeat", resp)
                if (now - last_warn_s) > 1.0:
                    last_warn_s = now
                    print("[tm01] PAUSED: TeleopDeviceConnection=0 or stale joy", flush=True)
            elif has_joy:
                if not calibrated_sticks:
                    centers = mapper.calibrate_stick_centers({"axes": latest_axes})
                    calibrated_sticks = True
                    print(f"[tm01] auto-calibrated neutral stick centers: {centers}", flush=True)
                if button_queue:
                    events = list(button_queue)
                    button_queue.clear()
                else:
                    events = [{}]
                dt_each = dt / max(1, len(events))
                left_m = _extract_arm(latest_sensor, "left_arm")
                right_m = _extract_arm(latest_sensor, "right_arm")
                merged_cmds: Dict[str, Any] = {}
                last_res: Optional[Dict[str, Any]] = None
                for ev in events:
                    res = mapper.update(
                        {"buttons": ev, "axes": latest_axes},
                        dt_each,
                        left_master=left_m,
                        right_master=right_m,
                    )
                    last_res = res
                    if res["estop"]:
                        merged_cmds = {}
                        break
                    merged_cmds.update(res["commands"])
                assert last_res is not None
                if last_res["estop"] and not prev_estop:
                    print("[tm01] ESTOP LATCHED", flush=True)
                prev_estop = bool(last_res["estop"])
                cv = last_res["chassis_vel"]
                cv_active = bool(args.enable_chassis) and any(abs(v) > 1e-4 for v in cv)
                if execute and tcp_client is not None:
                    if last_res["estop"]:
                        if chassis_moving:
                            _check_rpc("stop_base", tcp_client.call({"op": "stop_base"}))
                            chassis_moving = False
                        resp = tcp_client.call({"op": "estop"})
                        _check_rpc("estop", resp)
                    else:
                        resp = tcp_client.call({"op": "heartbeat"})
                        _check_rpc("heartbeat", resp)
                        for grp in ("leg", "head", "left_arm", "right_arm"):
                            if grp in merged_cmds:
                                resp = tcp_client.call(
                                    {
                                        "op": "set_joint_positions",
                                        "group": grp,
                                        "positions": merged_cmds[grp],
                                        "speed_rad_s": max_speed,
                                    }
                                )
                                _check_rpc(f"set_joint_positions:{grp}", resp)
                        if "left_gripper_m" in merged_cmds:
                            resp = tcp_client.call(
                                {"op": "set_gripper", "side": "left", "width_m": merged_cmds["left_gripper_m"]}
                            )
                            _check_rpc("set_gripper:left", resp)
                        if "right_gripper_m" in merged_cmds:
                            resp = tcp_client.call(
                                {"op": "set_gripper", "side": "right", "width_m": merged_cmds["right_gripper_m"]}
                            )
                            _check_rpc("set_gripper:right", resp)
                        if cv_active:
                            resp = tcp_client.call(
                                {"op": "set_base_velocity", "vx": cv[0], "vy": cv[1], "wz": cv[2]}
                            )
                            _check_rpc("set_base_velocity", resp)
                            chassis_moving = True
                        elif chassis_moving:
                            resp = tcp_client.call({"op": "stop_base"})
                            _check_rpc("stop_base", resp)
                            chassis_moving = False
                if (merged_cmds or cv_active) and (now - last_print) > 0.25:
                    last_print = now
                    log_cmds = dict(merged_cmds)
                    if cv_active:
                        log_cmds["chassis_vel"] = [round(v, 3) for v in cv]
                    print(
                        f"[{'LIVE' if execute else 'DRY'}] estop={last_res['estop']} "
                        f"arms_unlocked=({last_res['left_arm_unlocked']},{last_res['right_arm_unlocked']}) "
                        f"cmds={json.dumps(log_cmds)}",
                        flush=True,
                    )
            elif execute and tcp_client is not None:
                resp = tcp_client.call({"op": "heartbeat"})
                _check_rpc("heartbeat", resp)
            await asyncio.sleep(period)
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 0
    finally:
        stop_event.set()
        t1.cancel()
        t2.cancel()
        if tcp_client is not None:
            if execute and chassis_moving:
                try:
                    tcp_client.call({"op": "stop_base"})
                except Exception:
                    pass
            tcp_client.close()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--joy-url", default="ws://127.0.0.1:10900")
    p.add_argument("--sensor-url", default="ws://127.0.0.1:10800")
    p.add_argument("--hpu-teleop-url", default="tcp://192.168.1.88:8785")
    p.add_argument("--rate-hz", type=float, default=20.0)
    p.add_argument("--max-speed", type=float, default=0.10, help="Hard cap <= 0.15 rad/s")
    p.add_argument("--enable-chassis", action="store_true", help="Enable chassis velocity commands (default OFF)")
    p.add_argument("--inspect", type=float, default=None, help="Capture & summarize live TM01 packets for N seconds")
    p.add_argument("--execute", action="store_true", help="Send commands to HPU teleop daemon (default dry-run)")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.inspect is not None:
        return asyncio.run(_run_inspect(args.joy_url, args.sensor_url, float(args.inspect)))
    return asyncio.run(_run_bridge(args))


if __name__ == "__main__":
    raise SystemExit(main())
