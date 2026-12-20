#!/usr/bin/env python3
"""Companion PC connectivity, protocol-handshake & RTT smoke-test CLI for remote Ora servers.

Verifies both services hosted on Google Colab (or any remote GPU node):
  1. Ora Policy Server (default :18371 via omni_yam.front / :18060 direct serve.py):
       - HTTP/1.1 GET /health -> 200 "ok\\n" (same probe as Ora/ora/playground/server.py _probe)
       - Optional HTTP GET /image_encoding (exposed by omni_yam.front on :18371)
       - WebSocket MsgPack v6 handshake -> server_hello (camera_keys, camera_shapes,
         state_dim, action_space_id, action_horizon, replan_stride, max_context_tokens)
       - RTT statistics (min / median / p95 / max) + Playback Speed recommendation
  2. Ora Voice Worker (ora/playground/voice_worker.py, default :8779):
       - WebSocket-only JSON handshake -> {"type": "hello", "transcribe": ..., "speak": ..., ...}
       - Repeated {"op": "stats"} -> {"type": "stats", ...} WebSocket RTT probes

Works out-of-the-box with both the Companion PC venv (.venv/bin/python, using websockets +
msgpack) AND bare system python3 (pure-stdlib RFC6455 WebSocket + MsgPack fallback).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import secrets
import ssl
import struct
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:
    import msgpack as _msgpack  # type: ignore[import-not-found]
except ImportError:
    _msgpack = None

try:
    import websockets as _websockets  # type: ignore[import-not-found]
except ImportError:
    _websockets = None


# ---------------------------------------------------------------------------
# Minimal pure-stdlib MsgPack unpacker (fallback when msgpack package absent)
# Supports every type present in Ora protocol v6 server_hello frames.
# ---------------------------------------------------------------------------
class _StdlibMsgPackReader:
    def __init__(self, data: bytes) -> None:
        self._buf = memoryview(data)
        self._pos = 0

    def _take(self, n: int) -> bytes:
        end = self._pos + n
        if end > len(self._buf):
            raise ValueError("Truncated MsgPack payload")
        chunk = bytes(self._buf[self._pos : end])
        self._pos = end
        return chunk

    def read(self) -> Any:
        b = self._take(1)[0]
        if b <= 0x7F:
            return b
        if 0x80 <= b <= 0x8F:
            return self._read_map(b & 0x0F)
        if 0x90 <= b <= 0x9F:
            return [self.read() for _ in range(b & 0x0F)]
        if 0xA0 <= b <= 0xBF:
            return self._take(b & 0x1F).decode("utf-8", errors="replace")
        if b >= 0xE0:
            return b - 256
        if b == 0xC0:
            return None
        if b == 0xC2:
            return False
        if b == 0xC3:
            return True
        if b == 0xC4:
            return self._take(self._take(1)[0])
        if b == 0xC5:
            return self._take(struct.unpack("!H", self._take(2))[0])
        if b == 0xC6:
            return self._take(struct.unpack("!I", self._take(4))[0])
        if b == 0xCA:
            return struct.unpack("!f", self._take(4))[0]
        if b == 0xCB:
            return struct.unpack("!d", self._take(8))[0]
        if b == 0xCC:
            return self._take(1)[0]
        if b == 0xCD:
            return struct.unpack("!H", self._take(2))[0]
        if b == 0xCE:
            return struct.unpack("!I", self._take(4))[0]
        if b == 0xCF:
            return struct.unpack("!Q", self._take(8))[0]
        if b == 0xD0:
            return struct.unpack("!b", self._take(1))[0]
        if b == 0xD1:
            return struct.unpack("!h", self._take(2))[0]
        if b == 0xD2:
            return struct.unpack("!i", self._take(4))[0]
        if b == 0xD3:
            return struct.unpack("!q", self._take(8))[0]
        if b == 0xD9:
            return self._take(self._take(1)[0]).decode("utf-8", errors="replace")
        if b == 0xDA:
            return self._take(struct.unpack("!H", self._take(2))[0]).decode("utf-8", errors="replace")
        if b == 0xDB:
            return self._take(struct.unpack("!I", self._take(4))[0]).decode("utf-8", errors="replace")
        if b == 0xDC:
            return [self.read() for _ in range(struct.unpack("!H", self._take(2))[0])]
        if b == 0xDD:
            return [self.read() for _ in range(struct.unpack("!I", self._take(4))[0])]
        if b == 0xDE:
            return self._read_map(struct.unpack("!H", self._take(2))[0])
        if b == 0xDF:
            return self._read_map(struct.unpack("!I", self._take(4))[0])
        raise ValueError(f"Unsupported MsgPack marker: 0x{b:02x}")

    def _read_map(self, count: int) -> dict[Any, Any]:
        out: dict[Any, Any] = {}
        for _ in range(count):
            k = self.read()
            out[k] = self.read()
        return out


def unpack_msgpack(data: bytes) -> Any:
    if _msgpack is not None:
        return _msgpack.unpackb(data, raw=False, strict_map_key=False)
    return _StdlibMsgPackReader(data).read()


# ---------------------------------------------------------------------------
# Minimal pure-stdlib RFC6455 WebSocket client (fallback when websockets absent)
# ---------------------------------------------------------------------------
class _StdlibWebSocket:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer

    @classmethod
    async def connect(
        cls,
        url: str,
        *,
        timeout: float,
        extra_headers: dict[str, str] | None = None,
    ) -> "_StdlibWebSocket":
        u = urlparse(url)
        tls = u.scheme == "wss"
        host = u.hostname
        if not host:
            raise ValueError(f"Invalid WebSocket URL: {url}")
        port = u.port or (443 if tls else 80)
        path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        ssl_ctx = ssl.create_default_context() if tls else None

        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=ssl_ctx, server_hostname=host if tls else None),
            timeout=timeout,
        )
        key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
        expected = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")

        headers = {
            "Host": u.netloc,
            "Upgrade": "websocket",
            "Connection": "Upgrade",
            "Sec-WebSocket-Key": key,
            "Sec-WebSocket-Version": "13",
        }
        if extra_headers:
            headers.update(extra_headers)
        req = f"GET {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in headers.items()) + "\r\n"
        writer.write(req.encode("latin-1"))
        await asyncio.wait_for(writer.drain(), timeout=timeout)

        raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=timeout)
        lines = raw_head.decode("latin-1").split("\r\n")
        status_parts = lines[0].split(" ", 2)
        if len(status_parts) < 2 or status_parts[1] != "101":
            writer.close()
            raise RuntimeError(f"WebSocket handshake failed: {lines[0]}")
        resp_headers = {
            k.strip().lower(): v.strip()
            for ln in lines[1:]
            if ":" in ln
            for k, _, v in (ln.partition(":"),)
        }
        if resp_headers.get("sec-websocket-accept") != expected:
            writer.close()
            raise RuntimeError("Invalid Sec-WebSocket-Accept header")
        return cls(reader, writer)

    async def send(self, payload: str | bytes) -> None:
        if isinstance(payload, str):
            opcode, data = 0x1, payload.encode("utf-8")
        else:
            opcode, data = 0x2, payload
        await self._write_frame(opcode, data)

    async def _write_frame(self, opcode: int, data: bytes) -> None:
        mask = secrets.token_bytes(4)
        n = len(data)
        header = bytearray([0x80 | opcode])
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        self._writer.write(bytes(header) + masked)
        await self._writer.drain()

    async def recv(self, timeout: float) -> str | bytes:
        chunks: list[bytes] = []
        msg_opcode: int | None = None
        while True:
            b1, b2 = await asyncio.wait_for(self._reader.readexactly(2), timeout=timeout)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", await asyncio.wait_for(self._reader.readexactly(2), timeout=timeout))[0]
            elif length == 127:
                length = struct.unpack("!Q", await asyncio.wait_for(self._reader.readexactly(8), timeout=timeout))[0]
            mask = await asyncio.wait_for(self._reader.readexactly(4), timeout=timeout) if masked else None
            payload = await asyncio.wait_for(self._reader.readexactly(length), timeout=timeout)
            if mask is not None:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))

            if opcode == 0x8:  # close
                raise EOFError("WebSocket closed by peer")
            if opcode == 0x9:  # ping -> pong
                await self._write_frame(0xA, payload)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode != 0x0:
                msg_opcode = opcode
            chunks.append(payload)
            if fin:
                body = b"".join(chunks)
                return body.decode("utf-8") if msg_opcode == 0x1 else body

    async def close(self) -> None:
        try:
            await self._write_frame(0x8, b"")
        except Exception:
            pass
        try:
            self._writer.close()
            await self._writer.wait_closed()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# URL helpers, HTTP probe & statistics
# ---------------------------------------------------------------------------
def normalize_ws_url(url: str) -> str:
    url = url.strip().rstrip("/")
    if url.startswith("https://"):
        return "wss://" + url[len("https://") :]
    if url.startswith("http://"):
        return "ws://" + url[len("http://") :]
    if url.startswith(("ws://", "wss://")):
        return url
    raise ValueError(f"Expected ws://, wss://, http://, or https:// URL, got: {url!r}")


def ws_to_http_url(ws_url: str, path: str) -> str:
    base = ws_url.replace("wss://", "https://", 1).replace("ws://", "http://", 1).rstrip("/")
    return base + path


def summarize_rtts(samples_ms: list[float]) -> dict[str, float]:
    s = sorted(samples_ms)
    n = len(s)
    med = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0
    p95 = s[min(n - 1, int(round(0.95 * (n - 1))))]
    return {
        "count": float(n),
        "min_ms": round(s[0], 2),
        "median_ms": round(med, 2),
        "p95_ms": round(p95, 2),
        "max_ms": round(s[-1], 2),
    }


def recommend_playback_speed(median_rtt_ms: float) -> tuple[float, str]:
    """Recommend Playground UI Settings -> Control Playback Speed from network RTT.

    Grounded in Ora/ora/playground/server.py (LATE_CHUNKS=3, STATION_MS=20, MIN_SPEED=0.25)
    and Ora/docs/launch-real-playground.md (suggests 0.5 far from model server).
    """
    if median_rtt_ms < 30.0:
        return 1.0, "Low-latency link (<30 ms); native 1.0x speed is suitable."
    if median_rtt_ms < 120.0:
        return 0.5, "Moderate WAN/Colab RTT (30–120 ms); start at 0.5x per Ora docs, then tune up if stable."
    if median_rtt_ms < 250.0:
        return 0.25, "High WAN RTT (120–250 ms); start at 0.25x (Ora MIN_SPEED) to prevent 3-late-chunk auto-holds."
    return 0.25, "Very high RTT (>=250 ms); use 0.25x and consider switching tunnel provider or Colab region."


async def http_get(
    url: str,
    *,
    timeout: float,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes, float]:
    """Minimal async HTTP/1.1 GET matching Ora/ora/playground/server.py _ahttp."""
    u = urlparse(url)
    tls = u.scheme == "https"
    host = u.hostname
    if not host:
        raise ValueError(f"Invalid HTTP URL: {url}")
    port = u.port or (443 if tls else 80)
    path = (u.path or "/") + (f"?{u.query}" if u.query else "")
    ssl_ctx = ssl.create_default_context() if tls else None

    t0 = time.perf_counter()
    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(host, port, ssl=ssl_ctx, server_hostname=host if tls else None),
        timeout=timeout,
    )
    try:
        req = f"GET {path} HTTP/1.1\r\nHost: {u.netloc}\r\nConnection: close\r\n"
        if headers:
            req += "".join(f"{k}: {v}\r\n" for k, v in headers.items())
        req += "\r\n"
        writer.write(req.encode("latin-1"))
        await asyncio.wait_for(writer.drain(), timeout=timeout)
        raw = await asyncio.wait_for(reader.read(65536), timeout=timeout)
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    head_bytes, sep, body = raw.partition(b"\r\n\r\n")
    if not sep:
        raise RuntimeError(f"Malformed HTTP response from {url}")
    lines = head_bytes.decode("latin-1").split("\r\n")
    status = int(lines[0].split()[1])
    hdrs = {
        k.strip().lower(): v.strip()
        for ln in lines[1:]
        if ":" in ln
        for k, _, v in (ln.partition(":"),)
    }
    if "chunked" in hdrs.get("transfer-encoding", "").lower():
        out = bytearray()
        idx = 0
        while True:
            j = body.find(b"\r\n", idx)
            if j < 0:
                break
            size = int(body[idx:j].split(b";")[0] or b"0", 16)
            if size == 0:
                break
            out.extend(body[j + 2 : j + 2 + size])
            idx = j + 4 + size
        body = bytes(out)
    return status, body, elapsed_ms


async def http_keepalive_rtts(
    url: str,
    *,
    count: int,
    timeout: float,
    headers: dict[str, str] | None = None,
) -> tuple[int, str, list[float]]:
    """Measure GET /health RTT over a persistent connection (mirrors Playground UI _probe)."""
    u = urlparse(url)
    tls = u.scheme == "https"
    host = u.hostname
    if not host:
        raise ValueError(f"Invalid HTTP URL: {url}")
    port = u.port or (443 if tls else 80)
    path = (u.path or "/") + (f"?{u.query}" if u.query else "")
    ssl_ctx = ssl.create_default_context() if tls else None

    rtts: list[float] = []
    last_status = 0
    last_body = ""

    # Try keep-alive reuse; reconnect seamlessly if proxy sends Connection: close
    reader: asyncio.StreamReader | None = None
    writer: asyncio.StreamWriter | None = None
    extra = "".join(f"{k}: {v}\r\n" for k, v in (headers or {}).items())
    req_bytes = f"GET {path} HTTP/1.1\r\nHost: {u.netloc}\r\n{extra}\r\n".encode("latin-1")

    try:
        for _ in range(count):
            if reader is None or writer is None or writer.is_closing():
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(host, port, ssl=ssl_ctx, server_hostname=host if tls else None),
                    timeout=timeout,
                )
            t0 = time.perf_counter()
            writer.write(req_bytes)
            await asyncio.wait_for(writer.drain(), timeout=timeout)
            head_bytes = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=timeout)
            elapsed_ms = (time.perf_counter() - t0) * 1e3

            lines = head_bytes.decode("latin-1").split("\r\n")
            last_status = int(lines[0].split()[1])
            hdrs = {
                k.strip().lower(): v.strip()
                for ln in lines[1:]
                if ":" in ln
                for k, _, v in (ln.partition(":"),)
            }
            if "content-length" in hdrs:
                clen = int(hdrs["content-length"])
                body_bytes = await asyncio.wait_for(reader.readexactly(clen), timeout=timeout)
            else:
                body_bytes = await asyncio.wait_for(reader.read(4096), timeout=timeout)
                writer.close()
                reader = writer = None
            last_body = body_bytes.decode("utf-8", errors="replace").strip()
            rtts.append(elapsed_ms)
            if writer is not None and "close" in hdrs.get("connection", "").lower():
                writer.close()
                reader = writer = None
    finally:
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
    return last_status, last_body, rtts


# ---------------------------------------------------------------------------
# Service checks
# ---------------------------------------------------------------------------
async def check_policy_server(
    ws_url: str,
    *,
    pings: int,
    timeout: float,
    headers: dict[str, str] | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "url": ws_url,
        "ok": False,
        "ws_backend": "websockets" if _websockets is not None else "stdlib",
        "msgpack_backend": "msgpack" if _msgpack is not None else "stdlib",
    }

    # 1. HTTP /health + RTT probes
    health_url = ws_to_http_url(ws_url, "/health")
    try:
        status, body, rtts = await http_keepalive_rtts(health_url, count=pings, timeout=timeout, headers=headers)
        result["health_http_status"] = status
        result["health_body"] = body
        result["health_rtt"] = summarize_rtts(rtts)
        if status != 200 or body != "ok":
            result["error"] = f"GET /health expected 200 'ok', got {status} {body!r}"
            return result
    except Exception as exc:
        result["error"] = f"GET /health failed: {type(exc).__name__}: {exc}"
        return result

    # 2. Optional GET /image_encoding (answered by omni_yam.front on :18371)
    try:
        enc_status, enc_body, _ = await http_get(
            ws_to_http_url(ws_url, "/image_encoding"), timeout=min(timeout, 3.0), headers=headers
        )
        if enc_status == 200:
            result["image_encoding"] = json.loads(enc_body.decode("utf-8"))
    except Exception:
        pass

    # 3. WebSocket MsgPack v6 server_hello handshake
    t0 = time.perf_counter()
    try:
        if _websockets is not None:
            async with _websockets.connect(
                ws_url,
                open_timeout=timeout,
                close_timeout=5,
                max_size=50 * 1024 * 1024,
                compression=None,
                additional_headers=headers or None,
            ) as ws:
                frame = await asyncio.wait_for(ws.recv(), timeout=timeout)
        else:
            ws = await _StdlibWebSocket.connect(ws_url, timeout=timeout, extra_headers=headers)
            try:
                frame = await ws.recv(timeout=timeout)
            finally:
                await ws.close()
        ws_ms = (time.perf_counter() - t0) * 1e3
    except Exception as exc:
        result["error"] = f"Policy WebSocket handshake failed: {type(exc).__name__}: {exc}"
        return result

    if not isinstance(frame, (bytes, bytearray)):
        result["error"] = f"Expected binary MsgPack server_hello frame, got {type(frame).__name__}"
        return result

    try:
        hello = unpack_msgpack(bytes(frame))
    except Exception as exc:
        result["error"] = f"Failed to unpack MsgPack server_hello: {exc}"
        return result

    if not isinstance(hello, dict) or hello.get("type") != "server_hello":
        result["error"] = f"Expected type='server_hello', got {hello!r}"
        return result

    result["ws_handshake_ms"] = round(ws_ms, 2)
    result["server_hello"] = {
        "protocol_version": hello.get("protocol_version"),
        "server_id": hello.get("session_id"),
        "camera_keys": hello.get("camera_keys"),
        "camera_shapes": hello.get("camera_shapes"),
        "state_dim": hello.get("state_dim"),
        "action_space_id": hello.get("action_space_id"),
        "action_horizon": hello.get("action_horizon"),
        "action_dim": hello.get("action_dim"),
        "replan_stride": hello.get("replan_stride"),
        "action_start_offset_steps": hello.get("action_start_offset_steps"),
        "max_context_tokens": hello.get("max_context_tokens"),
        "max_image_tokens": hello.get("max_image_tokens"),
        "jpeg_observations": hello.get("jpeg_observations"),
    }
    speed, advice = recommend_playback_speed(result["health_rtt"]["median_ms"])
    result["recommended_playback_speed"] = speed
    result["speed_advice"] = advice
    result["ok"] = True
    return result


async def check_voice_worker(
    ws_url: str,
    *,
    pings: int,
    timeout: float,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "url": ws_url,
        "ok": False,
        "ws_backend": "websockets" if _websockets is not None else "stdlib",
    }

    t0 = time.perf_counter()
    stats_rtts: list[float] = []
    last_stats: dict[str, Any] | None = None
    try:
        if _websockets is not None:
            async with _websockets.connect(
                ws_url,
                open_timeout=timeout,
                close_timeout=5,
                max_size=32 << 20,
                compression=None,
            ) as ws:
                hello_raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
                handshake_ms = (time.perf_counter() - t0) * 1e3
                for _ in range(pings):
                    ts = time.perf_counter()
                    await ws.send(json.dumps({"op": "stats"}))
                    reply_raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
                    stats_rtts.append((time.perf_counter() - ts) * 1e3)
                    last_stats = json.loads(reply_raw)
        else:
            ws = await _StdlibWebSocket.connect(ws_url, timeout=timeout)
            try:
                hello_raw = await ws.recv(timeout=timeout)
                handshake_ms = (time.perf_counter() - t0) * 1e3
                for _ in range(pings):
                    ts = time.perf_counter()
                    await ws.send(json.dumps({"op": "stats"}))
                    reply_raw = await ws.recv(timeout=timeout)
                    stats_rtts.append((time.perf_counter() - ts) * 1e3)
                    last_stats = json.loads(reply_raw)
            finally:
                await ws.close()
    except Exception as exc:
        result["error"] = f"Voice Worker WebSocket failed: {type(exc).__name__}: {exc}"
        return result

    if not isinstance(hello_raw, str):
        result["error"] = f"Expected JSON text 'hello' frame, got {type(hello_raw).__name__}"
        return result

    try:
        hello = json.loads(hello_raw)
    except json.JSONDecodeError as exc:
        result["error"] = f"Invalid JSON in voice hello: {exc}"
        return result

    if hello.get("type") != "hello":
        result["error"] = f"Expected voice frame type='hello', got {hello!r}"
        return result
    if not isinstance(last_stats, dict) or last_stats.get("type") != "stats":
        result["error"] = f"Expected voice stats reply type='stats', got {last_stats!r}"
        return result

    result["ws_handshake_ms"] = round(handshake_ms, 2)
    result["hello"] = {
        "transcribe": hello.get("transcribe"),
        "speak": hello.get("speak"),
        "stt": hello.get("stt"),
        "tts": hello.get("tts"),
        "voice": hello.get("voice"),
        "voices": hello.get("voices"),
        "rate": hello.get("rate"),
    }
    result["stats"] = last_stats
    result["stats_rtt"] = summarize_rtts(stats_rtts)
    if not (hello.get("transcribe") or hello.get("speak")):
        result["warning"] = "Voice worker reachable, but both STT (transcribe) and TTS (speak) are disabled/unavailable."
    result["ok"] = True
    return result


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Smoke-test connectivity, handshakes & RTT from Companion PC to remote Ora Policy Server and Voice Worker (:8779).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  .venv/bin/python scripts/test_remote_ora.py \\\n"
            "    --model wss://<policy>.trycloudflare.com \\\n"
            "    --voice wss://<voice>.trycloudflare.com\n\n"
            "  python3 scripts/test_remote_ora.py --model ws://127.0.0.1:18371 --pings 10"
        ),
    )
    p.add_argument(
        "--model",
        default=os.environ.get("ORA_MODEL_URL", ""),
        help="Remote Ora Policy Server URL (ws://, wss://, http://, or https://). Env: ORA_MODEL_URL",
    )
    p.add_argument(
        "--model-headers",
        default=os.environ.get("ORA_MODEL_HEADERS", ""),
        help="Optional JSON file of HTTP/WS handshake headers for --model (matches Ora server.py --model-headers).",
    )
    p.add_argument(
        "--voice",
        default=os.environ.get("ORA_VOICE_URL", ""),
        help="Remote Ora Voice Worker URL (:8779; ws://, wss://, http://, or https://). Env: ORA_VOICE_URL",
    )
    p.add_argument(
        "--pings",
        type=int,
        default=5,
        help="Number of RTT probes per service (default: 5).",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Per-operation timeout in seconds (default: 10.0).",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON summary instead of human-readable report.",
    )
    return p


def print_human_report(report: dict[str, Any]) -> None:
    if "policy" in report:
        p = report["policy"]
        status = "PASS" if p["ok"] else "FAIL"
        print(f"[Policy Server] {status}  ({p['url']})")
        if not p["ok"]:
            print(f"  Error            : {p.get('error')}")
        else:
            rtt = p["health_rtt"]
            h = p["server_hello"]
            print(f"  HTTP /health     : {p['health_http_status']} {p['health_body']!r}")
            if "image_encoding" in p:
                print(f"  /image_encoding  : {p['image_encoding']}")
            print(
                f"  HTTP /health RTT : min={rtt['min_ms']} ms | median={rtt['median_ms']} ms | "
                f"p95={rtt['p95_ms']} ms | max={rtt['max_ms']} ms (n={int(rtt['count'])})"
            )
            print(f"  WS server_hello  : ok in {p['ws_handshake_ms']} ms (proto v{h['protocol_version']}, id={h['server_id']})")
            print(f"  Cameras          : {list(zip(h['camera_keys'] or [], h['camera_shapes'] or []))}")
            print(
                f"  Action contract  : {h['action_space_id']} | state_dim={h['state_dim']} | "
                f"action_dim={h['action_dim']} | horizon={h['action_horizon']} | stride={h['replan_stride']} | "
                f"offset={h['action_start_offset_steps']} | ctx={h['max_context_tokens']}"
            )
            print(f"  Playback Speed   : recommend {p['recommended_playback_speed']}x — {p['speed_advice']}")

    if "voice" in report:
        v = report["voice"]
        status = "PASS" if v["ok"] else "FAIL"
        print(f"[Voice Worker]  {status}  ({v['url']})")
        if not v["ok"]:
            print(f"  Error            : {v.get('error')}")
        else:
            rtt = v["stats_rtt"]
            h = v["hello"]
            print(f"  WS hello         : ok in {v['ws_handshake_ms']} ms")
            print(
                f"  STT / TTS        : transcribe={h['transcribe']} ({h['stt']}) | "
                f"speak={h['speak']} ({h['tts']}, voice={h['voice']}, rate={h['rate']} Hz)"
            )
            print(
                f"  WS stats RTT     : min={rtt['min_ms']} ms | median={rtt['median_ms']} ms | "
                f"p95={rtt['p95_ms']} ms | max={rtt['max_ms']} ms (n={int(rtt['count'])})"
            )
            if "warning" in v:
                print(f"  Warning          : {v['warning']}")


async def run_checks(args: argparse.Namespace) -> int:
    if not args.model and not args.voice:
        print("Error: provide at least one of --model URL or --voice URL (see --help).", file=sys.stderr)
        return 2
    if args.pings < 1:
        print("Error: --pings must be >= 1.", file=sys.stderr)
        return 2

    headers: dict[str, str] | None = None
    if args.model_headers:
        try:
            raw = json.loads(Path(args.model_headers).read_text(encoding="utf-8"))
            headers = {str(k): str(v) for k, v in raw.items()}
        except (OSError, ValueError, AttributeError) as exc:
            print(f"Error: failed to read --model-headers {args.model_headers!r}: {exc}", file=sys.stderr)
            return 2

    report: dict[str, Any] = {}
    all_ok = True

    if args.model:
        model_ws = normalize_ws_url(args.model)
        policy_res = await check_policy_server(model_ws, pings=args.pings, timeout=args.timeout, headers=headers)
        report["policy"] = policy_res
        all_ok = all_ok and policy_res["ok"]

    if args.voice:
        voice_ws = normalize_ws_url(args.voice)
        voice_res = await check_voice_worker(voice_ws, pings=args.pings, timeout=args.timeout)
        report["voice"] = voice_res
        all_ok = all_ok and voice_res["ok"]

    report["all_ok"] = all_ok
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print_human_report(report)
    return 0 if all_ok else 1


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return asyncio.run(run_checks(args))
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
