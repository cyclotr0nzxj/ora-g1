"""Framed binary TCP protocol and thread-safe client for Galbot G1 HPU Bridge.

Strict Python 3.8.10 compatibility: uses only stdlib (no websockets, msgpack,
cv2, mujoco, mink, yaml, or other g1_ora subpackages).
"""

from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import Future as ThreadFuture
import json
import socket
import struct
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

MAX_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB
HEADER_PREFIX_FMT = ">II"
HEADER_PREFIX_SIZE = struct.calcsize(HEADER_PREFIX_FMT)
DEFAULT_PORT = 8780
HEARTBEAT_INTERVAL_S = 0.04  # 40 ms
CAMERA_KEYS: Tuple[str, str, str] = ("top", "left_wrist", "right_wrist")


class ProtocolError(ValueError):
    """Raised when a binary bridge frame violates framing or size limits."""


def parse_hpu_url(url: str) -> Tuple[str, int]:
    """Parse ``tcp://host:port``, ``hpu://host:port``, ``ws://host:port``, or ``host:port``."""
    raw = str(url).strip()
    if not raw:
        raise ValueError("HPU URL must not be empty")
    if "://" in raw:
        parsed = urlsplit(raw)
        scheme = parsed.scheme.lower()
        if scheme not in ("tcp", "hpu", "ws", "wss"):
            raise ValueError("Unsupported HPU URL scheme: %r" % (parsed.scheme,))
        host = parsed.hostname
        port = parsed.port if parsed.port is not None else DEFAULT_PORT
    else:
        parsed = urlsplit("tcp://" + raw)
        host = parsed.hostname
        port = parsed.port if parsed.port is not None else DEFAULT_PORT
    if not host:
        raise ValueError("Could not parse host from HPU URL: %r" % (url,))
    if not (1 <= int(port) <= 65535):
        raise ValueError("Port out of valid range [1, 65535]: %r" % (port,))
    return str(host), int(port)


def set_tcp_nodelay(writer: asyncio.StreamWriter) -> None:
    """Enable TCP_NODELAY on an asyncio StreamWriter socket if available."""
    sock = writer.get_extra_info("socket")
    if sock is not None:
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass


def encode_frame(header: Dict[str, Any], blobs: Sequence[bytes] = ()) -> Tuple[bytes, bytes, List[bytes]]:
    """Validate and serialize a framed message into ``(prefix, hdr_bytes, blob_list)``."""
    if not isinstance(header, dict):
        raise ProtocolError("Frame header must be a dict")
    hdr_copy = dict(header)
    blob_list: List[bytes] = []
    payload_len = 0
    if blobs:
        lengths: List[int] = []
        for item in blobs:
            if isinstance(item, bytes):
                b = item
            elif isinstance(item, (bytearray, memoryview)):
                b = bytes(item)
            else:
                raise ProtocolError("Frame blob must be bytes-like, got %s" % (type(item).__name__,))
            blob_list.append(b)
            lengths.append(len(b))
            payload_len += len(b)
        hdr_copy["blobs"] = lengths
    else:
        hdr_copy.pop("blobs", None)

    hdr_bytes = json.dumps(hdr_copy, separators=(",", ":")).encode("utf-8")
    total_len = len(hdr_bytes) + payload_len
    if total_len > MAX_FRAME_BYTES:
        raise ProtocolError(
            "Frame size %d bytes exceeds MAX_FRAME_BYTES (%d)" % (total_len, MAX_FRAME_BYTES)
        )
    prefix = struct.pack(HEADER_PREFIX_FMT, total_len, len(hdr_bytes))
    return prefix, hdr_bytes, blob_list


async def write_frame(
    writer: asyncio.StreamWriter,
    header: Dict[str, Any],
    blobs: Sequence[bytes] = (),
) -> None:
    """Write one length-prefixed JSON+binary frame to ``writer``."""
    prefix, hdr_bytes, blob_list = encode_frame(header, blobs)
    writer.write(prefix)
    writer.write(hdr_bytes)
    for b in blob_list:
        if b:
            writer.write(b)
    await writer.drain()


async def read_frame(reader: asyncio.StreamReader) -> Tuple[Dict[str, Any], List[bytes]]:
    """Read one length-prefixed JSON+binary frame from ``reader``."""
    prefix = await reader.readexactly(HEADER_PREFIX_SIZE)
    total_len, hdr_len = struct.unpack(HEADER_PREFIX_FMT, prefix)
    if total_len > MAX_FRAME_BYTES:
        raise ProtocolError(
            "Incoming frame size %d bytes exceeds MAX_FRAME_BYTES (%d)" % (total_len, MAX_FRAME_BYTES)
        )
    if hdr_len == 0 or hdr_len > total_len:
        raise ProtocolError(
            "Invalid frame header length %d for total length %d" % (hdr_len, total_len)
        )
    hdr_bytes = await reader.readexactly(hdr_len)
    try:
        header = json.loads(hdr_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError("Malformed JSON frame header: %s" % (exc,)) from exc
    if not isinstance(header, dict):
        raise ProtocolError("Frame header JSON must be an object, got %s" % (type(header).__name__,))

    payload_len = total_len - hdr_len
    raw_blob_lens = header.get("blobs")
    if raw_blob_lens is None or raw_blob_lens == []:
        if payload_len != 0:
            raise ProtocolError("Unexpected %d payload bytes with empty blobs list" % (payload_len,))
        return header, []

    if not isinstance(raw_blob_lens, list):
        raise ProtocolError("Header 'blobs' must be a list of non-negative ints")
    blob_lens: List[int] = []
    expected_len = 0
    for item in raw_blob_lens:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ProtocolError("Invalid blob length entry: %r" % (item,))
        blob_lens.append(item)
        expected_len += item
    if expected_len != payload_len:
        raise ProtocolError(
            "Blob length sum %d does not match payload length %d" % (expected_len, payload_len)
        )

    blobs: List[bytes] = []
    for n in blob_lens:
        if n == 0:
            blobs.append(b"")
        else:
            blobs.append(await reader.readexactly(n))
    return header, blobs


class HpuBridgeClient:
    """Thread-safe synchronous client backed by a dedicated asyncio TCP loop thread."""

    def __init__(
        self,
        url: str,
        timeout_s: float = 3.0,
        heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
        reconnect_delay_s: float = 0.2,
    ) -> None:
        self.url = str(url)
        self.host, self.port = parse_hpu_url(self.url)
        self.timeout_s = float(timeout_s)
        self.heartbeat_interval_s = float(heartbeat_interval_s)
        self.reconnect_delay_s = float(reconnect_delay_s)

        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._latest_frame: Optional[Dict[str, Any]] = None
        self._latest_state: Optional[Dict[str, Any]] = None
        self._frame_count = 0
        self._state_count = 0
        self._cam_times: Tuple[Deque[float], Deque[float], Deque[float]] = (
            deque(maxlen=60),
            deque(maxlen=60),
            deque(maxlen=60),
        )
        self._last_cam_ts: List[Optional[float]] = [None, None, None]

        self._connected = False
        self._last_heartbeat_s = 0.0
        self._last_error: Optional[str] = None
        self._closed = False
        self._next_req_id = 1
        self._pending: Dict[int, ThreadFuture] = {}

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self._write_lock: Optional[asyncio.Lock] = None
        self._stop_event: Optional[asyncio.Event] = None

        self._ready_event = threading.Event()
        self._first_attempt_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="hpu-bridge-client-%s:%d" % (self.host, self.port),
            daemon=True,
        )
        self._thread.start()
        self._ready_event.wait(timeout=max(self.timeout_s, 1.0))
        self._first_attempt_event.wait(timeout=max(self.timeout_s, 1.0))

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def last_heartbeat_s(self) -> float:
        with self._lock:
            return self._last_heartbeat_s

    @property
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    def _compute_camera_fps_locked(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for idx, key in enumerate(CAMERA_KEYS):
            dq = self._cam_times[idx]
            if len(dq) >= 2 and dq[-1] > dq[0]:
                out[key] = float((len(dq) - 1) / (dq[-1] - dq[0]))
            else:
                out[key] = 0.0
        return out

    def camera_fps(self) -> Dict[str, float]:
        """Return rolling per-camera FPS as ``{"top": f, "left_wrist": f, "right_wrist": f}``."""
        with self._lock:
            return self._compute_camera_fps_locked()

    def latest_frame(self) -> Optional[Dict[str, Any]]:
        """Return the latest received ``op == 'frame'`` dict, or ``None`` if none arrived yet."""
        with self._lock:
            if self._latest_frame is None:
                return None
            return dict(self._latest_frame)

    def latest_state(self) -> Optional[Dict[str, Any]]:
        """Return the latest received state packet (``op == 'state'`` or ``'frame'``)."""
        with self._lock:
            if self._latest_state is None:
                return None
            return dict(self._latest_state)

    def wait_for_frame(self, timeout_s: Optional[float] = None) -> Dict[str, Any]:
        """Wait until at least one ``op == 'frame'`` packet is available."""
        eff = self.timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + eff
        with self._frame_cond:
            while self._latest_frame is None and not self._closed:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError(
                        "Timed out after %.2fs waiting for frame from HPU bridge %s" % (eff, self.url)
                    )
                self._frame_cond.wait(timeout=rem)
            if self._latest_frame is None:
                raise ConnectionError("HPU bridge client closed before receiving a frame from %s" % (self.url,))
            return dict(self._latest_frame)

    def request(self, op: str, timeout_s: Optional[float] = None, **kwargs: Any) -> Dict[str, Any]:
        """Send a correlated RPC request and block until the server replies."""
        eff = self.timeout_s if timeout_s is None else float(timeout_s)
        with self._lock:
            if self._closed or self._loop is None:
                raise ConnectionError("HPU bridge client is closed")
            if not self._connected:
                detail = (" (%s)" % self._last_error) if self._last_error else ""
                raise ConnectionError("Not connected to HPU bridge %s%s" % (self.url, detail))
            req_id = self._next_req_id
            self._next_req_id += 1
            fut: ThreadFuture = ThreadFuture()
            self._pending[req_id] = fut
            loop = self._loop

        msg: Dict[str, Any] = dict(kwargs)
        msg["op"] = str(op)
        msg["id"] = req_id
        try:
            send_fut = asyncio.run_coroutine_threadsafe(self._send_header(msg), loop)
            send_fut.result(timeout=eff)
            return fut.result(timeout=eff)
        except Exception:
            with self._lock:
                self._pending.pop(req_id, None)
            raise

    def send(self, op: str, **kwargs: Any) -> None:
        """Queue a non-blocking fire-and-forget message to the server."""
        with self._lock:
            if self._closed or not self._connected or self._loop is None:
                return
            loop = self._loop
        msg: Dict[str, Any] = dict(kwargs)
        msg["op"] = str(op)
        try:
            asyncio.run_coroutine_threadsafe(self._send_header_quiet(msg), loop)
        except RuntimeError:
            pass

    def close(self) -> None:
        """Close the connection and shut down the background asyncio event loop thread."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._connected = False
            loop = self._loop
            stop_ev = self._stop_event
            writer = self._writer
            self._fail_pending_locked(ConnectionError("HPU bridge client closed"))
            self._frame_cond.notify_all()
        if loop is not None and not loop.is_closed():
            def _shutdown() -> None:
                if stop_ev is not None:
                    stop_ev.set()
                if writer is not None:
                    writer.close()

            try:
                loop.call_soon_threadsafe(_shutdown)
            except RuntimeError:
                pass
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)

    def __enter__(self) -> "HpuBridgeClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _fail_pending_locked(self, exc: BaseException) -> None:
        pending = list(self._pending.values())
        self._pending.clear()
        for fut in pending:
            if not fut.done():
                fut.set_exception(exc)

    async def _send_header(self, header: Dict[str, Any]) -> None:
        writer = self._writer
        write_lock = self._write_lock
        if writer is None or write_lock is None:
            raise ConnectionError("Not connected to HPU bridge %s" % (self.url,))
        async with write_lock:
            await write_frame(writer, header)

    async def _send_header_quiet(self, header: Dict[str, Any]) -> None:
        try:
            await self._send_header(header)
        except Exception:
            pass

    def _record_state_unlocked(self, header: Dict[str, Any], recv_ts: float, op: str) -> None:
        self._state_count += 1
        self._latest_state = {
            "op": op,
            "seq": int(header.get("seq", self._state_count)),
            "left_arm": [float(x) for x in header.get("left_arm", [])],
            "right_arm": [float(x) for x in header.get("right_arm", [])],
            "leg_q": [float(x) for x in header.get("leg_q", [])],
            "head_q": [float(x) for x in header.get("head_q", [])],
            "gripper_widths_m": [float(x) for x in header.get("gripper_widths_m", [])],
            "wbc_poses": dict(header.get("wbc_poses", {})),
            "feedback_ts": header.get("feedback_ts"),
            "feedback_valid": bool(header.get("feedback_valid", True)),
            "feedback_error": header.get("feedback_error"),
            "held": bool(header.get("held", False)),
            "faults": dict(header.get("faults", {})),
            "readonly": bool(header.get("readonly", True)),
            "track": str(header.get("track", "track2")),
            "recv_ts": recv_ts,
        }

    def _record_state(self, header: Dict[str, Any]) -> None:
        recv_ts = time.monotonic()
        with self._lock:
            self._last_heartbeat_s = recv_ts
            self._record_state_unlocked(header, recv_ts, "state")

    def _record_frame(self, header: Dict[str, Any], blobs: List[bytes]) -> None:
        recv_ts = time.monotonic()
        raw_frame_ts = header.get("frame_ts")
        if isinstance(raw_frame_ts, list):
            frame_ts = [float(x) for x in raw_frame_ts]
        else:
            frame_ts = [recv_ts, recv_ts, recv_ts]
        with self._lock:
            self._last_heartbeat_s = recv_ts
            for idx in range(min(3, len(frame_ts))):
                ts = frame_ts[idx]
                if self._last_cam_ts[idx] is None or ts != self._last_cam_ts[idx]:
                    self._last_cam_ts[idx] = ts
                    self._cam_times[idx].append(recv_ts)
            fps_snap = self._compute_camera_fps_locked()
            self._frame_count += 1
            self._record_state_unlocked(header, recv_ts, "frame")
            self._latest_frame = {
                "op": "frame",
                "seq": int(header.get("seq", self._frame_count)),
                "blobs": blobs,
                "left_arm": [float(x) for x in header.get("left_arm", [])],
                "right_arm": [float(x) for x in header.get("right_arm", [])],
                "leg_q": [float(x) for x in header.get("leg_q", [])],
                "head_q": [float(x) for x in header.get("head_q", [])],
                "gripper_widths_m": [float(x) for x in header.get("gripper_widths_m", [])],
                "wbc_poses": dict(header.get("wbc_poses", {})),
                "frame_ts": frame_ts,
                "feedback_ts": header.get("feedback_ts"),
                "feedback_valid": bool(header.get("feedback_valid", True)),
                "feedback_error": header.get("feedback_error"),
                "held": bool(header.get("held", False)),
                "faults": dict(header.get("faults", {})),
                "readonly": bool(header.get("readonly", True)),
                "track": str(header.get("track", "track2")),
                "recv_ts": recv_ts,
                "camera_fps": fps_snap,
            }
            self._frame_cond.notify_all()

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._stop_event = asyncio.Event()
        self._write_lock = asyncio.Lock()
        self._ready_event.set()
        try:
            loop.run_until_complete(self._connection_manager())
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    async def _connection_manager(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            reader: Optional[asyncio.StreamReader] = None
            writer: Optional[asyncio.StreamWriter] = None
            ping_task: Optional[asyncio.Task] = None
            try:
                conn_coro = asyncio.open_connection(
                    self.host,
                    self.port,
                    limit=MAX_FRAME_BYTES,
                )
                reader, writer = await asyncio.wait_for(conn_coro, timeout=self.timeout_s)
                set_tcp_nodelay(writer)
                self._writer = writer
                now = time.monotonic()
                with self._lock:
                    self._connected = True
                    self._last_heartbeat_s = now
                    self._last_error = None
                self._first_attempt_event.set()

                if self.heartbeat_interval_s > 0.0:
                    ping_task = asyncio.ensure_future(self._heartbeat_loop())

                await self._read_loop(reader)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                with self._lock:
                    self._last_error = "%s: %s" % (type(exc).__name__, exc)
                self._first_attempt_event.set()
            finally:
                if ping_task is not None:
                    ping_task.cancel()
                    try:
                        await ping_task
                    except (asyncio.CancelledError, Exception):
                        pass
                self._writer = None
                if writer is not None:
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except Exception:
                        pass
                with self._lock:
                    self._connected = False
                    self._fail_pending_locked(
                        ConnectionError("Disconnected from HPU bridge %s" % (self.url,))
                    )
                    self._frame_cond.notify_all()
            if self._stop_event.is_set():
                break
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.reconnect_delay_s)
            except asyncio.TimeoutError:
                pass

    async def _heartbeat_loop(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            await self._send_header_quiet({"op": "ping", "t": time.monotonic()})
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.heartbeat_interval_s)
            except asyncio.TimeoutError:
                pass

    async def _read_loop(self, reader: asyncio.StreamReader) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            header, blobs = await read_frame(reader)
            now = time.monotonic()
            op = header.get("op")
            req_id = header.get("id")
            if req_id is not None and not isinstance(req_id, bool):
                with self._lock:
                    self._last_heartbeat_s = now
                    fut = self._pending.pop(int(req_id), None)
                if fut is not None and not fut.done():
                    fut.set_result(header)
                continue
            if op == "frame":
                self._record_frame(header, blobs)
            elif op == "state":
                self._record_state(header)
            else:
                with self._lock:
                    self._last_heartbeat_s = now
