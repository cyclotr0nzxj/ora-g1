#!/usr/bin/env python3
"""Launch a Galbot G1 station server wrapping Ora's StationServer."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import asyncio
import contextlib
import signal
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ORA_ROOT = _REPO_ROOT / "Ora"
for _p in (str(_REPO_ROOT), str(_ORA_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import msgpack  # noqa: E402
import websockets  # noqa: E402

from g1_ora.adapters.registry import load_adapter  # noqa: E402
from ora.playground.station_server import StationServer  # noqa: E402


class LivePreviewStationServer(StationServer):
    """StationServer subclass that pushes live idle camera previews for real stations."""

    def __init__(
        self,
        adapter,
        preview_hz: float,
        preview_scale: float,
        physics: ThreadPoolExecutor,
        record_dir: str | None = None,
        idle_preview_hz: float = 0.0,
    ) -> None:
        super().__init__(adapter, preview_hz, preview_scale, physics, record_dir)
        self.idle_preview_hz = max(0.0, float(idle_preview_hz))
        self._idle_pool = ThreadPoolExecutor(1, thread_name_prefix="idle-preview")
        self._hello_seq: int = 0

    def _rec_open(self, d, path=None):
        super()._rec_open(d, path)
        if hasattr(self.adapter, "control_record"):
            rec = self.rec
            rec.put("g1_calibration", d.get("g1_calibration", {}))
            self.adapter.control_record = lambda data: rec.put("g1_control", data)

    def _rec_detach(self):
        if hasattr(self.adapter, "control_record"):
            self.adapter.control_record = None
        return super()._rec_detach()

    def _hello(self) -> dict:
        res = super()._hello()
        self._hello_seq += 1
        return res

    async def _idle_preview_loop(self, ws, start_hello_seq: int) -> None:
        loop = asyncio.get_running_loop()
        while not (getattr(self, "driver", None) is ws and self._hello_seq > start_hello_seq):
            await asyncio.sleep(0.05)
        period = 1.0 / self.idle_preview_hz
        while getattr(self, "driver", None) is ws:
            t0 = loop.time()
            if not self.display_busy:
                try:
                    msg = await loop.run_in_executor(self._idle_pool, self._preview, None, True)
                    await ws.send(msgpack.packb(msg))
                except websockets.ConnectionClosed:
                    return
                except Exception:
                    pass
            dt = loop.time() - t0
            await asyncio.sleep(max(0.02, period - dt))

    async def handle(self, ws) -> None:
        if self.idle_preview_hz <= 0.0:
            await super().handle(ws)
            return
        idle_task = asyncio.create_task(self._idle_preview_loop(ws, self._hello_seq))
        try:
            await super().handle(ws)
        finally:
            idle_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await idle_task


async def main_async(args: argparse.Namespace) -> None:
    if not args.viser:
        args.view_port = None

    idle_hz = (
        (10.0 if args.adapter == "galbot_g1" else 0.0)
        if args.idle_preview_hz is None
        else max(0.0, float(args.idle_preview_hz))
    )
    physics = ThreadPoolExecutor(1, thread_name_prefix="physics")
    adapter = await asyncio.get_running_loop().run_in_executor(physics, load_adapter, args.adapter, args)
    server = LivePreviewStationServer(
        adapter,
        args.preview_hz,
        args.preview_scale,
        physics,
        args.record_dir,
        idle_preview_hz=idle_hz,
    )
    try:
        await asyncio.get_running_loop().run_in_executor(physics, server._hello)
        if getattr(adapter, "view", None) is not None:
            adapter.view.render_executor = server.view_pool
            await asyncio.get_running_loop().run_in_executor(server.view_pool, server._view_jpeg, None)
        if hasattr(adapter, "settle"):
            await asyncio.get_running_loop().run_in_executor(None, adapter.settle)
        async with websockets.serve(
            server.handle,
            args.host,
            args.port,
            max_size=None,
            compression=None,
            ping_timeout=120,
        ):
            print(
                f"STATION_READY ws://{args.host}:{args.port} adapter={args.adapter} name={adapter.name} idle_preview_hz={idle_hz:.1f}",
                flush=True,
            )
            await asyncio.Future()
    finally:
        try:
            physics.submit(adapter.close).result()
        finally:
            physics.shutdown(wait=True)
            server.view_pool.shutdown(wait=True)
            server.display_pool.shutdown(wait=False)
            server.preview_pool.shutdown(wait=False)
            server.view_jpeg_pool.shutdown(wait=False)
            server._idle_pool.shutdown(wait=False)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8790)
    p.add_argument(
        "--station-adapter",
        "--adapter",
        dest="adapter",
        default="galbot_g1_sim",
        help="Station adapter name registered in g1_ora.adapters.registry",
    )
    p.add_argument("--view-port", type=int, default=None, help="Loopback viser 3D view port (e.g. 8791)")
    p.add_argument("--no-view", dest="view", action="store_false", help="Disable MuJoCo EGL 3D view frames")
    p.add_argument("--no-viser", dest="viser", action="store_false", help="Disable viser 3D web view")
    p.add_argument("--task", default="tabletop_pick_place", help="Initial station task")
    p.add_argument("--seed", type=int, default=0, help="Initial tabletop randomization seed")
    p.add_argument("--preview-hz", type=float, default=10.0, help="Live camera preview rate during execution")
    p.add_argument(
        "--idle-preview-hz",
        type=float,
        default=None,
        help="Idle live camera preview rate in Hz (default: 10.0 for galbot_g1, 0.0 for sim)",
    )
    p.add_argument("--preview-scale", type=float, default=1.0, help="Scale factor for live preview JPEGs")
    p.add_argument(
        "--sim-clock",
        default="lockstep",
        choices=("lockstep", "realtime"),
        help="Simulation clock mode (lockstep or realtime)",
    )
    p.add_argument(
        "--leg-profile",
        default="raised",
        choices=("raised", "low"),
        help="Torso leg joint profile (raised or low)",
    )
    p.add_argument(
        "--wrist-tilt-deg",
        type=float,
        default=0.0,
        help="Extra downward pitch in degrees for wrist cameras (sim)",
    )
    p.add_argument("--config", default=None, help="Path to g1_station.json config file (real G1)")
    p.add_argument("--hpu-url", default=None, help="HPU bridge URL, e.g. tcp://192.168.1.88:8780 (real G1)")
    ctrl = p.add_mutually_exclusive_group()
    ctrl.add_argument(
        "--readonly",
        dest="readonly",
        action="store_true",
        default=True,
        help="Read-only mode: zero write RPCs sent to HPU (default for real G1)",
    )
    ctrl.add_argument(
        "--enable-control",
        dest="readonly",
        action="store_false",
        help="Enable live motion commands on real G1 (requires HPU bridge --enable-control)",
    )
    p.add_argument(
        "--track",
        default="track2",
        choices=("track2", "track1"),
        help="Real G1 control track: track2 (IK+joint) or track1 (WBC end-effector xyzw)",
    )
    p.add_argument(
        "--batch",
        action="store_true",
        default=False,
        help="Send Track 2 action chunks via cmd_joints_batch",
    )
    p.add_argument("--head-tilt-deg", type=float, default=None, help="Override head fisheye rectify downward tilt (deg; e.g. 23.5 with --head-cy 180)")
    p.add_argument("--head-f-new", type=float, default=None, help="Override head fisheye rectify focal length (px)")
    p.add_argument("--head-cx", type=float, default=None, help="Override head rectified principal point cx (px; default out_width/2)")
    p.add_argument("--head-cy", type=float, default=None, help="Override head rectified principal point cy (px; e.g. 180 to match YAM yam_box crop)")
    p.add_argument(
        "--left-wrist-rot",
        type=int,
        default=None,
        choices=(0, 90, 180, 270),
        help="Override left wrist camera clockwise rotation (deg)",
    )
    p.add_argument(
        "--right-wrist-rot",
        type=int,
        default=None,
        choices=(0, 90, 180, 270),
        help="Override right wrist camera clockwise rotation (deg)",
    )
    p.add_argument(
        "--camera-profile",
        default="yam_box",
        choices=("yam_box", "yam"),
        help="Camera resolution profile: yam_box (960x540 + 2x640x360) or yam (512x320 + 2x320x200 compact for hotspot)",
    )
    p.add_argument(
        "--guardrail-mode",
        default="dry_run",
        choices=("dry_run", "tabletop"),
        help="Real G1 safety guardrail profile (dry_run or tabletop)",
    )
    p.add_argument(
        "--max-speed-scale",
        type=float,
        default=0.25,
        help="Max playback speed cap for real G1 (0.10..1.0, default 0.25)",
    )
    p.add_argument(
        "--z-margin",
        type=float,
        default=None,
        help="Override Z-floor margin above z_table_g1 in meters (e.g. 0.020 for tabletop blocks; min 0.005)",
    )
    p.add_argument(
        "--min-inter-arm-dist",
        type=float,
        default=None,
        help="Override minimum inter-arm distance in meters (e.g. 0.05 for bimanual handover; min 0.03)",
    )
    p.add_argument("--preset", default="real", help="Playground preset name (real)")
    p.add_argument("--record-dir", default=None, help="Directory for station MCAP recordings")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    args = parse_args(argv)
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
