"""Galbot G1 MuJoCo simulation station adapter compatible with Ora StationServer."""

from __future__ import annotations

import collections
import contextlib
import importlib.util
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

if importlib.util.find_spec("ora") is None:
    _ORA_ROOT = Path(__file__).resolve().parents[2] / "Ora"
    if _ORA_ROOT.is_dir() and str(_ORA_ROOT) not in sys.path:
        sys.path.insert(0, str(_ORA_ROOT))

from ora.playground.presets import PRESETS  # noqa: E402

from g1_ora.kinematics.frame_align import (  # noqa: E402
    DELTA_T_DEFAULT,
    decode_action_chunk,
    mujoco_grip_to_ora,
    ora_grip_to_mujoco,
)
from g1_ora.kinematics.ik_7dof import (  # noqa: E402
    DEFAULT_G1_XML,
    DEFAULT_HEAD_Q,
    DEFAULT_LEG_Q,
    FOHChunkPlayer,
    G1_HOME_LOW_Q16,
    G1_HOME_Q16,
    G1_ZERO_Q16,
    GRIPPER_JOINTS,
    HEAD_JOINTS,
    LEFT_ARM_JOINTS,
    LEG_JOINTS,
    LOW_LEG_Q,
    RIGHT_ARM_JOINTS,
    G1ArmIK7DoF,
    QuinticRamp,
    q16_to_q14,
)
from g1_ora.safety.guardrails import (  # noqa: E402
    GuardrailConfig,
    SafetyGuardrails,
    WatchdogMonitor,
)
from g1_ora.sim.scene import (  # noqa: E402
    TRAY_HALF_INNER,
    TRAY_POS,
    Z_TABLE_G1,
    compile_g1_tabletop_model,
    randomize_objects,
)
from g1_ora.sim.view import G1StationView  # noqa: E402
from g1_ora.sim.viser_view import G1ViserView  # noqa: E402

CONTROL_DT = 1.0 / 30.0
IDLE_FROM_REST_S = 1.0
AT_HOME_EPS = 0.05
HOME_RAMP_S = 3.0

TOP_SHAPE = (540, 960, 3)
WRIST_SHAPE = (360, 640, 3)
CAMERAS = ("top", "left_wrist", "right_wrist")

TASKS: dict[str, str] = {
    "tabletop_pick_place": "pick up the red block and place it in the tray",
}


class Job:
    """Handle for a queued/playing streamed action chunk."""

    def __init__(
        self,
        identity: float,
        knots: np.ndarray | None = None,
        stationary: np.ndarray | None = None,
        skipped: bool = False,
    ) -> None:
        self.identity = float(identity)
        self.knots = knots
        self.stationary = stationary
        self.skipped = bool(skipped)
        self.started: Future = Future()
        self.done: Future = Future()
        self.prepared_at: float = time.monotonic()
        self.lookahead: bool = True


class GalbotG1SimStation:
    """Phase 2 MuJoCo simulation StationAdapter for Galbot G1."""

    name = "Galbot G1 Sim (MuJoCo)"
    rec_tap: Callable[..., Any] | None = None
    on_phase: Callable[[str], None] | None = None

    def __init__(
        self,
        task: str = "tabletop_pick_place",
        seed: int = 0,
        *,
        view: bool = True,
        view_port: int | None = None,
        preset: str = "real",
        sim_clock: str | None = "lockstep",
        leg_profile: str = "raised",
        wrist_tilt_deg: float = 0.0,
        guardrail_config: GuardrailConfig | None = None,
        xml_path: str | Path | None = None,
    ) -> None:
        self.task = self._check_task(task or "tabletop_pick_place")
        self.prompt = TASKS[self.task]
        self.seed = int(seed)

        if preset != "real":
            raise ValueError(f"Unknown preset {preset!r} (this station supports: 'real')")
        if sim_clock is None:
            sim_clock = "lockstep"
        if sim_clock not in ("lockstep", "realtime"):
            raise ValueError(
                f"Unknown sim_clock {sim_clock!r} (this station supports: 'lockstep', 'realtime')"
            )
        self.preset_name = "real"
        self.sim_clock = str(sim_clock)
        self.rt: bool = self.sim_clock == "realtime"
        self.clock: float = time.monotonic()
        self.stalls: int = 0
        self.stall_s: float = 0.0

        if leg_profile == "raised":
            self.leg_q = DEFAULT_LEG_Q.copy()
            self._home_q16 = G1_HOME_Q16.copy()
        elif leg_profile == "low":
            self.leg_q = LOW_LEG_Q.copy()
            self._home_q16 = G1_HOME_LOW_Q16.copy()
        else:
            raise ValueError(f"Unknown leg_profile {leg_profile!r} (this station supports: 'raised', 'low')")
        self.leg_profile = str(leg_profile)
        self.wrist_tilt_deg = float(wrist_tilt_deg)
        self.head_q = DEFAULT_HEAD_Q.copy()

        self.guardrails = SafetyGuardrails(guardrail_config)
        self.watchdog = WatchdogMonitor(self.guardrails.config)

        ik_xml = DEFAULT_G1_XML if xml_path is None else Path(xml_path)
        self.kin = G1ArmIK7DoF(
            xml_path=ik_xml,
            leg_q=self.leg_q,
            head_q=self.head_q,
            control_dt=CONTROL_DT,
            home_q16=self._home_q16,
        )
        self.ik_bounds = self.kin.bounds16

        self.model, self.data, self._scene_meta = compile_g1_tabletop_model(
            seed=self.seed,
            leg_q=self.leg_q,
            head_q=self.head_q,
            wrist_tilt_deg=self.wrist_tilt_deg,
            q16=self._home_q16,
        )
        self._bind_model_indices(self.model)
        self.mj_bounds = self._extract_mj_bounds16(self.model)
        self.bounds = self.ik_bounds

        self.lock = threading.Lock()
        self.cam = ThreadPoolExecutor(1, thread_name_prefix="g1-cam")
        self._cam_data = mujoco.MjData(self.model)
        self._renderer_top: mujoco.Renderer | None = None
        self._renderer_wrist: mujoco.Renderer | None = None
        self._copy_ring: list[mujoco.MjData] = [mujoco.MjData(self.model) for _ in range(8)]
        self._copy_ring_idx = 0

        self.view: G1StationView | None = G1StationView() if view else None
        self.viser: G1ViserView | None = None
        if self.view is not None:
            self.view.bind(self.model)
            if view_port is not None:
                self.viser = G1ViserView(
                    port=int(view_port),
                    camera=self.view.home,
                    on_camera=self.view.follow,
                    pose=self._pose,
                )
                self.view.on_aim = self.viser.aim

        self.timing: dict[str, Any] = {}
        self.metrics: dict[str, Any] = self._build_metrics()
        self.speed: float = 1.0
        self.chunk_shown: bool = True
        self.gravity_mode: bool = False

        self.hold: np.ndarray = self._home_q16.copy()
        self._prev_cmd16: np.ndarray = self._home_q16.copy()
        self.engine: FOHChunkPlayer | None = None
        self._engine_widened: bool = False
        self.homing: QuinticRamp | None = None
        self.home_done: Future | None = None
        self.jobs: dict[float, Job] = {}
        self.pending: collections.deque[Job] = collections.deque()

        self.tail: np.ndarray | None = None
        self.prev: np.ndarray | None = None
        self.anchor20: np.ndarray | None = None
        self.idle_since: float | None = None
        self.last_identity: float = 0.0
        self.had_started: bool = False
        self.underflows: int = 0
        self._phase: Any = None

        self.stop = False
        self.running = True
        self._settled = False

        sys.setswitchinterval(0.001)
        if self.viser is not None:
            self._show(wait=True)

        self.thread = threading.Thread(target=self._physics, name="g1-physics", daemon=True)
        self.thread.start()

    @property
    def fault_version(self) -> int:
        return self.watchdog.fault_version

    @staticmethod
    def _check_task(task: str) -> str:
        if task not in TASKS:
            raise ValueError(f"Unknown task {task!r} (available: {', '.join(sorted(TASKS))})")
        return task

    def _bind_model_indices(self, model: mujoco.MjModel) -> None:
        self._leg_qpos = np.array([model.jnt_qposadr[model.joint(n).id] for n in LEG_JOINTS], dtype=np.int32)
        self._leg_dof = np.array([model.jnt_dofadr[model.joint(n).id] for n in LEG_JOINTS], dtype=np.int32)
        self._head_qpos = np.array([model.jnt_qposadr[model.joint(n).id] for n in HEAD_JOINTS], dtype=np.int32)
        self._head_dof = np.array([model.jnt_dofadr[model.joint(n).id] for n in HEAD_JOINTS], dtype=np.int32)
        self._l_arm_qpos = np.array([model.jnt_qposadr[model.joint(n).id] for n in LEFT_ARM_JOINTS], dtype=np.int32)
        self._r_arm_qpos = np.array([model.jnt_qposadr[model.joint(n).id] for n in RIGHT_ARM_JOINTS], dtype=np.int32)
        self._grip_qpos = np.array([model.jnt_qposadr[model.joint(n).id] for n in GRIPPER_JOINTS], dtype=np.int32)

        joint_to_act: dict[str, int] = {}
        for act_id in range(model.nu):
            if model.actuator_trntype[act_id] == mujoco.mjtTrn.mjTRN_JOINT:
                jnt_id = int(model.actuator_trnid[act_id, 0])
                if jnt_id >= 0:
                    joint_to_act[model.joint(jnt_id).name] = act_id

        self._leg_act = np.array([joint_to_act[n] for n in LEG_JOINTS], dtype=np.int32)
        self._head_act = np.array([joint_to_act[n] for n in HEAD_JOINTS], dtype=np.int32)
        self._l_arm_act = np.array([joint_to_act[n] for n in LEFT_ARM_JOINTS], dtype=np.int32)
        self._r_arm_act = np.array([joint_to_act[n] for n in RIGHT_ARM_JOINTS], dtype=np.int32)
        self._grip_act = np.array([joint_to_act[n] for n in GRIPPER_JOINTS], dtype=np.int32)
        self._red_block_body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_block"))

    @staticmethod
    def _extract_mj_bounds16(model: mujoco.MjModel) -> np.ndarray:
        bounds = np.empty((16, 2), dtype=np.float64)
        for i, name in enumerate(LEFT_ARM_JOINTS):
            jid = int(model.joint(name).id)
            bounds[i] = model.jnt_range[jid]
        bounds[7] = [0.0, 1.0]
        for i, name in enumerate(RIGHT_ARM_JOINTS):
            jid = int(model.joint(name).id)
            bounds[8 + i] = model.jnt_range[jid]
        bounds[15] = [0.0, 1.0]
        return bounds

    def _read_q16_locked(self) -> np.ndarray:
        q16 = np.empty(16, dtype=np.float64)
        q16[0:7] = self.data.qpos[self._l_arm_qpos]
        q16[7] = mujoco_grip_to_ora(float(self.data.qpos[self._grip_qpos[0]]))
        q16[8:15] = self.data.qpos[self._r_arm_qpos]
        q16[15] = mujoco_grip_to_ora(float(self.data.qpos[self._grip_qpos[1]]))
        return q16

    def _apply_ctrl_locked(self, q16: np.ndarray) -> None:
        self.data.ctrl[self._leg_act] = self.leg_q
        self.data.ctrl[self._head_act] = self.head_q
        self.data.ctrl[self._l_arm_act] = q16[0:7]
        self.data.ctrl[self._r_arm_act] = q16[8:15]
        self.data.ctrl[self._grip_act[0]] = ora_grip_to_mujoco(float(q16[7]))
        self.data.ctrl[self._grip_act[1]] = ora_grip_to_mujoco(float(q16[15]))

    def _lock_torso_head_locked(self) -> None:
        self.data.qpos[self._leg_qpos] = self.leg_q
        self.data.qvel[self._leg_dof] = 0.0
        self.data.qpos[self._head_qpos] = self.head_q
        self.data.qvel[self._head_dof] = 0.0

    def _build_metrics(self) -> dict[str, Any]:
        red_in_tray = False
        red_z_above = 0.0
        red_id = getattr(self, "_red_block_body_id", -1)
        if red_id >= 0:
            pos = self.data.xpos[red_id]
            if np.all(np.isfinite(pos)):
                rx, ry, rz = float(pos[0]), float(pos[1]), float(pos[2])
                red_z_above = rz - float(Z_TABLE_G1)
                red_in_tray = (
                    abs(rx - float(TRAY_POS[0])) <= float(TRAY_HALF_INNER)
                    and abs(ry - float(TRAY_POS[1])) <= float(TRAY_HALF_INNER)
                    and float(Z_TABLE_G1) <= rz <= float(Z_TABLE_G1) + 0.08
                )
        return {
            "sim_clock": self.sim_clock,
            "underflows": int(getattr(self, "underflows", 0)),
            "stalls": int(getattr(self, "stalls", 0)),
            "stall_s": round(float(getattr(self, "stall_s", 0.0)), 3),
            "gravity": bool(getattr(self, "gravity_mode", False)),
            "faults": len(self.watchdog.faults),
            "sim_time_s": round(float(self.data.time), 3),
            "red_block_in_tray": bool(red_in_tray),
            "red_block_z_above_table_m": round(float(red_z_above), 4),
        }

    def _progress(self, key: str) -> None:
        if self.on_phase is not None:
            self.on_phase(key)

    def _drop_jobs_locked(self, reason: str) -> None:
        for job in list(self.jobs.values()) + list(self.pending):
            for fut in (job.started, job.done):
                if not fut.done():
                    fut.set_result(None)
        self.jobs.clear()
        self.pending.clear()
        if self.home_done is not None and not self.home_done.done():
            self.home_done.set_result(False)
        self.home_done = None

    def _fail_jobs_locked(self, exc: Exception) -> None:
        for job in list(self.jobs.values()) + list(self.pending):
            for fut in (job.started, job.done):
                if not fut.done():
                    fut.set_exception(exc)
        self.jobs.clear()
        self.pending.clear()

    def _copy_locked(self) -> tuple[mujoco.MjData, np.ndarray, float, dict[str, Any]]:
        d = self._copy_ring[self._copy_ring_idx % len(self._copy_ring)]
        self._copy_ring_idx += 1
        mujoco.mj_copyData(d, self.model, self.data)
        q16 = self._read_q16_locked()
        return d, q16, time.monotonic(), dict(self.metrics)

    def _now(self) -> float:
        return time.monotonic() if self.rt else self.clock

    def _hold_world_locked(self, now: float) -> bool | str:
        """Lockstep (under self.lock): False = step; 'idle' = nothing to play; 'stall' = wait for successor chunk."""
        if self.homing is not None:
            return False
        if self.watchdog.held or self.gravity_mode:
            return False
        e = self.engine
        if e is None:
            return False if self.pending else "idle"
        if self.pending:
            return False
        gate = e.gate(now)
        if gate == 2:
            job = self.jobs.get(e.active_identity)
            return "stall" if job is not None and job.lookahead else False
        return "idle" if gate == 1 else False

    # Physics thread -------------------------------------------------------------------------------------------
    def _physics(self) -> None:
        dt = float(self.model.opt.timestep)
        next_tick = time.monotonic()
        stalled: float | None = None
        while not self.stop:
            wall_now = time.monotonic()
            if not self.running:
                stalled = None
                time.sleep(0.005)
                next_tick = time.monotonic()
                continue

            finished_home: Future | None = None
            hold: bool | str = False
            with self.lock:
                if not self.running:
                    stalled = None
                    continue
                rt = self.rt
                if rt:
                    now = wall_now
                    stalled = None
                else:
                    now = self.clock
                    hold = self._hold_world_locked(now)
                    if hold:
                        if hold == "stall":
                            t = time.monotonic()
                            if stalled is None:
                                self.stalls += 1
                            else:
                                self.stall_s += t - stalled
                            stalled = t
                            self.metrics = {
                                **self.metrics,
                                "stalls": int(self.stalls),
                                "stall_s": round(float(self.stall_s), 3),
                            }
                        else:
                            stalled = None
                    else:
                        stalled = None

                if not hold:
                    q_meas = self._read_q16_locked()
                    # Check joint finiteness via watchdog on wall-clock time (never frozen sim clock).
                    self.watchdog.check_health(wall_now, q_meas, (wall_now, wall_now, wall_now), wall_now)

                    if self.homing is not None:
                        q_cmd, done = self.homing.sample(now)
                        self.hold = q_cmd
                        if done:
                            self.homing = None
                            finished_home = self.home_done
                            self.home_done = None
                        active_bounds = self.mj_bounds
                    elif self.watchdog.held or self.gravity_mode:
                        active_bounds = self.mj_bounds
                    else:
                        try:
                            self._stream_locked(now)
                        except (ValueError, RuntimeError) as exc:
                            detail = f"FOH playback rejected: {exc}"
                            self.watchdog.latch_fault("foh", detail, active=False)
                            self._fail_jobs_locked(RuntimeError(detail))
                            self.engine = None
                            self.tail = None
                            self.prev = None
                            self.anchor20 = None
                        active_bounds = self.mj_bounds

                    safe_q, warnings, fault_tripped = self.guardrails.filter_joint_command(
                        self._prev_cmd16,
                        self.hold,
                        active_bounds,
                        dt=dt,
                    )
                    if fault_tripped:
                        detail = f"Joint step guardrail fault: {'; '.join(warnings)}"
                        self.watchdog.latch_fault("guardrails", detail, active=False)
                        self._fail_jobs_locked(RuntimeError(detail))
                        self.engine = None
                        self.homing = None
                        if self.home_done is not None and not self.home_done.done():
                            self.home_done.set_result(False)
                            self.home_done = None
                        self.tail = None
                        self.prev = None
                        self.anchor20 = None
                    self.hold = safe_q
                    self._prev_cmd16 = safe_q.copy()

                    self._apply_ctrl_locked(self.hold)
                    mujoco.mj_step(self.model, self.data)
                    self._lock_torso_head_locked()
                    if not rt:
                        self.clock = now + dt
                    self.metrics = self._build_metrics()

                    tap = self.rec_tap
                    if tap is not None:
                        tap(wall_now, float(self.data.time), q16_to_q14(q_meas), q16_to_q14(self.hold))

            if hold:
                time.sleep(0.0005)
                next_tick = time.monotonic()
                continue

            if finished_home is not None and not finished_home.done():
                finished_home.set_result(True)

            next_tick += dt
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.05:
                next_tick = time.monotonic()

    def _stream_locked(self, now: float) -> None:
        if self.engine is None:
            if not self.pending:
                return
            outside_ik = bool(
                np.any((self.hold < self.ik_bounds[:, 0]) | (self.hold > self.ik_bounds[:, 1]))
            )
            if outside_ik:
                bounds = self.ik_bounds.copy()
                bounds[:, 0] = np.minimum(bounds[:, 0], self.hold)
                bounds[:, 1] = np.maximum(bounds[:, 1], self.hold)
                recovery = False
            else:
                bounds = self.ik_bounds
                recovery = self.had_started
            self._engine_widened = outside_ik
            self.engine = FOHChunkPlayer(
                CONTROL_DT / self.speed,
                bounds,
                self.hold,
                now,
                recovery=recovery,
                speed=self.speed,
            )
        e = self.engine
        while self.pending and not e.nq:
            job = self.pending.popleft()
            ready = max(job.prepared_at, now) if self.rt else min(job.prepared_at, e.last_time)
            assert job.knots is not None and job.stationary is not None
            e.enqueue(
                job.identity,
                job.knots,
                ready,
                stationary_arms=np.asarray(job.stationary, dtype=bool),
            )
            self.jobs[job.identity] = job

        before = e.underflows
        self.hold = e.sample(now)
        self.underflows += e.underflows - before
        self.had_started = e.started_once
        if self._engine_widened and e.started_once:
            pos = e.position
            if np.all((pos >= self.ik_bounds[:, 0] - 1e-9) & (pos <= self.ik_bounds[:, 1] + 1e-9)):
                e.bounds = self.ik_bounds.copy()
                self._engine_widened = False

        for identity, row, count, _ in e.events:
            job = self.jobs.get(identity)
            if job is None:
                continue
            if row == 0 and not job.started.done():
                job.started.set_result(self._copy_locked())
            if row == count:
                self.metrics = self._build_metrics()
                if not job.done.done():
                    job.done.set_result(dict(self.metrics))
                self.jobs.pop(identity, None)
        e.events.clear()

        idle = e.active_identity is None and not e.nq and not self.pending
        self.idle_since = (self.idle_since or now) if idle else None

    # Camera thread (EGL affinity) -----------------------------------------------------------------------------
    def _ensure_renderers_on_cam(self) -> tuple[mujoco.Renderer, mujoco.Renderer]:
        if self._renderer_top is None:
            self._renderer_top = mujoco.Renderer(self.model, height=TOP_SHAPE[0], width=TOP_SHAPE[1])
        if self._renderer_wrist is None:
            self._renderer_wrist = mujoco.Renderer(self.model, height=WRIST_SHAPE[0], width=WRIST_SHAPE[1])
        return self._renderer_top, self._renderer_wrist

    def _close_renderers_on_cam(self) -> None:
        for attr in ("_renderer_top", "_renderer_wrist"):
            r = getattr(self, attr, None)
            if r is not None:
                with contextlib.suppress(Exception):
                    r.close()
                setattr(self, attr, None)

    def _render_images(self, snap: tuple[mujoco.MjData, np.ndarray, float, dict[str, Any]]) -> list[np.ndarray]:
        snap_data = snap[0]
        mujoco.mj_copyData(self._cam_data, self.model, snap_data)
        mujoco.mj_forward(self.model, self._cam_data)
        r_top, r_wrist = self._ensure_renderers_on_cam()

        r_top.update_scene(self._cam_data, camera="top")
        top_rgb = np.ascontiguousarray(np.asarray(r_top.render(), dtype=np.uint8))

        r_wrist.update_scene(self._cam_data, camera="left_wrist")
        left_rgb = np.ascontiguousarray(np.asarray(r_wrist.render(), dtype=np.uint8))

        r_wrist.update_scene(self._cam_data, camera="right_wrist")
        right_rgb = np.ascontiguousarray(np.asarray(r_wrist.render(), dtype=np.uint8))

        return [top_rgb, left_rgb, right_rgb]

    def _observe(
        self,
        snap: tuple[mujoco.MjData, np.ndarray, float, dict[str, Any]] | None,
        jpeg_fn: Callable[[np.ndarray], bytes] | None = None,
    ) -> dict[str, Any]:
        if snap is None:
            with self.lock:
                snap = self._copy_locked()
        images = self._render_images(snap)
        q16 = snap[1]
        state = np.asarray(self.kin.encode_q16(q16), dtype=np.float32)
        q14 = q16_to_q14(q16)
        jpegs = [jpeg_fn(im) for im in images] if jpeg_fn is not None else None
        with self.lock:
            self.anchor20 = state.astype(np.float64)
        out: dict[str, Any] = {
            "images": images,
            "state": state,
            "q": q14,
            "metrics": snap[3],
            "prompt": self.prompt,
            "t_copy": float(snap[2]),
        }
        if jpegs is not None:
            out["jpegs"] = jpegs
        return out

    # StationAdapter & streaming surface -----------------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        catalog = [
            {
                "suite": "G1 Tabletop",
                "tasks": [
                    {
                        "name": name,
                        "prompt": prompt,
                        "ready": True,
                    }
                    for name, prompt in TASKS.items()
                ],
            }
        ]
        out: dict[str, Any] = {
            "task": self.task,
            "prompt": self.prompt,
            "seed": self.seed,
            "gripper": "linear",
            "shapes": [TOP_SHAPE, WRIST_SHAPE, WRIST_SHAPE],
            "state_dim": 20,
            "preset": self.preset_name,
            "presets": {"real": PRESETS["real"]},
            "sim_clock": self.sim_clock,
            "sim_clocks": ["lockstep", "realtime"],
            "catalog": catalog,
            "arms": [
                {
                    "id": "galbot_g1",
                    "label": "Galbot G1",
                    "detail": "Galbot G1 bimanual, 7 DoF per arm",
                }
            ],
            "home": "home pose",
            "fault": self.fault_state(),
        }
        if self.view is not None:
            out["view"] = self.view.describe()
        if self.viser is not None:
            out["view_port"] = int(self.viser.port)
        return out

    def joints(self) -> np.ndarray:
        with self.lock:
            q16 = self._read_q16_locked()
        return q16_to_q14(q16)

    def views(self) -> list[np.ndarray]:
        with self.lock:
            snap = self._copy_locked()
        return self.cam.submit(self._render_images, snap).result()

    def frames(self) -> list[np.ndarray]:
        return self.views()

    def task_preview(self, task: str) -> bytes:
        import cv2

        self._check_task(task)
        model, data, _ = compile_g1_tabletop_model(
            seed=0,
            leg_q=self.leg_q,
            head_q=self.head_q,
            wrist_tilt_deg=self.wrist_tilt_deg,
            q16=self._home_q16,
        )
        renderer = mujoco.Renderer(model, height=TOP_SHAPE[0], width=TOP_SHAPE[1])
        try:
            renderer.update_scene(data, camera="top")
            rgb = np.asarray(renderer.render(), dtype=np.uint8)
        finally:
            renderer.close()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("JPEG encode failed for task preview")
        return buf.tobytes()

    def capture(self, snapshot=None, jpeg=None) -> dict[str, Any]:
        if snapshot is None and self._phase is not None:
            snapshot, self._phase = self._phase, None
        return self.cam.submit(self._observe, snapshot, jpeg).result()

    def capture_started(self, job: Job, jpeg_fn: Callable[[np.ndarray], bytes]) -> Future:
        out: Future = Future()

        def _done(f: Future) -> None:
            if out.done():
                return
            exc = f.exception()
            if exc is not None:
                out.set_exception(exc)
            else:
                out.set_result(f.result())

        def _on_start(f: Future) -> None:
            if out.done():
                return
            exc = f.exception()
            if exc is not None:
                out.set_exception(exc)
                return
            snap = f.result()
            if snap is None:
                out.set_result(None)
                return
            try:
                self.cam.submit(self._observe, snap, jpeg_fn).add_done_callback(_done)
            except RuntimeError as e:
                out.set_exception(e)

        job.started.add_done_callback(_on_start)
        return out

    def _latch_submit_fault(self, detail: str) -> None:
        self.watchdog.latch_fault("guardrails", detail, active=False)
        with self.lock:
            self._fail_jobs_locked(RuntimeError(detail))
            self.engine = None
            self.tail = None
            self.prev = None
            self.anchor20 = None

    def submit(self, actions, speed: float = 1.0, lookahead: bool = True) -> Job:
        if self.watchdog.held:
            detail = "; ".join(f"{f['device']}: {f['detail']}" for f in self.fault_state()["faults"])
            raise RuntimeError(f"Station held ({detail}): Resume or Home")

        speed_f = float(speed)
        if not np.isfinite(speed_f) or not (0.25 <= speed_f <= 1.0):
            raise ValueError(f"Playback speed must be between 0.25 and 1.0, got {speed}")

        actions_arr = np.asarray(actions, dtype=np.float64).reshape(-1, 20)
        if actions_arr.shape[0] < 1 or not np.all(np.isfinite(actions_arr)):
            raise ValueError(f"actions must be finite with shape (H, 20) and H >= 1, got {actions_arr.shape}")

        with self.lock:
            if self.anchor20 is None:
                job = Job(0.0, None, None, skipped=True)
                job.started.set_result(None)
                job.done.set_result({**self.metrics, "skipped": "chunk planned before home / reset"})
                return job

            now = self._now()
            measured = self._read_q16_locked()
            rest = self.engine is None or (self.idle_since is not None and now - self.idle_since > IDLE_FROM_REST_S)
            seed = measured if self.tail is None else self.tail.copy()
            previous = None if rest or self.prev is None else self.prev.copy()
            anchor = self.anchor20.copy()

        # Check Cartesian TCP guardrails G1-G3 before solving IK.
        t0 = time.monotonic()
        goals = decode_action_chunk(actions_arr, anchor, delta_t=self.kin.delta_t)
        (p_l_prev, _), (p_r_prev, _) = self.kin.tcp_poses(seed)
        actions_safe = actions_arr.copy()
        for row_idx, ((p_l, _r_l, _g_l), (p_r, _r_r, _g_r)) in enumerate(goals):
            outcome = self.guardrails.check_tcp_targets(p_l, p_r, p_l_prev, p_r_prev)
            if not outcome.accepted or outcome.fault_tripped:
                reason = "; ".join(outcome.reasons) or "tcp_guardrail_rejected"
                detail = f"Cartesian guardrail rejected chunk: {reason}"
                self._latch_submit_fault(detail)
                raise RuntimeError(detail)
            if outcome.warnings:
                actions_safe[row_idx, 0:3] = (outcome.p_left + self.kin.delta_t) - anchor[0:3]
                actions_safe[row_idx, 10:13] = (outcome.p_right + self.kin.delta_t) - anchor[10:13]
            p_l_prev = outcome.p_left
            p_r_prev = outcome.p_right

        safe_seed = np.clip(seed, self.ik_bounds[:, 0], self.ik_bounds[:, 1])
        knots, stationary, ik_metrics = self.kin.plan(actions_safe, anchor, safe_seed, previous)

        # Check per-knot joint step guardrail and elbow tabletop clearance.
        q_prev_knot = safe_seed
        safe_knots = np.empty_like(knots)
        elbow_min_z = float("inf")
        elbow_clearance_ok = True
        elbow_hard_floor = self.guardrails.config.z_table_g1 + 0.01
        for row_idx in range(knots.shape[0]):
            safe_q, warnings, fault_tripped = self.guardrails.filter_joint_command(
                q_prev_knot,
                knots[row_idx],
                self.ik_bounds,
                dt=CONTROL_DT,
            )
            if fault_tripped:
                reason = "; ".join(warnings) or "joint_step_fault"
                detail = f"Joint guardrail fault: {reason}"
                self._latch_submit_fault(detail)
                raise RuntimeError(detail)
            p_el_l, p_el_r = self.kin.elbow_positions(safe_q)
            row_el_min = min(float(p_el_l[2]), float(p_el_r[2])) if np.all(np.isfinite(p_el_l)) and np.all(np.isfinite(p_el_r)) else float("-inf")
            elbow_min_z = min(elbow_min_z, row_el_min)
            el_ok, el_warnings = self.guardrails.check_elbow_clearance(p_el_l, p_el_r)
            if not el_ok:
                elbow_clearance_ok = False
                if not np.isfinite(row_el_min) or row_el_min < elbow_hard_floor:
                    reason = "; ".join(el_warnings) or "elbow_collision"
                    detail = f"Elbow clearance guardrail fault: {reason}"
                    self._latch_submit_fault(detail)
                    raise RuntimeError(detail)
            safe_knots[row_idx] = safe_q
            q_prev_knot = safe_q

        self.timing = {
            "plan_ms": (time.monotonic() - t0) * 1e3,
            "elbow_min_z_m": float(elbow_min_z),
            "elbow_clearance_ok": bool(elbow_clearance_ok),
            **ik_metrics,
        }

        if safe_knots.shape[0] == 1:
            safe_knots = np.repeat(safe_knots, 2, axis=0)

        with self.lock:
            if self.anchor20 is None:
                job = Job(0.0, None, None, skipped=True)
                job.started.set_result(None)
                job.done.set_result({**self.metrics, "skipped": "chunk cancelled by home / reset"})
                return job

            self.gravity_mode = False
            if self.engine is not None and speed_f != self.speed and self.engine.active_identity is None and not self.engine.nq:
                self.engine = None
            if self.engine is None:
                self.speed = speed_f

            identity = max(time.monotonic(), self.last_identity + 1e-6)
            self.last_identity = identity
            job = Job(identity, safe_knots, stationary)
            job.lookahead = bool(lookahead)
            job.prepared_at = self._now()
            self.tail = safe_knots[-1].copy()
            self.prev = safe_knots[-2].copy()
            e = self.engine
            if e is None or (e.active_identity is None and not e.nq and not self.pending):
                job.started.set_result(self._copy_locked())
            self.pending.append(job)
            self.running = True

        if self.chunk_shown:
            if self.view is not None:
                self.view.predictions(actions_safe, anchor, self.kin.delta_t)
            if self.viser is not None:
                self.viser.predictions(actions_safe, anchor, self.kin.delta_t)
        return job

    def execute(
        self,
        actions,
        anchor,
        on_tick: Callable[[dict[str, Any]], None] | None,
        speed: float = 1.0,
        on_start: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        if anchor is not None:
            with self.lock:
                if self.anchor20 is None:
                    self.anchor20 = np.asarray(anchor, dtype=np.float64).reshape(20).copy()
        job = self.submit(actions, speed=speed, lookahead=True)
        snap = job.started.result()
        if on_start is not None:
            self._phase = snap
            on_start()
        while not job.done.done():
            time.sleep(1.0 / 30.0)
            if on_tick is not None:
                on_tick(self.metrics)
        return job.done.result()

    def _ramp_to(
        self,
        target16: np.ndarray,
        on_tick: Callable[[dict[str, Any]], None] | None,
        *,
        speed: float = 1.0,
        relax: bool = False,
        if_away: bool = False,
    ) -> dict[str, Any]:
        target = np.asarray(target16, dtype=np.float64).reshape(16).copy()
        if if_away:
            with self.lock:
                self.watchdog.resume()
                q_cur = self._read_q16_locked()
            if float(np.max(np.abs(q_cur - target))) < AT_HOME_EPS:
                return {**self.metrics, "at_home": True}

        t0 = time.monotonic()
        self.hide_chunk()
        with self.lock:
            self.watchdog.resume()
            self._drop_jobs_locked("home")
            self.engine = None
            self._engine_widened = False
            self.tail = None
            self.prev = None
            self.anchor20 = None
            self.had_started = False
            self.gravity_mode = False
            home_done = Future()
            self.home_done = home_done
            self.homing = QuinticRamp(self.hold, target, duration_s=HOME_RAMP_S, start_time=self._now())
            self.running = True

        while not home_done.done():
            time.sleep(1.0 / 30.0)
            if on_tick is not None:
                on_tick(self.metrics)
        time.sleep(0.15)
        if relax:
            self.set_gravity(True)
        self.timing = {"home_ms": (time.monotonic() - t0) * 1e3}
        self.chunk_shown = True
        return dict(self.metrics)

    def home(
        self,
        on_tick: Callable[[dict[str, Any]], None] | None = None,
        speed: float = 1.0,
        relax: bool = False,
        if_away: bool = False,
        **_,
    ) -> dict[str, Any]:
        return self._ramp_to(self._home_q16, on_tick, speed=speed, relax=relax, if_away=if_away)

    def zero(
        self,
        on_tick: Callable[[dict[str, Any]], None] | None = None,
        speed: float = 1.0,
        relax: bool = False,
        **_,
    ) -> dict[str, Any]:
        return self._ramp_to(G1_ZERO_Q16, on_tick, speed=speed, relax=relax, if_away=False)

    def reset(
        self,
        seed: int | None = None,
        task: str | None = None,
        variant: str | None = None,
        randomization: dict | None = None,
    ) -> dict[str, Any]:
        del variant, randomization
        t0 = time.perf_counter()
        prev_task = self.task
        if task is not None:
            self.task = self._check_task(task)
            self.prompt = TASKS[self.task]
        task_changed = task is not None and self.task != prev_task
        if seed is not None:
            self.seed = int(seed)
        else:
            self.seed = 0 if task_changed else self.seed + 1

        self._progress("reset")
        with self.lock:
            was_running = self.running
            self.running = False
            self.watchdog.resume()
            self._drop_jobs_locked("episode reset")
            self.engine = None
            self._engine_widened = False
            self.homing = None
            self.tail = None
            self.prev = None
            self.anchor20 = None
            self.had_started = False
            self.idle_since = None
            self.underflows = 0
            self.stalls = 0
            self.stall_s = 0.0
            self.rt = self.sim_clock == "realtime"
            self.clock = time.monotonic()
            self.last_identity = 0.0
            self.gravity_mode = False
            self.hold = self._home_q16.copy()
            self._prev_cmd16 = self._home_q16.copy()
            self._scene_meta["object_poses"] = randomize_objects(
                self.model,
                self.data,
                self.seed,
                q16=self._home_q16,
                leg_q=self.leg_q,
                head_q=self.head_q,
            )
            self.metrics = self._build_metrics()
            self.running = was_running

        self._progress("show")
        if self.view is not None:
            self.view.bind(self.model)
        self._show(wait=False)
        self.chunk_shown = True
        self.timing = {"reset_s": time.perf_counter() - t0}
        return self.describe()

    def set_preset(self, name: str, sim_clock: str | None = None) -> dict[str, Any]:
        if name != "real":
            raise ValueError(f"Unknown preset {name!r} (this station supports: 'real')")
        if sim_clock not in (None, "lockstep", "realtime"):
            raise ValueError(
                f"Unknown sim_clock {sim_clock!r} (this station supports: 'lockstep', 'realtime')"
            )
        with self.lock:
            self.preset_name = "real"
            if sim_clock is not None:
                was_rt = self.rt
                self.sim_clock = str(sim_clock)
                self.rt = self.sim_clock == "realtime"
                if self.rt != was_rt:
                    if not self.rt:
                        e_last = self.engine.last_time if self.engine is not None else 0.0
                        self.clock = max(time.monotonic(), e_last)
                    elif self.engine is not None and self.engine.last_time > time.monotonic():
                        self.engine = None
                        self.tail = None
                        self.prev = None
                        self.idle_since = None
            self.metrics = self._build_metrics()
        return self.describe()

    def set_gravity(self, on: bool) -> dict[str, Any]:
        with self.lock:
            self.gravity_mode = bool(on)
            if self.gravity_mode:
                self._drop_jobs_locked("gravity hold")
                self.engine = None
                self.homing = None
                self.tail = None
                self.prev = None
                self.anchor20 = None
                self.had_started = False
                # Hold current joint angles via position ctrl (never drop arms under gravity).
                q_cur = self._read_q16_locked()
                self.hold = q_cur
                self._prev_cmd16 = q_cur.copy()
                self._apply_ctrl_locked(self.hold)
            self.metrics = self._build_metrics()
        return self.hardware()

    def hardware(self) -> dict[str, Any]:
        return {
            "online": True,
            "gravity": bool(self.gravity_mode),
            "mode": "hold",
            "fault": self.fault_state(),
            "gripper": {
                "modes": ["FORCE_POS"],
                "torque_cap_nm": 10.0,
                "velocity_limit_rad_s": 0.2,
                "clog_limiter": False,
            },
        }

    def gripper_mode(self, mode: str | None, torque_cap_nm: float = 10.0) -> dict[str, Any]:
        del mode, torque_cap_nm
        return self.hardware()

    def gripper_velocity(self, rad_s: float = 0.2) -> dict[str, Any]:
        del rad_s
        return self.hardware()

    def fault_state(self) -> dict[str, Any]:
        return self.watchdog.fault_state()

    def resume(self) -> dict[str, Any]:
        return self.watchdog.resume()

    def settle(self) -> None:
        self._settled = True

    def hide_chunk(self) -> None:
        self.chunk_shown = False
        if self.view is not None:
            self.view.clear_predictions()
        if self.viser is not None:
            self.viser.clear_predictions()

    def drain(self) -> None:
        with self.lock:
            for job in list(self.jobs.values()) + list(self.pending):
                job.lookahead = False

    def _pose(self) -> tuple[mujoco.MjModel | None, np.ndarray | None]:
        with self.lock:
            if self.model is None or self.data is None or self.view is None:
                return None, None
            return self.model, self.view.snapshot(self.data)[2]

    def _show(self, *, wait: bool = False) -> None:
        if self.viser is None:
            return
        with self.lock:
            pose = (
                self.view.snapshot(self.data)[2]
                if self.view is not None
                else np.concatenate((self.data.qpos.ravel(), self.data.mocap_pos.ravel(), self.data.mocap_quat.ravel()))
            )
            scene_num = self.view.scene if self.view is not None else 1
            done = self.view.touch if self.view is not None else None
        fut = self.viser.show(self.model, pose, scene_num, done)
        if wait:
            fut.result(timeout=60.0)

    def view_frame(self, last: tuple | None) -> tuple[np.ndarray | None, tuple | None]:
        if self.view is None:
            return None, last
        with self.lock:
            if self.model is None or self.data is None:
                return None, last
            pose_snap = self.view.snapshot(self.data)
        return self.view.view_frame(self.model, pose_snap, last)

    def close(self) -> None:
        self.stop = True
        if hasattr(self, "thread") and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        with self.lock:
            self._drop_jobs_locked("station closed")
        with contextlib.suppress(Exception):
            self.cam.submit(self._close_renderers_on_cam).result(timeout=5.0)
        self.cam.shutdown(wait=True)
        if self.view is not None:
            self.view.close()
        if self.viser is not None:
            self.viser.close()


def make(args: Any) -> GalbotG1SimStation:
    """Factory used by g1_ora.adapters.registry.load_adapter."""
    view = getattr(args, "view", True)
    view_port = getattr(args, "view_port", None)
    if not getattr(args, "viser", True):
        view_port = None
    return GalbotG1SimStation(
        task=getattr(args, "task", "tabletop_pick_place") or "tabletop_pick_place",
        seed=int(getattr(args, "seed", 0)),
        view=bool(view),
        view_port=view_port,
        preset=getattr(args, "preset", "real") or "real",
        sim_clock=getattr(args, "sim_clock", "lockstep") or "lockstep",
        leg_profile=getattr(args, "leg_profile", "raised") or "raised",
        wrist_tilt_deg=float(getattr(args, "wrist_tilt_deg", 0.0)),
    )
