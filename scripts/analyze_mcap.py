#!/usr/bin/env python3
"""One-click MCAP diagnostics for Galbot G1 x Ora real-robot recordings.

Reports:
1. Episode overview (station/track, duration, prompts, reasoning turns, faults).
2. Latency breakdown (server total/prepare/generate/decode, e2e obs->action,
   network+overhead, chunk execution duration).
3. Speed & pipelining health (UI requested speed vs inferred effective speed,
   explicit silent-cap warning, underflow count & ratio, camera FPS,
   recommended continuous playback speed for p50/p90 latency, and feasibility
   for 0.35x / 0.40x / 0.50x).
4. Control tracking error (|q_cmd - q_meas|) and measured joint velocity /
   acceleration smoothness metrics for Track 1 WBC vs Track 2 IK comparison.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory

STRIDE_ROWS = 4  # 5-row chunk leaves 4 steps (133.33 ms) for successor delivery at 1.0x
CHUNK_ROWS = 5
CONTROL_HZ = 30.0
STRIDE_MS = (STRIDE_ROWS / CONTROL_HZ) * 1000.0  # 133.33 ms
CHUNK_PLAY_1X_MS = (CHUNK_ROWS / CONTROL_HZ) * 1000.0  # 166.67 ms
STATION_MS = 20.0
SAFETY_FACTOR = 1.1
MIN_SPEED = 0.10
MAX_SPEED = 1.0


def _stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return {
        "n": int(arr.size),
        "min": float(np.min(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
    }


def _recommended_speed(e2e_ms: float | None) -> float | None:
    if e2e_ms is None or not math.isfinite(e2e_ms) or e2e_ms <= 0.0:
        return None
    raw = STRIDE_MS / ((e2e_ms + STATION_MS) * SAFETY_FACTOR)
    stepped = math.floor(raw * 20.0) / 20.0
    if stepped < MIN_SPEED:
        return None
    return min(MAX_SPEED, stepped)


def _speed_budget_ms(speed: float) -> float:
    return (STRIDE_MS / (speed * SAFETY_FACTOR)) - STATION_MS


def _extract_joint_positions(decoded: Any) -> np.ndarray | None:
    joints = getattr(decoded, "joints", None)
    if not joints:
        return None
    vals = [float(getattr(j, "position", float("nan"))) for j in joints]
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    return arr


def analyze_file(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    station_name: str | None = None
    track: str | None = None
    batch: bool | None = None
    prompts: list[str] = []
    reasoning: list[dict[str, Any]] = []
    ui_speeds: list[float] = []
    planned_speeds: list[float] = []
    fault_events: list[dict[str, Any]] = []
    error_events: int = 0

    obs_ts: dict[int, int] = {}
    action_chunk_seen = 0
    policy_action_count = 0
    rejected_actions: list[dict[str, Any]] = []
    skipped_actions: list[dict[str, Any]] = []
    corrected_actions: list[dict[str, Any]] = []
    server_total_ms: list[float] = []
    server_prepare_ms: list[float] = []
    server_generate_ms: list[float] = []
    server_decode_ms: list[float] = []
    e2e_ms: list[float] = []
    net_ms: list[float] = []

    chunk_starts: dict[float, int] = {}
    chunk_exec_ms: list[float] = []
    camera_fps_samples: list[float] = []
    last_underflows: int | None = None
    first_underflows: int | None = None
    last_faults: int | None = None
    full_tracking: list[float] = []
    full_lead: list[float] = []
    sdk_rejected = 0

    state_ts: list[float] = []
    state_q: list[np.ndarray] = []
    cmd_ts: list[float] = []
    cmd_q: list[np.ndarray] = []

    t_start_ns: int | None = None
    t_end_ns: int | None = None

    with file_path.open("rb") as fh:
        reader = make_reader(fh)
        proto_factory = DecoderFactory()
        proto_decoders: dict[int, Any] = {}
        summary = reader.get_summary()
        if summary and summary.statistics and summary.statistics.message_count > 0:
            t_start_ns = int(summary.statistics.message_start_time)
            t_end_ns = int(summary.statistics.message_end_time)

        topics = [
            "/episode",
            "/execution",
            "/observation",
            "/policy/observation",
            "/policy/action",
            "/policy/reasoning",
            "/state",
            "/action_intp",
        ]
        for schema, ch, msg in reader.iter_messages(topics=topics):
            t_ns = int(msg.log_time)
            if t_start_ns is None or t_ns < t_start_ns:
                t_start_ns = t_ns
            if t_end_ns is None or t_ns > t_end_ns:
                t_end_ns = t_ns

            if ch.topic in ("/state", "/action_intp"):
                dec = proto_decoders.get(ch.schema_id)
                if dec is None:
                    dec = proto_factory.decoder_for(ch.message_encoding, schema)
                    proto_decoders[ch.schema_id] = dec
                if dec is None:
                    continue
                decoded = dec(msg.data)
                q = _extract_joint_positions(decoded)
                if q is not None:
                    if ch.topic == "/state":
                        state_ts.append(t_ns * 1e-9)
                        state_q.append(q)
                    else:
                        cmd_ts.append(t_ns * 1e-9)
                        cmd_q.append(q)
                continue

            try:
                d = json.loads(msg.data.decode("utf-8"))
            except Exception:
                continue

            if ch.topic == "/observation":
                count = (d.get("metrics") or {}).get("underflows")
                if first_underflows is None and isinstance(count, (int, float)):
                    first_underflows = int(count)
            elif ch.topic == "/policy/observation":
                seq = d.get("observation_seq")
                rx = d.get("received_monotonic_ns")
                if seq is not None and rx is not None:
                    obs_ts[int(seq)] = int(rx)
            elif ch.topic == "/policy/action":
                policy_action_count += 1
                diag = d.get("diagnostics") or {}
                if track is None and diag.get("track"):
                    track = str(diag["track"])
                if d.get("rejected"):
                    rejected_actions.append({k: d.get(k) for k in ("id", "turn_id", "observation_seq", "reason", "diagnostics")})
                elif not d.get("skipped"):
                    if diag.get("z_corrections"):
                        corrected_actions.append({"id": d.get("id"), "corrections": diag["z_corrections"]})
                    if isinstance(diag.get("speed"), (int, float)):
                        planned_speeds.append(diag["speed"])
                spd = d.get("speed")
                if isinstance(spd, (int, float)) and math.isfinite(float(spd)):
                    ui_speeds.append(float(spd))
            elif ch.topic == "/policy/reasoning":
                txt = str(d.get("text", "")).strip().replace("\n", " ")
                reasoning.append(
                    {
                        "turn_id": d.get("turn_id"),
                        "observation_seq": d.get("observation_seq"),
                        "snippet": txt[:100],
                    }
                )
            elif ch.topic == "/execution":
                ev = d.get("event")
                cid = d.get("chunk")
                if ev == "chunk_start" and cid is not None:
                    chunk_starts[float(cid)] = t_ns
                elif ev == "chunk_done":
                    if cid is not None and float(cid) in chunk_starts:
                        chunk_exec_ms.append((t_ns - chunk_starts[float(cid)]) / 1e6)
                    metrics = d.get("metrics") or {}
                    if isinstance(metrics, dict):
                        if metrics.get("skipped"):
                            skipped_actions.append({"id": d.get("id"), "reason": metrics["skipped"],
                                                    "diagnostics": metrics.get("anchor_diagnostics")})
                        if track is None and metrics.get("track") is not None:
                            track = str(metrics["track"])
                        if batch is None and metrics.get("batch") is not None:
                            batch = bool(metrics["batch"])
                        if isinstance(metrics.get("underflows"), (int, float)):
                            last_underflows = int(metrics["underflows"])
                        if isinstance(metrics.get("faults"), (int, float)):
                            last_faults = int(metrics["faults"])
                        fps_list = metrics.get("camera_fps")
                        if isinstance(fps_list, list):
                            for fv in fps_list:
                                if isinstance(fv, (int, float)) and float(fv) > 0.0:
                                    camera_fps_samples.append(float(fv))
                elif ev in ("error", "fault"):
                    error_events += 1
                    fault_events.append(d)
            elif ch.topic == "/episode":
                ev = d.get("event")
                data = d.get("data") or {}
                if not isinstance(data, dict):
                    continue
                if ev == "g1_control":
                    if isinstance(data.get("faults"), list):
                        last_faults = len(data["faults"])
                    for ack in data.get("sdk") or []:
                        reply = ack.get("reply") or {}
                        if ack.get("error") or not reply.get("ok"):
                            sdk_rejected += 1
                    if data.get("feedback_valid") and data.get("active") and track != "track1":
                        q = np.asarray(data.get("measured_q16"), dtype=float)
                        plan = np.asarray(data.get("planned_q16"), dtype=float)
                        sent = np.asarray(data.get("accepted_q16"), dtype=float)
                        arms = np.r_[0:7, 8:15]
                        if q.shape == plan.shape == sent.shape == (16,):
                            full_tracking.extend(np.abs(plan[arms]-q[arms]).tolist())
                            if not data.get("batch"):
                                full_lead.extend(np.abs(sent[arms]-q[arms]).tolist())
                elif ev == "start":
                    if data.get("station"):
                        station_name = str(data["station"])
                elif ev == "start_episode":
                    pr = data.get("prompt")
                    if pr and str(pr) not in prompts:
                        prompts.append(str(pr))
                elif ev == "user_chat":
                    pr = data.get("text")
                    if pr:
                        prompts.append(f"[chat] {pr}")
                elif ev == "action_chunk":
                    action_chunk_seen += 1
                    tinfo = data.get("timing") or {}
                    srv_total = tinfo.get("total_ms")
                    if isinstance(srv_total, (int, float)):
                        server_total_ms.append(float(srv_total))
                    if isinstance(tinfo.get("prepare_ms"), (int, float)):
                        server_prepare_ms.append(float(tinfo["prepare_ms"]))
                    if isinstance(tinfo.get("generate_ms"), (int, float)):
                        server_generate_ms.append(float(tinfo["generate_ms"]))
                    if isinstance(tinfo.get("decode_ms"), (int, float)):
                        server_decode_ms.append(float(tinfo["decode_ms"]))
                    seq = data.get("observation_seq")
                    rx = data.get("received_monotonic_ns")
                    if seq is not None and rx is not None and int(seq) in obs_ts:
                        e2e = (int(rx) - obs_ts[int(seq)]) / 1e6
                        if e2e >= 0.0:
                            e2e_ms.append(e2e)
                            if isinstance(srv_total, (int, float)):
                                net_ms.append(e2e - float(srv_total))

    duration_s = ((t_end_ns - t_start_ns) / 1e9) if (t_start_ns is not None and t_end_ns is not None) else 0.0

    srv_stats = _stats(server_total_ms)
    prep_stats = _stats(server_prepare_ms)
    gen_stats = _stats(server_generate_ms)
    dec_stats = _stats(server_decode_ms)
    e2e_stats = _stats(e2e_ms)
    net_stats = _stats(net_ms)
    exec_stats = _stats(chunk_exec_ms)
    fps_stats = _stats(camera_fps_samples)

    ui_speed_med = float(np.median(ui_speeds)) if ui_speeds else None
    eff_speed = (CHUNK_PLAY_1X_MS / exec_stats["p50"]) if (exec_stats and exec_stats["p50"] > 0) else None
    planned_speed = float(np.median(planned_speeds)) if planned_speeds else None
    # Extra WBC subdivisions extend playback, even when the station accepted the UI speed.
    cap_reference = planned_speed if planned_speed is not None else eff_speed
    silent_speed_cap = bool(ui_speed_med is not None and cap_reference is not None
                            and ui_speed_med > cap_reference + (1e-6 if planned_speed is not None else 0.05))

    # A station-only recording may have no model events, especially on submit failures.
    action_chunk_seen = max(action_chunk_seen, policy_action_count)
    episode_underflows = (last_underflows - (first_underflows or 0)
                           if last_underflows is not None else None)
    if episode_underflows is not None and episode_underflows < 0:
        episode_underflows = None
    underflow_ratio = (
        (float(episode_underflows) / float(action_chunk_seen))
        if (episode_underflows is not None and action_chunk_seen > 0)
        else None
    )

    rec_p50 = _recommended_speed(e2e_stats["p50"] if e2e_stats else None)
    rec_p90 = _recommended_speed(e2e_stats["p90"] if e2e_stats else None)
    feasibility = {}
    for target_s in (0.15, 0.25, 0.35, 0.40, 0.50):
        budget = _speed_budget_ms(target_s)
        p50_val = e2e_stats["p50"] if e2e_stats else None
        feasibility[f"{target_s:.2f}x"] = {
            "budget_e2e_ms": round(budget, 1),
            "p50_ok": bool(p50_val is not None and p50_val <= budget),
            "p90_ok": bool(e2e_stats is not None and e2e_stats["p90"] <= budget),
        }

    # Tracking error & smoothness metrics from /state and /action_intp
    tracking_stats: dict[str, float] | None = None
    track1_flat_cmd = False
    vel_metrics: dict[str, float] | None = None
    acc_metrics: dict[str, float] | None = None

    if len(state_q) >= 3 and len({q.size for q in state_q}) == 1:
        qs = np.vstack(state_q)
        ts = np.asarray(state_ts, dtype=np.float64)
        dt = np.diff(ts)
        valid = dt > 1e-4
        if np.any(valid):
            dq = np.diff(qs, axis=0)[valid] / dt[valid, None]
            abs_vel = np.abs(dq)
            vel_metrics = {
                "rms_rad_s": float(np.sqrt(np.mean(dq * dq))),
                "p90_rad_s": float(np.percentile(abs_vel, 90)),
                "max_rad_s": float(np.max(abs_vel)),
            }
            if dq.shape[0] >= 2:
                dt_mid = 0.5 * (dt[valid][:-1] + dt[valid][1:])
                valid_a = dt_mid > 1e-4
                if np.any(valid_a):
                    ddq = np.diff(dq, axis=0)[valid_a] / dt_mid[valid_a, None]
                    abs_acc = np.abs(ddq)
                    acc_metrics = {
                        "rms_rad_s2": float(np.sqrt(np.mean(ddq * ddq))),
                        "p90_rad_s2": float(np.percentile(abs_acc, 90)),
                        "max_rad_s2": float(np.max(abs_acc)),
                    }

    if state_q and cmd_q and len(state_q) == len(cmd_q):
        q_s = np.vstack(state_q)
        q_c = np.vstack(cmd_q)
        if q_s.shape == q_c.shape:
            err = np.abs(q_c - q_s)
            tracking_stats = {
                "p50_rad": float(np.percentile(err, 50)),
                "p90_rad": float(np.percentile(err, 90)),
                "max_rad": float(np.max(err)),
            }
            cmd_span = float(np.max(np.ptp(q_c, axis=0)))
            state_span = float(np.max(np.ptp(q_s, axis=0)))
            if cmd_span < 1e-3 and state_span > 1e-2:
                track1_flat_cmd = True
    elif state_q and cmd_q:
        # Fallback: align by nearest timestamp when counts differ
        q_s = np.vstack(state_q)
        t_s = np.asarray(state_ts, dtype=np.float64)
        q_c = np.vstack(cmd_q)
        t_c = np.asarray(cmd_ts, dtype=np.float64)
        if q_s.shape[1] == q_c.shape[1]:
            idx = np.clip(np.searchsorted(t_c, t_s), 0, len(t_c) - 1)
            err = np.abs(q_c[idx] - q_s)
            tracking_stats = {
                "p50_rad": float(np.percentile(err, 50)),
                "p90_rad": float(np.percentile(err, 90)),
                "max_rad": float(np.max(err)),
            }
            cmd_span = float(np.max(np.ptp(q_c, axis=0)))
            state_span = float(np.max(np.ptp(q_s, axis=0)))
            if cmd_span < 1e-3 and state_span > 1e-2:
                track1_flat_cmd = True

    return {
        "file": str(file_path),
        "station": station_name,
        "track": track,
        "batch": batch,
        "duration_s": duration_s,
        "prompts": prompts,
        "reasoning_count": len(reasoning),
        "reasoning": reasoning,
        "action_chunks": action_chunk_seen,
        "rejected_actions": rejected_actions,
        "skipped_actions": skipped_actions,
        "corrected_actions": corrected_actions,
        "error_events": error_events,
        "sdk_rejected_commands": sdk_rejected,
        "final_faults": last_faults,
        "latency_ms": {
            "server_total": srv_stats,
            "server_prepare_p50": prep_stats["p50"] if prep_stats else None,
            "server_generate_p50": gen_stats["p50"] if gen_stats else None,
            "server_decode_p50": dec_stats["p50"] if dec_stats else None,
            "e2e_obs_to_action": e2e_stats,
            "network_overhead": net_stats,
            "chunk_exec": exec_stats,
        },
        "speed": {
            "ui_requested_median": ui_speed_med,
            "planned_median": planned_speed,
            "ui_requested_unique": sorted({round(x, 3) for x in ui_speeds}),
            "effective_inferred": eff_speed,
            "silent_speed_cap": silent_speed_cap,
            "underflows": episode_underflows,
            "underflows_start": first_underflows,
            "underflows_end": last_underflows,
            "underflow_ratio": underflow_ratio,
            "recommended_p50": rec_p50,
            "recommended_p90": rec_p90,
            "feasibility": feasibility,
        },
        "camera_fps": fps_stats,
        "smoothness": {
            "samples": len(state_q),
            "full_planned_tracking_rad": _stats(full_tracking),
            "full_sdk_accepted_lead_rad": _stats(full_lead),
            "tracking_error": tracking_stats,
            "cmd_flat_possible_track1": track1_flat_cmd,
            "velocity": vel_metrics,
            "acceleration": acc_metrics,
        },
    }


def _fmt_stat(label: str, st: dict[str, float] | None, unit: str = "ms") -> str:
    if not st:
        return f"  {label:<24s}: (n/a)"
    return (
        f"  {label:<24s}: min={st['min']:6.1f}  p50={st['p50']:6.1f}  "
        f"p90={st['p90']:6.1f}  max={st['max']:6.1f} {unit} (n={st['n']})"
    )


def print_report(rep: dict[str, Any]) -> None:
    print("=" * 78)
    print(f"FILE     : {rep['file']}")
    print(
        f"STATION  : {rep['station'] or '?'} | track={rep['track'] or '?'} | "
        f"batch={rep['batch']} | duration={rep['duration_s']:.1f}s"
    )
    print(f"PROMPTS  : {rep['prompts'] or ['(none)']}")
    print(
        f"CHUNKS   : {rep['action_chunks']} | reasoning={rep['reasoning_count']} | "
        f"errors={rep['error_events']} | final_faults={rep['final_faults']}"
    )
    for kind in ("rejected", "skipped", "corrected"):
        for item in rep[kind + "_actions"]:
            print(f"  {kind} id={item['id']}  {item.get('reason', item.get('corrections'))}")
            diag = item.get("diagnostics") or {}
            if diag.get("source"):
                print(f"    anchor={diag['source']} job={diag.get('source_job')} "
                      f"hold error={diag.get('hold_error_mm')} mm / {diag.get('hold_error_deg')} deg")
            if diag.get("failure"):
                print(f"    failed sample {diag['failure']}")
    if rep.get("sdk_rejected_commands"):
        print(f"SDK rejected commands: {rep['sdk_rejected_commands']}")
    if rep["reasoning"]:
        print("REASONING:")
        for r in rep["reasoning"]:
            print(f"  turn {r['turn_id']} (obs {r['observation_seq']}): {r['snippet']}")

    lat = rep["latency_ms"]
    print("\n[Latency Breakdown]")
    print(_fmt_stat("server total", lat["server_total"]))
    if lat["server_prepare_p50"] is not None:
        print(
            f"    p50 split             : prepare={lat['server_prepare_p50']:.1f} ms  "
            f"generate={lat['server_generate_p50']:.1f} ms  decode={lat['server_decode_p50']:.1f} ms"
        )
    print(_fmt_stat("e2e obs -> action", lat["e2e_obs_to_action"]))
    print(_fmt_stat("network + overhead", lat["network_overhead"]))
    print(_fmt_stat("chunk exec duration", lat["chunk_exec"]))

    sp = rep["speed"]
    print("\n[Speed & Pipelining Health]")
    ui_s = f"{sp['ui_requested_median']:.2f}x" if sp["ui_requested_median"] is not None else "n/a"
    eff_s = f"{sp['effective_inferred']:.2f}x" if sp["effective_inferred"] is not None else "n/a"
    print(f"  UI requested speed      : {ui_s} (unique: {sp['ui_requested_unique']})")
    if sp["planned_median"] is not None:
        print(f"  Planned speed (p50)     : {sp['planned_median']:.2f}x")
    print(f"  Effective speed (p50)   : {eff_s} (from 166.7 ms / chunk_exec_p50)")
    if sp["silent_speed_cap"]:
        print(
            f"  [WARNING] Silent speed cap detected! UI requested {ui_s} "
            "(check run_g1_station.py --max-speed-scale)."
        )
    uf = sp["underflows"]
    ufr = f"{sp['underflow_ratio'] * 100:.1f}%" if sp["underflow_ratio"] is not None else "n/a"
    print(f"  Underflows              : {uf if uf is not None else 'n/a'} ({ufr} of chunks)")
    if rep["camera_fps"]:
        print(
            f"  Camera FPS              : min={rep['camera_fps']['min']:.1f}  "
            f"p50={rep['camera_fps']['p50']:.1f} FPS"
        )
    fallback = f"<{MIN_SPEED:.2f}x (too slow)" if lat["e2e_obs_to_action"] else "n/a"
    rec50 = f"{sp['recommended_p50']:.2f}x" if sp["recommended_p50"] is not None else fallback
    rec90 = f"{sp['recommended_p90']:.2f}x" if sp["recommended_p90"] is not None else fallback
    print(f"  Recommended speed       : p50={rec50} | p90={rec90}")
    feas_parts = []
    for k, v in sp["feasibility"].items():
        tag = "OK(p90)" if v["p90_ok"] else ("OK(p50)" if v["p50_ok"] else "NO")
        feas_parts.append(f"{k}<={v['budget_e2e_ms']:.0f}ms:{tag}")
    print(f"  Target feasibility      : {' | '.join(feas_parts) if lat['e2e_obs_to_action'] else 'n/a'}")

    sm = rep["smoothness"]
    print("\n[Tracking & Motion Smoothness]")
    if sm["tracking_error"]:
        te = sm["tracking_error"]
        note = " (flat /action_intp; Track 1 streams EE poses)" if sm["cmd_flat_possible_track1"] else ""
        print(
            f"  Joint tracking |cmd-q|  : p50={te['p50_rad']:.4f}  p90={te['p90_rad']:.4f}  "
            f"max={te['max_rad']:.4f} rad{note}"
        )
    else:
        print("  Joint tracking |cmd-q|  : (n/a)")
    if sm["velocity"]:
        vm = sm["velocity"]
        print(
            f"  Measured velocity |dq|  : rms={vm['rms_rad_s']:.3f}  p90={vm['p90_rad_s']:.3f}  "
            f"max={vm['max_rad_s']:.3f} rad/s"
        )
    if sm["acceleration"]:
        am = sm["acceleration"]
        print(
            f"  Measured accel |ddq|    : rms={am['rms_rad_s2']:.3f}  p90={am['p90_rad_s2']:.3f}  "
            f"max={am['max_rad_s2']:.3f} rad/s^2"
        )


def _expand_paths(patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            out.extend(Path(m) for m in matches)
        else:
            out.append(Path(pat))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="One or more .mcap files or glob patterns")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON instead of text report")
    args = parser.parse_args(argv)

    paths = _expand_paths(args.paths)
    reports = []
    missing = False
    for p in paths:
        if not p.is_file():
            print(f"[error] file not found: {p}")
            missing = True
            continue
        reports.append(analyze_file(p))

    if args.json:
        print(json.dumps(reports, ensure_ascii=False, indent=2))
    else:
        for rep in reports:
            print_report(rep)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
