"""Offline multi-recording candidate station validation (no robot, no policy calls)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from replay import CFG, HOME, ROOT, read
from replay_fixed import recorded_kinematics, recorded_initial_q
from g1_ora.adapters.galbot_g1 import GalbotG1RealStation
from g1_ora.kinematics.ik_7dof import FOHChunkPlayer
from g1_ora.safety.guardrails import GuardrailConfig, SafetyGuardrails
from g1_ora.safety.mesh_clearance import MeshClearance

CANDIDATE = np.array([.9133302736, 2.2034925703, 1.2931463544, -.0013542202, -.0025167124])
DT = 1/30


def format_minima(checker):
    return {key: {"mm": round(value.distance_m*1000, 3), "pair": value.pair}
            for key, value in checker.minima.items()}


def make_station(kin):
    station = GalbotG1RealStation.__new__(GalbotG1RealStation)
    station.kin, station.track, station.ik_bounds = kin, "track2", kin.bounds16
    config = GuardrailConfig.for_real_tabletop(CFG["z_table_g1"])
    # 5d0c HPU safety envelope and current station watchdog values.
    for field in ("workspace_x_min", "workspace_x_max", "workspace_y_abs", "workspace_z_max",
                  "torso_x_max", "torso_y_abs", "min_inter_arm_dist", "tracking_error_rad",
                  "tracking_error_duration_s", "overspeed_rad_s", "overspeed_duration_s"):
        setattr(config, field, CFG["guardrails"][field])
    config.z_margin = .04
    station.guardrails = SafetyGuardrails(config)
    station.hpu_info = {"safety": {"max_joint_step_rad": .08}}
    return station


def extract(data):
    obs = {x["observation_seq"]: x["state"] for _, x in data["/policy/observation"]}
    policy = {x["id"]: x for _, x in data["/policy/action"]}
    actions = []
    missing = 0
    for k, (t, a) in enumerate(data["/action"]):
        p = policy.get(a.get("id"), {})
        anchor = obs.get(a.get("observation_seq"))
        if anchor is None or "eef" not in p or "position" not in a:
            missing += 1
            # Manual commands or missing anchors have no replayable model policy.
            break
        actions.append((k, t, np.array(anchor), np.array(list(p["eef"].values())),
                        np.array(list(a["position"].values()))))
    return actions, missing


def plan(station, initial, actions):
    seed, previous = initial.copy(), None
    jobs = []
    first = None
    max_xyz = max_rot = 0.
    for k, t, anchor, raw, old in actions:
        try:
            knots, stationary, metrics, _ = station._plan_track2(raw, anchor, seed, previous, .25)
        except RuntimeError as exc:
            first = {"k": k, "reason": str(exc)}
            break
        max_xyz = max(max_xyz, metrics["max_pos_err_m"]*1000)
        max_rot = max(max_rot, np.rad2deg(metrics["max_rot_err_rad"]))
        jobs.append((t, k, knots, stationary))
        seed, previous = knots[-1], knots[-2]
    return jobs, first, max_xyz, max_rot


def scan_knots(checker, initial, jobs, table_z):
    prev = initial.copy()
    first = first_penetration = None
    violations = 0
    for _, k, knots, _ in jobs:
        for row, q in enumerate(knots):
            issue = checker.check_path(prev, q, table_z, stop_on_violation=False)
            if issue:
                violations += 1
                if first is None:
                    first = {"k": k, "row": row, "reason": issue}
            if first_penetration is None:
                for kind in ("same_arm", "arm_body", "inter_arm"):
                    clearance = checker.minima[kind]
                    if clearance.distance_m < 0:
                        first_penetration = {"k": k, "row": row, "kind": kind,
                                             "mm": clearance.distance_m*1000, "pair": clearance.pair}
                        break
            prev = q
    return {"samples": checker.samples, "violating_segments": violations,
            "first": first, "first_penetration": first_penetration, "minima": format_minima(checker)}


def playback(station, checker, initial, jobs, lag_ticks=0, stop_when_unsafe=False):
    if not jobs:
        return {"completed": 0, "ticks": 0, "first": None, "minima": {}}
    q_meas = initial.copy()
    prev = initial.copy()
    # Zero extra ticks means the accepted position is available next cycle.
    history = [initial.copy()] * lag_ticks
    pending = list(jobs)
    first_t = jobs[0][0]
    player = FOHChunkPlayer(DT/.25, station.ik_bounds, initial, first_t, speed=.25, extrapolate=False)
    first = None
    completed = violating_ticks = 0
    peak_lag = peak_speed = 0.
    for tick in range(30000):
        now = first_t + tick*DT
        while pending and not player.nq and pending[0][0] <= now+1e-9:
            ready, ident, knots, stationary = pending.pop(0)
            player.enqueue(float(ident+1), knots, max(ready, now), stationary_arms=stationary)
        cmd = player.sample(now)
        safe, warnings, fault = station.guardrails.filter_joint_command(prev, cmd, station.ik_bounds)
        send = station._clamp_measured_lead(safe, q_meas)
        issue = str(warnings) if fault else station.guardrails.check_joint_path(station.kin, q_meas, send)
        mesh_issue = checker.check_path(q_meas, send, station.guardrails.config.z_table_g1, stop_on_violation=False)
        if issue or mesh_issue:
            violating_ticks += 1
            if first is None:
                identity = player.active_identity
                first = {"tick": tick, "k": int(identity)-1 if identity else None, "time_s": round(now, 3),
                         "reason": issue or mesh_issue}
            if stop_when_unsafe:
                break
        peak_lag = max(peak_lag, float(np.max(np.abs((safe-q_meas)[MeshClearance.ARM_SLICES]))))
        old_meas = q_meas.copy()
        history.append(send.copy())
        q_meas = history.pop(0)
        peak_speed = max(peak_speed, float(np.max(np.abs((q_meas-old_meas)[MeshClearance.ARM_SLICES]))/DT))
        prev = safe
        completed += sum(row == n for _, row, n, _ in player.events)
        player.events.clear()
        if not pending and not player.nq and player.active_identity is None:
            break
    else:
        raise RuntimeError("playback timed out")
    return {"completed": completed, "ticks": tick+1, "violating_ticks": violating_ticks,
            "first": first, "minima": format_minima(checker), "samples": checker.samples,
            "peak_tracking_rad": peak_lag, "peak_measured_speed_rad_s": peak_speed}


def run_one(path, profiles, playback_modes):
    data = read(path)
    if not data["/observation"]:
        return [{"record": path.stem[-4:], "profile": None, "status": "no observations"}]
    actions, missing = extract(data)
    if not actions:
        return [{"record": path.stem[-4:], "profile": None, "status": "no anchored actions"}]
    kin = recorded_kinematics(data)
    baseline = kin.leg_q.copy()
    initial = recorded_initial_q(kin, data["/observation"][0][1])
    results = []
    for profile in profiles:
        kin.update_base_pose(baseline if profile == "recorded" else CANDIDATE, CFG["head_q"], home_q16=HOME)
        station = make_station(kin)
        checker = MeshClearance(kin)
        fixed = checker.evaluate(initial, include_fixed=True)["fixed"]
        checker.reset_statistics()
        t0 = time.perf_counter()
        jobs, first, max_xyz, max_rot = plan(station, initial, actions)
        audit = scan_knots(checker, initial, jobs, CFG["z_table_g1"])
        row = {"record": path.stem[-4:], "profile": profile, "recorded_actions": len(data["/action"]),
               "replayable": len(actions), "missing_anchor_cutoff": bool(missing),
               "planned": len(jobs), "planner_rejection": first,
               "max_position_mm": max_xyz, "max_orientation_deg": max_rot,
               "fixed_mesh": {"mm": fixed.distance_m*1000, "pair": fixed.pair},
               "knots": audit, "playbacks": {}}
        for lag in playback_modes:
            checker.reset_statistics()
            row["playbacks"][str(lag)] = playback(station, checker, initial, jobs, lag_ticks=lag,
                                                   stop_when_unsafe=True)
        row["elapsed_s"] = round(time.perf_counter()-t0, 2)
        print(json.dumps({k: row[k] for k in ("record", "profile", "replayable", "planned", "planner_rejection",
                                             "elapsed_s")}, ensure_ascii=False),
              "mesh", audit["first"], "playback",
              [(lag, value["completed"], value["first"]) for lag, value in row["playbacks"].items()], flush=True)
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", nargs="+", default=["*"])
    parser.add_argument("--profiles", nargs="+", choices=["recorded", "candidate"], default=["recorded", "candidate"])
    parser.add_argument("--lag", nargs="*", type=int, default=[0, 2])
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("candidate_validation.json"))
    args = parser.parse_args()
    paths = sorted(p for p in (ROOT/"recordings").glob("*.mcap")
                   if "*" in args.records or p.stem[-4:] in args.records)
    results = []
    for path in paths:
        results.extend(run_one(path, args.profiles, args.lag))
        args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
