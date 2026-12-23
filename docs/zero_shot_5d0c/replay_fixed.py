"""Offline comparison using the patched Track 2 planner, original anchors, and original MCAP.

The frozen recorded inputs do not change when the planned robot trajectory changes.
This is a replay of controller decisions and limits, with no claim of policy success.
"""
from pathlib import Path
import asyncio
import csv
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from replay import CFG, DELTA, HOME, ROOT, G1ArmIK7DoF, register, read, pose
from g1_ora.adapters.galbot_g1 import GalbotG1RealStation
from g1_ora.kinematics.ik_7dof import FOHChunkPlayer
from g1_ora.hpu_bridge.backend import MockG1Backend
from g1_ora.hpu_bridge.bridge_server import HpuBridgeServer
from g1_ora.safety.guardrails import GuardrailConfig, SafetyGuardrails


def recorded_kinematics(data):
    kin = G1ArmIK7DoF(leg_q=CFG["leg_profiles"]["raised"], head_q=CFG["head_q"],
                      home_q16=HOME, delta_t=DELTA)
    rot, offset, _ = register(kin, data["/observation"])
    kin.tcp_poses(HOME)
    torso = kin.full_data.body("torso_base_link")
    target_p = rot @ torso.xpos + offset
    target_r = rot @ torso.xmat.reshape(3, 3)

    def residual(leg):
        kin.leg_q = leg.copy()
        kin.tcp_poses(HOME)
        body = kin.full_data.body("torso_base_link")
        return np.r_[body.xpos-target_p, Rotation.from_matrix(body.xmat.reshape(3, 3).T @ target_r).as_rotvec()]

    fit = least_squares(residual, kin.leg_q, xtol=1e-13, gtol=1e-13, ftol=1e-13)
    kin.update_base_pose(fit.x, CFG["head_q"], home_q16=HOME)
    r, t, error = register(kin, data["/observation"])
    assert np.linalg.norm(r-np.eye(3)) < 1e-5 and np.linalg.norm(t) < 1e-5 and error < 1e-5
    print("Reconstructed leg pose", fit.x.tolist())
    return kin


def recorded_initial_q(kin, observation):
    q14 = observation["q"]
    q = np.r_[q14[:6], HOME[6], q14[6:13], HOME[14], q14[13]]
    for arm, idx in ((0, 6), (1, 14)):
        _, r, _ = pose(observation["state"], arm)

        def residual(value):
            q[idx] = value[0]
            return Rotation.from_matrix(kin.tcp_poses(q)[arm][1].T @ r).as_rotvec()
        q[idx] = least_squares(residual, [q[idx]], bounds=kin.bounds16[idx:idx+1].T).x[0]
    return q


async def fault_test():
    backend = MockG1Backend()
    calls = []
    def fail(q, **unused):
        calls.append(q)
        return {"status": "FAULT"}
    backend.set_joint_commands = fail
    server = HpuBridgeServer(backend=backend, readonly=False)
    state = backend.get_state()
    cmd = {"q14": state["left_arm"] + state["right_arm"]}
    first = await server._dispatch("cmd_joints", cmd, object())
    after_first = len(calls)  # includes the one hold attempt
    second = await server._dispatch("cmd_joints", cmd, object())
    assert not first["ok"] and server.held and "sdk_cmd_joints" in server.faults
    assert not second["ok"] and len(calls) == after_first
    print("FAULT injection", first, "subsequent SDK writes:", len(calls)-after_first)



def playback(station, initial, jobs):
    """Run the production player, lead limiting and path guard at 30 Hz.

    Use ideal one-tick feedback and an in-memory SDK acknowledgement. Original
    submission times are preserved. Queue only the pre-fault prefix.
    """
    q_meas = initial.copy()
    station._accepted_cmd16 = q_meas.copy()
    station._last_sent_grip_m = [None, None]
    station.hpu_info = {"safety": {"max_joint_step_rad": .08}}
    station.cfg = type("Config", (), {"track1_wbc": type("Grips", (), {
        "gripper_effort": 10., "gripper_velocity_mps": .1})()})()
    backend = MockG1Backend()
    def ack(op, **message):
        if op == "cmd_joints":
            q14 = message["left_arm"] + message["right_arm"]
            result = backend.set_joint_commands(q14, time_from_start_s=0.)
            return {"q14": q14, "ok": True, "result": result}
        result = backend.set_gripper_command(message["side"], message["width_m"])
        return {"ok": True, "result": result}
    station._ack_command = ack
    first = jobs[0][0]
    player = FOHChunkPlayer(1/30/.25, station.ik_bounds, initial, first, speed=.25, extrapolate=False)
    last = initial.copy()
    tick = 0
    pending = list(jobs)
    minimum = float("inf")
    error = None
    completed = 0
    while pending or player.nq or player.active_identity is not None or tick == 0:
        now = first + tick/30
        while pending and not player.nq and pending[0][0] <= now + 1e-9:
            ready, ident, knots, stationary = pending.pop(0)
            player.enqueue(float(ident+1), knots, max(ready, now), stationary_arms=stationary)
        planned = player.sample(now)
        safe, warnings, fault = station.guardrails.filter_joint_command(last, planned, station.ik_bounds)
        if fault:
            error = str(warnings)
            break
        cmd = station._clamp_measured_lead(safe, q_meas)
        try:
            station._send_track2(cmd, q_meas, policy=True)
        except RuntimeError as exc:
            error = str(exc)
            break
        minimum = min(minimum, min(station.kin.finger_min_z(cmd)))
        q_meas = station._accepted_cmd16.copy()
        last = safe
        completed += sum(row == count for _, row, count, _ in player.events)
        player.events.clear()
        tick += 1
        if tick > 3000:
            raise RuntimeError("playback did not finish")
    print("30 Hz mock prefix: completed, ticks, min finger mm, fault", completed, tick, minimum*1000, error)
    return {"completed": completed, "ticks": tick, "min_finger_mm": minimum*1000, "fault": error}


def posture_probe(station, data, q_initial, anchors, actions):
    """Evaluate fixed recorded targets over three small compensating torso adjustments."""
    kin = station.kin
    original_leg = kin.leg_q.copy()
    for delta in (0., -.03, .0125):
        leg = original_leg + np.array([delta, 2*delta, delta, 0., 0.])
        kin.update_base_pose(leg, CFG["head_q"], home_q16=HOME)
        seed, previous = q_initial.copy(), None
        jobs = []
        peak_angle = 0.
        for k, (submitted, action) in enumerate(data["/action"]):
            try:
                knots, stationary, metrics, _ = station._plan_track2(
                    np.array(list(actions[action["id"]].values())),
                    np.array(anchors[action["observation_seq"]]), seed, previous, .25)
            except RuntimeError as exc:
                print("Torso probe", leg.round(5).tolist(), "first rejection", k, str(exc))
                break
            peak_angle = max(peak_angle, np.rad2deg(metrics["max_rot_err_rad"]))
            jobs.append((submitted, k, knots, stationary))
            seed, previous = knots[-1], knots[-2]
        else:
            print("Torso probe", leg.round(5).tolist(), "all chunks accepted")
        print("Torso candidate prefix", len(jobs), "max orientation deg", peak_angle,
              "playback", playback(station, q_initial, jobs))
    kin.update_base_pose(original_leg, CFG["head_q"], home_q16=HOME)

def run():
    path, = (ROOT/"recordings").glob("*-5d0c.mcap")
    data = read(path)
    kin = recorded_kinematics(data)
    station = GalbotG1RealStation.__new__(GalbotG1RealStation)
    station.kin, station.track, station.ik_bounds = kin, "track2", kin.bounds16
    station.guardrails = SafetyGuardrails(GuardrailConfig.for_real_tabletop(CFG["z_table_g1"]))
    anchors = {x["observation_seq"]: x["state"] for _, x in data["/policy/observation"]}
    actions = {x["id"]: x["eef"] for _, x in data["/policy/action"]}
    q_initial = recorded_initial_q(kin, data["/observation"][0][1])
    seed, prev = q_initial, None
    rows = []
    jobs = []
    first_rejection = None
    for k, (submitted, action) in enumerate(data["/action"]):
        original = np.array(list(action["position"].values()))
        anchor = np.array(anchors[action["observation_seq"]])
        raw = np.array(list(actions[action["id"]].values()))
        # Continue evaluating isolated chunks after the first fault from their recorded
        # pre-chunk seeds, solely to diagnose repeatable rejection reasons.
        if first_rejection is not None:
            seed = recorded_prev[-1]
            prev = recorded_prev[-2]
        recorded_prev = original
        row = {"k": k}
        t0 = time.perf_counter()
        p0, p1 = [pair[0] for pair in kin.tcp_poses(seed)]
        goals, safe, _, failed, _ = station._check_cartesian_goals(raw, anchor, p0, p1)
        if failed:
            row["candidate"] = "cartesian_rejected"
        else:
            candidate, _, metrics = kin.plan(safe, anchor, seed, prev, position_priority=True)
            distances = []
            for q, (target, _) in zip(candidate, goals):
                p, r = kin.tcp_poses(q)[0]
                distances.append(np.linalg.norm((p-target[0])[:2])*1000)
            row.update(candidate_max_xy_mm=max(distances), candidate_max_xyz_mm=metrics["max_pos_err_m"]*1000,
                       candidate_max_angle_deg=np.rad2deg(metrics["max_rot_err_rad"]),
                       candidate_min_finger_mm=min(min(kin.finger_min_z(q)) for q in candidate)*1000,
                       fallback=metrics["position_priority_count"], candidate_converged=metrics["converged"])
        try:
            knots, stationary, metrics, _ = station._plan_track2(raw, anchor, seed, prev, .25)
            if first_rejection is None:
                jobs.append((submitted, k, knots, stationary))
            row.update(accepted=True, plan_ms=metrics["plan_ms"])
            seed, prev = knots[-1], knots[-2]
        except RuntimeError as exc:
            row.update(accepted=False, reason=str(exc))
            if first_rejection is None:
                first_rejection = k
        row["replay_ms"] = (time.perf_counter()-t0)*1000
        rows.append(row)
    print("First live-path rejection", first_rejection, rows[first_rejection] if first_rejection is not None else None)
    print("Accepted isolated/continuous chunks", sum(r["accepted"] for r in rows), "/", len(rows))
    prefix = [row for row in rows if 7 <= row["k"] < first_rejection]
    print("k7..first rejection exclusive max candidate XY (mm)", max(r["candidate_max_xy_mm"] for r in prefix))
    print("k7..first rejection exclusive min candidate finger (mm)", min(r["candidate_min_finger_mm"] for r in prefix))
    print("Prefix playback result", playback(station, q_initial, jobs))

    window = rows[7:24]
    print("k7..23 max XY (mm)", max(r.get("candidate_max_xy_mm", 0) for r in window))
    print("k7..23 min finger (mm)", min(r.get("candidate_min_finger_mm", float("inf")) for r in window))
    print("k7..23 min original finger (mm)", min(float(row["plan_finger_mm"]) for row in
          csv.DictReader((Path(__file__).parent/"left_arm.csv").open()) if 7 <= int(row["k"]) <= 23))
    out = Path(__file__).parent/"fixed_replay.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    posture_probe(station, data, q_initial, anchors, actions)
    asyncio.run(fault_test())


if __name__ == "__main__":
    run()
