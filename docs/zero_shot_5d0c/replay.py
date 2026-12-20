"""Reproduce the 5d0c review offline. No SDK, network, or actuator output.

Run from ora-g1: .venv/bin/python docs/zero_shot_5d0c/replay.py
Optional: --csv /tmp/5d0c.csv --bridge-log /path/to/saved/bridge.log
"""
import argparse
import asyncio
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import mujoco as mj
import numpy as np
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from g1_ora.hpu_bridge.backend import MockG1Backend
from g1_ora.hpu_bridge.bridge_server import HpuBridgeServer
from g1_ora.kinematics.frame_align import (
    R_G1_TCP_FROM_YAM_GRASP, decode_action_chunk, rot6d_to_rotmat,
)
from g1_ora.kinematics.ik_7dof import G1ArmIK7DoF
from g1_ora.safety.guardrails import GuardrailConfig, SafetyGuardrails
from g1_ora.vision.wrist_reproject import CameraIntrinsics, WristReprojector, derive_g1_to_yam_transform
from scripts.analyze_mcap import analyze_file

CFG = json.loads((ROOT / 'g1_ora/config/g1_station.json').read_text())
HOME = np.array(CFG['home_profiles']['raised'])
DELTA = np.array(CFG['delta_t'])
GUARD = SafetyGuardrails(GuardrailConfig.for_real_tabletop(CFG['z_table_g1']))


def read(path):
    data = defaultdict(list)
    factory = DecoderFactory()
    with path.open('rb') as stream:
        reader = make_reader(stream)
        t0 = reader.get_summary().statistics.message_start_time
        decoder = None
        for schema, channel, m in reader.iter_messages():
            topic = channel.topic
            if topic == '/state':
                if decoder is None:
                    decoder = factory.decoder_for(channel.message_encoding, schema)
                obj = [j.position for j in decoder(m.data).joints]
            elif channel.message_encoding == 'json':
                obj = json.loads(m.data)
                if 'event' in obj:
                    topic += '.' + obj['event']
            else:
                continue
            stamp = m.publish_time if topic == '/observation' else m.log_time
            data[topic].append(((stamp - t0) / 1e9, obj))
    return data


def pose(state, arm=0):
    i = arm * 10
    r = rot6d_to_rotmat(state[i+3:i+9]) @ R_G1_TCP_FROM_YAM_GRASP.T
    return np.asarray(state[i:i+3]) - DELTA, r, state[i+9]


def register(ik, obs):
    # J7 is omitted from q14, but rotation around J7 leaves its own origin fixed.
    # Recover the same origin from state20 and fit nominal -> recorded torso FK.
    source, recorded = [], []
    for _, o in obs:
        q = o['q']
        fk = ik.tcp_poses(np.r_[q[:6], 0., q[6:13], 0., q[13]])
        for i, side in enumerate(('left', 'right')):
            p, r, _ = pose(o['state'], i)
            pn, rn = fk[i]
            center = ik.full_data.body(side + '_arm_link7').xpos.copy()
            source.append(center)
            recorded.append(p + r @ rn.T @ (center - pn))
    a, b = np.array(source), np.array(recorded)
    u, _, vt = np.linalg.svd((b-b.mean(0)).T @ (a-a.mean(0)))
    rot = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    off = b.mean(0) - rot @ a.mean(0)
    err = np.linalg.norm(a @ rot.T + off - b, axis=1).max()
    if err > 1e-5:
        raise ValueError(f'Inconsistent wrist registration: {err:.6g} m')
    return rot, off, err


def finger_z(ik, p, r, grip):
    # Model estimate only. The recorded normalized width is mapped to MJCF angle.
    q = HOME.copy()
    q[7] = grip
    pn, rn = ik.tcp_poses(q)[0]
    m, d = ik.full_model, ik.full_data
    mj.mj_fwdPosition(m, d)
    z = []
    for i in range(m.ngeom):
        name = m.geom(i).name
        if not (name.startswith('left_gripper_') and 'finger_link_collision' in name):
            continue
        mesh = m.geom_dataid[i]
        start = m.mesh_vertadr[mesh]
        vertices = m.mesh_vert[start:start+m.mesh_vertnum[mesh]]
        local = (vertices @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i] - pn) @ rn
        z.append(p[2] + np.min(local @ r[2]))
    return min(z)


def position_only_check(ik, p, r, last, prev, step):
    # Offline feasibility probe on fixed post-guard goals, not a controller.
    bounds = ik.bounds16[:7]
    lo = np.maximum(bounds[:, 0] + .01, last - step)
    hi = np.minimum(bounds[:, 1] - .01, last + step)

    def fk(q):
        return ik.tcp_poses(np.r_[q, HOME[7:]])[0]

    def objective(q):
        angle = Rotation.from_matrix(fk(q)[1].T @ r).magnitude()
        return (angle**2 + .0009 * np.sum((q-last-.5*(last-prev))**2)
                + .0004 * np.sum((q-HOME[:7])**2))

    result = minimize(objective, np.clip(last, lo, hi), method='SLSQP',
                      bounds=list(zip(lo, hi)), options={'ftol': 1e-10, 'maxiter': 100},
                      constraints={'type': 'eq', 'fun': lambda q: fk(q)[0]-p})
    pp, rr = fk(result.x)
    return result.x, result.success, np.linalg.norm(pp-p), np.degrees(Rotation.from_matrix(rr.T @ r).magnitude())


def replay(ik, data, detailed):
    rot, off, residual = register(ik, data['/observation'])
    policy = {a['id']: a for _, a in data['/policy/action']}
    anchors = {o['observation_seq']: o for _, o in data['/policy/observation']}
    capture = {o['capture_seq']: t for t, o in data['/observation']}
    starts = {a['chunk']: t for t, a in data['/execution.chunk_start']}
    rows, differences, trials = [], [], defaultdict(list)
    prior = {}
    for k, (submitted, action) in enumerate(data['/action']):
        a = policy[action['id']]
        if not detailed and a.get('observation_seq') not in anchors:
            # Earlier sessions also contain manual control chunks with no policy anchor.
            previous = np.array(list(action['position'].values()))
            continue
        o = anchors[a['observation_seq']]
        state = o['state']
        t = capture[o['capture_seq']]
        keys = list(action['position'])
        goals = decode_action_chunk([a['eef'][name] for name in keys], state, DELTA)
        knots = np.array([action['position'][name] for name in keys])
        if k == 0:
            seed, prev = HOME.copy(), HOME.copy()
        else:
            seed, prev = previous[-1], previous[-2]
        previous = knots
        pl, pr = [rot @ p + off for p, _ in ik.tcp_poses(seed)]
        po, ro, go = pose(state)
        for j, ((p, r, g), (p2, _, _)) in enumerate(goals):
            safe = GUARD.check_tcp_targets(p, p2, pl, pr)
            pl, pr = safe.p_left, safe.p_right
            q = knots[j]
            pf, rf = ik.tcp_poses(q)[0]
            pf, rf = rot @ pf + off, rot @ rf
            margin = np.min(np.abs(ik.bounds16[4:7] - q[4:7, None]), axis=1)
            diff = pf - pl
            angle = Rotation.from_matrix(rf.T @ r).magnitude()
            row = dict(k=k, step=j, capture_seq=o['capture_seq'], observation_seq=a['observation_seq'],
                       receipt_s=t, submitted_s=submitted, playback_s=starts.get(action['identity']),
                       g_observed=go, g_requested=g, obs_x_mm=po[0]*1000,
                       obs_y_mm=po[1]*1000, obs_z_mm=po[2]*1000,
                       raw_x_mm=p[0]*1000, raw_y_mm=p[1]*1000, raw_z_mm=p[2]*1000,
                       guarded_x_mm=pl[0]*1000, guarded_y_mm=pl[1]*1000, guarded_z_mm=pl[2]*1000,
                       plan_x_mm=pf[0]*1000, plan_y_mm=pf[1]*1000, plan_z_mm=pf[2]*1000,
                       xy_vs_raw_mm=np.linalg.norm((pf-p)[:2])*1000,
                       xy_vs_guard_mm=np.linalg.norm(diff[:2])*1000, xyz_vs_guard_mm=np.linalg.norm(diff)*1000,
                       orientation_deg=np.degrees(angle), near_limits=' '.join(f'J{i+5}' for i in np.where(margin<=.001)[0]))
            if detailed:
                row.update(obs_finger_mm=1000*finger_z(ik, po, ro, go),
                           plan_finger_mm=1000*finger_z(ik, pf, rf, q[7]))
                if 7 <= k <= 30:
                    assert safe.accepted and not safe.fault_tripped
                    target, orient = rot.T @ (pl-off), rot.T @ r
                    sol, diag = ik._solve_arm(0, target, orient, seed[:7], q_prev_arm=prev[:7])
                    differences.append(np.max(np.abs(sol-q[:7])))
                    row['replayed_left_converged'] = diag['converged']
                    if k <= 23:
                        for step in (.12, .07):
                            last, before = prior.get(step, (seed[:7], prev[:7]))
                            x, ok, error, deg = position_only_check(ik, target, orient, last, before, step)
                            prior[step] = (x, last)
                            px, rx = ik.tcp_poses(np.r_[x, HOME[7:]])[0]
                            z = finger_z(ik, rot @ px+off, rot @ rx, q[7])
                            trials[step].append((ok, error*1000, deg, z*1000))
            prev, seed = seed, q
            rows.append(row)
    big = [r for r in rows if r['xy_vs_raw_mm'] > 20]
    print('rows, XY>20 mm, among these J5/6/7 near limit, all three near limit, fit residual (m):',
          len(rows), len(big), sum(bool(r['near_limits']) for r in big),
          sum(r['near_limits']=='J5 J6 J7' for r in rows), f'{residual:.3g}')
    if detailed:
        print('max left IK replay difference k=7..30 (rad):', max(differences))
        print('left IK chunks with failed rows:', sorted({r['k'] for r in rows if r.get('replayed_left_converged') is False}))
        for step, results in trials.items():
            ok, err, angle, tip = np.array(results).T
            print('position probe: step (rad), successes, worst mm/deg, min finger mm:',
                  step, int(ok.sum()), err.max(), angle.max(), tip.min())
    return rows


def timing(data, rows):
    state = dict(data['/state'])
    motor = {t: d['gripper'] for t, d in data['/motor']}
    assert state.keys() == motor.keys()
    ts = np.array(sorted(state))
    y = np.array([state[t] + motor[t]['position'] for t in ts])
    cmd = np.array([motor[t]['action_intp'][0] for t in ts])
    cuts = np.r_[0, 1+np.where(np.any(np.diff(y, axis=0) != 0, axis=1))[0], len(y)]
    i = np.argmax(np.diff(cuts))
    first, end = cuts[i:i+2]
    print('unchanged samples, first/last s, left grip:', end-first, ts[first], ts[end-1], y[first, -2])
    print('chunks marked done in this interval:',
          sum(ts[first] <= t <= ts[end-1] for t, _ in data['/execution.chunk_done']))
    print('first >=.99 command, feedback (s):', ts[cmd >= .99][0], ts[y[:, -2] >= .99][0])
    u0 = data['/observation'][0][1]['metrics']['underflows']
    u1 = data['/execution.chunk_done'][-1][1]['metrics']['underflows']
    heads = [r for r in rows if r['step']==0]
    print('underflows start/end/delta per chunk:', u0, u1, (u1-u0)/len(heads))
    for field in ('receipt_s', 'submitted_s'):
        print(field, 'to playback p50/p90 (ms):',
              np.percentile([(r['playback_s']-r[field])*1000 for r in heads], [50, 90]))


async def mock_fault():
    backend = MockG1Backend()
    backend.set_joint_commands = lambda *args, **kwargs: {'status': 'FAULT'}
    bridge = HpuBridgeServer(backend=backend, readonly=False)
    s = backend.get_state()
    for _ in range(2):
        reply = await bridge._dispatch('cmd_joints', {'q14': s['left_arm']+s['right_arm']}, object())
        print('mock reply ok, held, faults:', reply['ok'], bridge.held, bridge.faults)


def wrist():
    dst = CameraIntrinsics.from_fovy()
    for side in ('left', 'right'):
        tf = derive_g1_to_yam_transform(side, intrinsics=dst)
        print(side, tf.summary())
        for path in sorted((ROOT / 'recordings/real_wrist_rgbd').glob(side + '_f*.npz')):
            with np.load(path, allow_pickle=False) as d:
                src = CameraIntrinsics.from_matrix(d['K'], 640, 360)
                rp = WristReprojector(tf.T_yam_cam_from_g1_cam, src_intrinsics=src, dst_intrinsics=dst)
                result = rp.reproject(d['rgb'], d['depth'].astype(np.float32)*float(d['depth_scale']))
                print(path.name, 'hole ratio', round(result.hole_ratio, 5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--bridge-log', type=Path)
    args = parser.parse_args()
    ik = G1ArmIK7DoF(leg_q=CFG['leg_profiles']['raised'], head_q=CFG['head_q'], home_q16=HOME, delta_t=DELTA)
    for suffix in ('c2df', '8adb', '5d0c'):
        path, = (ROOT / 'recordings').glob(f'*-{suffix}.mcap')
        data = read(path)
        stats = analyze_file(path)
        print(suffix, stats['prompts'])
        print('network+overhead and policy roundtrip p50 (ms):',
              stats['latency_ms']['network_overhead']['p50'], stats['latency_ms']['e2e_obs_to_action']['p50'])
        rows = replay(ik, data, suffix == '5d0c')
        if suffix == '5d0c':
            timing(data, rows)
            if args.csv:
                with args.csv.open('x', newline='') as output:
                    writer = csv.DictWriter(output, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                    writer.writeheader()
                    for r in rows:
                        writer.writerow({key: round(v, 6) if isinstance(v, (float, np.floating)) else v for key, v in r.items()})
    if args.bridge_log:
        lines = args.bridge_log.read_text(errors='replace').splitlines()
        matches = [i for i, line in enumerate(lines, 1) if 'SDK_STATUS op=cmd_joints ' in line and 'FAULT' in line]
        print('bridge FAULT count, first/last line:', len(matches), matches[:1], matches[-1:])
    asyncio.run(mock_fault())
    wrist()


if __name__ == '__main__':
    main()
