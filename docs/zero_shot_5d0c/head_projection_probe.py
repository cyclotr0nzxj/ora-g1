"""Approximate 5d0c head projection consistency using visible finger tips.

No surveyed landmarks were recorded. These manually selected pixels and FK
mesh points are a diagnostic proxy, not an independent camera calibration.
"""
from pathlib import Path
import json

import numpy as np
from mcap.reader import make_reader
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from replay import CFG, ROOT, read
from replay_fixed import recorded_kinematics, recorded_initial_q
from validate_candidate import CANDIDATE

# 960 x 540 decoded head frames, manually selected visible black tip ends.
# Use the pair centroid to avoid relying on left/right finger naming.
ANNOTATIONS = [
    (0, "left", [(166, 177), (252, 191)], "fit"),
    (0, "right", [(748, 200), (834, 180)], "fit"),
    (2, "left", [(207, 139), (283, 150)], "fit"),
    (72, "left", [(341, 62), (424, 75)], "fit"),
    (73, "left", [(262, 55), (343, 72)], "heldout"),
    (74, "left", [(217, 89), (301, 112)], "fit"),
    (75, "left", [(148, 125), (227, 146)], "heldout"),
    (76, "left", [(116, 154), (212, 183)], "heldout"),
    (78, "left", [(88, 163), (191, 191)], "fit"),
    (85, "left", [(73, 158), (183, 180)], "heldout"),
    (95, "left", [(85, 150), (195, 172)], "fit"),
]


def tip_points(kin, q, side):
    _, grasp_r = kin.tcp_poses(q)[0 if side == "left" else 1]
    model, data = kin.full_model, kin.full_data
    points = []
    for finger in ("l", "r"):
        gid = model.geom(f"{side}_gripper_{finger}_finger_link_visual_2").id
        mid = model.geom_dataid[gid]
        start = model.mesh_vertadr[mid]
        local = model.mesh_vert[start:start+model.mesh_vertnum[mid]]
        world = local @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
        along = world @ grasp_r[:, 0]
        points.append(world[along >= along.max()-.001].mean(axis=0))
    return np.array(points)


def nominal_camera(kin):
    body = kin.full_data.body("head_link2")
    head_r = body.xmat.reshape(3, 3)
    pos = body.xpos + head_r @ [.105, -.04, 0.]
    right = head_r @ [0., 0., -1.]
    up = head_r @ [.562246, -.826970, 0.]
    forward = -np.cross(right, up)
    world_to_camera = np.stack((right, -up, forward))
    return np.r_[pos, Rotation.from_matrix(world_to_camera).as_rotvec()]


def project(params, points, cy):
    rotation = Rotation.from_rotvec(params[3:]).as_matrix()
    coordinates = (points-params[:3]) @ rotation.T
    return (649.46 * coordinates[..., :2] / coordinates[..., 2:] + [480., cy]).mean(axis=1)


def describe(params):
    r = Rotation.from_rotvec(params[3:]).as_matrix()
    return {"position_m": params[:3].tolist(), "world_to_camera": r.tolist(),
            "pitch_deg": float(np.rad2deg(np.arcsin(r[2, 2])))}


def main():
    path, = (ROOT/"recordings").glob("*-5d0c.mcap")
    data = read(path)
    with path.open("rb") as stream:
        reader = make_reader(stream)
        t0 = reader.get_summary().statistics.message_start_time
        image_times = [(message.publish_time-t0)/1e9 for _, _, message in
                       reader.iter_messages(topics=["/observation/image/head"])]
    observation_times = [stamp for stamp, _ in data["/observation"]]
    if image_times != observation_times:
        raise RuntimeError("Head image and observation timestamps do not align")
    kin = recorded_kinematics(data)
    points, pixels, is_fit = [], [], []
    for frame, side, observed, subset in ANNOTATIONS:
        q = recorded_initial_q(kin, data["/observation"][frame][1])
        points.append(tip_points(kin, q, side))
        pixels.append(np.mean(observed, axis=0))
        is_fit.append(subset == "fit")
    points, pixels, is_fit = np.array(points), np.array(pixels), np.array(is_fit)
    nominal = nominal_camera(kin)
    out = {"method": __doc__, "aligned_frames": len(image_times), "annotations": ANNOTATIONS,
           "nominal": describe(nominal), "variants": []}
    for cy in (180., 270.):
        def residual(params):
            return (project(params, points[is_fit], cy)-pixels[is_fit]).ravel()
        fit = least_squares(residual, nominal, max_nfev=200)
        result = {"cy_px": cy, "fit_pose": describe(fit.x), "pose_shift_mm": float(np.linalg.norm(fit.x[:3]-nominal[:3])*1000)}
        for label, params in (("nominal", nominal), ("fit", fit.x)):
            pred = project(params, points, cy)
            errors = np.linalg.norm(pred-pixels, axis=1)
            result[label] = {"fit_rms_px": float(np.sqrt(np.mean(errors[is_fit]**2))),
                             "heldout_rms_px": float(np.sqrt(np.mean(errors[~is_fit]**2))),
                             "per_landmark_error_px": errors.tolist(), "predicted_pixels": pred.tolist()}
        out["variants"].append(result)
    # A rigid camera mount follows the head when the torso profile changes.
    # Record the nominal pose change, without claiming a measured pose.
    kin.update_base_pose(CANDIDATE, CFG["head_q"])
    kin.tcp_poses(q)
    out["candidate_nominal"] = describe(nominal_camera(kin))
    Path(__file__).with_name("head_projection_probe.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
