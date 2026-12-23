"""Signed mesh distances for the G1 full-body kinematic model.

The stock MJCF disables robot/robot contacts. Query the collision meshes
explicitly, with a conservative world-AABB broad phase, rather than relying on
the physics contact buffer. The results refer to the model's convex meshes.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class Clearance:
    distance_m: float
    pair: tuple[str, str]


class MeshClearance:
    CUTOFF = .015
    ARM_SLICES = np.r_[0:7, 8:15]

    def __init__(self, kin):
        self.kin = kin
        model = kin.full_model
        # The D405 mounting bracket has a visual mesh but no collision mesh.
        # Include its convex hull rather than leave that volume unexamined.
        self.ids = np.array([i for i in range(model.ngeom)
                             if model.geom_group[i] == 3
                             or model.geom(i).name.endswith("_arm_wrist_camera_stand_visual")])
        self.names = [model.geom(i).name for i in self.ids]
        body_ids = model.geom_bodyid[self.ids]
        self.bodies = [model.body(i).name for i in body_ids]
        self.groups = np.array([1 if n.startswith("left_") else 2 if n.startswith("right_") else 0
                                for n in self.bodies])
        welded = model.body_weldid[body_ids]
        parents = model.body_weldid[model.body_parentid[welded]]
        i, j = np.triu_indices(len(self.ids), 1)
        # Direct joint neighbours and rigid assemblies contain overlapping connection
        # meshes by design. Other pairs, including the separated arm links, are queried.
        keep = (welded[i] != welded[j]) & (welded[i] != parents[j]) & (welded[j] != parents[i])
        self.i, self.j = i[keep], j[keep]
        self.categories = []
        for a, b in zip(self.i, self.j):
            if self.groups[a] == self.groups[b] == 0:
                category = "fixed"
            elif self.groups[a] != self.groups[b]:
                category = "inter_arm" if self.groups[a] and self.groups[b] else "arm_body"
            elif "_gripper_" in self.bodies[a] and "_gripper_" in self.bodies[b]:
                # Four-bar linkage and intended opposing finger closure. Report
                # separately because hinge-connected internal parts have tiny gaps.
                category = "gripper_internal"
            else:
                category = "same_arm"
            self.categories.append(category)
        self.categories = np.asarray(self.categories)
        self.aabb = model.geom_aabb[self.ids].copy()
        self.arm_indices = np.flatnonzero(self.groups)
        self.vertices = {}
        for index in self.arm_indices:
            mesh = model.geom_dataid[self.ids[index]]
            if mesh < 0:
                raise ValueError(f"Unsupported arm clearance geom {self.names[index]}")
            start = model.mesh_vertadr[mesh]
            self.vertices[index] = model.mesh_vert[start:start+model.mesh_vertnum[mesh]].astype(float)
        self.samples = 0
        self.minima: dict[str, Clearance] = {}

    def reset_statistics(self):
        self.samples = 0
        self.minima = {}

    def _update(self, results):
        self.samples += 1
        for kind, clearance in results.items():
            if kind not in self.minima or clearance.distance_m < self.minima[kind].distance_m:
                self.minima[kind] = clearance

    def evaluate(self, q16, *, include_fixed=False, leg_q=None, head_q=None):
        model, data = self.kin.full_model, self.kin.full_data
        q = np.asarray(q16, dtype=float)
        if q.shape != (16,) or not np.isfinite(q).all():
            raise ValueError("Invalid mesh-clearance configuration")
        with self.kin._fk_lock:
            self.kin._sync_full_data(q, leg_q=leg_q, head_q=head_q)
            rot = data.geom_xmat[self.ids].reshape(-1, 3, 3)
            xyz = data.geom_xpos[self.ids]
            center = xyz + np.einsum("nij,nj->ni", rot, self.aabb[:, :3])
            half = np.einsum("nij,nj->ni", np.abs(rot), self.aabb[:, 3:])
            delta = np.maximum(np.abs(center[self.i]-center[self.j])-half[self.i]-half[self.j], 0.)
            near = np.sum(delta*delta, axis=1) < self.CUTOFF**2
            if not include_fixed:
                near &= self.categories != "fixed"
            categories = ("same_arm", "inter_arm", "arm_body", "gripper_internal") + (("fixed",) if include_fixed else ())
            result = {kind: Clearance(self.CUTOFF, ("beyond_range", "beyond_range")) for kind in categories}
            for idx in np.flatnonzero(near):
                a, b = self.i[idx], self.j[idx]
                dist = float(mujoco.mj_geomDistance(model, data, self.ids[a], self.ids[b], self.CUTOFF, None))
                kind = self.categories[idx]
                if dist < result[kind].distance_m:
                    result[kind] = Clearance(dist, (self.names[a], self.names[b]))
            # Exact minimum mesh vertex elevation, including arms, D405 and supports.
            lower = center[:, 2]-half[:, 2]
            z = float("inf")
            name = ""
            for i in self.arm_indices[np.argsort(lower[self.arm_indices])]:
                if lower[i] >= z:
                    break
                value = float(np.min(self.vertices[i] @ rot[i, 2]) + xyz[i, 2])
                if value < z:
                    z, name = value, self.names[i]
            result["table_z"] = Clearance(z, (name, "table_plane"))
        self._update(result)
        return result

    @staticmethod
    def violation(result, table_z):
        # Same-arm links can travel with small clearances in the CAD model.
        # Require 1 mm for nonadjacent links and 5 mm across independent structures.
        thresholds = {"same_arm": .001, "inter_arm": .005, "arm_body": .005,
                      "gripper_internal": -.0005, "table_z": table_z+.005}
        for kind, limit in thresholds.items():
            c = result[kind]
            if c.distance_m < limit:
                return f"{kind}: {c.distance_m*1000:.2f} mm < {limit*1000:.2f} mm ({' / '.join(c.pair)})"
        return None

    def check_path(self, start, end, table_z, *, stop_on_violation=True):
        """Sample joint interpolation and independent gripper opening combinations."""
        a, b = np.asarray(start), np.asarray(end)
        arm_count = max(1, int(np.ceil(np.max(np.abs((b-a)[self.ARM_SLICES]))/.025)))
        grip_counts = np.maximum(1, np.ceil(np.abs((b-a)[[7, 15]])/.1).astype(int))
        grips = [np.unique(np.linspace(a[index], b[index], count+1))
                 for index, count in zip((7, 15), grip_counts)]
        first = None
        for alpha in np.linspace(0., 1., arm_count+1):
            q = a + alpha*(b-a)
            for left in grips[0]:
                for right in grips[1]:
                    q[7], q[15] = left, right
                    result = self.evaluate(q)
                    issue = self.violation(result, table_z)
                    if issue and first is None:
                        first = issue
                        if stop_on_violation:
                            return first
        return first
