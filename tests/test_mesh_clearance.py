"""Offline mesh audit detects contacts the stock MJCF filters out."""
import mujoco
import numpy as np
import pytest

from g1_ora.kinematics.ik_7dof import G1ArmIK7DoF, G1_HOME_Q16
from g1_ora.safety.mesh_clearance import MeshClearance


def test_nonadjacent_wrist_interference_and_path():
    kin = G1ArmIK7DoF()
    checker = MeshClearance(kin)
    start = G1_HOME_Q16.copy()
    start[6] = -.463
    end = start.copy()
    end[6] = -1.
    home = checker.evaluate(start)
    assert home["same_arm"].distance_m > .001
    result = checker.evaluate(end)
    clearance = result["same_arm"]
    assert clearance.distance_m < -.003
    assert all(name.startswith("left_arm_link") for name in clearance.pair)
    a, b = [kin.full_model.geom(name).id for name in clearance.pair]
    assert clearance.distance_m == pytest.approx(mujoco.mj_geomDistance(
        kin.full_model, kin.full_data, a, b, checker.CUTOFF, None))
    checker.reset_statistics()
    assert "same_arm" in checker.check_path(start, end, .75)
    assert checker.samples > 1


def test_full_arm_table_height_matches_mesh_vertices():
    kin = G1ArmIK7DoF()
    checker = MeshClearance(kin)
    result = checker.evaluate(G1_HOME_Q16)
    data = kin.full_data
    z = min(float(np.min(checker.vertices[index] @ data.geom_xmat[gid].reshape(3, 3)[2]
                         + data.geom_xpos[gid, 2]))
            for index in checker.arm_indices for gid in [checker.ids[index]])
    assert result["table_z"].distance_m == pytest.approx(z)
