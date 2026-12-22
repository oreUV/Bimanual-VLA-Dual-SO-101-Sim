"""Calibrated top-view detection for the orange mug with right-facing handle."""

import mujoco as mj
import numpy as np

ORIGIN = np.array([0.035, -0.42])
RANGE = np.array([0.04, 0.034])
SIZE = 320


def localize(rgb):
    # Fit the outside of the rim, ignoring the narrow handle on the right.
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    mask = (r > 85) & (r > 1.5 * b) & (g > 1.45 * b) & (g > 0.42 * r)
    mask[:64] = False
    mask[:, :45] = False
    mask[:, -25:] = False
    rows = np.flatnonzero(mask.sum(axis=1) > 12)
    cols = np.flatnonzero(mask.sum(axis=0) > 24)
    if len(rows) < 42 or len(cols) < 43 or np.ptp(rows) > 76:
        raise ValueError("Mug rim not visible")
    # Project to the calibrated rim plane at 710 mm.
    scale = 2 * 0.42 * np.tan(np.deg2rad(22)) / SIZE
    u = (cols.min() + cols.max() + 1) / 2
    v = (rows.min() + rows.max() + 1) / 2
    return np.array([(u - 160) * scale, -0.42 - (v - 160) * scale])


def capture(renderer, lab):
    renderer.update_scene(lab.d, camera="survey")
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    return renderer.render().copy()


def solve_base(lab, delta):
    # Planar IK using the two prismatic base joints with the wrist fixed.
    jac = np.zeros((3, lab.m.nv))
    mj.mj_jacSite(lab.m, lab.d, jac, None, lab.m.site("right_gripperframe").id)
    dofs = [lab.m.joint("right_base_" + k).dofadr[0] for k in ("x", "y")]
    return np.linalg.solve(jac[:2, dofs], delta)
