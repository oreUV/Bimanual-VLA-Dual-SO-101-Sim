"""Offline only. Generate compact display meshes, leaving simulation assets intact."""

from pathlib import Path

import meshoptimizer
import mujoco as mj
import numpy as np


def build():
    model = mj.MjModel.from_xml_path("runs/dual_so101_phase1.xml")
    out = {}
    for i in range(model.nmesh):
        name = model.mesh(i).name
        if name == "mesh_cutlery":
            continue
        nv, nf = model.mesh_vertnum[i], model.mesh_facenum[i]
        va, fa = model.mesh_vertadr[i], model.mesh_faceadr[i]
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, model.mesh_quat[i])
        xyz = (
            model.mesh_vert[va : va + nv] @ rotation.reshape(3, 3).T + model.mesh_pos[i]
        )
        faces = model.mesh_face[fa : fa + nf]
        xyz, inv = np.unique(np.round(xyz, 5), axis=0, return_inverse=True)
        faces = inv[faces].astype("i")
        faces = faces[
            (faces[:, 0] != faces[:, 1])
            & (faces[:, 1] != faces[:, 2])
            & (faces[:, 2] != faces[:, 0])
        ]
        idx = np.ascontiguousarray(faces.ravel(), dtype=np.uint32)
        dest = np.empty_like(idx)
        count = meshoptimizer.simplify(
            dest,
            idx,
            xyz.astype("f"),
            target_index_count=3 * (1250 if name.startswith("mesh_") else 920),
            target_error=0.035,
        )
        used, remap = np.unique(dest[:count], return_inverse=True)
        f = remap.reshape(-1, 3)
        v = xyz[used]
        print(name, nf, len(f))
        out[name + "_v"] = v.astype("f")
        out[name + "_f"] = f.astype("i")
        out[name + "_size"] = np.array([nv, nf])
    np.savez_compressed(Path(__file__).with_name("preview.npz"), **out)


if __name__ == "__main__":
    build()
