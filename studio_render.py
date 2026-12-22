"""One native MuJoCo viewport. Only the graphics context gets simplified meshes."""

import copy
from pathlib import Path

import mujoco as mj
import numpy as np

IDENTITY = np.eye(3).ravel()
PREVIEW = Path(__file__).with_name("preview.npz")


def display_model(original):
    m = copy.copy(original)
    if not PREVIEW.exists():
        return m
    with np.load(PREVIEW, allow_pickle=False) as assets:
        for i in range(m.nmesh):
            k = m.mesh(i).name
            if k == "mesh_dinner_plate":
                continue  # This mesh has a different scale in the placement scene.
            if k + "_size" not in assets or list(assets[k + "_size"]) != [
                m.mesh_vertnum[i],
                m.mesh_facenum[i],
            ]:
                continue
            v, f = assets[k + "_v"], assets[k + "_f"]
            if (
                len(v) > m.mesh_vertnum[i]
                or len(f) > m.mesh_facenum[i]
                or f.min() < 0
                or f.max() >= len(v)
            ):
                raise ValueError("Invalid preview mesh: " + k)
            r = np.empty(9)
            mj.mju_quat2Mat(r, m.mesh_quat[i])
            v = (v - m.mesh_pos[i]) @ r.reshape(3, 3)
            a, b, c = v[f].transpose(1, 0, 2)
            n = np.cross(b - a, c - a)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            va, fa, na = m.mesh_vertadr[i], m.mesh_faceadr[i], m.mesh_normaladr[i]
            m.mesh_vert[va : va + len(v)] = v
            m.mesh_face[fa : fa + len(f)] = f
            if len(n) <= m.mesh_normalnum[i]:
                m.mesh_normal[na : na + len(f)] = n
                m.mesh_facenormal[fa : fa + len(f)] = np.arange(len(f))[:, None]
            else:
                norms = np.zeros_like(v)
                for j in range(3):
                    np.add.at(norms, f[:, j], n)
                norms /= np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-12)
                m.mesh_normal[na : na + len(v)] = norms
                m.mesh_facenormal[fa : fa + len(f)] = f
            m.mesh_facenum[i] = len(f)
    return m


def furnish(tree):
    import xml.etree.ElementTree as ET

    asset = tree.find("asset")
    ET.SubElement(
        asset,
        "texture",
        name="oak",
        type="2d",
        builtin="flat",
        width="512",
        height="512",
    )
    ET.SubElement(
        asset, "material", name="veneer", texture="oak", specular=".14", shininess=".35"
    )
    top = tree.find(".//geom[@name='table_top']")
    top.attrib.pop("rgba", None)
    top.set("material", "veneer")
    world = tree.find("worldbody")
    for name, x in [("fork", -0.46), ("cutlery", -0.34)]:
        ET.SubElement(
            world,
            "geom",
            type="mesh",
            mesh="mesh_" + name,
            pos=f"{x} -.09 .449",
            contype="0",
            conaffinity="0",
            rgba=".73 .76 .79 1",
        )


def palette(model):
    if model.ntex and mj.mj_name2id(model, mj.mjtObj.mjOBJ_TEXTURE, "oak") >= 0:
        tex = model.texture("oak")
        y, x = np.indices((512, 512))
        rng = np.random.default_rng(45)
        grain = y + 0.9 * np.sin(x * 0.024 + y * 0.05) + 1.7 * np.sin(x * 0.012)
        tone = (
            1
            + 0.025 * np.sin(grain * 1.9)
            + rng.normal(0, 0.03, x.shape)
            + rng.normal(0, 0.04, 512)[grain.astype(int) % 512]
        )
        tone[y % 64 == 0] *= 0.78
        start = int(model.tex_adr[tex.id])
        model.tex_data[start : start + 512 * 512 * 3] = (
            (tone[..., None] * [161, 125, 99]).astype("uint8").ravel()
        )

    model.vis.headlight.ambient[:] = (0.41, 0.43, 0.47)
    model.vis.headlight.diffuse[:] = (0.54, 0.53, 0.51)
    model.vis.headlight.specular[:] = (0.24, 0.24, 0.24)
    model.light_diffuse[:] = (0.44, 0.41, 0.37)
    model.light_dir[:] = (0.36, 0.48, -0.8)
    model.vis.quality.shadowsize = 1024
    model.vis.rgba.fog[:] = (0.12, 0.16, 0.21, 1)
    for i in range(model.ngeom):
        geom = model.geom(i)
        body = model.body(geom.bodyid[0]).name
        name = geom.name
        color = None
        if name == "table_top" and geom.matid[0] >= 0:
            continue
        if geom.matid[0] >= 0:
            part = model.mesh(geom.dataid[0]).name
            motor = part.startswith(
                (
                    "sts3215",
                    "motor_holder",
                    "base_motor",
                    "moving_jaw",
                    "wrist_roll_follower",
                    "rotation_pitch",
                )
            )
            color = (
                (0.13, 0.16, 0.21)
                if motor
                else (
                    (0.16, 0.70, 0.68)
                    if body.startswith("left")
                    else (0.95, 0.46, 0.19)
                )
            )
            geom.matid[0] = -1
        if name == "floor":
            color = (0.12, 0.155, 0.20)
            geom.size[:2] = 0
        if body == "dining_table":
            color = (0.36, 0.405, 0.46) if name == "table_top" else (0.13, 0.16, 0.22)
        if body == "drawer_unit":
            color = (0.24, 0.30, 0.38)
        if body == "drawer":
            color = (0.66, 0.71, 0.76) if name == "drawer_front" else (0.18, 0.22, 0.28)
        if name == "drawer_handle":
            color = (0.88, 0.67, 0.39)
        if name.startswith("pull_post"):
            color = (0.65, 0.45, 0.24)
        if name.startswith("pull_collar"):
            color = (0.095, 0.11, 0.15)
        if (
            name == "drawer_front"
            and model.geom("drawer_handle").type[0] == mj.mjtGeom.mjGEOM_CAPSULE
        ):
            color = (0.18, 0.26, 0.33)
        if name == "geom_coffee_mug":
            color = (0.99, 0.63, 0.17)
        if name.endswith("_chassis"):
            color = (0.13, 0.16, 0.21)
        if color:
            geom.rgba[:3] = color


class View:
    def __init__(self, lab, full=False):
        self.lab = lab
        self.m = lab.m
        palette(self.m)
        self.options = mj.MjvOption()
        self.options.geomgroup[3] = 0
        self.options.sitegroup[:] = 0
        self.scene = mj.MjvScene(self.m, maxgeom=500)
        self.cam = mj.MjvCamera()
        self.select(0)
        self.shadows = False
        render = self.m if full else display_model(self.m)
        self.context = mj.MjrContext(render, mj.mjtFontScale.mjFONTSCALE_100)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_WINDOW, self.context)
        self.triangles = sum(
            int(render.mesh_facenum[g])
            for g, t, group in zip(
                render.geom_dataid, render.geom_type, render.geom_group
            )
            if t == mj.mjtGeom.mjGEOM_MESH and group != 3
        )

    def select(self, index):
        self.index = index
        if index == 0:
            self.cam.type = mj.mjtCamera.mjCAMERA_FREE
            self.cam.lookat[:] = (0, -0.17, 0.57)
            self.cam.distance = 1.04
            self.cam.azimuth = -68
            self.cam.elevation = -28
        else:
            self.cam.type = mj.mjtCamera.mjCAMERA_FIXED
            self.cam.fixedcamid = self.m.camera(
                ("top_cam", "left_wrist_cam", "right_wrist_cam")[index - 1]
            ).id

    def move(self, action, dx, dy):
        if not self.index:
            mj.mjv_moveCamera(self.m, action, dx, dy, self.cam)
            self.cam.distance = max(0.18, min(4, self.cam.distance))

    def camera_rgb(self, name, size=320):
        camera = mj.MjvCamera()
        camera.type = mj.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = self.m.camera(name).id
        mj.mjv_updateScene(
            self.m,
            self.lab.d,
            self.options,
            None,
            camera,
            mj.mjtCatBit.mjCAT_ALL,
            self.scene,
        )
        self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        self.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        rect = mj.MjrRect(0, 0, size, size)
        mj.mjr_render(rect, self.scene, self.context)
        pixels = np.empty((size, size, 3), np.uint8)
        mj.mjr_readPixels(pixels, None, rect, self.context)
        return pixels[::-1].copy()

    def draw(self, rect):
        mj.mjv_updateScene(
            self.m,
            self.lab.d,
            self.options,
            None,
            self.cam,
            mj.mjtCatBit.mjCAT_ALL,
            self.scene,
        )
        self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = self.shadows
        self.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        self.accents()
        mj.mjr_render(rect, self.scene, self.context)

    def accents(self):
        # Decoration exists only in the render list, never the physical model.
        sc = self.scene

        def add(kind, size, pos, rgba, mat=IDENTITY):
            geom = sc.geoms[sc.ngeom]
            mj.mjv_initGeom(
                geom,
                kind,
                np.array(size, dtype=float),
                np.array(pos, dtype=float),
                mat,
                np.array(rgba, dtype="f"),
            )
            geom.specular = 0
            sc.ngeom += 1

        box = mj.mjtGeom.mjGEOM_BOX
        disk = mj.mjtGeom.mjGEOM_ELLIPSOID
        if self.index == 0:
            for i in range(-10, 11):
                add(
                    box,
                    (0.0018, 3, 0.0001),
                    (i * 0.3, 0, 0.001),
                    (0.155, 0.196, 0.242, 1),
                )
                add(
                    box,
                    (3, 0.0018, 0.0001),
                    (0, i * 0.3, 0.001),
                    (0.155, 0.196, 0.242, 1),
                )
        d = self.lab.d
        for side, color in [
            ("left", (0.1, 0.82, 0.74, 1)),
            ("right", (1, 0.47, 0.16, 1)),
        ]:
            b = d.body(side + "_mobile_base")
            x, y, _z = b.xpos
            if abs(x) < 0.5 and -0.15 < y < 0.65:
                for radius, alpha in ((0.143, 0.13), (0.126, 0.17), (0.108, 0.21)):
                    add(
                        disk,
                        (radius, radius * 0.92, 0.0003),
                        (x, y, 0.4407),
                        (0.02, 0.04, 0.07, alpha),
                    )
            for sign in (-1, 1):
                add(
                    box,
                    (0.049, 0.001, 0.0035),
                    b.xpos + b.xmat.reshape(3, 3) @ np.array([0, 0.0902 * sign, 0.015]),
                    color,
                    b.xmat,
                )
        mug = d.body("prop_coffee_mug")
        if (
            abs(mug.xpos[0]) < 0.14
            and abs(mug.xpos[1] + 0.47) < 0.15
            and abs(mug.xpos[2] - 0.63) < 0.02
        ):
            for radius, alpha in ((0.058, 0.13), (0.048, 0.21), (0.042, 0.26)):
                add(
                    disk,
                    (radius, radius, 0.0002),
                    (*mug.xpos[:2], 0.6304),
                    (0.02, 0.04, 0.06, alpha),
                )
