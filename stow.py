"""Scripted mug placement using physical finger contacts and an unpowered drawer."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from perception import ORIGIN, localize, solve_base


def configure(tree):
    world = tree.find("worldbody")
    ET.SubElement(world, "camera", name="survey", pos="0 -.42 1.13", fovy="44")
    top = world.find("body[@name='drawer_unit']/geom[@pos='0 0 0.61']")
    top.attrib.update(pos="0 0 .620", size=".19 .19 .01")
    for name in ["prop_cutlery", "prop_fork"]:
        world.remove(world.find(f"body[@name='{name}']"))
    # Side plate on the left, leaving the right bay clear for the mug.
    plate = world.find("body[@name='prop_dinner_plate']")
    plate.set("pos", "-.062 -.375 .520")
    plate.find("geom").set("pos", ".02445 .000006 -.00098")
    tree.find(".//mesh[@name='mesh_dinner_plate']").set("scale", ".0005 .0005 .0005")
    mug = world.find("body[@name='prop_coffee_mug']")
    mug.set("pos", "0.035 -0.42 0.63")
    mug.remove(mug.find("geom"))

    # Separate contact mask for the mug: the fitted finger pads replace the
    # convex jaw hulls at the handle. The original housing still hits furniture.
    def part(name, kind, pos, size, mass):
        ET.SubElement(
            mug,
            "geom",
            name=name,
            type=kind,
            pos=pos,
            size=size,
            mass=mass,
            contype="4",
            conaffinity="1",
            rgba=".99 .63 .17 1",
            friction="2 .05 .03",
            condim="6",
            solref=".005 1",
        )

    part("geom_coffee_mug", "cylinder", "0 0 .04", ".033 .04", ".055")
    # A hollow visual shell surrounds the simple collision cylinder.
    mug.find("geom").set("rgba", "0 0 0 0")
    for theta in np.linspace(0, 2 * np.pi, 36, endpoint=False):
        ET.SubElement(
            mug,
            "geom",
            type="box",
            pos=f"{0.031 * np.cos(theta)} {0.031 * np.sin(theta)} .04",
            size=".002 .003 .04",
            euler=f"0 0 {theta}",
            mass="0",
            contype="0",
            conaffinity="0",
            rgba=".99 .63 .17 1",
        )
    ET.SubElement(
        mug,
        "geom",
        type="cylinder",
        pos="0 0 .002",
        size=".031 .002",
        mass="0",
        contype="0",
        conaffinity="0",
        rgba=".86 .48 .11 1",
    )
    for z in [".009", ".071"]:
        part("bridge" + z, "box", ".052 0 " + z, ".022 .007 .005", ".003")
    part("grip", "box", ".069 0 .04", ".009 .009 .031", ".009")
    drawer = world.find(".//body[@name='drawer']")
    for g in drawer.findall("geom"):
        if np.isclose(float(g.get("pos").split()[1]), 0.0315):
            drawer.remove(g)
    drawer.find("geom[@name='drawer_front']").attrib.update(
        size=".149 .009 .026", pos="0 0 -.006"
    )
    bar = drawer.find("geom[@name='drawer_handle']")
    bar.attrib.update(
        type="capsule", pos="0 .066 .009", size=".008 .121", euler="0 1.570796 0"
    )
    drawer.find("site").set("pos", "0 .066 .009")
    for side in (-1, 1):
        for name, y, radius, length in (
            ("post", 0.037, 0.007, 0.029),
            ("collar", 0.012, 0.012, 0.004),
        ):
            ET.SubElement(
                drawer,
                "geom",
                name=f"pull_{name}_{side}",
                type="cylinder",
                pos=f"{side * 0.112} {y} .009",
                size=f"{radius} {length}",
                euler="1.570796 0 0",
            )
    drawer.find("joint").set("frictionloss", "1")
    tree.find(".//position[@name='drawer_slide']").attrib.update(kp="0", kv="0")
    for name, pos, size in [
        ("right_gripper", "-.0139 -.0002 -.0921", ".0065 .009 .014"),
        ("right_moving_jaw_so101_v1", "-.0061 -.0687 .019", ".0065 .014 .009"),
    ]:
        ET.SubElement(
            world.find(f".//body[@name='{name}']"),
            "geom",
            name=name + "_pad",
            type="box",
            pos=pos,
            size=size,
            mass=".001",
            rgba=".19 .20 .23 1",
            contype="2",
            conaffinity="5",
            friction="3 .05 .04",
            condim="6",
            solref=".005 1",
        )
    return tree


class Pickup:
    def __init__(self, lab, offset=(0, 0), camera=None, close=True):
        self.close = close
        self.lab = lab
        lab.reset()
        lab.sim.assist_on = False
        self.mug = lab.d.body("prop_coffee_mug")
        self.done = self.success = False
        self.peak_lift = 0.0
        self.pulled = False
        self.settled = 0.0
        self.start_z = self.mug.xpos[2]
        self.drawer = lab.d.body("drawer")
        self.slide = lab.d.joint("drawer_slide")
        self.handle = lab.m.geom("grip").id
        self.pull = lab.m.geom("drawer_handle").id
        self.pads = {
            lab.m.geom(n + "_pad").id
            for n in ("right_gripper", "right_moving_jaw_so101_v1")
        }
        self.left = lab.m.body("left_gripper").id
        self.cup = lab.m.geom("geom_coffee_mug").id
        self.status = "Ready"
        home = lab.d.ctrl.copy()
        # Start both mobile bases clear of the front of the cabinet.
        for k in [14, 17]:
            home[k] = 0.22 if k == 17 else 0.12
            lab.d.qpos[lab.indices[k]] = home[k]
        lab.d.joint("joint_coffee_mug").qpos[:2] = ORIGIN + offset
        mj.mj_forward(lab.m, lab.d)
        self.initial = self.mug.xpos[:2].copy()
        self.image = camera(lab) if camera else None
        self.detected = localize(self.image) if camera else self.initial
        correction = solve_base(lab, self.detected - ORIGIN)
        self.max_open = 0.0
        self.closed_by_arm = False
        self.points = [(0, home, "Ready")]

        # Right tuple: shoulder, elbow, base x/y, jaw opening. Counter-rotate
        # the wrist to keep the cup upright. Left tuple moves the mobile base.
        def add(t, label, r=None, left=None):
            v = self.points[-1][1].copy()
            if r:
                a, b, x, y, j = r
                v[6:12] = [0, a, b, -a - b, 1.62, j]
                v[16:18] = x, y
            if left:
                x, y, v[2] = left
                v[5] = -0.15
                v[13:15] = x, y
            self.points.append((t, v, label))

        add(1.4, "Align", (0, 0, 0, 0.22, 0.28), (0, 0.09, -0.43))
        add(2.5, "Reach", (0.55, -0.55, -0.096, 0.14, 0.28))
        add(3.7, "Handle", (0.55, -0.55, -0.096, 0.068, 0.28))
        add(4.3, "Grip", (0.55, -0.55, -0.096, 0.068, 0.005))
        add(5.8, "Lift", (0.15, -0.48, -0.096, 0.068, 0.005))
        add(6.45, "Above pull", left=(0.14, 0.09, -0.43))
        add(7, "Hook", left=(0.14, 0.033, 0))
        add(8.6, "Pull", left=(0.14, 0.234, 0))
        add(8.95, "Hold", (0.15, -0.48, -0.096, 0.09, 0.005))
        add(
            9.55,
            "Clear pull",
            (0.15, -0.48, -0.096, 0.18, 0.005),
            left=(0.14, 0.275, -0.43),
        )
        add(
            10.2, "Transfer", (0.15, -0.48, -0.096, 0.29, 0.005), left=(0, 0.275, -0.43)
        )
        add(12.6, "Lower", (1.54, -1.54, -0.096, 0.345, 0.005))
        add(13.2, "Release", (1.54, -1.54, -0.096, 0.345, 0.16))
        add(14.6, "Withdraw", (1.54, -1.54, -0.096, 0.46, 0.16))
        add(17, "Check")
        add(18.4, "Clear drawer", (0, 0, 0, 0.41, 0.28), left=(0.145, 0.33, 0))
        add(20.8, "Close drawer", left=(0.145, 0.077, 0))
        add(21.4, "Release pull", left=(0.145, 0.14, 0))
        add(23.4, "Return home")
        self.points[-1] = (23.4, home, "Return home")
        add(24, "Verify")
        self.placed = False

        for t, v, _ in self.points:
            if 2.5 <= t <= 8.6:
                v[16:18] += correction
            elif 8.6 < t < 10.2:
                v[16:18] += correction * (10.2 - t) / 1.6

    def step(self):
        m, d = self.lab.m, self.lab.d
        for (start, a, _), (end, b, label) in zip(self.points, self.points[1:]):
            if d.time <= end:
                u = (d.time - start) / (end - start)
                d.ctrl[:] = a + (b - a) * u * u * (3 - 2 * u)
                self.status = label
                break
        if getattr(self, "policy", None) is not None:
            self.policy.apply(self)
        mj.mj_step(m, d)
        self.max_open = max(self.max_open, self.slide.qpos[0])
        if d.time < 4.3:
            return
        pads = set()
        supported = False
        for c in d.contact:
            if c.efc_address < 0:
                continue
            a, b = c.geom
            if self.handle in (a, b):
                pads.add(b if a == self.handle else a)
            if (
                self.pull in (a, b)
                and m.geom_bodyid[b if a == self.pull else a] == self.left
                and self.slide.qpos[0] > 0.04
            ):
                self.pulled = True
                if d.time > 19 and self.slide.qvel[0] < -0.005:
                    self.closed_by_arm = True
            if (
                self.cup in (a, b)
                and m.geom_bodyid[b if a == self.cup else a] == self.drawer.id
            ):
                supported = True
        if self.pads <= pads and d.time < 6:
            self.peak_lift = max(self.peak_lift, self.mug.xpos[2] - self.start_z)
        if d.time >= 5.8 and self.peak_lift < 0.05:
            self.done = True
            self.status = "Missed grasp - F6 to retry"
        elif 8.6 <= d.time <= 16 and (not self.pulled or self.slide.qpos[0] < 0.12):
            self.done = True
            self.status = "Drawer blocked - F6 to retry"
        elif d.time >= 14.6:
            x, y, z = self.mug.xpos - self.drawer.xpos
            stable = (
                supported
                and not self.pads.intersection(pads)
                and abs(x) < 0.105
                and -0.30 < y < -0.042
                and abs(z + 0.022) < 0.005
                and self.mug.xmat[8] > 0.98
                and np.linalg.norm(d.joint("joint_coffee_mug").qvel[:3]) < 0.015
            )
            self.settled = self.settled + m.opt.timestep if stable else 0.0
            if d.time >= 17 and not self.placed:
                self.placed = self.settled >= 1
                if self.placed and not self.close:
                    self.done = self.success = True
                    self.status = "Stowed upright"
                if not self.placed:
                    self.done = True
                    self.status = "Placement missed"
            if d.time >= 24:
                self.done = True
                self.success = (
                    stable and self.slide.qpos[0] < 0.01 and self.closed_by_arm
                )
                self.status = "Complete" if self.success else "Close failed"
