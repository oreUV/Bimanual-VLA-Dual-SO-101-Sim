"""Contact-only two-arm pickup for the standard Studio dining scene."""

import mujoco as mj


class Pickup:
    def __init__(self, lab):
        lab.reset()
        self.lab = lab
        lab.sim.assist_on = False
        self.mug = lab.d.body("prop_coffee_mug")
        self.start_z = self.mug.xpos[2]
        self.geom = lab.m.geom("geom_coffee_mug").id
        self.held = 0.0
        self.status = "Aligning arms"
        self.done = False
        home = lab.d.ctrl.copy()

        def pose(shoulder, elbow, spread, advance):
            cmd = home.copy()
            for side, sign in (("left", -1), ("right", 1)):
                angles = (sign * 0.26, shoulder, elbow, -shoulder - elbow, 1.62, -0.04)
                for joint, angle in zip(
                    (
                        "shoulder_pan",
                        "shoulder_lift",
                        "elbow_flex",
                        "wrist_flex",
                        "wrist_roll",
                        "gripper",
                    ),
                    angles,
                ):
                    cmd[lab.m.actuator(side + "_" + joint).id] = angle
                cmd[lab.m.actuator(side + "_base_x_act").id] = self.mug.xpos[
                    0
                ] + sign * (spread - 0.2)
                cmd[lab.m.actuator(side + "_base_y_act").id] = advance
            return cmd

        pinch = pose(0.43, -0.43, 0.158, 0.023)
        self.points = [
            (0, home, "Home"),
            (1.4, pose(0, 0, 0.24, 0.17), "Aligning arms"),
            (2.6, pose(0.43, -0.43, 0.24, 0.16), "Matching cup height"),
            (4.0, pose(0.43, -0.43, 0.24, 0.023), "Approaching cup"),
            (5.0, pinch, "Gripping from both sides"),
            (5.5, pinch, "Settling grip"),
            (7.0, pose(0.03, -0.43, 0.135, 0.023), "Lifting cup"),
        ]

    def bilateral(self):
        sides = set()
        m = self.lab.m
        for contact in self.lab.d.contact:
            if self.geom in contact.geom and contact.efc_address >= 0:
                other = (
                    contact.geom[1] if contact.geom[0] == self.geom else contact.geom[0]
                )
                name = m.body(m.geom_bodyid[other]).name
                if "gripper" in name or "moving_jaw" in name:
                    sides.add(name.split("_")[0])
        return sides == {"left", "right"}

    def step(self):
        if self.done:
            return
        m, d = self.lab.m, self.lab.d
        for (start, a, _), (end, b, label) in zip(self.points, self.points[1:]):
            if d.time <= end:
                u = (d.time - start) / (end - start)
                d.ctrl[:] = a + (b - a) * u * u * (3 - 2 * u)
                self.status = label
                break
        else:
            self.status = "Checking grip"
        mj.mj_step(m, d)
        if d.time >= 7:
            lift = self.mug.xpos[2] - self.start_z
            if lift > 0.05 and self.bilateral():
                self.held += m.opt.timestep
            else:
                self.held = 0.0
            if self.held >= 2 or d.time >= 11:
                self.done = True
                self.status = (
                    f"Cup lifted {lift * 100:.1f} cm  /  Held 2 s"
                    if self.held >= 2
                    else "Grip lost"
                )
