"""MuJoCo simulation backend: scene loading, real-time stepping, objects,
grasp sensing (pad contacts) and optional virtual-grip welds."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time

import mujoco
import numpy as np

PAD_HALF_GAP = 0.0235          # finger origin offset 0.021 + pad face 0.0025
TCP_OFFSET = 0.126             # link5 -> tool centre point


@dataclass
class SimObject:
    name: str
    label: str
    kind: str                  # "box" | "sphere"
    body: int
    geom: int
    qadr: int
    vadr: int
    half_size: float           # half width (box) or radius (sphere)
    home_pos: np.ndarray
    home_yaw: float
    half_z: float = 0.0        # half height (box) or radius (sphere)
    color: tuple = (220, 220, 222)   # display colour (from the geom's material)


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def quat_yaw(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class SimArmIO:
    """ArmIO for one attached arm (name prefix such as 'a1/')."""

    def __init__(self, world: "SimWorld", prefix: str):
        m = world.model
        self.world = world
        self.prefix = prefix
        self.name = prefix.rstrip("/")
        self.qadr = [int(m.joint(f"{prefix}joint{i}").qposadr[0]) for i in range(1, 5)]
        self.qadr.append(int(m.joint(f"{prefix}finger_l").qposadr[0]))
        self.act = [m.actuator(f"{prefix}act_joint{i}").id for i in range(1, 5)]
        self.act.append(m.actuator(f"{prefix}act_gripper").id)
        self.base_body = m.body(f"{prefix}base").id
        self.link5 = m.body(f"{prefix}link5").id
        self.pads = {m.geom(f"{prefix}pad_l").id, m.geom(f"{prefix}pad_r").id}
        self.pad_l = m.geom(f"{prefix}pad_l").id
        self.pad_r = m.geom(f"{prefix}pad_r").id
        self.ee_site = m.site(f"{prefix}ee").id
        d = world.data
        self.base_pos = np.array(d.xpos[self.base_body], dtype=float)
        R = d.xmat[self.base_body].reshape(3, 3)
        self.base_yaw = math.atan2(R[1, 0], R[0, 0])
        self.welds = {}                                   # object name -> eq id
        for obj in world.objects:
            name = f"vgrip_{self.name}_{obj}"
            eid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, name)
            if eid >= 0:
                self.welds[obj] = eid

    def read(self) -> np.ndarray:
        q = self.world.data.qpos
        return np.array([q[a] for a in self.qadr], dtype=float)

    def write(self, cmd) -> None:
        ctrl = self.world.data.ctrl
        for a, v in zip(self.act, cmd):
            ctrl[a] = v

    # --- sensing ---------------------------------------------------------
    def tcp_world(self) -> np.ndarray:
        return np.array(self.world.data.site_xpos[self.ee_site], dtype=float)

    def gripper_gap(self) -> float:
        return 2.0 * (PAD_HALF_GAP + float(self.world.data.qpos[self.qadr[4]]))

    def pad_contacts(self) -> dict[str, set[str]]:
        """Objects currently touching each pad."""
        m, d = self.world.model, self.world.data
        touching = {"l": set(), "r": set()}
        geom_to_obj = self.world.geom_to_object
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            for pad, side in ((self.pad_l, "l"), (self.pad_r, "r")):
                other = g2 if g1 == pad else g1 if g2 == pad else None
                if other is not None and other in geom_to_obj:
                    touching[side].add(geom_to_obj[other])
        return touching

    def object_in_gripper_frame(self, obj: "SimObject") -> np.ndarray:
        d = self.world.data
        R = d.xmat[self.link5].reshape(3, 3)
        return R.T @ (d.xpos[obj.body] - d.xpos[self.link5])

    def object_extent_in_gripper_frame(self, obj: "SimObject") -> np.ndarray:
        """Half-extents of the object along the gripper (link5) axes."""
        d = self.world.data
        if obj.kind == "sphere":
            return np.full(3, obj.half_size)
        R = d.xmat[self.link5].reshape(3, 3).T @ d.xmat[obj.body].reshape(3, 3)
        return np.abs(R) @ np.array([obj.half_size, obj.half_size, obj.half_z])

    def set_weld(self, obj_name: str, active: bool) -> bool:
        eid = self.welds.get(obj_name)
        if eid is None:
            return False
        m, d = self.world.model, self.world.data
        if active:
            obj = self.world.objects[obj_name]
            R1 = d.xmat[self.link5].reshape(3, 3)
            relpos = R1.T @ (d.xpos[obj.body] - d.xpos[self.link5])
            q1inv = np.zeros(4)
            mujoco.mju_negQuat(q1inv, d.xquat[self.link5])
            relquat = np.zeros(4)
            mujoco.mju_mulQuat(relquat, q1inv, d.xquat[obj.body])
            m.eq_data[eid, 0:3] = 0.0
            m.eq_data[eid, 3:6] = relpos
            m.eq_data[eid, 6:10] = relquat
            m.eq_data[eid, 10] = 1.0
        d.eq_active[eid] = 1 if active else 0
        return True


class SimWorld:
    def __init__(self, scene_path: Path):
        self.scene_path = Path(scene_path)
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.objects: dict[str, SimObject] = {}
        self.geom_to_object: dict[int, str] = {}
        mujoco.mj_forward(m, self.data)
        for b in range(m.nbody):
            name = m.body(b).name
            if not name.startswith("obj_"):
                continue
            jnt = int(m.body_jntadr[b])
            geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
            g = geoms[0]
            kind = "sphere" if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE else "box"
            half = float(m.geom_size[g][0])
            label = {"obj_box": "Red box", "obj_ball": "White ball", "obj_block": "Tall block"}.get(
                name, name[4:].replace("_", " ").title())
            qadr = int(m.jnt_qposadr[jnt])
            obj = SimObject(name, label, kind, b, g, qadr, int(m.jnt_dofadr[jnt]), half,
                            np.array(self.data.qpos[qadr:qadr + 3]),
                            quat_yaw(self.data.qpos[qadr + 3:qadr + 7]),
                            half if kind == "sphere" else float(m.geom_size[g][2]),
                            _geom_color(m, g))
            self.objects[name] = obj
            for gg in geoms:
                self.geom_to_object[gg] = name
        self.spots = {m.site(s).name[5:]: np.array(self.data.site_xpos[s], dtype=float)
                      for s in range(m.nsite) if m.site(s).name.startswith("spot_")}
        self.arm_prefixes = sorted(m.body(b).name[:-4] for b in range(m.nbody)
                                   if m.body(b).name.endswith("/base"))
        self.arms = {p.rstrip("/"): SimArmIO(self, p) for p in self.arm_prefixes}
        self._arm_vs_arm_contacts()
        self.sim_time = 0.0
        self._wall_anchor = None
        self.realtime_factor = 1.0
        self._rtf_window = []
        self.time_scale = 1.0

    def _arm_vs_arm_contacts(self):
        """Give every arm its own collision bit so arms collide with EACH OTHER
        (links, grippers, pads) while an arm still never collides with itself.

        MuJoCo creates a contact when (contype_a & conaffinity_b) or
        (contype_b & conaffinity_a) is non-zero. Table/objects: contype 1,
        conaffinity 3. Arm k: contype = 2 << k, conaffinity = 1 | bits of the
        other arms -> arm-vs-table/object and arm-vs-other-arm, never arm-vs-self.
        """
        if len(self.arm_prefixes) < 2:
            return
        m = self.model
        bits = {p: 2 << k for k, p in enumerate(self.arm_prefixes)}
        all_bits = sum(bits.values())
        for g in range(m.ngeom):
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue                                     # visual-only geom
            body = m.body(m.geom_bodyid[g]).name
            prefix = next((p for p in self.arm_prefixes if body.startswith(p)), None)
            if prefix is None:
                continue
            m.geom_contype[g] = bits[prefix]
            m.geom_conaffinity[g] = 1 | (all_bits & ~bits[prefix])
        # The broad phase filters on per-body masks (OR of the body's geoms)
        # computed at compile time, so refresh those too.
        if hasattr(m, "body_contype"):
            m.body_contype[:] = 0
            m.body_conaffinity[:] = 0
            for g in range(m.ngeom):
                b = m.geom_bodyid[g]
                m.body_contype[b] |= m.geom_contype[g]
                m.body_conaffinity[b] |= m.geom_conaffinity[g]

    def arm_clearance(self, arm_name: str, q4, ignore=(), distmax: float = 0.05, other_arms=()) -> float:
        """Smallest gap (m) between this arm's collision shapes and the table,
        fixed scenery, objects and the arms named in ``other_arms`` (where they
        are now), with this arm placed at joints ``q4``. Used to plan grasps that keep the
        gripper off the table. Objects in ``ignore`` are not counted."""
        m = self.model
        if getattr(self, "_probe", None) is None:
            self._probe = mujoco.MjData(m)
            self._probe_geoms = {}
            env = []
            for g in range(m.ngeom):
                if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                    continue
                body = m.body(m.geom_bodyid[g]).name
                prefix = next((p for p in self.arm_prefixes if body.startswith(p)), None)
                if prefix is not None:
                    self._probe_geoms.setdefault(prefix.rstrip("/"), []).append(g)
                elif m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE:
                    env.append(g)
            self._probe_env = env
        d = self._probe
        d.qpos[:] = self.data.qpos
        io = self.arms[arm_name]
        for k in range(4):
            d.qpos[io.qadr[k]] = float(q4[k])
        mujoco.mj_kinematics(m, d)
        skip = {g for name in ignore for g, o in self.geom_to_object.items() if o == name}
        best = distmax
        others = [g for name in other_arms if name != arm_name for g in self._probe_geoms.get(name, [])]
        for ga in self._probe_geoms[arm_name]:
            for gb in self._probe_env + others:
                if gb in skip:
                    continue
                best = min(best, mujoco.mj_geomDistance(m, d, ga, gb, distmax, None))
        return float(best)

    def arm_contacts(self) -> list[tuple[str, str]]:
        """Geom pairs currently touching between two different arms."""
        m, d = self.model, self.data
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            b1 = m.body(m.geom_bodyid[c.geom1]).name
            b2 = m.body(m.geom_bodyid[c.geom2]).name
            p1 = b1.split("/")[0] if "/" in b1 else None
            p2 = b2.split("/")[0] if "/" in b2 else None
            if p1 and p2 and p1 != p2:
                out.append((m.geom(c.geom1).name, m.geom(c.geom2).name))
        return out

    # --- stepping --------------------------------------------------------
    def advance(self, wall_dt: float, max_steps: int = 60) -> float:
        """Step physics to cover ``wall_dt`` of real time (scaled). Returns sim dt."""
        ts = self.model.opt.timestep
        want = max(0.0, wall_dt) * self.time_scale
        n = int(round(want / ts))
        n = min(n, max_steps)
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
        dt = n * ts
        self.sim_time += dt
        if wall_dt > 0:
            self._rtf_window.append((wall_dt, dt))
            if len(self._rtf_window) > 60:
                self._rtf_window.pop(0)
            w = sum(a for a, _ in self._rtf_window)
            s = sum(b for _, b in self._rtf_window)
            self.realtime_factor = s / w if w > 0 else 1.0
        return dt

    def step_n(self, n: int):
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
        self.sim_time += n * self.model.opt.timestep

    def note_rtf(self, wall_dt: float, sim_dt: float):
        if wall_dt <= 0:
            return
        self._rtf_window.append((wall_dt, sim_dt))
        if len(self._rtf_window) > 60:
            self._rtf_window.pop(0)
        w = sum(a for a, _ in self._rtf_window)
        self.realtime_factor = sum(b for _, b in self._rtf_window) / w if w > 0 else 1.0

    def step_seconds(self, seconds: float):
        for _ in range(int(round(seconds / self.model.opt.timestep))):
            mujoco.mj_step(self.model, self.data)
        self.sim_time += seconds

    # --- objects ---------------------------------------------------------
    def set_object_pose(self, name: str, pos, yaw: float = 0.0):
        obj = self.objects[name]
        d = self.data
        d.qpos[obj.qadr:obj.qadr + 3] = pos
        d.qpos[obj.qadr + 3:obj.qadr + 7] = yaw_quat(yaw)
        d.qvel[obj.vadr:obj.vadr + 6] = 0.0
        mujoco.mj_forward(self.model, d)

    def object_pos(self, name: str) -> np.ndarray:
        return np.array(self.data.xpos[self.objects[name].body], dtype=float)

    def object_yaw(self, name: str) -> float:
        return quat_yaw(self.data.xquat[self.objects[name].body])

    def object_resting_z(self, name: str) -> float:
        return self.objects[name].half_z

    def release_all_welds(self):
        for arm in self.arms.values():
            for obj in list(arm.welds):
                arm.set_weld(obj, False)

    def reset_objects(self):
        self.release_all_welds()
        for name, obj in self.objects.items():
            self.set_object_pose(name, obj.home_pos, obj.home_yaw)

    def nearest_arm(self, p):
        return min(self.arms.values(), key=lambda a: float(np.hypot(*(np.asarray(p)[:2] - a.base_pos[:2]))))

    def nearest_arm_yaw(self, p) -> float:
        a = self.nearest_arm(p)
        return radial_yaw(p, a.base_pos, a.base_yaw)

    def place_on_spot(self, name: str, spot: str, yaw: float | None = None):
        p = self.spots[spot].copy()
        p[2] = round(p[2] - 0.0006, 4) + self.object_resting_z(name) + 0.0005
        if yaw is None:
            yaw = self.nearest_arm_yaw(p)
        self.set_object_pose(name, p, yaw)


def _geom_color(m, g) -> tuple:
    mat = int(m.geom_matid[g])
    rgba = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]
    return tuple(int(255 * min(1.0, float(c))) for c in rgba[:3])


def radial_yaw(p, base_pos, base_yaw: float = 0.0) -> float:
    """Yaw that lines a box's faces up with the gripper fingers when the arm
    reaches it head-on from ``base_pos`` (the fingers close tangentially).
    The shoulder axis sits 12 mm in front of the base along the arm's heading."""
    sx = base_pos[0] + 0.012 * math.cos(base_yaw)
    sy = base_pos[1] + 0.012 * math.sin(base_yaw)
    return math.atan2(p[1] - sy, p[0] - sx)


class RealtimeClock:
    def __init__(self):
        self.last = time.perf_counter()

    def tick(self, cap: float = 0.05) -> float:
        now = time.perf_counter()
        dt = min(now - self.last, cap)
        self.last = now
        return dt
