"""MuJoCo 3D view (native passive viewer) with camera presets and overlays."""
from __future__ import annotations

from collections import deque

import mujoco
import mujoco.viewer
import numpy as np

CAMERAS = {
    "Overview": dict(lookat=(0.10, 0.0, 0.06), distance=0.85, azimuth=145, elevation=-26),
    "Front": dict(lookat=(0.14, 0.0, 0.08), distance=0.70, azimuth=180, elevation=-14),
    "Top": dict(lookat=(0.12, 0.0, 0.0), distance=0.95, azimuth=180, elevation=-89),
    "Gripper": dict(lookat=(0.18, 0.0, 0.03), distance=0.42, azimuth=120, elevation=-30),
}
DUAL_CAMERAS = {
    "Overview": dict(lookat=(0.0, 0.0, 0.06), distance=1.05, azimuth=125, elevation=-28),
    "Front": dict(lookat=(0.0, 0.0, 0.08), distance=0.95, azimuth=90, elevation=-16),
    "Top": dict(lookat=(0.0, 0.0, 0.0), distance=1.15, azimuth=90, elevation=-89),
    "Handover": dict(lookat=(-0.03, -0.03, 0.08), distance=0.55, azimuth=75, elevation=-18),
}

EYE3 = np.eye(3).flatten()


class Viewer3D:
    def __init__(self, world, dual: bool = False):
        self.world = world
        self.handle = None
        self.presets = DUAL_CAMERAS if dual else CAMERAS
        self.camera = "Overview"
        self.show_cloud = False
        self.show_grid = False
        self.show_trace = True
        self.cloud = None          # (N,3) world points
        self.pick = None           # (straight-down radius, tilted radius) of the auto-pick zone
        self.reach = None          # [(centre xyz, radius)] full-reach disc per arm (any angle)
        self.target = None         # (xyz, ok)
        self.waypoints = []        # list of xyz
        self.trace: dict[str, deque] = {}
        self.open()

    @property
    def running(self) -> bool:
        return self.handle is not None and self.handle.is_running()

    def open(self):
        if self.running:
            return
        try:
            self.handle = mujoco.viewer.launch_passive(self.world.model, self.world.data,
                                                       show_left_ui=False, show_right_ui=False)
        except Exception:
            self.handle = None
            return
        self.set_camera(self.camera)

    def close(self):
        if self.handle is not None:
            try:
                self.handle.close()
            except Exception:
                pass
        self.handle = None

    def set_camera(self, name: str):
        self.camera = name
        if not self.running:
            return
        p = self.presets[name]
        with self.handle.lock():
            cam = self.handle.cam
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = p["lookat"]
            cam.distance = p["distance"]
            cam.azimuth = p["azimuth"]
            cam.elevation = p["elevation"]

    def add_trace_point(self, arm: str, p, moving: bool):
        q = self.trace.setdefault(arm, deque(maxlen=420))
        if moving and (not q or np.linalg.norm(np.asarray(p) - q[-1]) > 0.003):
            q.append(np.array(p, dtype=float))

    def clear_trace(self):
        self.trace.clear()

    def sync(self):
        if not self.running:
            return
        h = self.handle
        with h.lock():
            scn = h.user_scn
            scn.ngeom = 0
            cap = scn.maxgeom

            def add(gtype, size, pos, rgba, mat=EYE3):
                if scn.ngeom >= cap:
                    return
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], gtype, np.asarray(size, dtype=float),
                                    np.asarray(pos, dtype=float), mat, np.asarray(rgba, dtype=np.float32))
                scn.ngeom += 1

            if self.target is not None:
                p, ok = self.target
                add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.009, 0, 0], p,
                    [0.93, 0.22, 0.22, 0.55] if ok else [0.95, 0.7, 0.2, 0.55])
            for i, p in enumerate(self.waypoints):
                add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.006, 0, 0], p, [0.25, 0.85, 0.5, 0.75])
            if self.show_trace:
                for pts in self.trace.values():
                    for p in pts:
                        add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.0022, 0, 0], p, [0.95, 0.3, 0.3, 0.5])
            if self.show_grid and self.reach is not None:
                for c, radius in self.reach:
                    add(mujoco.mjtGeom.mjGEOM_CYLINDER, [radius, 0.0002, 0], c, [0.35, 0.6, 0.98, 0.16])
                    if self.pick is not None:
                        down, tilt = self.pick
                        add(mujoco.mjtGeom.mjGEOM_CYLINDER, [tilt, 0.0003, 0], c + [0, 0, 0.0002],
                            [0.24, 0.83, 0.46, 0.18])
                        add(mujoco.mjtGeom.mjGEOM_CYLINDER, [down, 0.0004, 0], c + [0, 0, 0.0004],
                            [0.24, 0.83, 0.46, 0.30])
            if self.show_cloud and self.cloud is not None:
                z = self.cloud[:, 2]
                t = (z - z.min()) / (np.ptp(z) + 1e-9)
                for p, tt in zip(self.cloud, t):
                    add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.0028, 0, 0], p,
                        [0.2 + 0.2 * tt, 0.5 + 0.35 * tt, 0.95, 0.35])
        h.sync()
