"""Teach / record / playback (JSON compatible with the original app).

In simulation the recorder captures the *commanded* pose stream (what the
operator did); on hardware in mirror mode it captures measured encoder poses
(hand-guiding). Files use the original 'openx_trajectory_v1' format.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from our_project.core.config import RECORDINGS_DIR
from our_project.core.motion import JointMove, SampledPath, joint_move_time, smooth_path

FORMAT = "openx_trajectory_v1"
MIN_DELTA = 1e-4


class Recorder:
    def __init__(self):
        self.samples: list[dict] = []
        self.recording = False
        self._t0 = 0.0
        self.source = "command"

    @property
    def duration(self) -> float:
        return self.samples[-1]["t"] if self.samples else 0.0

    def start(self, sim_time: float, source: str = "command"):
        self.samples = []
        self.recording = True
        self._t0 = sim_time
        self.source = source

    def stop(self):
        self.recording = False

    def sample(self, sim_time: float, pose):
        if not self.recording:
            return
        q = [float(v) for v in pose]
        t = float(sim_time - self._t0)
        if self.samples:
            if t <= self.samples[-1]["t"]:
                return
            if max(abs(a - b) for a, b in zip(q, self.samples[-1]["q"])) < MIN_DELTA:
                # still keep a sparse heartbeat so pauses are preserved
                if t - self.samples[-1]["t"] < 0.25:
                    return
        self.samples.append({"t": t, "q": q})

    # --- files ---------------------------------------------------------------
    @staticmethod
    def list_files() -> list[Path]:
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        return sorted(RECORDINGS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)

    def save(self, name: str) -> Path:
        if len(self.samples) < 2:
            raise ValueError("Record a movement before saving.")
        safe = "".join(c for c in name.strip() if c.isalnum() or c in "-_ ").strip() or "recording"
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        path = RECORDINGS_DIR / f"{safe}.json"
        path.write_text(json.dumps({"format": FORMAT, "source": self.source, "samples": self.samples},
                                   indent=1), encoding="utf-8")
        return path

    def load(self, path: Path):
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        samples = obj.get("samples", obj) if isinstance(obj, dict) else obj
        if not isinstance(samples, list) or len(samples) < 2:
            raise ValueError("Recording has too few samples.")
        clean = []
        for s in samples:
            q = [float(v) for v in s["q"]]
            t = float(s["t"])
            if len(q) != 5 or not all(np.isfinite(q)) or t < 0:
                raise ValueError("Invalid sample data.")
            clean.append({"t": t, "q": q})
        if any(clean[i]["t"] <= clean[i - 1]["t"] for i in range(1, len(clean))):
            raise ValueError("Timestamps must increase.")
        self.samples = clean
        self.recording = False
        self.source = obj.get("source", "measured") if isinstance(obj, dict) else "measured"

    def playback_segments(self, arm) -> list:
        """Ease into the first frame (no jump), then follow the recording."""
        if len(self.samples) < 2:
            raise ValueError("Nothing to play back.")
        m = arm.cfg.motion
        times, poses = smooth_recording([s["t"] for s in self.samples], [s["q"] for s in self.samples],
                                        m["max_joint_speed"], m["manual_gripper_rate"])
        first = poses[0]
        approach = JointMove(arm.cmd, first, max(1.5, joint_move_time(arm.cmd, first, m["max_joint_speed"] * 0.6,
                                                                      m["min_move_time"])), "Ease to start")
        path = SampledPath(times, poses, "Playback")
        return [approach, path]


def smooth_recording(times, poses, max_joint_speed: float, max_grip_speed: float,
                     dt: float = 0.01, window_s: float = 0.16):
    """Make a recording safe and smooth to replay:
    * resample on a uniform 100 Hz clock;
    * low-pass it (two moving-average passes ~ triangular filter) so sudden
      starts/stops - e.g. a slider grabbed at full speed - become gentle ramps;
      start and end poses are kept exactly and the motion eases in and out;
    * if any joint (or the gripper) would still exceed its speed limit, the
      whole replay is stretched in time until it does not."""
    t = np.asarray(times, dtype=float) - float(times[0])
    q = np.asarray(poses, dtype=float)
    if t[-1] <= dt:
        return t, q
    tu = np.arange(0.0, t[-1] + 1e-9, dt)
    qu = np.stack([np.interp(tu, t, q[:, j]) for j in range(q.shape[1])], axis=1)
    pad = int(round(window_s / dt))                      # hold still briefly at both ends
    qu = np.concatenate([np.repeat(qu[:1], pad, axis=0), qu, np.repeat(qu[-1:], pad, axis=0)])
    tu = np.arange(len(qu)) * dt
    qs = smooth_path(qu, max(3, int(round(window_s / dt)) | 1))
    v = np.abs(np.diff(qs, axis=0)) / dt
    over = max(float(v[:, :4].max()) / max_joint_speed, float(v[:, 4].max()) / max(max_grip_speed, 1e-6), 1.0)
    return tu * over, qs
