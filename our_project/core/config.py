"""Robot configuration (joint specs, poses, motion and hardware settings)."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE_ROOT.parent
CONFIG_PATH = PACKAGE_ROOT / "config" / "openx_arm.json"
ASSETS = PACKAGE_ROOT / "assets"
RECORDINGS_DIR = PROJECT_ROOT / "recordings"


@dataclass
class JointSpec:
    key: str
    label: str
    unit: str
    limits: tuple[float, float]
    motor: str
    dxl_id: int
    direction: int = 1
    offset_rad: float = 0.0


@dataclass
class RobotConfig:
    joints: list[JointSpec]
    gripper_open: float
    gripper_closed: float
    poses: dict[str, list[float]]
    motion: dict[str, float]
    grasp: dict[str, float]
    hardware: dict = field(default_factory=dict)
    motor_assumption: str = ""

    @property
    def limits(self) -> list[tuple[float, float]]:
        return [j.limits for j in self.joints]

    @property
    def arm_limits(self):
        return tuple(j.limits for j in self.joints[:4])


def load_config(path: Path = CONFIG_PATH) -> RobotConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    joints = [JointSpec(key=j["key"], label=j["label"], unit=j["unit"], limits=tuple(j["limits"]),
                        motor=j["motor"], dxl_id=int(j["dxl_id"]), direction=int(j.get("direction", 1)),
                        offset_rad=float(j.get("offset_rad", 0.0))) for j in raw["joints"]]
    if len(joints) != 5:
        raise ValueError("Config must define 4 arm joints + 1 gripper.")
    return RobotConfig(
        joints=joints,
        gripper_open=float(raw["gripper"]["open"]),
        gripper_closed=float(raw["gripper"]["closed"]),
        poses={k: [float(v) for v in vals] for k, vals in raw["poses"].items()},
        motion={k: float(v) for k, v in raw["motion"].items()},
        grasp={k: float(v) for k, v in raw["grasp"].items()},
        hardware=raw.get("hardware", {}),
        motor_assumption=raw.get("motor_assumption", ""),
    )
