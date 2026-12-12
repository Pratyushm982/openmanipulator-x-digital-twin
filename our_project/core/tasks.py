"""Task engine: robot jobs written as Python generators.

A task yields a short status string while it waits for the robot; the runner
advances it once per frame. Every motion goes through the arm controllers
(same IK, trajectories and safety as manual use), so tasks are honest
demonstrations of the control stack - nothing is teleported.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Generator, Iterable

import numpy as np

from our_project.core import kinematics as K
from our_project.core.motion import Hold, JointMove, LineMove, PlanError

TaskGen = Generator[str, None, str | None]


class TaskError(Exception):
    pass


@dataclass
class TaskContext:
    world: object                          # SimWorld
    arms: dict                             # name -> ArmController
    grasp: dict                            # name -> GraspMonitor
    cfg: object                            # RobotConfig
    log: Callable[[str, str], None] = lambda msg, level="info": None
    shared: dict = field(default_factory=dict)

    @property
    def sim_time(self) -> float:
        return self.world.sim_time


class TaskRunner:
    def __init__(self, ctx: TaskContext):
        self.ctx = ctx
        self.gen: TaskGen | None = None
        self.name = ""
        self.step = ""
        self.result = ""
        self.ok = None
        self.started_at = 0.0

    @property
    def running(self) -> bool:
        return self.gen is not None

    def start(self, name: str, gen: TaskGen) -> bool:
        if self.running:
            self.ctx.log(f"'{self.name}' is still running - stop it first.", "warn")
            return False
        if any(a.estopped for a in self.ctx.arms.values()):
            self.ctx.log("E-STOP active - press Resume first.", "error")
            return False
        self.gen, self.name, self.step, self.ok = gen, name, "Starting", None
        self.started_at = self.ctx.sim_time
        self.ctx.log(f"Task started: {name}", "info")
        return True

    def stop(self, reason: str = "Stopped by operator"):
        if not self.running:
            return
        self.gen.close()
        self.gen = None
        for arm in self.ctx.arms.values():
            arm.stop_motion(silent=True)
        self.ok, self.result = False, reason
        self.ctx.log(f"Task '{self.name}' stopped: {reason}", "warn")

    def update(self):
        if not self.running:
            return
        if any(a.estopped for a in self.ctx.arms.values()):
            self.stop("E-STOP")
            return
        try:
            self.step = next(self.gen)
        except StopIteration as done:
            self.gen = None
            self.ok = True
            self.result = done.value or "Done"
            dur = self.ctx.sim_time - self.started_at
            self.ctx.log(f"Task complete: {self.name} - {self.result} ({dur:.1f} s)", "ok")
        except (TaskError, PlanError) as exc:
            self.gen = None
            self.ok = False
            self.result = str(exc)
            for arm in self.ctx.arms.values():
                arm.stop_motion(silent=True)
            self.ctx.log(f"Task failed: {self.name} - {exc}", "error")


# --- primitives -----------------------------------------------------------

def run_segments(arm, segments, label: str) -> TaskGen:
    result = []
    if not arm.run(list(segments), owner="task", on_done=result.append):
        raise TaskError(arm.status)
    while arm.busy:
        yield label
    if result and not result[0] and arm.status.startswith("Stopped:"):
        raise TaskError(f"{arm.label}: {arm.status}")
    return None


def wait(ctx: TaskContext, seconds: float, label: str = "Waiting") -> TaskGen:
    t0 = ctx.sim_time
    while ctx.sim_time - t0 < seconds:
        yield label
    return None


def move_pose(ctx, arm, pose, label: str) -> TaskGen:
    yield from run_segments(arm, [arm.plan_to_pose(pose, label)], label)


def move_tcp(ctx, arm, p_world, grip: float, label: str, pitch: float = K.PITCH_DOWN,
             strict: bool = False) -> TaskGen:
    """Joint-space move to a Cartesian target (fast transfer)."""
    local = arm.to_local(p_world)
    sol = (K.ik(local, pitch, arm.arm_limits, arm.cmd[:4]) if strict
           else K.ik_auto_pitch(local, pitch, arm.arm_limits, arm.cmd[:4]))
    if not sol.ok:
        raise TaskError(f"{label}: target not reachable ({sol.message})")
    yield from move_pose(ctx, arm, [*sol.q, grip], label)


def line_tcp(ctx, arm, p_world, label: str, pitch: float = K.PITCH_DOWN, strict: bool = False,
             speed: float | None = None) -> TaskGen:
    start = arm.cmd.copy()
    p0, _ = K.fk(start)
    seg = LineMove(start, p0, arm.to_local(p_world), start[4],
                   speed or arm.cfg.motion["cartesian_speed"], pitch, arm.arm_limits, label, strict,
                   max_joint_speed=arm.cfg.motion["max_joint_speed"])
    yield from run_segments(arm, [seg], label)


def set_gripper(ctx, arm, value: float, label: str) -> TaskGen:
    goal = arm.cmd.copy()
    goal[4] = value
    yield from run_segments(arm, [JointMove(arm.cmd, goal, arm.cfg.grasp["close_time"], label),
                                  Hold(goal, arm.cfg.grasp["settle_time"], label)], label)


# --- pick & place -----------------------------------------------------------

def grasp_point(ctx, arm, obj_name: str, below_top: float | None = None) -> np.ndarray:
    """TCP target (world) for a top-down grasp of an object at its live pose.
    ``below_top`` grips that far under the object's top face instead of at its
    centre (used to leave room on a tall object for a second gripper)."""
    world = ctx.world
    p = world.object_pos(obj_name)
    obj = world.objects[obj_name]
    top = p[2] + (obj.half_size if obj.kind == "sphere" else world.model.geom_size[obj.geom][2])
    if below_top is None and obj.kind == "box" and obj.half_z > TALL_HALF_Z:
        below_top = TALL_GRIP_BELOW_TOP          # tall object: grip near the top, like a person would
    if below_top is not None:
        return np.array([p[0], p[1], max(top - below_top, ctx.cfg.grasp["fingertip_clearance_z"])])
    z = max(p[2], ctx.cfg.grasp["fingertip_clearance_z"])
    z = min(z, top - 0.006)          # keep at least a little of the object between the pads
    return np.array([p[0], p[1], z])


TALL_HALF_Z = 0.025            # boxes taller than 5 cm count as "tall"
TALL_GRIP_BELOW_TOP = 0.015
PAD_REACH_BELOW_TCP = 0.017    # finger pads reach this far below the tool centre
APPROACH_CLEARANCE = 0.005     # pads stay at least this far above an object top while approaching


def object_top(world, obj_name: str) -> float:
    return float(world.object_pos(obj_name)[2] + world.objects[obj_name].half_z)


def approach_height(arm, p_world, preferred: float, minimum: float = 0.02,
                    pitch: float = K.PITCH_DOWN) -> float:
    """Largest approach height <= preferred that keeps the approach point
    reachable at ``pitch`` (objects near the edge of reach need a lower one)."""
    h = preferred
    while h >= minimum - 1e-9:
        if K.ik(arm.to_local(np.asarray(p_world) + [0, 0, h]), pitch, arm.arm_limits).ok:
            return h
        h -= 0.005
    return minimum


def check_top_down(arm, p_world, label: str):
    sol = K.ik(arm.to_local(p_world), K.PITCH_DOWN, arm.arm_limits, arm.cmd[:4])
    if not sol.ok:
        raise TaskError(f"{label} at ({p_world[0]:+.3f}, {p_world[1]:+.3f}, {p_world[2]:+.3f}) "
                        "is outside the top-down workspace.")


# --- grasp planning (top-down first, tilted gripper further out) ------------
#
# Straight-down grasps only reach ~24 cm from the base. Further out the arm can
# still get to the table, but only with the gripper tilted towards level, so the
# planner tries the steepest angle first and tilts in 5 deg steps down to level.
# The fingers close sideways whatever the tilt (there is no wrist roll), so the
# squeeze is the same. Every candidate pose is checked against the table and the
# other objects with the real collision shapes, and the object stays upright as
# long as it is put down at the same tilt it was picked at.

GRASP_PITCHES = [math.radians(d) for d in range(90, -1, -5)]
TABLE_GAP = 0.003              # gripper/arm stays at least this far off the table and other objects
PAD_OVERLAP = 0.012            # at least this much pad height on the object when tilted


def _gripper_low(pitch: float) -> float:
    """How far the finger boxes / pads reach below the tool centre at a tilt."""
    sp, cp = math.sin(pitch), math.cos(pitch)
    return max(0.0157 * sp + 0.020 * cp, 0.0167 * sp + 0.011 * cp)


def _pad_low(pitch: float) -> float:
    return 0.0167 * math.sin(pitch) + 0.011 * math.cos(pitch)


def tool_axis(arm, q, pitch: float) -> np.ndarray:
    """Unit vector (world) the gripper points along for joints ``q``."""
    q1 = float(q[0])
    local = np.array([math.cos(pitch) * math.cos(q1), math.cos(pitch) * math.sin(q1), -math.sin(pitch)])
    c, s_ = math.cos(arm.io.base_yaw), math.sin(arm.io.base_yaw)
    return np.array([c * local[0] - s_ * local[1], s_ * local[0] + c * local[1], local[2]])


def _line_ok(arm, a, b, pitch, seed, n: int = 6):
    """Straight line a->b reachable at a fixed pitch without a branch flip."""
    q = np.asarray(seed[:4], dtype=float)
    for t in np.linspace(0.0, 1.0, n + 1)[1:]:
        sol = K.ik(arm.to_local(a + t * (np.asarray(b) - a)), pitch, arm.arm_limits, q)
        if not sol.ok or np.max(np.abs(sol.q - q)) > 0.6:
            return None
        q = sol.q
    return q


@dataclass
class GraspPlan:
    pitch: float
    tcp: np.ndarray            # grasp / release point of the tool centre (world)
    pre: np.ndarray            # approach point (before the grasp, after the release)
    lift: float                # vertical lift / lower distance at this tilt
    q: np.ndarray

    @property
    def tilted(self) -> bool:
        return self.pitch < K.PITCH_DOWN - 1e-6

    def describe(self) -> str:
        return "top-down" if not self.tilted else f"gripper tilted to {math.degrees(self.pitch):.0f} deg"


def _clear(ctx, arm, q, ignore, others: bool = True) -> bool:
    # Another arm counts as an obstacle only while it stands still; one that is
    # moving is choreographed by the task (and a collision would stop the arm).
    still = [n for n, a in ctx.arms.items() if others and a is not arm and not a.busy]
    return ctx.world.arm_clearance(arm.io.name, q, ignore, other_arms=still) >= TABLE_GAP


def _plan_at(ctx, arm_name, tcp_nominal, pitch, top, ignore, z_from_top: bool, back_off_min: float = 0.0,
             others: bool = True):
    """One pitch: tool-centre target, approach point and lift, or None."""
    arm = ctx.arms[arm_name]
    g = ctx.cfg.grasp
    tcp = np.array(tcp_nominal, dtype=float)
    if pitch < K.PITCH_DOWN - 1e-6:
        z_lo = _gripper_low(pitch) + (g["fingertip_clearance_z"] - 0.0167)
        z_hi = top - PAD_OVERLAP + _pad_low(pitch) if z_from_top else tcp[2] + 0.004
        if z_lo > z_hi:
            return None
        tcp[2] = min(max(tcp[2], z_lo), z_hi)
    sol = K.ik(arm.to_local(tcp), pitch, arm.arm_limits, arm.cmd[:4])
    if not sol.ok:
        return None
    axis = tool_axis(arm, sol.q, pitch)
    if pitch < K.PITCH_DOWN - 1e-6:
        radial = tcp[:2] - arm.to_world((K.BASE_X, 0, 0))[:2]
        if float(np.dot(axis[:2], radial)) < 0:            # must point away from its own base
            return None
    if not _clear(ctx, arm, sol.q, ignore, others):
        return None
    # Approach / retreat along the gripper's own axis (straight down when top-down).
    back = max(g["approach_height"], back_off_min)
    pre = None
    while back >= max(back_off_min, 0.02) - 1e-9:
        cand = tcp - back * axis
        qa = _line_ok(arm, tcp, cand, pitch, sol.q)
        if qa is not None and _clear(ctx, arm, qa, ignore, others):
            pre = cand
            break
        back -= 0.005
    if pre is None:
        return None
    lift = None
    h = g["lift_height"]
    while h >= 0.03 - 1e-9:
        if _line_ok(arm, tcp, tcp + [0, 0, h], pitch, sol.q) is not None:
            lift = h
            break
        h -= 0.01
    if lift is None:
        return None
    return GraspPlan(pitch, tcp, pre, lift, sol.q)


def pick_zone_radii(ctx, arm_name: str, half: float = 0.015, step: float = 0.005) -> tuple[float, float]:
    """How far from its base axis an arm can auto-pick a small (30 mm) object:
    (straight-down limit, tilted-gripper limit), in metres. The base turns all
    the way round, so the zone is a pair of rings around each arm."""
    arm = ctx.arms[arm_name]
    z = max(half, ctx.cfg.grasp["fingertip_clearance_z"])
    down = tilt = 0.0
    for r in np.arange(0.04, 0.40, step):
        tcp = arm.to_world((K.BASE_X + r, 0.0, 0.0))
        tcp[2] = z
        for pitch in GRASP_PITCHES:
            need = 2 * half + PAD_REACH_BELOW_TCP + APPROACH_CLEARANCE - z if pitch >= K.PITCH_DOWN - 1e-6 else 0.05
            if _plan_at(ctx, arm_name, tcp, pitch, 2 * half, set(ctx.world.objects), True, need,
                        others=False) is not None:
                if pitch >= K.PITCH_DOWN - 1e-6:
                    down = r
                tilt = r
                break
    return float(down), float(tilt)


def plan_pick(ctx, arm_name: str, obj_name: str, below_top: float | None = None, pitches=None) -> GraspPlan:
    arm = ctx.arms[arm_name]
    if obj_name not in ctx.world.objects:
        raise TaskError(f"Unknown object {obj_name}")
    gp = grasp_point(ctx, arm, obj_name, below_top)
    top = object_top(ctx.world, obj_name)
    for pitch in (pitches or GRASP_PITCHES):
        # Open pads must start clear above (top-down) / beside the object.
        need = top + PAD_REACH_BELOW_TCP + APPROACH_CLEARANCE - gp[2] if pitch >= K.PITCH_DOWN - 1e-6 else 0.05
        plan = _plan_at(ctx, arm_name, gp, pitch, top, {obj_name}, z_from_top=True, back_off_min=need)
        if plan is not None:
            return plan
    label = ctx.world.objects[obj_name].label
    raise TaskError(f"{label} is out of reach for {arm.label} at any gripper angle.")


def plan_place(ctx, arm_name: str, obj_name: str, dest_world, pitch: float, offset) -> GraspPlan:
    """Release pose for an object held at ``offset`` (tool centre - object
    centre) and picked at ``pitch``: same tilt, so the object lands upright."""
    dest = np.asarray(dest_world, dtype=float)
    ignore = {obj_name} | {n for n in ctx.world.objects
                           if np.hypot(*(ctx.world.object_pos(n)[:2] - dest[:2])) < 0.04}
    tcp = dest + np.asarray(offset, dtype=float)
    plan = _plan_at(ctx, arm_name, tcp, pitch, dest[2], ignore, z_from_top=False)
    if plan is None:
        label = ctx.world.objects[obj_name].label
        how = "top-down" if pitch >= K.PITCH_DOWN - 1e-6 else f"at the {math.degrees(pitch):.0f} deg tilt it was picked with"
        raise TaskError(f"Destination ({dest[0]:+.3f}, {dest[1]:+.3f}) is out of reach {how} for the {label}.")
    return plan


def plan_pick_and_place(ctx, arm_name: str, obj_name: str, dest_world):
    """Steepest gripper tilt that works for BOTH the pick and the place."""
    dest = resolve_place_height(ctx, obj_name, dest_world)
    obj = ctx.world.object_pos(obj_name)
    last = None
    for pitch in GRASP_PITCHES:
        try:
            pk = plan_pick(ctx, arm_name, obj_name, pitches=[pitch])
            pl = plan_place(ctx, arm_name, obj_name, dest, pitch, pk.tcp - obj)
            return pk, pl, dest
        except TaskError as exc:
            last = exc
    label = ctx.world.objects[obj_name].label
    try:
        plan_pick(ctx, arm_name, obj_name)
    except TaskError as exc:
        raise exc from None
    raise TaskError(f"No gripper angle reaches both the {label} and the destination "
                    f"({dest[0]:+.3f}, {dest[1]:+.3f}).") from last


def pick(ctx: TaskContext, arm_name: str, obj_name: str, below_top: float | None = None,
         pitch: float | None = None) -> TaskGen:
    arm = ctx.arms[arm_name]
    open_v, closed_v = ctx.cfg.gripper_open, ctx.cfg.gripper_closed
    if obj_name not in ctx.world.objects:
        raise TaskError(f"Unknown object {obj_name}")
    label = ctx.world.objects[obj_name].label
    plan = plan_pick(ctx, arm_name, obj_name, below_top, None if pitch is None else [pitch])
    if plan.tilted:
        ctx.log(f"{arm.label}: {label} is beyond top-down reach - {plan.describe()}.", "info")
    p = plan.pitch
    yield from move_tcp(ctx, arm, plan.pre, open_v, f"Approach {label}", pitch=p, strict=True)
    yield from line_tcp(ctx, arm, plan.tcp, f"Descend onto {label}", pitch=p, strict=True)
    yield from set_gripper(ctx, arm, closed_v, f"Close gripper on {label}")
    monitor = ctx.grasp[arm_name]
    monitor.update()
    if monitor.held != obj_name:
        yield from set_gripper(ctx, arm, open_v, "Re-open gripper")
        raise TaskError(f"Grasp check failed: {label} is not between both finger pads.")
    ctx.log(f"{arm.label}: gripping {label} ({monitor.mode} grasp).", "ok")
    yield from line_tcp(ctx, arm, plan.tcp + [0, 0, plan.lift], f"Lift {label}", pitch=p, strict=True)
    # Where the object really sits in the hand (tool centre - object centre).
    ctx.shared[f"{arm_name}_grasp_off"] = arm.tcp_world() - ctx.world.object_pos(obj_name)
    ctx.shared[f"{arm_name}_grasp_pitch"] = p
    return f"Picked {label}"


def _footprint(world, name: str) -> float:
    obj = world.objects[name]
    return obj.half_size if obj.kind == "sphere" else obj.half_size * 1.2


def resolve_place_height(ctx: TaskContext, obj_name: str, dest_world) -> np.ndarray:
    """Destination with its height corrected for whatever already stands there.

    If another object occupies the destination, the new one is placed ON it
    (the arm stops lowering at the stacked height instead of pressing down
    into it). Only short, flat-bottomed objects are stacked, and only on a
    box: a ball would roll off, a tall block topples, and nothing can rest on
    a ball - those are refused before anything is picked up."""
    world = ctx.world
    dest = np.asarray(dest_world, dtype=float).copy()
    me = world.objects[obj_name]
    top, under = None, None
    for name, other in world.objects.items():
        if name == obj_name:
            continue
        p = world.object_pos(name)
        if np.hypot(*(p[:2] - dest[:2])) < _footprint(world, obj_name) + _footprint(world, name) - 0.004:
            t = p[2] + other.half_z
            if top is None or t > top:
                top, under = t, other
    if under is None:
        return dest
    if under.kind == "sphere":
        raise TaskError(f"That spot is taken by the {under.label} - nothing can be stacked on a ball. "
                        "Choose a free spot.")
    if me.kind == "sphere":
        raise TaskError(f"That spot is taken by the {under.label} - a ball would roll off it. "
                        "Choose a free spot.")
    if me.half_z > TALL_HALF_Z:
        raise TaskError(f"That spot is taken by the {under.label} - the {me.label} is too tall to stand "
                        "on it safely. Choose a free spot.")
    dest[2] = max(dest[2], top + me.half_z + 0.001)
    return dest


def place(ctx: TaskContext, arm_name: str, obj_name: str, dest_world) -> TaskGen:
    arm = ctx.arms[arm_name]
    label = ctx.world.objects[obj_name].label
    dest = resolve_place_height(ctx, obj_name, dest_world)
    if dest[2] > float(np.asarray(dest_world)[2]) + 1e-4:
        ctx.log(f"Destination occupied - stacking the {label} on top.", "info")
    pitch = ctx.shared.get(f"{arm_name}_grasp_pitch", K.PITCH_DOWN)
    off = ctx.shared.get(f"{arm_name}_grasp_off")
    if off is None:
        off = arm.tcp_world() - ctx.world.object_pos(obj_name)
    plan = plan_place(ctx, arm_name, obj_name, dest, pitch, off)
    travel = plan.tcp + [0, 0, plan.lift]
    yield from move_tcp(ctx, arm, travel, arm.cmd[4], f"Carry {label}", pitch=pitch, strict=True)
    if ctx.grasp[arm_name].held != obj_name:
        ctx.grasp[arm_name].update()
        if ctx.grasp[arm_name].held != obj_name:
            raise TaskError(f"{label} was dropped during transport.")
    if not plan.tilted:
        yield from line_tcp(ctx, arm, plan.pre, "Align above target", pitch=pitch, strict=True)
    yield from line_tcp(ctx, arm, plan.tcp, f"Lower {label}", pitch=pitch, strict=True)
    yield from set_gripper(ctx, arm, ctx.cfg.gripper_open, f"Release {label}")
    yield from line_tcp(ctx, arm, plan.pre, "Retract", pitch=pitch, strict=True)
    yield from wait(ctx, 0.3, "Settling")
    ctx.shared.pop(f"{arm_name}_grasp_off", None)
    ctx.shared.pop(f"{arm_name}_grasp_pitch", None)
    final = ctx.world.object_pos(obj_name)
    err = float(np.linalg.norm(final[:2] - dest[:2]))
    if err > 0.015:
        raise TaskError(f"{label} came to rest {err*1000:.0f} mm from the target.")
    return f"Placed {label} ({err*1000:.1f} mm from target)"


def pick_and_place(ctx: TaskContext, arm_name: str, obj_name: str, dest_world,
                   return_home: bool = True, rest_pose: str = "ready") -> TaskGen:
    # Validate the destination (and choose one gripper tilt for both ends)
    # before touching the object.
    arm = ctx.arms[arm_name]
    pk, _, _ = plan_pick_and_place(ctx, arm_name, obj_name, dest_world)
    yield from pick(ctx, arm_name, obj_name, pitch=pk.pitch)
    msg = yield from place(ctx, arm_name, obj_name, dest_world)
    if return_home:
        yield from move_pose(ctx, arm, ctx.cfg.poses[rest_pose], f"Return to {rest_pose}")
    return msg


def spot_center(ctx: TaskContext, spot: str, obj_name: str) -> np.ndarray:
    p = ctx.world.spots[spot].copy()
    p[2] = round(p[2] - 0.0006, 4) + ctx.world.object_resting_z(obj_name)   # spot sites sit 0.6 mm above their surface
    return p


def sequence(*gens: Iterable) -> TaskGen:
    last = None
    for g in gens:
        last = yield from g
    return last


def yaw_deg(a: float) -> str:
    return f"{math.degrees(a):.0f} deg"
