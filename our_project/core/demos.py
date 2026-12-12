"""Scripted showcase demos.

Each demo is a task generator built only from the normal control features
(IK, Cartesian lines, waypoints, recorder, pick & place, grasp monitor), so a
demo is a faithful run of the feature it showcases - objects move only
through simulated contact (or the clearly labelled virtual grip).
"""
from __future__ import annotations

import math

import numpy as np

from our_project.core import kinematics as K
from our_project.core.tasks import (TaskError, line_tcp, move_pose, move_tcp, pick, pick_and_place, place,
                                    set_gripper, spot_center, wait)


def _arm_pose_world(arm):
    return arm.to_world(K.fk(arm.cmd)[0])


# --- waypoints ------------------------------------------------------------------

def run_waypoints(ctx, arm_name: str, waypoints: list[dict], label: str = "Waypoint"):
    arm = ctx.arms[arm_name]
    if not waypoints:
        raise TaskError("Add at least one waypoint.")
    # Validate everything before moving (sequence is not started if any fails).
    for i, wp in enumerate(waypoints):
        sol = K.ik_auto_pitch(arm.to_local(wp["xyz"]), wp.get("pitch", K.PITCH_DOWN), arm.arm_limits)
        if not sol.ok:
            raise TaskError(f"{label} {i + 1} is unreachable - sequence not started.")
    for i, wp in enumerate(waypoints):
        target = np.asarray(wp["xyz"], dtype=float)
        grip = float(wp["grip"])
        pitch = float(wp.get("pitch", K.PITCH_DOWN))
        cur = _arm_pose_world(arm)
        name = f"{label} {i + 1}/{len(waypoints)}"
        moved = np.linalg.norm(target - cur)
        if moved > 0.002:
            if np.linalg.norm(target[:2] - cur[:2]) < 0.004:
                yield from line_tcp(ctx, arm, target, f"{name}: vertical line", pitch)
            else:
                yield from move_tcp(ctx, arm, target, arm.cmd[4], f"{name}: move", pitch)
        if abs(grip - arm.cmd[4]) > 1e-4:
            yield from set_gripper(ctx, arm, grip, f"{name}: gripper {'close' if grip < arm.cmd[4] else 'open'}")
    return f"Executed {len(waypoints)} waypoints"


def pick_place_waypoints(ctx, arm_name: str, obj_name: str, dest) -> list[dict]:
    """The 8 classic stages expressed as plain waypoints (for the waypoint demo)."""
    cfg = ctx.cfg
    from our_project.core.tasks import grasp_point
    gp = grasp_point(ctx, ctx.arms[arm_name], obj_name)
    dz = gp[2] - ctx.world.object_pos(obj_name)[2]
    dp = np.array([dest[0], dest[1], max(dest[2] + dz, cfg.grasp["fingertip_clearance_z"])])
    up = np.array([0, 0, cfg.grasp["approach_height"]])
    o, c = cfg.gripper_open, cfg.gripper_closed
    pts = [(gp + up, o), (gp, o), (gp, c), (gp + up, c), (dp + up, c), (dp, c), (dp, o), (dp + up, o)]
    return [{"arm": arm_name, "xyz": p.tolist(), "pitch": K.PITCH_DOWN, "grip": g} for p, g in pts]


# --- individual demos -------------------------------------------------------------

def demo_cartesian_tour(ctx, arm_name="a1", obj_name="obj_box"):
    """Cartesian XYZ control: visit points around the box, straight-line moves."""
    arm = ctx.arms[arm_name]
    yield from move_pose(ctx, arm, ctx.cfg.poses["ready"], "Ready pose")
    c = ctx.world.object_pos(obj_name)
    radial = np.array([c[0] - arm.io.base_pos[0], c[1] - arm.io.base_pos[1], 0.0])
    radial /= np.linalg.norm(radial)
    tangent = np.array([-radial[1], radial[0], 0.0])
    plan = [
        ("Above the box", c + [0, 0, 0.065], K.PITCH_DOWN),
        ("Left of the box", c + 0.065 * tangent + [0, 0, 0.055], K.PITCH_DOWN),
        ("Front face (45 deg)", c - 0.075 * radial + [0, 0, 0.05], math.radians(45)),
        ("Right of the box", c - 0.065 * tangent + [0, 0, 0.055], K.PITCH_DOWN),
        ("Hover just above", c + [0, 0, 0.05], K.PITCH_DOWN),
    ]
    first = True
    for name, p, pitch in plan:
        ctx.log(f"Cartesian target {name}: ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})", "info")
        if first:
            yield from move_tcp(ctx, arm, p, ctx.cfg.gripper_open, f"Go: {name}", pitch)
            first = False
        else:
            yield from line_tcp(ctx, arm, p, f"Straight line: {name}", pitch)
        yield from wait(ctx, 0.5, f"At: {name}")
    yield from move_pose(ctx, arm, ctx.cfg.poses["ready"], "Back to ready")
    return "Cartesian tour complete"


def demo_workspace_check(ctx, arm_name="a1"):
    """Reachability: check each location, hover over reachable ones, reject an unreachable one."""
    arm = ctx.arms[arm_name]
    ctx.shared["show_grid"] = True
    yield from move_pose(ctx, arm, ctx.cfg.poses["ready"], "Ready pose")
    for spot in sorted(ctx.world.spots):
        p = ctx.world.spots[spot].copy()
        p[2] = ctx.cfg.grasp["fingertip_clearance_z"]
        ok = K.ik(arm.to_local(p), K.PITCH_DOWN, arm.arm_limits).ok
        ctx.log(f"Spot {spot}: {'reachable top-down' if ok else 'NOT reachable top-down'}", "ok" if ok else "warn")
        if ok:
            yield from move_tcp(ctx, arm, p + [0, 0, 0.05], ctx.cfg.gripper_open, f"Hover over spot {spot}")
            yield from wait(ctx, 0.4, f"Spot {spot} verified")
    far = arm.to_world(np.array([0.42, 0.0, 0.02]))
    sol = K.ik_auto_pitch(arm.to_local(far))
    ctx.log(f"Test point ({far[0]:+.2f}, {far[1]:+.2f}, {far[2]:+.2f}): "
            f"{'reachable' if sol.ok else 'rejected - outside workspace, arm not moved'}", "warn")
    yield from wait(ctx, 0.6, "Unreachable target rejected")
    yield from move_pose(ctx, arm, ctx.cfg.poses["ready"], "Back to ready")
    return "Workspace check complete"


def demo_waypoints(ctx, session, arm_name="a1", obj_name="obj_ball", spot="C"):
    """Waypoints: build an 8-point pick & place program and execute it."""
    arm = ctx.arms[arm_name]
    yield from move_pose(ctx, arm, ctx.cfg.poses["ready"], "Ready pose")
    wps = pick_place_waypoints(ctx, arm_name, obj_name, spot_center(ctx, spot, obj_name))
    session.waypoints = wps
    ctx.log(f"Waypoint program: {len(wps)} points (approach, descend, close, lift, carry, lower, release, retract).",
            "info")
    msg = yield from run_waypoints(ctx, arm_name, wps)
    yield from move_pose(ctx, arm, ctx.cfg.poses["ready"], "Back to ready")
    return msg


def demo_teach_replay(ctx, session, arm_name="a1", obj_name="obj_box", spot="D"):
    """Teach & replay: record a box transfer, reset the box, replay the recording."""
    arm = ctx.arms[arm_name]
    yield from move_pose(ctx, arm, ctx.cfg.poses["ready"], "Ready pose")
    start = ctx.world.object_pos(obj_name)
    start_yaw = ctx.world.object_yaw(obj_name)
    session.record_arm = arm_name
    session.recorder.start(ctx.sim_time, "command")
    ctx.log("Recording started (teach run).", "info")
    yield from pick_and_place(ctx, arm_name, obj_name, spot_center(ctx, spot, obj_name), return_home=True)
    session.recorder.stop()
    n = len(session.recorder.samples)
    ctx.log(f"Recording stopped: {n} samples, {session.recorder.duration:.1f} s.", "ok")
    yield from wait(ctx, 0.4, "Taught")
    ctx.world.set_object_pose(obj_name, start, start_yaw)
    ctx.log("Box returned to its start position (scene reset) - replaying the recording.", "info")
    yield from wait(ctx, 0.5, "Box reset")
    from our_project.core.tasks import run_segments
    yield from run_segments(arm, session.recorder.playback_segments(arm), "Replaying recording")
    yield from wait(ctx, 0.4, "Settling")
    dest = spot_center(ctx, spot, obj_name)
    err = float(np.linalg.norm(ctx.world.object_pos(obj_name)[:2] - dest[:2]))
    if err > 0.015:
        raise TaskError(f"Replay finished but the box is {err*1000:.0f} mm from the taught spot.")
    return f"Replay reproduced the transfer ({err*1000:.1f} mm from taught position)"


def demo_tidy(ctx, arm_name="a1"):
    """Repeatability: move both objects out and back again."""
    yield from pick_and_place(ctx, arm_name, "obj_box", spot_center(ctx, "C", "obj_box"), False)
    yield from pick_and_place(ctx, arm_name, "obj_ball", spot_center(ctx, "D", "obj_ball"), False)
    yield from pick_and_place(ctx, arm_name, "obj_box", spot_center(ctx, "A", "obj_box"), False)
    msg = yield from pick_and_place(ctx, arm_name, "obj_ball", spot_center(ctx, "B", "obj_ball"), True)
    return "Four transfers complete - " + msg


def demo_full_showcase(ctx, session, arm_name="a1"):
    _showcase_mark(ctx, None, start=True)
    steps = [
        ("Cartesian tour", lambda: demo_cartesian_tour(ctx, arm_name)),
        ("Workspace check", lambda: demo_workspace_check(ctx, arm_name)),
        ("Pick & place: box", lambda: pick_and_place(ctx, arm_name, "obj_box", spot_center(ctx, "C", "obj_box"))),
        ("Pick & place: ball", lambda: pick_and_place(ctx, arm_name, "obj_ball", spot_center(ctx, "D", "obj_ball"))),
        ("Waypoint program", lambda: demo_waypoints(ctx, session, arm_name, "obj_ball", "B")),
        ("Teach & replay", lambda: demo_teach_replay(ctx, session, arm_name, "obj_box", "A")),
    ]
    for i, (name, make) in enumerate(steps, 1):
        ctx.log(f"Showcase {i}/{len(steps)}: {name}", "info")
        _showcase_mark(ctx, name)
        yield f"Showcase {i}/{len(steps)}: {name}"
        yield from make()
        _showcase_mark(ctx, None, done=name)
    session.world.reset_objects()
    return "Full showcase complete"


def _showcase_mark(ctx, current, done=None, start=False):
    """Tell the Demos page which demo the showcase is on (its card turns green)."""
    sc = ctx.shared.setdefault("showcase", {"current": None, "done": []})
    if start:
        sc["done"] = []
    if done:
        sc["done"].append(done)
    sc["current"] = current


SHOWCASE_TASKS = ("Full showcase", "Dual showcase")


# --- multi-arm combinators -----------------------------------------------------------

def parallel(*gens):
    """Advance several task generators together until all finish."""
    live = list(gens)
    results = [None] * len(live)
    alive = list(range(len(live)))
    while alive:
        labels = []
        for i in list(alive):
            try:
                labels.append(next(live[i]))
            except StopIteration as done:
                results[i] = done.value
                alive.remove(i)
        if alive:
            yield " | ".join(labels)
    return results


def demo_relay(ctx, obj_name="obj_box", give="a1", take="a2", handoff="H", dest="E"):
    """Dual arm: A carries the object to the shared pad, B collects it and delivers it."""
    a, b = ctx.arms[give], ctx.arms[take]
    # Both start parked (gripper tucked beside its own base): "home" and
    # "ready" hold the gripper out over the shared middle of the table.
    yield from parallel(move_pose(ctx, a, ctx.cfg.poses["park"], f"{a.label}: park"),
                        move_pose(ctx, b, ctx.cfg.poses["park"], f"{b.label}: park"))
    yield from pick(ctx, give, obj_name)
    yield from place(ctx, give, obj_name, spot_center(ctx, handoff, obj_name))
    ctx.log(f"{a.label} placed the object on the hand-off pad; {b.label} takes over.", "info")
    msg = yield from parallel(
        move_pose(ctx, a, ctx.cfg.poses["park"], f"{a.label}: clear the pad"),
        _then(pick(ctx, take, obj_name), place(ctx, take, obj_name, spot_center(ctx, dest, obj_name))))
    yield from move_pose(ctx, b, ctx.cfg.poses["park"], f"{b.label}: park")
    return f"Relay complete - {msg[1]}"


def _then(*gens):
    last = None
    for g in gens:
        last = yield from g
    return last


# --- mid-air handover --------------------------------------------------------------

HANDOVER = {
    "x": -0.06,          # world x of the hand-off point (on the line between the bases)
    "z_a": 0.105,        # giver's TCP height (top-down grip near the top of the block)
    "below_top": 0.012,  # giver grips this far under the block's top face
    "dz_b": 0.045,       # taker's horizontal grip sits this far under the giver's (~8 mm finger clearance)
    "slide": 0.05,       # taker's horizontal approach / retract distance
    "retreat": 0.04,     # giver backs off this far (pads are 32 mm long, block 30 mm)
}


def _radial_offset(arm, p_world, dist: float) -> np.ndarray:
    """Point ``dist`` further out (+) or back towards the base (-) along the
    arm's radial direction through ``p_world`` (same height)."""
    local = np.asarray(arm.to_local(p_world), dtype=float)
    d = local[:2] - [0.012, 0.0]
    d = d / max(np.linalg.norm(d), 1e-9)
    local[:2] += dist * d
    return arm.to_world(local)


def demo_handover(ctx, obj_name="obj_block", give="a1", take="a2", dest="S"):
    """Dual arm: mid-air handover of the tall block.

    The giver lifts the block gripping near its top and presents it top-down;
    the taker slides in horizontally below that grip, closes, the giver lets go
    and backs away, then the taker sets the block down upright with the same
    horizontal grip.  Both grips are ordinary contact grasps (or the labelled
    virtual grip when that mode is selected)."""
    H = HANDOVER
    a, b = ctx.arms[give], ctx.arms[take]
    g = ctx.cfg.grasp
    open_v, closed_v = ctx.cfg.gripper_open, ctx.cfg.gripper_closed
    label = ctx.world.objects[obj_name].label
    if ctx.world.objects[obj_name].half_z < 0.03:
        raise TaskError(f"The {label} is too short for two grippers - use the tall block.")
    yield from parallel(move_pose(ctx, a, ctx.cfg.poses["park"], f"{a.label}: park"),
                        move_pose(ctx, b, ctx.cfg.poses["park"], f"{b.label}: park"))

    # 1. Giver picks the block near its top. Meanwhile nothing is near the
    #    hand-off point, so the taker lines up there first (waiting off to
    #    the side): it then never has to swing past the giver's wrist.
    hand_a = np.array([H["x"], 0.0, H["z_a"]])
    hand_b = np.array([H["x"], 0.0, H["z_a"] - H["dz_b"]])
    pre_b = _radial_offset(b, hand_b, -H["slide"])
    yield from pick(ctx, give, obj_name, below_top=H["below_top"])
    yield from move_tcp(ctx, b, pre_b, open_v, f"{b.label}: line up", pitch=0.0, strict=True)

    # 2. Giver presents the block; the taker slides in horizontally under the
    #    giver's fingers (about 8 mm clearance) and closes.
    yield from move_tcp(ctx, a, hand_a, closed_v, f"{a.label}: present {label}", strict=True)
    yield from wait(ctx, 0.3, "Steady")
    yield from line_tcp(ctx, b, hand_b, f"{b.label}: slide in", pitch=0.0, strict=True, speed=0.04)
    yield from set_gripper(ctx, b, closed_v, f"{b.label}: close")
    mon_b = ctx.grasp[take]
    mon_b.update()
    if mon_b.held != obj_name:
        yield from set_gripper(ctx, b, open_v, f"{b.label}: re-open")
        raise TaskError(f"Handover failed: {b.label} does not have the {label} between its pads.")
    ctx.log(f"{b.label}: has the {label} - {a.label} releasing.", "ok")

    # 3. Giver opens and backs away along its own reach direction.
    yield from set_gripper(ctx, a, open_v, f"{a.label}: release")
    yield from line_tcp(ctx, a, _radial_offset(a, hand_a, -H["retreat"]), f"{a.label}: back away", strict=True)
    yield from wait(ctx, 0.2, "Steady")
    mon_b.update()
    if mon_b.held != obj_name:
        raise TaskError(f"Handover failed: the {label} slipped when {a.label} let go.")
    ctx.log(f"Handover complete: {b.label} holds the {label}.", "ok")

    # 4. Taker sets the block down upright (horizontal grip) while the giver parks.
    dest_p = spot_center(ctx, dest, obj_name)
    dz = float(hand_b[2] - ctx.world.object_pos(obj_name)[2])
    put = np.array([dest_p[0], dest_p[1], dest_p[2] + dz])
    above = put + [0, 0, g["approach_height"]]

    def taker():
        yield from line_tcp(ctx, b, pre_b, f"{b.label}: withdraw", pitch=0.0, strict=True)
        yield from move_tcp(ctx, b, above, closed_v, f"{b.label}: carry {label}", pitch=0.0, strict=True)
        yield from line_tcp(ctx, b, put, f"{b.label}: lower {label}", pitch=0.0, strict=True, speed=0.04)
        yield from set_gripper(ctx, b, open_v, f"{b.label}: release")
        away = _radial_offset(b, put, -H["slide"])
        yield from line_tcp(ctx, b, away, f"{b.label}: back away", pitch=0.0, strict=True)
        # Rise clear of the block before the joint-space move home (which
        # would otherwise sweep low across the shelf).
        yield from line_tcp(ctx, b, away + [0, 0, g["approach_height"]], f"{b.label}: rise", pitch=0.0)
        yield from move_pose(ctx, b, ctx.cfg.poses["park"], f"{b.label}: park")

    yield from parallel(move_pose(ctx, a, ctx.cfg.poses["park"], f"{a.label}: park"), taker())
    yield from wait(ctx, 0.3, "Settling")
    final = ctx.world.object_pos(obj_name)
    err = float(np.linalg.norm(final[:2] - dest_p[:2]))
    upright = abs(final[2] - dest_p[2]) < 0.005
    if not upright:
        raise TaskError(f"The {label} did not end up standing upright.")
    return f"Mid-air handover complete - {label} stood on {dest} ({err*1000:.1f} mm from target)"


def wait_until(ctx, cond, label: str, timeout: float = 30.0):
    t0 = ctx.sim_time
    while not cond():
        if ctx.sim_time - t0 > timeout:
            raise TaskError(f"{label}: timed out")
        yield label
    return None


def _zone_clear(ctx, arm_name: str, half_width: float = 0.06) -> bool:
    """True when the arm's tool is outside the shared middle strip |y| < half_width
    (or the arm is parked high above it)."""
    p = ctx.arms[arm_name].tcp_world()
    return abs(p[1]) > half_width or p[2] > 0.16


def demo_dual_parallel(ctx):
    """Dual arm: both arms run their own pick & place at the same time. Their
    transfer arcs cross the middle of the table, so the shared zone is
    interlocked: Arm B holds its object until Arm A has cleared the middle."""
    a, b = ctx.arms["a1"], ctx.arms["a2"]

    def job_a():
        msg = yield from pick_and_place(ctx, "a1", "obj_box", spot_center(ctx, "F", "obj_box"), rest_pose="park")
        return msg

    def job_b():
        yield from pick(ctx, "a2", "obj_ball")
        if not (a.tcp_world()[1] < -0.06 or not a.busy):
            ctx.log(f"{b.label}: shared zone busy - waiting for {a.label} to cross.", "info")
        yield from wait_until(ctx, lambda: a.tcp_world()[1] < -0.06 or not a.busy,
                              f"{b.label}: waiting for shared zone", timeout=120)
        ctx.log(f"{b.label}: shared zone clear.", "info")
        msg = yield from place(ctx, "a2", "obj_ball", spot_center(ctx, "E", "obj_ball"))
        yield from move_pose(ctx, b, ctx.cfg.poses["park"], f"{b.label}: park")
        return msg

    res = yield from parallel(job_a(), job_b())
    return f"Both arms finished: {res[0]}; {res[1]}"


def demo_dual_showcase(ctx):
    """All dual-arm demos back to back from the reset layout."""
    results = []
    _showcase_mark(ctx, None, start=True)
    for name, gen in (("Mid-air handover", demo_handover(ctx)),
                      ("Relay hand-off", demo_relay(ctx, "obj_box", "a1", "a2", "H", "E")),
                      ("Relay back", demo_relay(ctx, "obj_box", "a2", "a1", "H", "A")),
                      ("Parallel jobs", demo_dual_parallel(ctx))):
        ctx.log(f"Showcase: {name}", "info")
        _showcase_mark(ctx, name)
        results.append((yield from gen))
        _showcase_mark(ctx, None, done=name)
    return "Dual showcase complete - " + "; ".join(r.split(" - ")[0] for r in results)
