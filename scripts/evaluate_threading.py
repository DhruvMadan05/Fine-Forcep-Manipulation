'''
Runs the full task in AMBF several times and scores each needle threading against the true eye poses.

There is no thread in hand yet, so an eye counts as threaded (virtually) when, at the handoff (the receiving arm closing
its jaws, with the pushing arm at its insertion point):
  - the two jaw tips are on opposite sides of the eye, the pushing tip before it and the receiving tip past it;
  - the line between the tips, standing in for the thread, passes both faces of the eye at least one thread radius
    inside the opening;
  - neither jaw cuts into the ring.
A trial succeeds when the state machine completes the plan and every needle was threaded this way.

Each trial can add a perception error: the eye hook poses the planner reads are shifted by a fixed distance in a random
direction, while the scoring uses the true poses. Throughout each trial the tools' clearance from the eye rings is
sampled as the arms move (negative = the tool would cut into a ring).

Start the simulator first (scripts/launch_sim.sh), then from the repo root:
  python3 scripts/evaluate_threading.py --noise-mm 0 1 2 --trials 3
'''

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import main as task_main  # noqa: E402  (also puts task_planning on sys.path)
from environment import Environment, Needle  # noqa: E402
from state_machine import StateMachine  # noqa: E402

from motion_planning.robot_interface import RobotInterface  # noqa: E402
from motion_planning.task_interface import TaskMotionInterface  # noqa: E402
from motion_planning.collision_checker import CAPSULE_CONFIG  # noqa: E402
from motion_planning.inverse_kinematics import AMBF_INSERTION_OFFSET  # noqa: E402
from motion_planning.scene_obstacles import TARGETS_FILE, load_hook_dimensions  # noqa: E402
from arm_geometry import arm_capsules  # noqa: E402
import yaml  # noqa: E402

GEOMETRY = Environment([], [0, 0, 0], [0, 0, 0]) #eye and thread sizes; they match the eye hook mesh to 0.01 mm
EYE_OBJECTS = GEOMETRY.needle_objects #needle name -> AMBF body
RING_INNER = GEOMETRY.eye_radius #5.65 mm
RING_OUTER = load_hook_dimensions(yaml.safe_load(TARGETS_FILE.read_text()))["ring_outer_radius"] #measured from the mesh
HALF_THICKNESS = GEOMETRY.eye_thickness / 2
THREAD_RADIUS = GEOMETRY.thread_radius

TOOL_PARTS = ("jaw", "wrist", "shaft") #parts checked against the rings
SAMPLE_EVERY = 5 #executor commands (25 Hz) between clearance samples


def true_eyes(read_transform): # needle name -> (eye centre, unit axis) in world, from the hook bodies

    needles = [Needle(name, [0, 0, 0], [1, 0, 0]) for name in EYE_OBJECTS]
    environment = Environment(needles, [0, 0, 0], [0, 0, 0])
    environment.update_from_simulation(read_transform, lambda arm: (np.zeros(3), np.array([0, 0, 0, 1.0])))
    return {n.name: (n.eye_position.copy(), n.direction.copy()) for n in needles}


def ring_clearance(points, centre, axis): # signed distance (m) of points (..., 3) from the eye ring, a washer around the axis

    d = points - centre
    z = d @ axis
    rho = np.linalg.norm(d - z[..., None] * axis, axis=-1)
    q = np.stack([np.abs(rho - (RING_INNER + RING_OUTER) / 2) - (RING_OUTER - RING_INNER) / 2, np.abs(z) - HALF_THICKNESS], axis=-1)
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)


def tool_segments(robot, model, arm, read_joints): # world (a, b, radius) of the jaw (to the very tip), wrist and shaft from the measured joints

    q = read_joints(arm)
    q[2] -= AMBF_INSERTION_OFFSET
    T = robot.get_link_transform(arm, "baselink")
    caps = arm_capsules(model, q[None], T[None, :3, :3], T[None, :3, 3], dict(CAPSULE_CONFIG, tip_clearance_m=0.0))
    return {name: (caps[name][0][0], caps[name][1][0], caps[name][2]) for name in TOOL_PARTS}


def tool_clearance(segments, eye): # smallest clearance of any tool part from one ring, and that part

    s = np.linspace(0.0, 1.0, 60)[:, None]
    best = (np.inf, None)
    for name, (a, b, r) in segments.items():
        c = ring_clearance(a + s * (b - a), *eye).min() - r
        if c < best[0]:
            best = (float(c), name)
    return best


def score_handoff(push_tip, receive_tip, eye, threading_direction): # virtual thread metrics for one eye

    centre, axis = eye
    axis = axis if axis @ threading_direction > 0 else -axis #true axis, signed along the planned threading direction
    zp, zr = (push_tip - centre) @ axis, (receive_tip - centre) @ axis
    line = receive_tip - push_tip
    result = {
        "push_tip_depth_mm": 1e3 * zp, #along the threading direction from the eye centre
        "receive_tip_depth_mm": 1e3 * zr,
        "angle_to_axis_deg": float(np.degrees(np.arccos(np.clip(line @ axis / np.linalg.norm(line), -1, 1)))),
        "opposite_sides": bool(zp < 0 < zr),
    }
    if zr - zp > 1e-6:
        faces = [push_tip + (z - zp) / (zr - zp) * line for z in (-HALF_THICKNESS, HALF_THICKNESS)]
        offsets = [np.linalg.norm((p - centre) - ((p - centre) @ axis) * axis) for p in faces]
        result["off_centre_mm"] = 1e3 * float(max(offsets))
        result["margin_mm"] = 1e3 * float(RING_INNER - THREAD_RADIUS - max(offsets))
    else:
        result["off_centre_mm"] = result["margin_mm"] = None
    return result


def run_trial(robot, noise_m, rng):

    read_transform = robot.get_object_transform
    eyes = true_eyes(read_transform)

    # perception error: every eye hook is read shifted by noise_m in its own random direction
    shifts = {}
    for name, body in EYE_OBJECTS.items():
        v = rng.normal(size=3)
        shifts[body.split("/")[-1].replace(" ", "")] = noise_m * v / np.linalg.norm(v)

    def noisy_transform(name, *args, **kwargs):
        T = read_transform(name, *args, **kwargs).copy()
        key = name.split("/")[-1].replace(" ", "")
        if key in shifts:
            T[:3, 3] += shifts[key]
        return T

    record = {"noise_mm": 1e3 * noise_m, "handoffs": {}, "min_ring_clearance_mm": {}, "error": None}
    model = None

    # clearance from the true rings, sampled whenever the executor commands an arm or reads it while it settles
    set_joints = robot.set_planner_joint_positions
    read_joints = robot.get_planner_joint_positions
    calls = [0]

    def sample(arm):
        calls[0] += 1
        if model is None or calls[0] % SAMPLE_EVERY:
            return
        segments = tool_segments(robot, model, arm, read_joints)
        for needle, eye in eyes.items():
            c, part = tool_clearance(segments, eye)
            key = f"{arm}-{needle}"
            if 1e3 * c < record["min_ring_clearance_mm"].get(key, (np.inf,))[0]:
                record["min_ring_clearance_mm"][key] = (1e3 * c, part)

    def sampling_set(arm, q, *args, **kwargs):
        set_joints(arm, q, *args, **kwargs)
        sample(arm)

    def sampling_read(arm, *args, **kwargs):
        q = read_joints(arm, *args, **kwargs)
        sample(arm)
        return q

    # score each handoff when the receiving arm closes its jaws
    execute_command = TaskMotionInterface.execute_command

    def scoring_execute(interface, step):
        if step.get("command") == "grasp":
            pusher, receiver = step["parameters"][0], step["parameters"][1]
            needle = step["needle_name"]
            push_tip = interface.read_tool_pose(pusher)[0]
            receive_tip = interface.read_tool_pose(receiver)[0]
            score = score_handoff(push_tip, receive_tip, eyes[needle], step["direction_world"])
            clear = {arm: tool_clearance(tool_segments(robot, model, arm, read_joints), eyes[needle]) for arm in (pusher, receiver)}
            score["tool_ring_clearance_mm"] = {arm: 1e3 * c for arm, (c, _) in clear.items()}
            score["pusher"], score["receiver"] = pusher, receiver
            score["threaded"] = bool(score["opposite_sides"] and (score["margin_mm"] or -1) > 0 and min(c for c, _ in clear.values()) >= 0)
            record["handoffs"][needle] = score
            print(f"  handoff {needle}: {score}")
        return execute_command(interface, step)

    enter_error = StateMachine.Enter_ERROR

    def recording_error(machine, message):
        record["error"] = f"action {machine.action_index + 1} {machine.current_action}: {message}"
        enter_error(machine, message)

    robot.get_object_transform = noisy_transform
    robot.set_planner_joint_positions = sampling_set
    robot.get_planner_joint_positions = sampling_read
    TaskMotionInterface.execute_command = scoring_execute
    StateMachine.Enter_ERROR = recording_error
    from motion_planning.inverse_kinematics import PSMKinematics
    model = PSMKinematics.load()

    start = time.monotonic()
    try:
        record["completed"] = bool(task_main.run_task(robot))
    except Exception as error: # keep going with the next trial
        record["completed"] = False
        record["error"] = record["error"] or repr(error)
    finally:
        del robot.get_object_transform, robot.set_planner_joint_positions, robot.get_planner_joint_positions
        TaskMotionInterface.execute_command = execute_command
        StateMachine.Enter_ERROR = enter_error

    record["time_s"] = time.monotonic() - start
    record["eyes_threaded"] = sum(h["threaded"] for h in record["handoffs"].values())
    record["success"] = record["completed"] and record["eyes_threaded"] == len(eyes)
    return record


def wilson(k, n, z=1.96): # 95% interval for a success rate

    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarise(trials):

    lines = ["| perception error | trials | task success (95% CI) | eyes threaded | off-centre mean / max (mm) | worst margin (mm) | worst tool-ring clearance at handoff (mm) | worst tool-ring clearance in motion (mm) | time (min) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for noise in sorted({t["noise_mm"] for t in trials}):
        group = [t for t in trials if t["noise_mm"] == noise]
        handoffs = [h for t in group for h in t["handoffs"].values()]
        k = sum(t["success"] for t in group)
        lo, hi = wilson(k, len(group))
        off = [h["off_centre_mm"] for h in handoffs if h["off_centre_mm"] is not None]
        margins = [h["margin_mm"] for h in handoffs if h["margin_mm"] is not None]
        jaw = [c for h in handoffs for c in h["tool_ring_clearance_mm"].values()]
        motion = [c for t in group for c, _ in t["min_ring_clearance_mm"].values()]
        fmt = lambda xs, f: f(xs) if xs else float("nan")
        lines.append(f"| {noise:.1f} mm | {len(group)} | {k}/{len(group)} ({100 * lo:.0f}–{100 * hi:.0f}%) | "
                     f"{sum(t['eyes_threaded'] for t in group)}/{3 * len(group)} | "
                     f"{fmt(off, np.mean):.2f} / {fmt(off, max):.2f} | {fmt(margins, min):.2f} | {fmt(jaw, min):.2f} | "
                     f"{fmt(motion, min):.2f} | {np.mean([t['time_s'] for t in group]) / 60:.1f} |")
    failures = [f"- trial {i + 1} ({t['noise_mm']:.1f} mm): {t['error'] or 'completed, but an eye was not threaded'}"
                for i, t in enumerate(trials) if not t["success"]]
    return "\n".join(lines + (["", "Failures:"] + failures if failures else []))


def main():

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--noise-mm", type=float, nargs="+", default=[0.0], help="perception error levels (mm)")
    parser.add_argument("--trials", type=int, default=3, help="trials per error level")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=REPO / "results" / "threading_eval" / datetime.now().strftime("%Y%m%d_%H%M"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    robot = RobotInterface()
    robot.connect()

    trials = []
    try:
        for noise in args.noise_mm:
            for i in range(args.trials):
                print(f"=== perception error {noise} mm, trial {i + 1}/{args.trials} ===")
                trials.append(run_trial(robot, noise / 1e3, rng))
                t = trials[-1]
                print(f"=== success={t['success']} eyes={t['eyes_threaded']}/3 time={t['time_s'] / 60:.1f} min error={t['error']}")
                (args.out / "trials.json").write_text(json.dumps(trials, indent=1, default=float))
                (args.out / "summary.md").write_text(summarise(trials) + "\n")
    finally:
        robot.disconnect()

    print(summarise(trials))
    return 0


if __name__ == "__main__":
    sys.exit(main())
