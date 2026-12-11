'''
How many of the bracket's needle-eye cases the motion layer could thread, offline (no simulator).

config/task1_eye_targets.yaml lists 1684 cases: every hole, with the eye turned horizontal or vertical and threaded
either way. For each case, and each way of splitting the arms (psm1 pushes and psm2 receives, or the reverse), this
solves the IK the task would ask for, with the task's own targets and cones (task_planner.py, task_interface.py):

  pushing arm:   entry (5 mm before the eye), insertion (2 mm before), retreat (20 mm before), jaw along the thread
  receiving arm: exit (5 mm past the eye), pull-through (15 mm past), retreat (20 mm past), jaw pointing back

and checks each pose the way the planner would: inside the joint limits, the wrist straight while inside the cannula,
clear of the bracket plates and of that case's own eye hook. Then the arms must clear each other at the handoff
(insertion with exit) and the pull-through (insertion with pull-through). A case counts as covered when every check
passes for at least one split. Paths between the poses are not planned.

The arm and bracket poses come from results/planner_benchmark/scene.json (planner_benchmark.py record).

  python3 scripts/eye_coverage.py --workers 4
'''

import argparse
import contextlib
import csv
import io
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from planner_benchmark import StandInRobot, SCENE_FILE, HOME  # noqa: E402

OUT = REPO / "results" / "eye_coverage"
TARGETS = REPO / "config" / "task1_eye_targets.yaml"
CONE, RETREAT_CONE = 20.0, 45.0

POSES = ( # (name, role, offset along the threading direction (m), jaw along (+1) or against (-1) it, cone)
    ("move-entry", "pusher", -0.005, 1, CONE),
    ("push", "pusher", -0.002, 1, CONE),
    ("move-back-pushing", "pusher", -0.020, 1, RETREAT_CONE),
    ("move-exit", "receiver", 0.005, -1, CONE),
    ("thread-needle-through", "receiver", 0.015, -1, CONE),
    ("move-back-receiving", "receiver", 0.020, -1, RETREAT_CONE),
)

_w = {}


def init_worker():

    from motion_planning.inverse_kinematics import InverseKinematics
    from motion_planning.collision_checker import CollisionChecker
    from motion_planning.configuration_space import ConfigurationSpace
    from motion_planning.scene_obstacles import SceneObstacles, load_hook_dimensions
    from eye_feasibility import needle_capsules

    doc = yaml.safe_load(TARGETS.read_text())
    robot = StandInRobot(json.loads(SCENE_FILE.read_text()))
    scene = SceneObstacles(robot) #bracket plates; its hooks are replaced by each case's own
    _w.update(robot=robot, ik=InverseKinematics(robot), cs=ConfigurationSpace(), scene=scene,
              hook=load_hook_dimensions(doc), needle_capsules=needle_capsules, CollisionChecker=CollisionChecker,
              T_bracket=np.linalg.inv(scene.T_world_to_bracket))


def check_case(target):

    robot, ik, cs, scene = _w["robot"], _w["ik"], _w["cs"], _w["scene"]
    caps = _w["needle_capsules"](target, _w["hook"]) #this case's eye hook, bracket frame
    scene.hook_a = np.array([c[0] for c in caps])
    scene.hook_b = np.array([c[1] for c in caps])
    scene.hook_r = np.array([c[2] for c in caps]) + 0.002

    T = _w["T_bracket"]
    eye = T[:3, :3] @ np.array(target["position"]) + T[:3, 3]
    direction = T[:3, :3] @ np.array(target["eye_direction"], dtype=float)

    row = {"id": target["id"], "hole": target["hole"], "orientation": target["orientation"],
           "height_mm": round(1e3 * target["hole_position"][2], 1)}
    for pusher, receiver in (("psm1", "psm2"), ("psm2", "psm1")):
        arms = {"pusher": pusher, "receiver": receiver}
        q, failure = {}, None
        for name, role, offset, sign, cone in POSES:
            arm = arms[role]
            other = receiver if arm == pusher else pusher
            with contextlib.redirect_stdout(io.StringIO()):
                q[name] = ik.solve(arm, eye + offset * direction, sign * direction, q_seed=np.array(HOME), cone_deg=cone)
            if q[name] is None:
                failure = f"IK {name}"
                break
            if not cs.is_within_bounds(q[name]):
                failure = f"limits {name}"
                break
            if not cs.is_wrist_clear_of_cannula(q[name]):
                failure = f"wrist in cannula {name}"
                break
            robot.q[other] = np.array(HOME)
            checker = _w["CollisionChecker"](robot, arm, other, scene=scene) #other arm parked at HOME
            if not checker.is_collision_free(q[name]):
                failure = f"scene {name}"
                break
        if failure is None:
            for receiving_pose in ("move-exit", "thread-needle-through"):
                robot.q[receiver] = q[receiving_pose]
                if not _w["CollisionChecker"](robot, pusher, receiver, scene=scene).is_collision_free(q["push"]):
                    failure = f"arms collide at {receiving_pose}"
                    break
        row[f"{pusher}_pushes"] = failure or "ok"
    row["covered"] = "ok" in (row["psm1_pushes"], row["psm2_pushes"])
    return row


def main():

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="only the first N cases (testing)")
    args = parser.parse_args()

    targets = yaml.safe_load(TARGETS.read_text())["targets"][:args.limit]
    with Pool(args.workers, initializer=init_worker) as pool:
        rows = pool.map(check_case, targets, chunksize=8)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "cases.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    n = len(rows)
    covered = sum(r["covered"] for r in rows)
    lines = [f"Covered: **{covered} of {n} eye cases ({100 * covered / n:.0f}%)** (all six poses reachable and clear, for at least one split of the arms).", "",
             "| split | cases ok |", "|---|---|"]
    for col in ("psm1_pushes", "psm2_pushes"):
        k = sum(r[col] == "ok" for r in rows)
        lines.append(f"| {col.replace('_', ' ')} | {k} ({100 * k / n:.0f}%) |")
    lines += ["", "By eye orientation:", "", "| orientation | covered |", "|---|---|"]
    for o in sorted({r["orientation"] for r in rows}):
        rs = [r for r in rows if r["orientation"] == o]
        lines.append(f"| {o} | {sum(r['covered'] for r in rs)}/{len(rs)} ({100 * np.mean([r['covered'] for r in rs]):.0f}%) |")
    lines += ["", "By hole height above the bracket base:", "", "| height | covered |", "|---|---|"]
    edges = [0, 20, 40, 60, 80, 100, 140]
    for lo, hi in zip(edges[:-1], edges[1:]):
        rs = [r for r in rows if lo <= r["height_mm"] < hi]
        if rs:
            lines.append(f"| {lo}-{hi} mm | {sum(r['covered'] for r in rs)}/{len(rs)} ({100 * np.mean([r['covered'] for r in rs]):.0f}%) |")
    lines += ["", "First failing check, for cases not covered (psm1 pushing / psm2 pushing):", "", "| check | psm1 pushes | psm2 pushes |", "|---|---|---|"]
    misses = [r for r in rows if not r["covered"]]
    c1, c2 = Counter(r["psm1_pushes"] for r in misses), Counter(r["psm2_pushes"] for r in misses)
    for reason in sorted(set(c1) | set(c2), key=lambda k: -(c1[k] + c2[k])):
        lines.append(f"| {reason} | {c1[reason]} | {c2[reason]} |")
    summary = "\n".join(lines)
    (OUT / "summary.md").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
