'''
Offline benchmark of the joint-space motion planner on the planning queries of the real task.

  1. record: read the arm base poses and the bracket and eye hook poses from a running AMBF (once).
  2. collect: replay the whole task (main.run_task) without the simulator, against a stand-in robot whose joints move
     instantly, and log every planning query: arm, start, goal, and where the other arm is. --perturb-mm shifts the eye
     hooks by that much in a random direction, which gives more (still realistic) queries.
  3. bench: plan every query with several planner variants, several times each, and write the statistics.

  python3 scripts/planner_benchmark.py record
  python3 scripts/planner_benchmark.py collect --perturb-mm 0 1 1 2 2
  python3 scripts/planner_benchmark.py bench --repeats 5
'''

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

OUT = REPO / "results" / "planner_benchmark"
SCENE_FILE = OUT / "scene.json"
QUERY_FILE = OUT / "queries.json"
SCENE_OBJECTS = ("task1/Needle L Bracket", "task1/Eye Hook", "task1/Eye Hook2", "task1/Eye Hook3")
HOME = [0.0, 0.0, 0.05, 0.0, 0.0, 0.0]


def key(name): # AMBF object names drop spaces; compare on the last part only
    return name.split("/")[-1].replace(" ", "")


class StandInRobot: # what the planning code reads from RobotInterface, from a recorded scene; joints move instantly

    def __init__(self, scene, object_shift=None):
        self.arms = {"psm1": None, "psm2": None}
        self.base = {arm: np.array(scene["base"][arm]) for arm in self.arms}
        self.objects = {key(n): np.array(T) for n, T in scene["objects"].items()}
        for name, shift in (object_shift or {}).items():
            self.objects[name][:3, 3] += shift
        self.q = {arm: np.array(HOME) for arm in self.arms}
        self.jaw_angles = {arm: 0.0 for arm in self.arms}

    def get_planner_joint_positions(self, arm):
        return self.q[arm].copy()

    def set_planner_joint_positions(self, arm, q):
        self.q[arm] = np.array(q, dtype=float)

    def get_link_transform(self, arm, link):
        assert link == "baselink"
        return self.base[arm].copy()

    def get_object_transform(self, name, timeout=5.0):
        return self.objects[key(name)].copy()

    def set_jaw_angle(self, arm, angle):
        self.jaw_angles[arm] = angle

    def disconnect(self):
        pass


def record(args):

    from motion_planning.robot_interface import RobotInterface
    robot = RobotInterface()
    robot.connect()
    try:
        scene = {"base": {arm: robot.get_link_transform(arm, "baselink").tolist() for arm in ("psm1", "psm2")},
                 "objects": {name: robot.get_object_transform(name).tolist() for name in SCENE_OBJECTS}}
    finally:
        robot.disconnect()
    OUT.mkdir(parents=True, exist_ok=True)
    SCENE_FILE.write_text(json.dumps(scene, indent=1))
    print(f"wrote {SCENE_FILE}")


def collect_one(job): # replay the task once; returns its planning queries

    perturb_mm, seed = job
    import main as task_main
    from motion_planning.motion_planner import MotionPlanner
    from motion_planning.task_interface import TaskMotionInterface
    from motion_planning.trajectory_executor import TrajectoryExecutor

    rng = np.random.default_rng(seed)
    shift = {}
    for name in SCENE_OBJECTS[1:]:
        v = rng.normal(size=3)
        shift[key(name)] = perturb_mm * 1e-3 * v / np.linalg.norm(v)
    robot = StandInRobot(json.loads(SCENE_FILE.read_text()), shift)

    queries, context = [], {}

    def instant_path(executor, arm, path):
        robot.set_planner_joint_positions(arm, path[-1])
        return True

    plan_motion = TaskMotionInterface.plan_motion

    def logging_plan_motion(interface, request):
        other = "psm2" if request.arm_id == "psm1" else "psm1"
        context.update(arm=request.arm_id, other=other, q_other=robot.q[other].tolist(), motion=request.motion_type)
        return plan_motion(interface, request)

    plan_joint_path = MotionPlanner.plan_joint_path

    def logging_plan_joint_path(planner, q_start, q_goal, is_collision_free=None, timeout=5.0):
        if context:
            queries.append(dict(context, q_start=list(map(float, q_start)), q_goal=list(map(float, q_goal)), perturb_mm=perturb_mm, seed=seed))
        return plan_joint_path(planner, q_start, q_goal, is_collision_free, timeout)

    TrajectoryExecutor.execute_path = instant_path
    TaskMotionInterface.plan_motion = logging_plan_motion
    MotionPlanner.plan_joint_path = logging_plan_joint_path
    completed = task_main.run_task(robot)
    print(f"collect perturb {perturb_mm} mm seed {seed}: completed={completed}, {len(queries)} queries", flush=True)
    return queries


def collect(args):

    jobs = [(p, i) for i, p in enumerate(args.perturb_mm)]
    with Pool(min(len(jobs), args.workers)) as pool:
        queries = [q for result in pool.map(collect_one, jobs) for q in result]
    QUERY_FILE.write_text(json.dumps(queries, indent=1))
    print(f"wrote {len(queries)} queries to {QUERY_FILE}")


# ---------------------------------------------------------------- bench

VARIANTS = { # name -> (planner, solve budget s, simplification, try the straight line first)
    "baseline": ("RRTConnect", 5.0, "full", False), #what the task uses now
    "rrtc-nosimplify": ("RRTConnect", 5.0, "none", False),
    "rrtc-simplify1s": ("RRTConnect", 5.0, "timed1", False),
    "rrtc-reduce": ("RRTConnect", 5.0, "shortcut", False),
    "straight+rrtc-reduce": ("RRTConnect", 5.0, "shortcut", True),
    "rrtc-1s-budget": ("RRTConnect", 1.0, "none", False),
    "rrtc-0.25s-budget": ("RRTConnect", 0.25, "none", False),
    "rrtstar-2s": ("RRTstar", 2.0, "none", False),
    "bitstar-2s": ("BITstar", 2.0, "none", False),
    "prm-2s": ("PRM", 2.0, "none", False),
    "lbkpiece-5s": ("LBKPIECE1", 5.0, "none", False),
}

_cache = {}


def setup_for(query): # planner, collision checker and kinematics for one query (cached per process)

    from ompl import util as ou
    ou.setLogLevel(ou.LogLevel.LOG_ERROR)
    from motion_planning.motion_planner import MotionPlanner
    from motion_planning.collision_checker import CollisionChecker
    from motion_planning.scene_obstacles import SceneObstacles
    from motion_planning.inverse_kinematics import PSMKinematics

    if "scene" not in _cache: #built once per process: SceneObstacles reads and measures the hook mesh, which is slow
        _cache["scene"] = json.loads(SCENE_FILE.read_text())
        _cache["model"] = PSMKinematics.load()
        _cache["obstacles"] = SceneObstacles(StandInRobot(_cache["scene"]))
    robot = StandInRobot(_cache["scene"])
    robot.q[query["other"]] = np.array(query["q_other"])
    checker = CollisionChecker(robot, query["arm"], query["other"], scene=_cache["obstacles"])
    return MotionPlanner(), checker, robot


def tip_path(model, base, q_path): # jaw tip positions (world) along a joint path, densely interpolated

    from motion_planning.inverse_kinematics import AMBF_INSERTION_OFFSET
    pts = []
    for a, b in zip(q_path[:-1], q_path[1:]):
        n = max(2, int(np.ceil(np.max(np.abs(b - a) / np.array([0.01, 0.01, 0.001, 0.01, 0.01, 0.01])))))
        for s in np.linspace(0, 1, n, endpoint=False):
            q = a + s * (b - a)
            q = q.copy(); q[2] -= AMBF_INSERTION_OFFSET
            tip, _ = model.tip_and_axis(q)
            pts.append(base[:3, :3] @ tip + base[:3, 3])
    q = q_path[-1].copy(); q[2] -= AMBF_INSERTION_OFFSET
    pts.append(base[:3, :3] @ model.tip_and_axis(q)[0] + base[:3, 3])
    return np.array(pts)


def bench_one(job):

    from ompl import base as ob, geometric as og
    qi, query, variant, rep = job
    planner_name, budget, simplify, straight_first = VARIANTS[variant]
    mp, checker, robot = setup_for(query)
    cs, si, setup = mp.configSpace, mp.setup.getSpaceInformation(), mp.setup

    checks = [0]

    def counted(q):
        checks[0] += 1
        return checker.is_collision_free(q)

    cs.collision_checker = counted
    if planner_name != "RRTConnect":
        setup.setPlanner(getattr(og, planner_name)(si))

    q_start, q_goal = np.array(query["q_start"]), np.array(query["q_goal"])
    start, goal = mp.space.allocState(), mp.space.allocState()
    for i in range(6):
        start[i] = float(q_start[i] * cs.scale[i])
        goal[i] = float(q_goal[i] * cs.scale[i])

    result = dict(query=qi, variant=variant, rep=rep, motion=query["motion"], arm=query["arm"])
    setup.clear()
    setup.setStartAndGoalStates(start, goal)
    setup.setup() #checkMotion only checks the end points until the space information is set up
    t0 = time.perf_counter()
    if straight_first and si.checkMotion(start, goal):
        path = np.array([q_start, q_goal])
        result.update(success=True, straight=True, solve_s=time.perf_counter() - t0, simplify_s=0.0)
    else:
        setup.solve(budget)
        solve_s = time.perf_counter() - t0
        if not setup.haveExactSolutionPath():
            result.update(success=False, straight=False, solve_s=solve_s, simplify_s=0.0, checks=checks[0])
            return result
        t1 = time.perf_counter()
        if simplify == "full":
            setup.simplifySolution()
        elif simplify == "timed1":
            setup.simplifySolution(1.0)
        elif simplify == "shortcut":
            og.PathSimplifier(si).reduceVertices(setup.getSolutionPath(), 20, 10) #a few cheap vertex shortcuts
        solution = setup.getSolutionPath()
        path = np.array([[solution.getState(i)[j] / cs.scale[j] for j in range(6)] for i in range(solution.getStateCount())])
        result.update(success=True, straight=False, solve_s=solve_s, simplify_s=time.perf_counter() - t1)

    # every edge of the returned path must be valid, checked independently of the planner every 0.005 (scaled), 5x finer than OMPL's step
    def edge_ok(a, b):
        n = max(2, int(np.linalg.norm((b - a) * cs.scale) / 0.005) + 1)
        return all(cs.is_within_bounds(q) and cs.is_wrist_clear_of_cannula(q) and checker.is_collision_free(q) for q in (a + s * (b - a) for s in np.linspace(0, 1, n)))
    result["path_valid"] = bool(all(edge_ok(a, b) for a, b in zip(path[:-1], path[1:])))

    scaled = path * cs.scale
    seg = np.diff(scaled, axis=0)
    tips = tip_path(_cache["model"], robot.base[query["arm"]], path)
    turns = [np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)) for u, v in zip(seg[:-1], seg[1:]) if np.linalg.norm(u) > 1e-9 and np.linalg.norm(v) > 1e-9]
    result.update(
        checks=checks[0],
        waypoints=len(path),
        joint_length=float(np.linalg.norm(seg, axis=1).sum()), #scaled joint space (rad; insertion x10)
        straight_joint_length=float(np.linalg.norm(scaled[-1] - scaled[0])),
        tip_length_mm=1e3 * float(np.linalg.norm(np.diff(tips, axis=0), axis=1).sum()),
        straight_tip_mm=1e3 * float(np.linalg.norm(tips[-1] - tips[0])),
        turning_deg=float(np.degrees(np.sum(turns))) if turns else 0.0,
    )
    return result


def bench(args):

    queries = json.loads(QUERY_FILE.read_text())
    variants = args.variants or list(VARIANTS)
    jobs = [(qi, q, v, r) for r in range(args.repeats) for v in variants for qi, q in enumerate(queries)]
    print(f"{len(queries)} queries x {len(variants)} variants x {args.repeats} repeats = {len(jobs)} plans", flush=True)
    results = []
    start = time.time()
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(bench_one, jobs)):
            results.append(r)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(jobs)} plans, {(time.time() - start) / 60:.1f} min", flush=True)
                (OUT / "bench_results.json").write_text(json.dumps(results))
    (OUT / "bench_results.json").write_text(json.dumps(results))
    summary = summarise(results, variants)
    (OUT / "bench_summary.md").write_text(summary + "\n")
    print(summary)


def summarise(results, variants):

    lines = ["| variant | plans | success | path valid | planning time mean / p95 / max (s) | of which simplifying (s, mean) | collision checks (mean) | waypoints | joint path / straight | tip path / straight | turning (deg, mean) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in variants:
        rs = [r for r in results if r["variant"] == v]
        ok = [r for r in rs if r["success"]]
        if not rs:
            continue
        total = np.array([r["solve_s"] + r["simplify_s"] for r in rs])
        ratio = lambda a, b: np.mean([r[a] / r[b] for r in ok if r[b] > 1e-9]) if ok else float("nan")
        mean = lambda k: np.mean([r[k] for r in ok]) if ok else float("nan")
        lines.append(f"| {v} | {len(rs)} | {100 * len(ok) / len(rs):.1f}% | {100 * np.mean([r['path_valid'] for r in ok]) if ok else float('nan'):.1f}% | "
                     f"{total.mean():.2f} / {np.percentile(total, 95):.2f} / {total.max():.2f} | {np.mean([r['simplify_s'] for r in rs]):.2f} | "
                     f"{np.mean([r['checks'] for r in rs]):.0f} | {mean('waypoints'):.1f} | {ratio('joint_length', 'straight_joint_length'):.2f} | "
                     f"{ratio('tip_length_mm', 'straight_tip_mm'):.2f} | {mean('turning_deg'):.0f} |")
    straight = [r for r in results if r.get("straight")]
    if straight:
        lines.append(f"\nStraight line valid for {len({r['query'] for r in straight})} of {len({r['query'] for r in results})} queries.")
    return "\n".join(lines)


def main():

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("record")
    c = sub.add_parser("collect")
    c.add_argument("--perturb-mm", type=float, nargs="+", default=[0.0])
    c.add_argument("--workers", type=int, default=5)
    b = sub.add_parser("bench")
    b.add_argument("--repeats", type=int, default=5)
    b.add_argument("--workers", type=int, default=6)
    b.add_argument("--variants", nargs="+", choices=list(VARIANTS))
    args = parser.parse_args()
    {"record": record, "collect": collect, "bench": bench}[args.command](args)


if __name__ == "__main__":
    main()
