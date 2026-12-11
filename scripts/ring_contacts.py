'''
Which moves bring a tool into an eye ring, from the moves evaluate_threading.py logged (no simulator needed).

For every logged move it replays the measured joints, and finds the smallest clearance between each arm's jaw, wrist and
shaft and each true eye ring (negative = the tool would cut into the ring; in AMBF that means contact). The arm and eye
poses come from results/planner_benchmark/scene.json, recorded from the same simulator setup.

  python3 scripts/ring_contacts.py results/threading_eval/position_sweep [more run folders]
'''

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from planner_benchmark import StandInRobot, SCENE_FILE  # noqa: E402
from evaluate_threading import true_eyes, tool_clearance, tool_segments  # noqa: E402
from motion_planning.inverse_kinematics import PSMKinematics  # noqa: E402


def main():

    robot = StandInRobot(json.loads(SCENE_FILE.read_text()))
    eyes = true_eyes(robot.get_object_transform)
    model = PSMKinematics.load()
    contacts = defaultdict(list) #(action, arm, needle) -> min clearance per move
    lines = []
    for folder in map(Path, sys.argv[1:]):
        trials = json.loads((folder / "trials.json").read_text())
        for i, trial in enumerate(trials):
            moves = json.loads((folder / f"moves_trial{i + 1:02d}.json").read_text())
            for move in moves:
                arm = move["arm"]
                best = {}
                for s in move["samples"][::2]:
                    robot.q[arm] = np.array(s[2])
                    segments = tool_segments(robot, model, arm, robot.get_planner_joint_positions)
                    for needle, eye in eyes.items():
                        c, part = tool_clearance(segments, eye)
                        if c < best.get(needle, (np.inf,))[0]:
                            best[needle] = (c, part)
                for needle, (c, part) in best.items():
                    contacts[(move["action"], arm, needle)].append(1e3 * c)
                    if c < 0:
                        lines.append(f"| {folder.name} | {i + 1} | {'yes' if trial['success'] else 'no'} | {move['action']} | {arm} | {needle} | {part} | {1e3 * c:.2f} |")

    out = ["Moves where a tool cuts into an eye ring (measured joints, true eye poses):", "",
           "| run | trial | trial succeeded | action | arm | ring | part | clearance (mm) |", "|---|---|---|---|---|---|---|---|"] + lines
    out += ["", "Per action, arm and ring: moves with contact / moves, and the worst clearance:", "",
            "| action | arm | ring | contact | worst (mm) |", "|---|---|---|---|---|"]
    for (action, arm, needle), cs in sorted(contacts.items()):
        n_bad = sum(c < 0 for c in cs)
        if n_bad:
            out.append(f"| {action} | {arm} | {needle} | {n_bad}/{len(cs)} | {min(cs):.2f} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
