'Needle bracket plates and placed eye hooks as collision obstacles, from config/task1_eye_targets.yaml'

from pathlib import Path

import numpy as np
import yaml

from .inverse_kinematics import PSMKinematics  # noqa: F401  (puts scripts/reachability on sys.path)
from arm_geometry import segment_distance  # noqa: E402
from place_psm import segment_hits_boxes  # noqa: E402
from eye_feasibility import needle_capsules  # noqa: E402
from extract_eye_targets import HOOK_STL, hook_geometry  # noqa: E402
from stl_mesh import TriMesh  # noqa: E402

TARGETS_FILE = Path(__file__).resolve().parents[1] / "config" / "task1_eye_targets.yaml"
BRACKET_OBJECT = "task1/Needle L Bracket" #AMBF body; its frame is the bracket frame of TARGETS_FILE


def load_hook_dimensions(doc): # eye hook ring/shank sizes, measured from the STL as in scripts/reachability/eye_feasibility.py

    hook = dict(doc["eye_hook"])
    g = hook_geometry(HOOK_STL)
    scale = doc["eye_hook"]["scale"]
    vertices = TriMesh.from_stl(HOOK_STL).tri.reshape(-1, 3)
    shank_dir = (g["shank_end"] - g["centre"]) / np.linalg.norm(g["shank_end"] - g["centre"])
    across = np.cross(g["axis"], shank_dir)
    near_ring = np.abs((vertices - g["centre"]) @ shank_dir) < 3.0
    hook["ring_outer_radius"] = float(np.abs((vertices[near_ring] - g["centre"]) @ across).max() * scale)
    far = (vertices - g["centre"]) @ shank_dir > 20.0
    hook["shank_half_width"] = float(np.abs((vertices[far] - g["centre"]) @ across).max() * scale)
    return hook


class SceneObstacles:

    def __init__(self, robot, hook_clearance=0.002):

        doc = yaml.safe_load(TARGETS_FILE.read_text())

        self.boxes_min = np.array([b["min"] for b in doc["collision_boxes"]]) #bracket frame
        self.boxes_max = np.array([b["max"] for b in doc["collision_boxes"]])

        # the eye hooks placed in the scene: each measured hole, in the orientation it was placed
        orientation = {m["hole"]: m["orientation"] for m in doc["eye_hook"]["measured_from"]}
        placed = [t for t in doc["targets"] if t["hole"] in orientation and t["orientation"] == orientation[t["hole"]] and t["id"].endswith("+")]
        hook = load_hook_dimensions(doc)
        capsules = [c for target in placed for c in needle_capsules(target, hook)] #ring chords and shank, bracket frame
        self.hook_a = np.array([c[0] for c in capsules])
        self.hook_b = np.array([c[1] for c in capsules])
        self.hook_r = np.array([c[2] for c in capsules]) + hook_clearance

        self.T_world_to_bracket = np.linalg.inv(robot.get_object_transform(BRACKET_OBJECT))


    def is_clear(self, capsules, hook_names=("wrist", "shaft", "cannula"), plate_names=("jaw", "wrist", "shaft", "cannula")): # capsules: arm_capsules output for one configuration, world frame

        R, t = self.T_world_to_bracket[:3, :3], self.T_world_to_bracket[:3, 3]

        for name in set(hook_names) | set(plate_names):

            a, b, radius = capsules[name]
            a = (R @ a[0] + t)[None]
            b = (R @ b[0] + t)[None]

            if name in plate_names and segment_hits_boxes(a, b, self.boxes_min, self.boxes_max, radius)[0]:
                return False

            if name in hook_names and np.any(segment_distance(a, b, self.hook_a, self.hook_b) < self.hook_r + radius):
                return False

        return True
