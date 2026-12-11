'Collision check for one moving PSM against the other (static) PSM and an optional table'

import numpy as np

from .inverse_kinematics import PSMKinematics, AMBF_INSERTION_OFFSET  # also puts scripts/reachability on sys.path
from arm_geometry import arm_capsules, segment_distance, capsule_below, TIP_PAIRS  # noqa: E402

# Capsule sizes from config/reachability.yaml
CAPSULE_CONFIG = {"shaft_radius_m": 0.0042, "wrist_radius_m": 0.0025, "tip_clearance_m": 0.003}


class CollisionChecker:

    def __init__(self, robot, arm_id, other_arm_id, arm_clearance=0.005, table_z=None, table_center=(0.0, 0.0), table_half_size=0.30, scene=None):

        self.model = PSMKinematics.load()

        self.arm_clearance = arm_clearance #minimum gap between the two arms (m)

        self.table_z = table_z #world height of the table top; None skips the table check
        self.table_half_size = table_half_size

        self.scene = scene #optional SceneObstacles (bracket plates, eye hooks); checked in world coordinates
        self.shift = np.array([table_center[0], table_center[1], 0.0])

        # Capsules are computed in a world frame shifted so the table is centred on the origin (what capsule_below expects)
        shift = np.array([table_center[0], table_center[1], 0.0])

        T_base_to_world = robot.get_link_transform(arm_id, "baselink")
        self.R = T_base_to_world[None, :3, :3]
        self.t = T_base_to_world[None, :3, 3] - shift

        T_other_to_world = robot.get_link_transform(other_arm_id, "baselink")
        q_other = self.to_model(robot.get_planner_joint_positions(other_arm_id))
        self.other_capsules = arm_capsules(self.model, q_other[None], T_other_to_world[None, :3, :3],
                                           T_other_to_world[None, :3, 3] - shift, CAPSULE_CONFIG)

        self.names = list(self.other_capsules) #same capsule names for both arms
        self.checked = np.array([[(a, b) not in TIP_PAIRS for b in self.names] for a in self.names]) #wrist/jaw pairs are skipped, as in arm_geometry.arm_arm_clearance
        self.other_a, self.other_b, self.other_r = self.stack(self.other_capsules)


    def stack(self, capsules): # capsule dict -> start points (n, 3), end points (n, 3), radii (n,)

        a = np.stack([capsules[n][0][0] for n in self.names])
        b = np.stack([capsules[n][1][0] for n in self.names])
        r = np.array([capsules[n][2] for n in self.names])
        return a, b, r


    def to_model(self, q_mp): # AMBF insertion -> DH model insertion

        q = np.array(q_mp, dtype=float)
        q[2] -= AMBF_INSERTION_OFFSET
        return q


    def is_collision_free(self, q_mp): # True if the arm at q_mp keeps clear of the other arm and the table

        capsules = arm_capsules(self.model, self.to_model(q_mp)[None], self.R, self.t, CAPSULE_CONFIG)

        a, b, r = self.stack(capsules)

        gaps = segment_distance(a[:, None], b[:, None], self.other_a[None], self.other_b[None]) - r[:, None] - self.other_r[None] #every capsule pair at once

        if gaps[self.checked].min() < self.arm_clearance:
            return False

        if self.table_z is not None and capsule_below(capsules, self.table_z, half_size=self.table_half_size)[0]:
            return False

        if self.scene is not None:
            world = {name: (a + self.shift, b + self.shift, r) for name, (a, b, r) in capsules.items()} #undo the table-centred shift
            if not self.scene.is_clear(world):
                return False

        return True
