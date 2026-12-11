'Turns world-frame jaw tip targets into planner joint configurations'

import sys
from pathlib import Path

import numpy as np

from .configuration_space import ConfigurationSpace

# Reuses the IK from the reachability analysis (scripts/reachability/psm_kinematics.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "reachability"))
from psm_kinematics import PSMKinematics  # noqa: E402

# The AMBF tool's wrist sits ~7 mm further back along the shaft than the dVRK DH model's,
# so at equal joints the AMBF jaw tip stops short (see scripts/reachability/validate_two_psm_sim.py).
# Added to every IK insertion; measure it in the sim for an exact value.
AMBF_INSERTION_OFFSET = 0.007

LIMIT_MARGIN = 0.005 #rad or m kept inside the joint limits


class InverseKinematics:

    def __init__(self, robot):

        self.robot = robot #Used to get each arm's base (RCM) frame in world

        self.model = PSMKinematics.load() #dVRK PSM model; its base frame is AMBF's baselink frame

        self.configSpace = ConfigurationSpace()

        self.limits = np.column_stack([self.configSpace.lower_bounds, self.configSpace.upper_bounds]) #Solve within the planner's joint limits
        self.limits[2, 1] -= AMBF_INSERTION_OFFSET #Leaves room for the insertion offset
        self.limits += [LIMIT_MARGIN, -LIMIT_MARGIN] #Keeps goals off the limits, where tracking error would read as out of bounds

        self.max_position_error = 0.001 #m
        self.max_angle_error = 1.0 #deg outside the approach cone


    def solve(self, arm_id, target_position, approach_direction, q_seed=None, cone_deg=20.0): # Returns planner joints putting the jaw tip on target_position with the jaw axis within cone_deg of approach_direction (both world frame), or None

        T_base_to_world = self.robot.get_link_transform(arm_id, "baselink")

        T_world_to_base = np.linalg.inv(T_base_to_world)

        tip = (T_world_to_base @ np.append(target_position, 1.0))[:3] #target in base frame

        approach = T_world_to_base[:3, :3] @ np.asarray(approach_direction, dtype=float) #direction in base frame

        seeds = [0.0, np.pi / 2, -np.pi / 2, np.pi * 0.95] #roll seeds

        if q_seed is not None:
            seeds.insert(0, float(q_seed[3])) #Try the current roll first so the arm doesn't spin needlessly

        result = self.model.ik(tip, approach, cone_deg=cone_deg, seeds=seeds, limits=self.limits)

        if result["pos_err"][0] > self.max_position_error or result["ang_err"][0] > self.max_angle_error:
            print(f"IK failed for {arm_id}: position error {result['pos_err'][0] * 1000:.1f} mm, "
                  f"angle error {result['ang_err'][0]:.1f} deg")
            return None

        q_mp = result["q"][0].copy()

        q_mp[2] += AMBF_INSERTION_OFFSET #model insertion -> AMBF insertion

        return q_mp
