'Connects the task layer (task_planning/state_machine.py, action_interface.py) to the motion planner and AMBF'

import time

import numpy as np
from scipy.spatial.transform import Rotation

from interfaces import MotionResult

from .collision_checker import CollisionChecker
from .inverse_kinematics import InverseKinematics, AMBF_INSERTION_OFFSET
from .motion_planner import MotionPlanner
from .scene_obstacles import SceneObstacles
from .trajectory_executor import TrajectoryExecutor

# The jaw axis may lie this far (deg) from a request's approach direction; IK uses the slack to keep the wrist straighter
APPROACH_CONE_DEG = 20.0

# Retreats only need to back the jaws away from the eye, so their direction may be much looser
RETREAT_ACTIONS = ("move-back-pushing", "move-back-receiving")
RETREAT_CONE_DEG = 45.0


class TaskMotionInterface:

    def __init__(self, robot, table_z=None, jaw_open_angle=0.6, avoid_scene=True):

        self.robot = robot #connected RobotInterface

        self.ik = InverseKinematics(robot)
        self.planner = MotionPlanner()
        self.executor = TrajectoryExecutor(robot)

        self.table_z = table_z #world height of the table top for collision checking; None skips it
        self.scene = SceneObstacles(robot) if avoid_scene else None #bracket plates and eye hooks
        self.jaw_open_angle = jaw_open_angle #rad
        self.jaw_wait = 0.5 #seconds for the jaws to open or close


    def plan_motion(self, request): # StateMachine's plan_motion: MotionRequest -> MotionResult (IK + collision-free joint path)

        arm_id = request.arm_id
        other_arm_id = "psm2" if arm_id == "psm1" else "psm1"

        # request orientation is an XYZW quaternion whose z axis is the jaw approach direction (action_interface.get_target_orientation)
        approach = Rotation.from_quat(request.target_orientation).as_matrix()[:, 2]

        q_start = self.robot.get_planner_joint_positions(arm_id)

        cone_deg = RETREAT_CONE_DEG if request.motion_type in RETREAT_ACTIONS else APPROACH_CONE_DEG

        q_goal = self.ik.solve(arm_id, request.target_position, approach, q_seed=q_start, cone_deg=cone_deg)

        if q_goal is None:
            return MotionResult(success=False, message=f"No IK solution for {request.motion_type} ({arm_id})")

        checker = CollisionChecker(self.robot, arm_id, other_arm_id, table_z=self.table_z, scene=self.scene) #against the other arm where it is now, and the scene

        joint_path = self.planner.plan_joint_path(q_start, q_goal, checker.is_collision_free)

        if joint_path is None:
            return MotionResult(success=False, message=f"No collision-free path for {request.motion_type} ({arm_id})")

        return MotionResult(success=True, joint_path=joint_path)


    def execute_command(self, step): # ActionInterface's execute_physical_command: push / thread-needle-through / grasp / release

        command = step["command"]
        arm_id = step["arm_id"] #receiving arm for grasp, releasing arm for release

        if command in ("grasp", "release"):

            self.robot.set_jaw_angle(arm_id, 0.0 if command == "grasp" else self.jaw_open_angle)
            time.sleep(self.jaw_wait)
            return True

        if command in ("push", "thread-needle-through"): #short moves along the threading direction

            result = self.plan_motion(step["request"])

            if not result.success:
                print(result.message)
                return False

            return self.executor.execute_path(arm_id, result.joint_path)

        print(f"Unknown command {command}")
        return False


    def read_tool_pose(self, arm_id): # Jaw tip position and XYZW quaternion (z axis = jaw axis) in world, from the measured joints

        q_model = self.robot.get_planner_joint_positions(arm_id)
        q_model[2] -= AMBF_INSERTION_OFFSET #AMBF insertion -> DH model insertion

        T_jaw = self.ik.model.fk(q_model) #jaw frame in the base frame; its y axis is the jaw axis
        tip, _ = self.ik.model.tip_and_axis(q_model)

        R_tool = T_jaw[:3, [2, 0, 1]] #reorder axes so z is the jaw axis (cyclic, so still a rotation)

        T_base_to_world = self.robot.get_link_transform(arm_id, "baselink")

        position = T_base_to_world[:3, :3] @ tip + T_base_to_world[:3, 3]
        orientation = Rotation.from_matrix(T_base_to_world[:3, :3] @ R_tool).as_quat()

        return position, orientation
