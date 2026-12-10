'Runs a task plan from TaskPlanner.select_best_plan on the robot: IK -> motion plan -> execution for each motion'

import time

from .collision_checker import CollisionChecker
from .inverse_kinematics import InverseKinematics
from .motion_planner import MotionPlanner
from .trajectory_executor import TrajectoryExecutor

# Actions done by the arm on the entry side of the eye (jaws point along the threading direction);
# the other motion actions happen on the exit side (jaws point back at the eye)
ENTRY_SIDE_ACTIONS = ["move-entry", "push", "move-back-pushing"]


class TaskExecutor:

    def __init__(self, robot, task_planner, jaw_open_angle=0.6, table_z=None):

        self.robot = robot
        self.task_planner = task_planner #used for its environment and get_action_target

        self.ik = InverseKinematics(robot)
        self.planner = MotionPlanner()
        self.executor = TrajectoryExecutor(robot)

        self.jaw_open_angle = jaw_open_angle #rad
        self.jaw_wait = 0.5 #seconds for the jaws to open or close
        self.table_z = table_z #world height of the table top for collision checking; None skips it


    def execute_plan(self, best_configuration): # Executes every action of best_configuration (from select_best_plan); returns True if all succeed

        environment = self.task_planner.environment

        # pairs each needle with its threading direction the same way calculate_plan_cost does
        needles = environment.get_unthreaded_needles()
        needle_directions = {}
        for needle, direction in zip(needles, best_configuration["direction_combination"]):
            needle_directions[needle.name] = direction

        for action in best_configuration["plan"]:

            action_name = action["action"]
            parameters = action["parameters"]

            print(f"Executing {action_name} {' '.join(parameters)}")

            if action_name == "grasp": #receiving arm closes on the thread
                self.set_jaw(parameters[1], 0.0)
                continue

            if action_name == "release": #pushing arm lets go of the thread
                self.set_jaw(parameters[0], self.jaw_open_angle)
                continue

            if action_name == "advance-needle": #no motion
                continue

            needle = environment.get_needle(parameters[-1])
            direction = needle_directions[needle.name]

            arm, target = self.task_planner.get_action_target(action_name, parameters, needle, direction)

            threading_direction = -needle.direction if direction else needle.direction

            approach = threading_direction if action_name in ENTRY_SIDE_ACTIONS else -threading_direction

            if action_name == "move-exit": #receiving arm arrives with open jaws
                self.set_jaw(arm, self.jaw_open_angle)

            if not self.move_arm(arm, target, approach):
                print(f"Stopping: {action_name} {' '.join(parameters)} failed")
                return False

            environment.update_arm_position(arm, target)

            if action_name == "thread-needle-through":
                environment.mark_as_threaded(needle.name)

        return True


    def move_arm(self, arm_id, target_position, approach_direction): # IK -> collision-free joint path -> execution

        other_arm_id = "psm2" if arm_id == "psm1" else "psm1"

        q_start = self.robot.get_planner_joint_positions(arm_id)

        q_goal = self.ik.solve(arm_id, target_position, approach_direction, q_seed=q_start)

        if q_goal is None:
            return False

        checker = CollisionChecker(self.robot, arm_id, other_arm_id, table_z=self.table_z) #uses the other arm's current configuration

        joint_path = self.planner.plan_joint_path(q_start, q_goal, checker.is_collision_free)

        if joint_path is None:
            return False

        return self.executor.execute_path(arm_id, joint_path)


    def set_jaw(self, arm_id, jaw_angle): # Opens or closes an arm's jaws and waits for them to move

        self.robot.set_jaw_angle(arm_id, jaw_angle)

        time.sleep(self.jaw_wait)
