'''
Runs the needle threading task in AMBF: reads the scene, plans the task, then executes it with the state machine.

Start the simulator first (scripts/launch_sim.sh), then from the repo root:  python3 main.py
'''

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "task_planning")) #task_planning modules import each other by bare name

from environment import Environment, Needle
from task_planner import TaskPlanner
from action_interface import ActionInterface, make_physical_verifier, get_target_orientation
from state_machine import StateMachine

from motion_planning.robot_interface import RobotInterface
from motion_planning.task_interface import TaskMotionInterface, APPROACH_CONE_DEG

# False: go through every motion without the thread. Grasp/release only move the jaws, and push/pull-through
# only check that the arm reached its target. True needs thread attachment and contact feedback (not written yet).
THREAD_IN_HAND = False

POSITION_TOLERANCE = 0.003 #m, jaw tip vs target when verifying a move (the executor accepts 0.01 rad per joint, ~2 mm at the tip)
ORIENTATION_TOLERANCE = np.deg2rad(APPROACH_CONE_DEG + 2.0) #the IK may tilt the jaw up to APPROACH_CONE_DEG off the request


def main():

    robot = RobotInterface()
    robot.connect()

    interface = TaskMotionInterface(robot)

    # Needle poses are placeholders until read from the simulator below
    needles = [Needle(f"needle{i}", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]) for i in (1, 2, 3)]
    environment = Environment(needles, psm1_position=[0.0, 0.0, 0.0], psm2_position=[0.0, 0.0, 0.0], holding_arm="psm1")
    environment.update_from_simulation(robot.get_object_transform, interface.read_tool_pose)

    task_planner = TaskPlanner(environment)
    best_configuration = task_planner.select_best_plan()

    if best_configuration is None:
        print("No feasible task plan found")
        return False

    print(f"Needle order {best_configuration['needle_order']}, directions {best_configuration['direction_combination']}")

    def verify_without_thread(action, step): # no thread: an arm move only has to reach its target, a jaw command always succeeds
        request = step.get("request")
        return request is None or verify_physical_action.check_tool_pose(request)

    verify_physical_action = make_physical_verifier(
        interface.read_tool_pose,
        verify_contact_action=None if THREAD_IN_HAND else verify_without_thread,
        position_tolerance=POSITION_TOLERANCE,
        orientation_tolerance=ORIENTATION_TOLERANCE)

    actions = ActionInterface(
        task_planner, best_configuration, get_target_orientation,
        verify_physical_action=verify_physical_action,
        execute_physical_command=interface.execute_command,
        read_arm_position=lambda arm: interface.read_tool_pose(arm)[0])

    state_machine = StateMachine(
        robot, interface.planner, interface.executor,
        actions.resolve_action, actions.verify_action,
        execute_command=actions.execute_command,
        plan_motion=interface.plan_motion)

    return state_machine.run(best_configuration["plan"])


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
