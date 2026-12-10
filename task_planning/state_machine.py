from enum import Enum, auto
import numpy as np
from interfaces import MotionRequest, MotionResult

class StateMachine:

    ###########
    #States####
    ###########

    class RobotStates(Enum):
        IDLE = auto()
        GET_NEXT_ACTION = auto()
        GET_NEXT_STEP = auto()
        MOTION_PLANNING = auto()
        TRAJECTORY_EXECUTION = auto()
        COMMAND_EXECUTION = auto()
        VERIFY_ACTION = auto()
        TASK_COMPLETE = auto()
        ERROR = auto()

    def __init__(self, robot, motion_planner, trajectory_executor, resolve_action, verify_action, execute_command=None, plan_motion=None):
        self.robot = robot
        self.motion_planner = motion_planner
        self.trajectory_executor = trajectory_executor
        # New integration functions supplied by the action layer.
        self.resolve_action = resolve_action # resolve_action(action) -> iterable of step dictionaries
        self.verify_action = verify_action # verify_action(action) -> bool (physical action outcome)
        self.execute_command = execute_command # execute_command(step) -> bool (optional non-motion handler)
        # Shared boundary: plan_motion(MotionRequest) -> MotionResult.
        # Supply the actual partner implementation when it is available.
        self.plan_motion = plan_motion
        self.Enter_IDLE()

    ###########
    #StateEntry
    ###########

    def Enter_IDLE(self):
        self.ROBOT_STATE = self.RobotStates.IDLE
        self.task_plan = []
        self.action_index = 0
        self.current_action = None
        self.steps = None
        self.step_index = 0
        self.current_step = None
        self.arm_id = None
        self.q_start = None
        self.q_goal = None
        self.motion_request = None
        self.motion_result = None
        self.joint_path = None
        self.execution_success = False
        self.error_message = None

    def Enter_GET_NEXT_ACTION(self):
        self.ROBOT_STATE = self.RobotStates.GET_NEXT_ACTION
        self.current_action = None
        self.steps = None
        self.step_index = 0

    def Enter_GET_NEXT_STEP(self):
        self.ROBOT_STATE = self.RobotStates.GET_NEXT_STEP
        self.current_step = None
        self.arm_id = None
        self.q_start = None
        self.q_goal = None
        self.motion_request = None
        self.motion_result = None
        self.joint_path = None
        self.execution_success = False

    def Enter_MOTION_PLANNING(self):
        self.ROBOT_STATE = self.RobotStates.MOTION_PLANNING

    def Enter_TRAJECTORY_EXECUTION(self):
        self.ROBOT_STATE = self.RobotStates.TRAJECTORY_EXECUTION

    def Enter_COMMAND_EXECUTION(self):
        self.ROBOT_STATE = self.RobotStates.COMMAND_EXECUTION

    def Enter_VERIFY_ACTION(self):
        self.ROBOT_STATE = self.RobotStates.VERIFY_ACTION

    def Enter_TASK_COMPLETE(self):
        self.ROBOT_STATE = self.RobotStates.TASK_COMPLETE
        print("All task actions completed successfully")

    def Enter_ERROR(self, message):
        self.ROBOT_STATE = self.RobotStates.ERROR
        self.error_message = message
        # Stops the FSM from issuing additional steps. This is NOT
        # an actuator stop, watchdog reset, or emergency-stop command.
        print(f"ERROR: action {self.action_index + 1}, step {self.step_index + 1}: {message}")

    ###########
    #Update####
    ###########

    def Update(self):
        if self.ROBOT_STATE == self.RobotStates.IDLE:
            pass

        elif self.ROBOT_STATE == self.RobotStates.GET_NEXT_ACTION:
            if self.check_task_complete():
                self.handle_task_complete()
            else:
                self.current_action = self.task_plan[self.action_index]
                if not isinstance(self.current_action, dict):
                    raise ValueError("Task action must be a dictionary")
                if ("action" not in self.current_action or "parameters" not in self.current_action):
                    raise ValueError("Task action is missing action or parameters")
                print(f"Action {self.action_index + 1}/{len(self.task_plan)}: {self.current_action}")
                # An iterator also permits lazy goal generation from feedback.
                self.steps = iter(self.resolve_action(self.current_action))
                self.handle_next_action()

        elif self.ROBOT_STATE == self.RobotStates.GET_NEXT_STEP:
            try:
                self.current_step = next(self.steps)
            except StopIteration:
                if self.step_index == 0:
                    self.Enter_ERROR("Action resolved to zero executable steps")
                else:
                    self.Enter_VERIFY_ACTION()
                return
            if not isinstance(self.current_step, dict):
                raise ValueError("Each step must be a dictionary")
            if self.current_step.get("kind") == "motion":
                self.motion_request = self.current_step["request"]
                if not isinstance(self.motion_request, MotionRequest):
                    raise ValueError("Expected a MotionRequest")
                self.arm_id = self.motion_request.arm_id
                if self.current_step.get("arm_id", self.arm_id) != self.arm_id:
                    raise ValueError("Motion step and request arm IDs differ")
                if self.check_motion_goal_valid():
                    self.handle_motion_step()
                else:
                    self.Enter_ERROR("Invalid Cartesian motion request")
            elif self.current_step.get("kind") == "command":
                self.handle_command_step()
            else:
                self.Enter_ERROR("Unknown step kind")

        elif self.ROBOT_STATE == self.RobotStates.MOTION_PLANNING:
            # Always plan from the actual current arm configuration.
            self.q_start = np.asarray(self.robot.get_planner_joint_positions(self.arm_id), dtype=float)
            if not self.check_joint_configuration(self.q_start):
                self.Enter_ERROR("Invalid measured starting configuration")
                return
            if self.plan_motion is None:
                self.Enter_ERROR("Connect a MotionRequest -> MotionResult planner")
                return
            self.motion_result = self.plan_motion(self.motion_request)
            if not isinstance(self.motion_result, MotionResult):
                self.Enter_ERROR("Planner did not return a MotionResult")
                return
            if not isinstance(self.motion_result.success, (bool, np.bool_)) or not self.motion_result.success:
                self.Enter_ERROR(self.motion_result.message or "Motion planning failed")
                return
            if self.motion_result.joint_path is None:
                self.handle_planning_failed()
                return
            self.joint_path = np.asarray(self.motion_result.joint_path, dtype=float)
            if not self.check_path_valid():
                self.handle_planning_failed()
                return
            # Verify execution against the planner's final joint waypoint.
            # Cartesian accuracy is separately checked by verify_action().
            self.q_goal = self.joint_path[-1].copy()
            self.handle_path_valid()

        elif self.ROBOT_STATE == self.RobotStates.TRAJECTORY_EXECUTION:
            if not self.check_path_start():
                self.Enter_ERROR("Arm no longer matches the path's first waypoint")
                return
            self.execution_success = self.trajectory_executor.execute_path(self.arm_id, self.joint_path)
            if self.check_trajectory_complete():
                self.handle_step_complete()
            else:
                self.handle_execution_failed()

        elif self.ROBOT_STATE == self.RobotStates.COMMAND_EXECUTION:
            # Gripper/contact/coordinated operations need their own implementation.
            if self.execute_command is None:
                self.Enter_ERROR("No command executor has been implemented")
                return
            self.execution_success = self.execute_command(self.current_step)
            if self.check_execution_success():
                self.handle_step_complete()
            else:
                self.handle_execution_failed()

        elif self.ROBOT_STATE == self.RobotStates.VERIFY_ACTION:
            if self.check_action_successful():
                self.handle_action_successful()
            else:
                self.Enter_ERROR("Physical action verification failed")

        elif self.ROBOT_STATE == self.RobotStates.TASK_COMPLETE:
            pass

        elif self.ROBOT_STATE == self.RobotStates.ERROR:
            pass

    ###########
    #Checkers##
    ###########

    def check_task_plan_valid(self):
        # A missing/empty plan is not treated as proof of task success.
        return len(self.task_plan) > 0

    def check_task_complete(self):
        return self.action_index >= len(self.task_plan)

    def check_joint_configuration(self, q):
        return (q.shape == (6,) and np.all(np.isfinite(q)) and self.motion_planner.configSpace.is_within_bounds(q))

    def check_motion_goal_valid(self):
        position = np.asarray(self.motion_request.target_position, dtype=float)
        orientation = np.asarray(self.motion_request.target_orientation, dtype=float)
        return (self.arm_id in self.robot.arms and self.motion_request.frame_id == "world" and position.shape == (3,) and np.all(np.isfinite(position)) and orientation.size > 0 and np.all(np.isfinite(orientation)))

    def check_path_valid(self):
        if self.joint_path is None:
            return False
        path = np.asarray(self.joint_path, dtype=float)
        if (path.ndim != 2 or path.shape[1] != 6 or len(path) == 0 or not np.all(np.isfinite(path))):
            return False
        # Joint bounds only: this does not validate collision clearance.
        if not all(self.check_joint_configuration(q) for q in path):
            return False
        tolerance = self.trajectory_executor.tolerance
        return np.all(np.abs(path[0] - self.q_start) <= tolerance)

    def check_path_start(self):
        q_current = np.asarray(self.robot.get_planner_joint_positions(self.arm_id), dtype=float)
        return (self.check_joint_configuration(q_current) and np.all(np.abs(q_current - self.joint_path[0]) <= self.trajectory_executor.tolerance))

    def check_execution_success(self):
        # None (the unfinished executor's current return) is a failure.
        return (isinstance(self.execution_success, (bool, np.bool_)) and bool(self.execution_success))

    def check_trajectory_complete(self):
        if not self.check_execution_success():
            return False
        q_current = np.asarray(self.robot.get_planner_joint_positions(self.arm_id), dtype=float)
        return (self.check_joint_configuration(q_current) and np.all(np.abs(q_current - self.q_goal) <= self.trajectory_executor.tolerance))

    def check_action_successful(self):
        # Joint-position success alone cannot prove grasping or threading.
        result = self.verify_action(self.current_action)
        return isinstance(result, (bool, np.bool_)) and bool(result)

    ###########
    #Handlers##
    ###########

    def handle_start_requested(self):
        self.Enter_GET_NEXT_ACTION()

    def handle_next_action(self):
        self.Enter_GET_NEXT_STEP()

    def handle_motion_step(self):
        self.Enter_MOTION_PLANNING()

    def handle_command_step(self):
        self.Enter_COMMAND_EXECUTION()

    def handle_path_valid(self):
        self.Enter_TRAJECTORY_EXECUTION()

    def handle_planning_failed(self):
        self.Enter_ERROR("Failed to generate a valid joint path")

    def handle_execution_failed(self):
        self.Enter_ERROR("Step execution failed or goal was not reached")

    def handle_step_complete(self):
        self.step_index += 1
        self.Enter_GET_NEXT_STEP()

    def handle_action_successful(self):
        print(f"Verified action: {self.current_action}")
        self.action_index += 1
        self.Enter_GET_NEXT_ACTION()

    def handle_task_complete(self):
        self.Enter_TASK_COMPLETE()

    ###########
    #RunCode###
    ###########

    def run(self, task_plan):
        # RobotInterface.connect() must already have succeeded.
        # task_plan is the action list produced by the task planner.
        self.Enter_IDLE()
        try:
            self.task_plan = [] if task_plan is None else list(task_plan)
            if not self.check_task_plan_valid():
                self.Enter_ERROR("Task plan is missing or empty")
                return False
            self.handle_start_requested()
            while self.ROBOT_STATE not in (self.RobotStates.TASK_COMPLETE, self.RobotStates.ERROR):
                # The planner/executor are synchronous. The executor owns
                # the 25 Hz joint-command loop, not this high-level FSM.
                self.Update()
        except Exception as error:
            self.Enter_ERROR(str(error))
        return self.ROBOT_STATE == self.RobotStates.TASK_COMPLETE
