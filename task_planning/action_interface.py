import numpy as np
from scipy.spatial.transform import Rotation
from interfaces import MotionRequest


class ActionInterface:
    def __init__(self, task_planner, best_configuration, get_target_orientation, verify_physical_action=None, execute_physical_command=None, read_arm_position=None):
        self.task_planner = task_planner
        self.environment = task_planner.environment
        # Callback: (arm_id, needle, direction_world, action_name) -> orientation.
        # The orientation representation must match the motion planner's convention.
        self.get_target_orientation = get_target_orientation
        self.verify_physical_action = verify_physical_action
        self.execute_physical_command = execute_physical_command
        self.read_arm_position = read_arm_position

        # Directions are indexed by environment order, NOT best needle order.
        needles = self.environment.get_unthreaded_needles()
        directions = best_configuration["direction_combination"]
        if len(needles) != len(directions):
            raise ValueError("Needles and threading directions do not match")
        self.needle_directions = {needle.name: reverse for needle, reverse in zip(needles, directions)}
        self.needle_order = list(best_configuration["needle_order"])
        if len(self.needle_order) != len(needles) or set(self.needle_order) != set(self.needle_directions):
            raise ValueError("Needle order must contain each unthreaded needle once")
        self.needle_index = 0
        self.current_action = None
        self.current_step = None

    ###################
    #ActionResolution##
    ###################

    def resolve_action(self, action):
        # Called by the state machine before planning/executing an action.
        self.current_action = None
        self.current_step = None
        name = action["action"]
        params = action["parameters"]
        parameter_counts = {"move-entry": 2, "move-exit": 2, "push": 3, "grasp": 3, "release": 3, "thread-needle-through": 3, "move-back-pushing": 2, "move-back-receiving": 2, "advance-needle": 4}
        if name not in parameter_counts or len(params) != parameter_counts[name]:
            raise ValueError(f"Invalid action: {action}")
        arms = params[:1] if len(params) == 2 else params[:2]
        if any(arm not in ("psm1", "psm2") for arm in arms):
            raise ValueError(f"Invalid arm: {arms}")
        if len(arms) == 2 and arms[0] == arms[1]:
            raise ValueError("Pushing and receiving arms must differ")

        if name == "advance-needle":
            step = {"kind": "command", "command": name, "parameters": list(params)}
        else:
            needle = self.environment.get_needle(params[-1])
            if self.needle_index >= len(self.needle_order) or needle.name != self.needle_order[self.needle_index]:
                raise ValueError("Action targets the wrong active needle")
            reverse = self.needle_directions[needle.name]
            direction = -needle.direction if reverse else needle.direction
            arm = params[1] if name in ("grasp", "thread-needle-through") else params[0]
            targets = {
                "move-entry": lambda: needle.get_entry_point(reverse=reverse),
                "move-exit": lambda: needle.get_exit_point(reverse=reverse),
                "push": lambda: self.task_planner.get_insertion_point(needle, reverse),
                "thread-needle-through": lambda: self.task_planner.get_pull_through_point(needle, reverse),
                "move-back-pushing": lambda: self.task_planner.get_pushing_retreat_point(needle, reverse),
                "move-back-receiving": lambda: self.task_planner.get_receiving_retreat_point(needle, reverse)
            }
            step = {"arm_id": arm, "needle_name": needle.name, "action_name": name, "parameters": list(params), "direction_world": direction.copy(), "reverse": reverse}
            if name in targets:
                step["target_world"] = targets[name]()

            # Create a Cartesian motion request for every positioning action.
            # The motion planner, not this class, is responsible for IK.
            if name in targets:
                if self.get_target_orientation is None:
                    raise NotImplementedError("Connect a target orientation provider")

                orientation = np.asarray(self.get_target_orientation(arm, needle, direction.copy(), name), dtype=float)
                position = np.asarray(step["target_world"], dtype=float)

                if position.shape != (3,) or not np.all(np.isfinite(position)):
                    raise ValueError("Target position must contain three finite values")
                if orientation.size == 0 or not np.all(np.isfinite(orientation)):
                    raise ValueError("Invalid target orientation")

                step["request"] = MotionRequest(arm_id=arm, target_position=position.copy(), target_orientation=orientation.copy(), motion_type=name, needle_id=needle.name)

            # Free-space moves go to the state machine's motion planning state.
            if name in ("move-entry", "move-exit", "move-back-pushing", "move-back-receiving"):
                step["kind"] = "motion"
            else:
                # Push/pull require contact-aware execution. Their MotionRequest
                # is included for the command handler. Grasp/release have no
                # Cartesian motion request; they require gripper control.
                step.update(kind="command", command=name)

        self.current_action = {"action": name, "parameters": list(params)}
        self.current_step = step
        return [step]

    ###################
    #CommandExecution##
    ###################

    def execute_command(self, step):
        if step is not self.current_step or step.get("kind") != "command":
            return False
        if step["command"] == "advance-needle":
            return self.check_advance_needle(step["parameters"])
        if self.execute_physical_command is None or self.verify_physical_action is None:
            raise NotImplementedError("Connect physical command execution and verification")
        return self.check_success(self.execute_physical_command(step))

    ###########
    #Checkers##
    ###########

    @staticmethod
    def check_success(result):
        return isinstance(result, (bool, np.bool_)) and bool(result)

    def check_advance_needle(self, parameters):
        current_name, next_name = parameters[2:]
        if self.needle_index + 1 >= len(self.needle_order):
            return False
        return current_name == self.needle_order[self.needle_index] and next_name == self.needle_order[self.needle_index + 1] and self.environment.get_needle(current_name).threaded and not self.environment.get_needle(next_name).threaded

    ####################
    #ActionVerification#
    ####################

    def verify_action(self, action):
        if action != self.current_action or self.current_step is None:
            return False
        name = action["action"]
        params = action["parameters"]
        step = self.current_step
        if name == "advance-needle":
            if not self.check_advance_needle(params):
                return False
            self.needle_index += 1
        else:
            # A completed trajectory is not proof of grasping or threading.
            if self.verify_physical_action is None or not self.check_success(self.verify_physical_action(action, step)):
                return False

            # Optional: keep environment positions synchronized with actual feedback.
            if self.read_arm_position is not None:
                arm = step["arm_id"]
                position = np.asarray(self.read_arm_position(arm), dtype=float)
                if position.shape != (3,) or not np.all(np.isfinite(position)):
                    return False
                self.environment.update_arm_position(arm, position)

            # Apply symbolic effects only after verified physical success.
            if name == "grasp":
                self.environment.grasp_thread(params[1])
            elif name == "release":
                if not self.environment.is_holding_thread(params[0]):
                    return False
                self.environment.release_thread(params[0])
            elif name == "thread-needle-through":
                self.environment.mark_as_threaded(params[-1])

        self.current_action = None
        self.current_step = None
        return True


# read_object_transform(object_name) returns a 4x4 body-to-world transform.
# verify_contact_feedback(action, step) verifies grasp/release or recorded pull-through passage.
def make_contact_verifier(environment, read_object_transform, verify_contact_feedback=None):
    if not callable(read_object_transform):
        raise ValueError("Connect an AMBF object transform reader")
    if verify_contact_feedback is not None and not callable(verify_contact_feedback):
        raise ValueError("Contact feedback verifier must be callable")

    def verify_contact_action(action, step):
        name = action["action"]
        if name not in ("push", "grasp", "release", "thread-needle-through"):
            return False
        needle_name = action["parameters"][-1]
        if step.get("needle_name") != needle_name or step.get("action_name") != name or "reverse" not in step:
            return False
        reverse = step["reverse"]

        # Retrieve the latest measured thread endpoints in the world frame.
        environment.update_thread_pose(read_object_transform)

        # Confirm that the thread passes through both faces of the eye opening.
        if name == "push":
            return bool(environment.check_thread_inserted(needle_name, reverse))

        # Confirm that the thread is beyond the correct exit side.
        if name == "thread-needle-through":
            if not environment.check_thread_past_eye(needle_name, reverse):
                return False
            # Final position alone does not prove passage through the opening.
            # Require additional feedback recorded during the pull-through motion.

        # Grasp/release require physical feedback, not symbolic holding_arms.
        # Pull-through also requires evidence of passage through the opening.
        if verify_contact_feedback is None:
            print(f"Additional physical feedback required for {name}")
            return False
        return ActionInterface.check_success(verify_contact_feedback(action, step))

    return verify_contact_action


######################
#PhysicalVerification#
######################

# read_tool_pose(arm_id) returns world-frame TCP position and XYZW quaternion.
# verify_contact_action(action, step) must use measured thread/grasp feedback.
def make_physical_verifier(read_tool_pose, verify_contact_action=None, position_tolerance=0.001, orientation_tolerance=np.deg2rad(5)):
    if not callable(read_tool_pose):
        raise ValueError("Connect a tool pose reader")
    if verify_contact_action is not None and not callable(verify_contact_action):
        raise ValueError("Contact verifier must be callable")
    if not np.isfinite(position_tolerance) or position_tolerance <= 0 or not np.isfinite(orientation_tolerance) or not 0 < orientation_tolerance <= np.pi:
        raise ValueError("Invalid physical verification tolerances")

    # Verify position and orientation of the same tool frame used for planning.
    def check_tool_pose(request):
        if request.frame_id != "world":
            return False
        desired_position = np.asarray(request.target_position, dtype=float)
        desired_orientation = np.asarray(request.target_orientation, dtype=float)
        actual_position, actual_orientation = read_tool_pose(request.arm_id)
        actual_position = np.asarray(actual_position, dtype=float)
        actual_orientation = np.asarray(actual_orientation, dtype=float)
        if desired_position.shape != (3,) or actual_position.shape != (3,):
            return False
        if desired_orientation.shape != (4,) or actual_orientation.shape != (4,):
            return False
        if not all(np.all(np.isfinite(value)) for value in (desired_position, actual_position, desired_orientation, actual_orientation)):
            return False

        # Calculate Cartesian position error in meters.
        position_error = np.linalg.norm(desired_position - actual_position)

        # Calculate the angle between the desired and actual approach (z) axes of the XYZW quaternions.
        # Roll about the approach axis is left free by the planner's IK, so it is not compared.
        desired_norm = np.linalg.norm(desired_orientation)
        actual_norm = np.linalg.norm(actual_orientation)
        if not np.isfinite(desired_norm) or not np.isfinite(actual_norm) or desired_norm == 0 or actual_norm == 0:
            return False
        desired_axis = Rotation.from_quat(desired_orientation).as_matrix()[:, 2]
        actual_axis = Rotation.from_quat(actual_orientation).as_matrix()[:, 2]
        orientation_error = np.arccos(np.clip(np.dot(desired_axis, actual_axis), -1, 1))
        print(f"Position error: {position_error * 1000:.3f} mm")
        print(f"Orientation error: {np.rad2deg(orientation_error):.3f} degrees")
        return bool(position_error <= position_tolerance and orientation_error <= orientation_tolerance)

    # Dispatch physical verification according to the current PDDL action.
    def verify_physical_action(action, step):
        name = action["action"]
        if name in ("move-entry", "move-exit", "move-back-pushing", "move-back-receiving"):
            request = step.get("request")
            return isinstance(request, MotionRequest) and check_tool_pose(request)
        if name in ("push", "grasp", "release", "thread-needle-through"):
            # A successful pose or gripper command alone cannot prove thread contact.
            if verify_contact_action is None:
                print(f"Physical verification not implemented for {name}")
                return False
            return ActionInterface.check_success(verify_contact_action(action, step))
        return False

    # Exposed so a caller can check a step's tool pose directly (e.g. a run without the thread)
    verify_physical_action.check_tool_pose = check_tool_pose

    return verify_physical_action


def get_target_orientation(arm_id, needle, direction_world, action_name):

    # Normalize threading direction
    direction = np.asarray(direction_world, dtype=float)
    magnitude = np.linalg.norm(direction)

    if direction.shape != (3,) or not np.isfinite(magnitude) or magnitude < 1e-9:
        raise ValueError("Invalid threading direction")

    direction = direction / magnitude

    # Determine forceps approach direction
    if action_name in ("move-entry", "push", "move-back-pushing"):
        z_axis = direction

    elif action_name in ("move-exit", "thread-needle-through", "move-back-receiving"):
        z_axis = -direction

    else:
        raise ValueError(f"Invalid motion action: {action_name}")

    # Define reference direction using world Z axis
    reference = np.array([0.0, 0.0, 1.0])

    # Avoid parallel vectors when calculating cross product
    if abs(np.dot(z_axis, reference)) > 0.95:
        reference = np.array([1.0, 0.0, 0.0])

    # Calculate remaining orientation axes
    x_axis = np.cross(reference, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)

    # Construct rotation matrix
    R = np.column_stack((x_axis, y_axis, z_axis))

    # Convert rotation matrix to XYZW quaternion
    orientation = Rotation.from_matrix(R).as_quat()

    return orientation