import numpy as np

class Needle: 

    def __init__(self, name, eye_position, direction):

        self.name = name

        # XYZ position of needle eye
        self.eye_position = np.array(
            eye_position, dtype=float
        )

    # Normalizes needle eye vector
        direction = np.array(direction, dtype=float)
        magnitude = np.linalg.norm(direction)

        if magnitude == 0:
            raise ValueError("Direction cannot be zero")

        self.direction = direction / magnitude

    # If needle is threaded = True, if not = False
        self.threaded = False

    def get_entry_point(self, delta = 0.005, reverse = False):
        if reverse == True: 
            direction = -self.direction
        else: 
            direction = self.direction
        return self.eye_position - delta * direction

    def get_exit_point(self, delta = 0.005, reverse = False):
        if reverse == True: 
            direction = -self.direction
        else: 
            direction = self.direction
        return self.eye_position + delta * direction

class Environment: 

    def __init__(self, needles, psm1_position, psm2_position, holding_arm="psm1", needle_order=None):

        self.needles = needles
        self.needle_objects = {"needle1": "task1/Eye Hook", "needle2": "task1/Eye Hook2", "needle3": "task1/Eye Hook3"}
        # initializes end effector positions
        self.psm1_position = np.array(psm1_position, dtype=float)
        self.psm2_position = np.array(psm2_position, dtype=float)

        # initialize holding arm
        self.holding_arms = {holding_arm}

        # initialize needle order
        self.needle_order = needle_order

        # creates variable representing needles threaded
        #self.needles_threaded = 0

        # Local needle eye geometry in meters
        self.eye_offset_local = np.array([0.0081488, 0.0025, 0.0081488])
        self.eye_direction_local = np.array([0.0, 1.0, 0.0])
        self.eye_radius = 0.005647
        self.eye_thickness = 0.005

        # Thread geometry in meters
        self.thread_length = 0.01905
        self.thread_radius = 0.001
        self.thread_direction_local = np.array([1.0, 0.0, 0.0])

        # Thread endpoints in local frame
        self.thread_start_local = np.array([0.0, 0.001, 0.001])
        self.thread_end_local = np.array([0.01905, 0.001, 0.001])

        # AMBF thread object
        self.thread_object = "task1/Thread"

        # Thread endpoints in world frame
        self.thread_start = None
        self.thread_end = None

    def get_needle(self, name):

        # iterate through list of needles and return needle object
        for needle in self.needles:
            if needle.name == name:
                return needle
        raise ValueError(f"Needle {name} not found")

    def get_arm_position(self, arm):

        #check whether arm is psm1 or psm2
        if arm == "psm1":
            return self.psm1_position
        elif arm == "psm2":
            return self.psm2_position
        else: 
            raise ValueError(f"Neither arm found")

    

    def update_arm_position(self, arm, position):

        # creates variable storing psm position
        position = np.array(position, dtype=float)

        if arm == "psm1":
            self.psm1_position = position

        elif arm == "psm2":
            self.psm2_position = position

        else:
            raise ValueError(f"Neither arm position found")

    def update_needle_pose(self, needle_name, position, direction):
        needle = self.get_needle(needle_name)
        position = np.asarray(position, dtype=float)
        direction = np.asarray(direction, dtype=float)

        # Check validity of needle pose
        if position.shape != (3,) or direction.shape != (3,) or not np.all(np.isfinite(position)) or not np.all(np.isfinite(direction)):
            raise ValueError("Invalid needle pose")

        # Normalize needle direction
        magnitude = np.linalg.norm(direction)
        if not np.isfinite(magnitude) or magnitude == 0:
            raise ValueError("Invalid needle direction")

        # Update needle position and direction
        needle.eye_position = position.copy()
        needle.direction = direction / magnitude

    def update_from_simulation(self, read_hook_transform, read_tool_pose):
        # Convert local eye geometry to numpy arrays
        eye_offset_local = np.asarray(self.eye_offset_local, dtype=float)
        eye_direction_local = np.asarray(self.eye_direction_local, dtype=float)

        # Check validity of local eye geometry
        if eye_offset_local.shape != (3,) or eye_direction_local.shape != (3,) or not np.all(np.isfinite(eye_offset_local)) or not np.all(np.isfinite(eye_direction_local)):
            raise ValueError("Invalid local eye geometry")

        # Normalize local threading direction
        magnitude = np.linalg.norm(eye_direction_local)
        if not np.isfinite(magnitude) or magnitude == 0:
            raise ValueError("Invalid local eye direction")
        eye_direction_local = eye_direction_local / magnitude

        # Retrieve pose of each needle
        needle_poses = {}
        for needle in self.needles:
            object_name = self.needle_objects[needle.name]
            T = np.asarray(read_hook_transform(object_name), dtype=float)

            # Check validity of transformation matrix
            if T.shape != (4, 4) or not np.all(np.isfinite(T)) or not np.allclose(T[3], [0, 0, 0, 1]):
                raise ValueError(f"Invalid transform for {object_name}")

            # Extract rotation matrix
            R = T[:3, :3]

            # Check validity of rotation matrix
            if not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(R), 1.0, atol=1e-6):
                raise ValueError(f"Invalid rotation for {object_name}")

            # Calculate needle eye position and direction in world frame
            eye_position = T[:3, 3] + R @ eye_offset_local
            direction = R @ eye_direction_local

            if not np.all(np.isfinite(eye_position)):
                raise ValueError(f"Invalid eye position for {object_name}")

            needle_poses[needle.name] = (eye_position, direction)

        # Retrieve current positions of both PSMs
        arm_positions = {}
        for arm in ("psm1", "psm2"):
            position, orientation = read_tool_pose(arm)
            position = np.asarray(position, dtype=float)

            if position.shape != (3,) or not np.all(np.isfinite(position)):
                raise ValueError(f"Invalid tool position for {arm}")

            arm_positions[arm] = position.copy()

        # Update needle positions and directions
        for name, (position, direction) in needle_poses.items():
            self.update_needle_pose(name, position, direction)

        # Update arm positions
        for arm, position in arm_positions.items():
            self.update_arm_position(arm, position)


    def update_thread_pose(self, read_object_transform):

        # Retrieve thread transformation matrix
        T = np.asarray(read_object_transform(self.thread_object), dtype=float)

        # Check validity of transformation matrix
        if T.shape != (4, 4) or not np.all(np.isfinite(T)) or not np.allclose(T[3], [0, 0, 0, 1]):
            raise ValueError("Invalid thread transformation")

        # Extract rotation and translation
        R = T[:3, :3]
        position = T[:3, 3]

        # Check validity of rotation matrix
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(R), 1.0, atol=1e-6):
            raise ValueError("Invalid thread rotation")

        # Calculate thread endpoints in world frame
        self.thread_start = position + R @ self.thread_start_local
        self.thread_end = position + R @ self.thread_end_local


    def check_thread_inserted(self, needle_name, reverse=False):

        # Ensure thread position has been retrieved
        if self.thread_start is None or self.thread_end is None:
            return False

        needle = self.get_needle(needle_name)

        # Retrieve needle eye geometry
        eye_position = needle.eye_position
        direction = -needle.direction if reverse else needle.direction

        # Calculate thread vector
        thread_vector = self.thread_end - self.thread_start
        magnitude = np.linalg.norm(thread_vector)

        if magnitude == 0:
            return False

        # Calculate alignment between thread and needle
        thread_direction = thread_vector / magnitude
        alignment = abs(np.dot(thread_direction, direction))

        if alignment < 1e-6:
            return False

        # Calculate signed distances from needle eye center plane
        start_distance = np.dot(self.thread_start - eye_position, direction)
        end_distance = np.dot(self.thread_end - eye_position, direction)

        # Calculate distance from center to each face
        half_thickness = self.eye_thickness / 2

        # Check whether thread extends through both faces
        if min(start_distance, end_distance) >= -half_thickness:
            return False

        if max(start_distance, end_distance) <= half_thickness:
            return False

        # Calculate available radial clearance
        clearance = self.eye_radius - self.thread_radius / alignment

        if clearance <= 0:
            return False

        # Check intersection with both faces of needle eye
        for face in (-half_thickness, half_thickness):

            t = (face - start_distance) / (end_distance - start_distance)

            if not 0 <= t <= 1:
                return False

            # Calculate intersection point
            intersection = self.thread_start + t * thread_vector
            face_center = eye_position + face * direction

            # Calculate distance from center of opening
            radial_distance = np.linalg.norm(intersection - face_center)

            if radial_distance > clearance:
                return False

        return True

    def check_thread_past_eye(self, needle_name, reverse=False):

        # Ensure thread position has been retrieved
        if self.thread_start is None or self.thread_end is None:
            return False

        needle = self.get_needle(needle_name)

        # Determine threading direction
        direction = -needle.direction if reverse else needle.direction

        # Calculate signed distances from needle eye
        start_distance = np.dot(self.thread_start - needle.eye_position, direction)
        end_distance = np.dot(self.thread_end - needle.eye_position, direction)

        # Calculate required exit distance
        exit_distance = self.eye_thickness / 2 + self.thread_radius

        # Check whether entire thread has passed exit plane
        return min(start_distance, end_distance) >= exit_distance
    
    # assigns arm as holding arm for grasping thread
    def grasp_thread(self, arm):

        self.holding_arms.add(arm)

    # removes arm from holding_arms for releasing thread
    def release_thread(self, arm):

        self.holding_arms.remove(arm)

    # returns a Boolean indicating whether specified arm is holding the thread
    def is_holding_thread(self, arm):

        return arm in self.holding_arms

    # marks a needle as threaded
    def mark_as_threaded(self, name):
        needle = self.get_needle(name)
        needle.threaded = True 

    # returns the unthreaded needle objects
    def get_unthreaded_needles(self):

        unthreaded_needles = []
        for needle in self.needles:
            if needle.threaded == False:
                unthreaded_needles.append(needle)

        return unthreaded_needles

    # returns the threaded needle objects
    def get_threaded_needles(self):

        threaded_needles = []

        for needle in self.needles:
            if needle.threaded == True:
                threaded_needles.append(needle)

        return threaded_needles

    # returns needles that have been threaded
    def task_complete(self):

        return all(needle.threaded for needle in self.needles)


if __name__ == "__main__":

    needle1 = Needle(
    "needle1",
    [0.05, 0.03, 0.04],
    [1, 0, 0]
    )

    needle2 = Needle(
        "needle2",
        [0.06, 0.04, 0.05],
        [0, 0, 1]
    )

    needle3 = Needle(
        "needle3",
        [0.07, 0.05, 0.06],
        [0, 1, 0]
    )

    environment = Environment(
        needles=[needle1, needle2, needle3],
        psm1_position=[0.0, 0.0, 0.1],
        psm2_position=[0.1, 0.1, 0.1],
        holding_arm="psm1",
        needle_order=None
    )

