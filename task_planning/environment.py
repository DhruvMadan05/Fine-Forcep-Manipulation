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

        # initializes end effector positions
        self.psm1_position = np.array(psm1_position, dtype=float)
        self.psm2_position = np.array(psm2_position, dtype=float)

        # initialize holding arm
        self.holding_arms = {holding_arm}

        # initialize needle order
        self.needle_order = needle_order

        # creates variable representing needles threaded
        #self.needles_threaded = 0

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

