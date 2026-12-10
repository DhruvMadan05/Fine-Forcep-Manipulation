import time
import numpy as np

from .configuration_space import ConfigurationSpace

class TrajectoryExecutor:

    def __init__(self, robot):

        self.robot = robot #Allows communication with robot interface class
        self.configSpace = ConfigurationSpace()
        self.rate = 25.0 #Hz
        self.dt = 1/self.rate #Time between commands
        self.max_velocity = np.array([ #joint velocity limits (rad/s or m/s)
            0.2,    # yaw
            0.2,    # pitch
            0.02,   # insertion
            0.2,    # roll
            0.2,    # wrist pitch
            0.2     # wrist yaw
        ])

          # Acceptable final joint errors (rad or m)
        self.tolerance = np.array([
            0.01, 0.01, 0.001, 0.01, 0.01, 0.01
        ])


        

        