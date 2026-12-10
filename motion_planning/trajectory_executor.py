import time
import numpy as np

from .configuration_space import ConfigurationSpace
from .robot_interface import RobotInterface

class TrajectoryExecutor:

    def __init__(self, robot: RobotInterface):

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

    def execute_path(self, arm_id, joint_path): #moves arm for a planned task

        if joint_path is  None:

            return False

        if joint_path.ndim != 2 or joint_path.shape[1] != 6:
            return False

        if len(joint_path) == 0:
            return False

        if not np.all(np.isfinite(joint_path)):
            return False


        q_current = self.robot.get_planner_joint_positions(arm_id) #gets current robot joint positions

        q_start = joint_path[0]

        error = np.abs(q_current-q_start)

        if not np.all(error <= self.tolerance): #Makes sure robot hasnt moved in between path generation and excecution prep

            print("Robot starting configuration is outside tolerance")
            return False


        for i in range (len(joint_path)-1):

            q_start = joint_path[i]
            q_end = joint_path[i+1]
        




        
            



        