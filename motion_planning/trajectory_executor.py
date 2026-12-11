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
        # AMBF's joint controllers respond with a ~1.7 s time constant, so the arm trails a moving command by about
        # velocity * 1.7 s; these limits keep that lag (and the shortcut it takes off the planned path) small
        self.max_velocity = np.array([ #joint velocity limits (rad/s or m/s)
            0.1,    # yaw
            0.1,    # pitch
            0.01,   # insertion
            0.1,    # roll
            0.1,    # wrist pitch
            0.1     # wrist yaw
        ])

          # Acceptable final joint errors (rad or m)
        self.tolerance = np.array([
            0.01, 0.01, 0.001, 0.01, 0.01, 0.01
        ])

        self.settle_timeout = 8.0 #seconds to wait for the robot to reach the end of the path (~5 s to settle in AMBF)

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

            num_steps = int(np.ceil(np.max(np.abs(q_end - q_start) / (self.max_velocity * self.dt)))) #steps needed so no joint exceeds its velocity limit
            num_steps = max(num_steps, 1)

            for step in range(1, num_steps + 1): #sends evenly spaced commands along the segment at the command rate

                q_command = q_start + (q_end - q_start) * step / num_steps

                self.robot.set_planner_joint_positions(arm_id, q_command)

                time.sleep(self.dt)

        deadline = time.monotonic() + self.settle_timeout

        while time.monotonic() < deadline: #waits for the robot to reach the final configuration

            error = np.abs(self.robot.get_planner_joint_positions(arm_id) - joint_path[-1])

            if np.all(error <= self.tolerance):
                return True

            time.sleep(self.dt)

        print(f"Robot did not reach the final configuration, joint errors: {error}")
        return False
