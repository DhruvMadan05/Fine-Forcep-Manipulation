import numpy as np
from ompl import base as ob
from ompl import geometric as og

from .configuration_space import ConfigurationSpace

class MotionPlanner:

    def __init__(self):

        self.configSpace = ConfigurationSpace() #Creates a config space object

        self.space = self.configSpace.create_state_space() #Create the OMPL state space

        self.setup = og.SimpleSetup(self.space) #manages planning

        self.setup.setStateValidityChecker(self.configSpace.is_state_valid) #Tells it what function to use to see if a state is valid

        self.setup.getSpaceInformation().setStateValidityCheckingResolution(0.003) #check edges every 0.3% of the space extent (~0.025 rad) so thin parts can't pass through each other

        self.planner = og.RRTConnect(self.setup.getSpaceInformation())#Create the RRT Connect Planner

        self.setup.setPlanner(self.planner) #Tells SimpleSetup to use the RRT-Connect Planner


    def plan_joint_path(self, q_start, q_goal, is_collision_free=None, timeout=5.0): # Generates a joint-space path between two robot configurations. is_collision_free: optional function q -> bool (e.g. CollisionChecker.is_collision_free); timeout in seconds

        if not self.configSpace.is_within_bounds(q_start):
            raise ValueError("Starting joint configuration is not in bounds")

        if not self.configSpace.is_within_bounds(q_goal):
                raise ValueError("Goal joint configuration is not in bounds")

        self.configSpace.collision_checker = is_collision_free #used by is_state_valid

        if not self.configSpace.is_wrist_clear_of_cannula(q_start):
            print("Starting joint configuration bends the wrist inside the cannula")
            return None

        if not self.configSpace.is_wrist_clear_of_cannula(q_goal):
            print("Goal joint configuration bends the wrist inside the cannula")
            return None

        if is_collision_free is not None and not is_collision_free(q_start):
            print("Starting joint configuration is in collision")
            return None

        if is_collision_free is not None and not is_collision_free(q_goal):
            print("Goal joint configuration is in collision")
            return None

        self.setup.clear() #clears any previous planning results

        start_state = self.space.allocState() #Creates an OMPL state object for starting position
        goal_state = self.space.allocState() #Creates an OMPL state object for goal position

        for i in range(self.configSpace.dimension): #populate both OMPL states in scaled joints
             start_state[i] = float(q_start[i] * self.configSpace.scale[i])
             goal_state[i] = float(q_goal[i] * self.configSpace.scale[i])

        self.setup.setStartAndGoalStates(start_state, goal_state)#register the start and goal state

        self.setup.solve(timeout) #Attempts to solve for timeout seconds

        if self.setup.haveExactSolutionPath():
            print("Path found successfully")

        else:
            print(f"Failed to find an exact path within {timeout} s")
            return None

        self.setup.simplifySolution() #removes any uneccesary movement

        solution = self.setup.getSolutionPath() #grabs solution
        num_waypoints = solution.getStateCount() #gets number of waypoints in solution

        joint_path = []

        for i in range(num_waypoints): #gets all 6 joint positions from each waypoint and adds them as a row to an array

            state = solution.getState(i)

            joint_pos = []

            for j in range(self.configSpace.dimension):

                joint_pos.append(state[j] / self.configSpace.scale[j]) #scaled -> joints

            joint_path.append(joint_pos)

        joint_path = np.array(joint_path)

        return joint_path


    def interpolate_path(self, joint_path): #Takes in a joint path and returns a path with intermediate configurations for smooth movement
        
        interpolated_path = []

        interpolated_path.append(joint_path[0]) #Add starting waypoint

        for i in range(len(joint_path)-1): #Add 11 waypoints inbetween every set of waypoints
             
             intermediate_points = np.linspace(joint_path[i],joint_path[i+1], 11)

             interpolated_path.extend(intermediate_points[1:])

        interpolated_path = np.array(interpolated_path)

        return interpolated_path
             