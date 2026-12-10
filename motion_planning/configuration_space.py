import numpy as np
from ompl import base as ob

class ConfigurationSpace:

    def __init__(self):

        self.dimension = 6
        self.joint_names = [
            "yaw",
            "pitch",
            "insertion",
            "roll",
            "wrist_pitch",
            "wrist_yaw"
        ]
        self.lower_bounds = np.array([
            -1.588,
            -0.925025,
             0.0,
            -3.0543,
            -1.39626,
            -1.39626
        ])
        self.upper_bounds = np.array([
            1.588,
            0.925025,
            0.24,
            3.0543,
            1.39626,
            1.39626
        ])

        # OMPL works in scaled joints so insertion (m) and the rotations (rad) count comparably in distances: 1 rad ~ 0.1 m
        self.scale = np.array([1.0, 1.0, 10.0, 1.0, 1.0, 1.0])

        self.collision_checker = None #Optional function q_mp -> True if collision free (see collision_checker.py)


    def is_within_bounds(self, q_mp): # Checks whether all joint positions are within their allowable limits.

        if len(q_mp) != 6:
            raise ValueError ("incorrect number of joint parametrers")
        
        for i in range(self.dimension):
            if q_mp[i] > self.upper_bounds[i] or q_mp[i] < self.lower_bounds[i]:
                return False

        return True    


    def create_state_space(self): # Creates a six-dimensional OMPL state space with joint limits.
        
        state_space = ob.RealVectorStateSpace(self.dimension)

        vector_bounds = ob.RealVectorBounds(self.dimension)

        vector_bounds.setLow(0, self.lower_bounds[0] * self.scale[0])
        vector_bounds.setHigh(0, self.upper_bounds[0] * self.scale[0])

        vector_bounds.setLow(1, self.lower_bounds[1] * self.scale[1])
        vector_bounds.setHigh(1, self.upper_bounds[1] * self.scale[1])

        vector_bounds.setLow(2, self.lower_bounds[2] * self.scale[2])
        vector_bounds.setHigh(2, self.upper_bounds[2] * self.scale[2])

        vector_bounds.setLow(3, self.lower_bounds[3] * self.scale[3])
        vector_bounds.setHigh(3, self.upper_bounds[3] * self.scale[3])

        vector_bounds.setLow(4, self.lower_bounds[4] * self.scale[4])
        vector_bounds.setHigh(4, self.upper_bounds[4] * self.scale[4])

        vector_bounds.setLow(5, self.lower_bounds[5] * self.scale[5])
        vector_bounds.setHigh(5, self.upper_bounds[5] * self.scale[5])

        state_space.setBounds(vector_bounds)

        return state_space


    def is_state_valid(self, state):# Determines whether an OMPL state is a valid robot configuration.

            state1 = state[0]
            state2 = state[1]
            state3 = state[2]
            state4 = state[3]
            state5 = state[4]
            state6 = state[5]

            q_mp = np.array([state1,state2,state3, state4,state5,state6]) / self.scale #OMPL state -> joints

            if not self.is_within_bounds(q_mp):
                return False

            if self.collision_checker is not None and not self.collision_checker(q_mp):
                return False

            return True
                 
    
