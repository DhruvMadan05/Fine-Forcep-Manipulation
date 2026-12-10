'''
This file contains any mathematical functions related to coordinate transformations
'''

import numpy as np

def quaternion_to_rotation_matrix(quaternion):#this function takes in a rotation quaternion and outputs a 3x3 rotation matrix
    quaternion_magnitude = np.linalg.norm(quaternion)

    if quaternion_magnitude == 0:
        raise ValueError("quaternion magnitude is 0")

    normalized_quaternion = quaternion/quaternion_magnitude

    x,y,z,w = normalized_quaternion

    rotation_matrix = np.array([

        [1-2*(y**2 + z**2), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x**2+z**2), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x**2+y**2)]

    ])

    return rotation_matrix

def create_homogeneous_transformation_matrix(position, rotation_matrix):#takes in a position vector and a 3x3 rotation matrix and outputs a 4x4 homogeneous transformation matrix

    T = np.eye(4)

    T[:3, :3] = rotation_matrix

    T[:3, 3] = position

    return T