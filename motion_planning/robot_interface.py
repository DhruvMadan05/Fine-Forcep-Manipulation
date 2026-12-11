'Communicator between AMBF and python code'

import time
import numpy as np
from ambf_client import Client

from .transforms import (
    quaternion_to_rotation_matrix,
    create_homogeneous_transformation_matrix
)
# AMBF joint names in the order ambf_to_planner_joints / planner_to_ambf_joints use
AMBF_JOINT_NAMES = [
    "baselink-yawlink",
    "maininsertionlink-toolrolllink",
    "pitchendlink-maininsertionlink",
    "toolpitchlink-toolgripper1link",
    "toolpitchlink-toolgripper2link",
    "toolrolllink-toolpitchlink",
    "yawlink-pitchbacklink"
]

GRIPPER_LIMIT = 1.5708 #AMBF limit of each gripper joint (rad)

class RobotInterface:
    def __init__(self):

        self.client = Client("motion_planner")

        self.arms = {}

        self.arm_object_names = {
            "psm1": "psm1/baselink", 
            "psm2": "psm2/baselink"
        }

        self.jaw_angles = {"psm1": 0.0, "psm2": 0.0} #jaw opening (rad) applied on every joint command; 0 = closed

        self.object_handles = {} #scene object handles (eye hooks, thread), see get_object_transform

    def connect(self, timeout = 10.0):
        self.client.connect() #Connects to ambf

        for arm_id, object_name in self.arm_object_names.items(): #Iterates through both Psms and 

            deadline = time.monotonic() + timeout

            handle = None

            while time.monotonic() < deadline:
                handle = self.client.get_obj_handle(object_name) #Sets the handle variable to the object handle of the psm
               
                if handle is not None: #if arm is successfully found break
                    break

                time.sleep(0.2)

            handle = self.client.get_obj_handle(object_name) #Try to get the handle one more time after the timeout

            if handle is None:
                raise RuntimeError( f"could not connect to {arm_id}")
            
            self.arms[arm_id] = handle #sets the key "psmX" to the object handle in the arms dictionary

            missing = set(AMBF_JOINT_NAMES) - set(self.get_joint_names(arm_id)) #waits for joint data and checks every expected joint exists
            if missing:
                raise RuntimeError(f"{arm_id} is missing joints {sorted(missing)}")
            
            print(f"connected to arm{arm_id}")

    def disconnect(self): #Stops the AMBF client cleanly (without it the process aborts on exit)

        self.client.clean_up()
        self.client.get_ral().shutdown()


    def get_joint_names(self,arm_id, timeout = 10 ): #returns all the joints belonging to a specific arm 

        arm_handle = self.arms[arm_id] #grabs handle for arm

        deadline = time.monotonic() + timeout 

        while time.monotonic() < deadline: #Attempts to grab joint names for at most 10 seconds

            joint_names = arm_handle.get_joint_names()

            if  joint_names:
                break
            time.sleep(0.2) #sleeps .2 seconds and tries again if joint names arent found
               

        if not joint_names: #raises error if names not found
            raise RuntimeError(f"could not find arm: {arm_id} joint names") 

        return joint_names

    def get_joint_positions(self, arm_id): #Returns all joint positions for a given arm 

        arm_handle = self.arms[arm_id] #grabs handle for arm 

        joint_names = AMBF_JOINT_NAMES #fixed order expected by ambf_to_planner_joints

        joint_positions = []

        for joint_name in joint_names: # Iterates through each name, gets its position, and appends it to the joint_positions list 
            position = arm_handle.get_joint_pos(joint_name)
            joint_positions.append(position)

        joint_positions_array = np.array(joint_positions)

        return joint_positions_array

    def set_joint_positions(self, arm_id, positions): #Takes in arm is and a list of joint positions corresponding to the joints in this order: ['baselink-yawlink', 'maininsertionlink-toolrolllink', 'pitchendlink-maininsertionlink', 'toolpitchlink-toolgripper1link', 'toolpitchlink-toolgripper2link', 'toolrolllink-toolpitchlink', 'yawlink-pitchbacklink'] and actuates teh joints to those positions
        
        arm_handle = self.arms[arm_id] #grabs handle for arm 

        joint_names = AMBF_JOINT_NAMES #fixed order expected by planner_to_ambf_joints

        if len(positions) != len(joint_names): #Ensures right number of positions are passed 
            raise ValueError(f"incorrect number of positions passed")
        i = 0
        
        for joint_name in joint_names: #Iterates through joint names and commands it to its corresponding position passed  in the function parameter

            arm_handle.set_joint_pos(joint_name, positions[i])

            i+=1

    def get_link_pose(self, arm_id, link_name): #takes in an arm id and a link name and returns its pose in world frame 
        
        link_handle = self.client.get_obj_handle(f"{arm_id}/{link_name}")
        if not link_handle:
            raise RuntimeError(f"{link_name} handle cannot be found")
        
        pos =  link_handle.get_pos()

        position = np.array([pos.x, pos.y, pos.z])

        rot = link_handle.get_rot()

        orientation = np.array([rot.x, rot.y, rot.z, rot.w])


        return position, orientation#Orientation is in quaternion form
    

    def get_object_transform(self, object_name, timeout=5.0): # Returns the 4x4 object-to-world transform of a scene object, e.g. "task1/Eye Hook"

        object_name = object_name.replace(" ", "") #AMBF publishes body names without spaces

        if not object_name.startswith("/"): #full name: AMBF matches partial names as substrings, so "task1/EyeHook" also matches EyeHook2/3
            object_name = "/ambf/env/" + object_name

        if object_name not in self.object_handles:

            deadline = time.monotonic() + timeout
            handle = self.client.get_obj_handle(object_name)

            while handle is None and time.monotonic() < deadline:
                time.sleep(0.2)
                handle = self.client.get_obj_handle(object_name)

            if handle is None:
                raise RuntimeError(f"could not find object {object_name}")

            time.sleep(0.5) #the simulator only starts publishing the pose once the handle is requested

            self.object_handles[object_name] = handle

        handle = self.object_handles[object_name]

        pos = handle.get_pos()
        rot = handle.get_rot()

        rotation_matrix = quaternion_to_rotation_matrix(np.array([rot.x, rot.y, rot.z, rot.w]))

        return create_homogeneous_transformation_matrix(np.array([pos.x, pos.y, pos.z]), rotation_matrix)


    def get_link_transform(self, arm_id, linkname):# Returns the 4x4 homogeneous transformation matrix from the specified link frame to the world frame.

        link_pos, link_rot = self.get_link_pose(arm_id,linkname)

        rot_matrix = quaternion_to_rotation_matrix(link_rot)

        transformation_matrix = create_homogeneous_transformation_matrix(link_pos,rot_matrix)
        
        return transformation_matrix

    def world_to_base(self,arm_id, T_goal_to_world): #Takes in a Transformation from goal to world ( given by task planner) and changes it to goal to robot base frame
    
        T_base_to_world = self.get_link_transform(arm_id, "baselink")
        
        T_world_to_base = np.linalg.inv(T_base_to_world)

        T_goal_to_base = T_world_to_base @ T_goal_to_world

        return T_goal_to_base

    def base_to_world(self, arm_id, T_goal_to_base): #Takes in a Transformation from goal to base and changes it to goal to world

        T_base_to_world = self.get_link_transform(arm_id, "baselink")

        T_goal_to_world = T_base_to_world @ T_goal_to_base

        return T_goal_to_world

    def ambf_to_planner_joints(self, q_ambf):  # Converts AMBF's seven joint positions into the motion planner's six joint positions.

        if len(q_ambf) != 7:
            raise ValueError ("incorrect number of joint parameters")
        yaw = q_ambf[0]
        roll = q_ambf[1]
        insertion = q_ambf[2]
        gripper_1 = q_ambf[3]
        gripper_2 = q_ambf[4]
        wrist_pitch = q_ambf[5]
        pitch = q_ambf[6]

        wrist_yaw = (gripper_1 - gripper_2)/2

        q_mp = np.array([yaw, pitch, insertion, roll, wrist_pitch, wrist_yaw])

        return q_mp

    def planner_to_ambf_joints(self, q_mp, jaw_angle=0.0):# Converts the motion planner's six joint positions into AMBF's seven joint positions, jaws opened by jaw_angle (0 = closed).

        if len(q_mp) != 6:
            raise ValueError("Incorrect number of joint parameters")

        yaw = q_mp[0]
        pitch = q_mp[1]
        insertion = q_mp[2]
        roll = q_mp[3]
        wrist_pitch = q_mp[4]
        wrist_yaw = q_mp[5]

        # gripper2's joint axis is flipped in AMBF, so g1 = w, g2 = -w is closed jaws yawed by w; each jaw then opens by half the jaw angle.
        # Near the wrist yaw limits a full opening would push one gripper past its AMBF limit, so open only as far as both can go.
        jaw_angle = max(0.0, min(jaw_angle, 2 * (GRIPPER_LIMIT - abs(wrist_yaw))))

        gripper_1 = wrist_yaw + jaw_angle / 2
        gripper_2 = -wrist_yaw + jaw_angle / 2

        q_ambf = np.array([yaw, roll, insertion, gripper_1,
                        gripper_2, wrist_pitch, pitch])

        return q_ambf

    def get_planner_joint_positions(self, arm_id): # Retrieves the robot's current joint positions in planner order.

        joint_positions_in_ambf = self.get_joint_positions(arm_id)

        joint_positions_in_mp = self.ambf_to_planner_joints(joint_positions_in_ambf)

        return joint_positions_in_mp

    def set_planner_joint_positions(self, arm_id, q_mp): #Sets joint positions for an arm in mp format

        mp_joints_in_ambf = self.planner_to_ambf_joints(q_mp, self.jaw_angles[arm_id])

        self.set_joint_positions(arm_id, mp_joints_in_ambf)

    def set_jaw_angle(self, arm_id, jaw_angle): #Opens (jaw_angle > 0) or closes (0) an arm's jaws without moving the other joints

        self.jaw_angles[arm_id] = jaw_angle

        self.set_planner_joint_positions(arm_id, self.get_planner_joint_positions(arm_id))

        



        




