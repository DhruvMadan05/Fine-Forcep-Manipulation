from dataclasses import dataclass
import numpy as np

'''
Data structure that acts as tyhe interface between task planner and motion planner
'''
@dataclass
class MotionRequest:

    arm_id: str
    target_position: np.ndarray
    target_orientation: np.ndarray
    motion_type: str
    needle_id: str | None = None
    frame_id = "world"

@dataclass
class MotionResult:
    success: bool
    joint_path: np.ndarray | None = None
    path_cost: float | None = None
    message: str = "" 
        
