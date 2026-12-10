'Tests for motion_planning that need no simulator. Run from the repo root: python3 -m pytest tests'

import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("ompl") # motion_planning imports OMPL throughout

try:
    import ambf_client  # noqa: F401
except ImportError: # only RobotInterface.__init__ uses it; the tests use fake robots
    sys.modules["ambf_client"] = types.SimpleNamespace(Client=object)

from motion_planning.collision_checker import CollisionChecker
from motion_planning.configuration_space import ConfigurationSpace
from motion_planning.inverse_kinematics import InverseKinematics, AMBF_INSERTION_OFFSET
from motion_planning.motion_planner import MotionPlanner
from motion_planning.robot_interface import RobotInterface, AMBF_JOINT_NAMES
from motion_planning.trajectory_executor import TrajectoryExecutor


class FakeRobot: # stands in for RobotInterface: arms follow commands instantly

    def __init__(self, other_arm_offset=(1.0, 0.0, 0.0)):
        self.T = {"psm1": np.eye(4), "psm2": np.eye(4)}
        self.T["psm2"][:3, 3] = other_arm_offset
        self.q = {arm: np.array([0.0, 0.0, 0.1, 0.0, 0.0, 0.0]) for arm in self.T}

    def get_link_transform(self, arm_id, link_name):
        return self.T[arm_id]

    def get_planner_joint_positions(self, arm_id):
        return self.q[arm_id].copy()

    def set_planner_joint_positions(self, arm_id, q_mp):
        self.q[arm_id] = np.array(q_mp, dtype=float)


def random_configs(n, seed=0):
    cs = ConfigurationSpace()
    return np.random.default_rng(seed).uniform(cs.lower_bounds, cs.upper_bounds, (n, 6))


def test_joint_conversion_round_trip():
    robot = object.__new__(RobotInterface) # skips connecting to AMBF
    for q in random_configs(20):
        for jaw in [0.0, 0.5]:
            assert np.allclose(robot.ambf_to_planner_joints(robot.planner_to_ambf_joints(q, jaw)), q)


def test_joint_order_does_not_depend_on_ambf():
    class Handle:
        def __init__(self):
            self.joints = {name: 0.0 for name in reversed(AMBF_JOINT_NAMES)}
        def get_joint_names(self):
            return list(self.joints)
        def set_joint_pos(self, name, value):
            self.joints[name] = value
        def get_joint_pos(self, name):
            return self.joints[name]

    robot = object.__new__(RobotInterface)
    robot.arms = {"psm1": Handle()}
    robot.jaw_angles = {"psm1": 0.3}
    q = np.array([0.1, -0.2, 0.12, 0.5, 0.3, -0.4])
    robot.set_planner_joint_positions("psm1", q)
    assert np.allclose(robot.get_planner_joint_positions("psm1"), q)
    assert robot.arms["psm1"].joints["yawlink-pitchbacklink"] == pytest.approx(-0.2) # pitch


def test_bounds():
    cs = ConfigurationSpace()
    assert cs.is_within_bounds(cs.lower_bounds) and cs.is_within_bounds(cs.upper_bounds)
    assert not cs.is_within_bounds(cs.upper_bounds + [0, 0, 0.01, 0, 0, 0])
    with pytest.raises(ValueError):
        cs.is_within_bounds([0.0] * 5)


def test_ik_round_trip():
    robot = FakeRobot()
    robot.T["psm1"][:3, 3] = [0.1, -0.2, 0.5]
    ik = InverseKinematics(robot)
    rng = np.random.default_rng(1)
    solved = 0
    for _ in range(20):
        q = rng.uniform(ik.limits[:, 0], ik.limits[:, 1])
        q[2] = rng.uniform(0.08, 0.2)
        tip, axis = ik.model.tip_and_axis(q)
        target = tip + robot.T["psm1"][:3, 3]
        q_ik = ik.solve("psm1", target, axis, q_seed=q)
        if q_ik is None:
            continue
        q_model = q_ik.copy()
        q_model[2] -= AMBF_INSERTION_OFFSET
        assert np.linalg.norm(ik.model.tip_and_axis(q_model)[0] + robot.T["psm1"][:3, 3] - target) < 1e-3
        solved += 1
    assert solved >= 18


def test_collision_checker():
    q = np.array([0.0, 0.0, 0.1, 0.0, 0.0, 0.0])
    assert CollisionChecker(FakeRobot((1.0, 0, 0)), "psm1", "psm2").is_collision_free(q)
    assert not CollisionChecker(FakeRobot((0.0, 0, 0)), "psm1", "psm2").is_collision_free(q) # arms on top of each other
    with_table = CollisionChecker(FakeRobot((1.0, 0, 0)), "psm1", "psm2", table_z=-0.15)
    assert not with_table.is_collision_free([0.0, 0.0, 0.24, 0.0, 0.0, 0.0])


def test_planner():
    planner = MotionPlanner()
    for q_start, q_goal in random_configs(6, seed=2).reshape(3, 2, 6):
        path = planner.plan_joint_path(q_start, q_goal, timeout=2.0)
        assert path is not None
        assert np.allclose(path[0], q_start) and np.allclose(path[-1], q_goal)
        assert all(planner.configSpace.is_within_bounds(q) for q in path)

    assert planner.plan_joint_path(q_start, q_goal, is_collision_free=lambda q: False) is None


def test_planner_avoids_other_arm():
    robot = FakeRobot()
    robot.T["psm2"][:3, :3] = np.diag([-1.0, -1.0, 1.0]) # facing psm1, 25 cm away
    robot.T["psm2"][:3, 3] = [0.0, 0.25, 0.0]
    robot.q["psm2"] = np.array([0.0, 0.0, 0.15, 0.0, 0.0, 0.0])
    checker = CollisionChecker(robot, "psm1", "psm2")

    free = [q for q in random_configs(400, seed=3) if checker.is_collision_free(q)]
    for q_start, q_goal in zip(free[::2], free[1::2]):
        if not all(checker.is_collision_free(q_start + (q_goal - q_start) * s) for s in np.linspace(0, 1, 100)):
            break # a pair whose straight line is blocked
    else:
        pytest.fail("no blocked start/goal pair found")

    path = MotionPlanner().plan_joint_path(q_start, q_goal, checker.is_collision_free, timeout=10.0)
    assert path is not None
    dense = [a + (b - a) * s for a, b in zip(path[:-1], path[1:]) for s in np.linspace(0, 1, 50)]
    assert all(checker.is_collision_free(q) for q in dense[::5]) # edges are checked by OMPL at a finer step than this


def test_executor(monkeypatch):
    import motion_planning.trajectory_executor as trajectory_executor
    monkeypatch.setattr(trajectory_executor.time, "sleep", lambda seconds: None)

    path = np.array([[0, 0, 0.1, 0, 0, 0], [0.1, 0.05, 0.12, 0.2, 0, 0], [0.1, 0.05, 0.12, 0.2, 0.1, -0.1]])
    robot = FakeRobot()
    robot.q["psm1"] = path[0].copy()
    commands = []
    robot.set_planner_joint_positions = lambda arm, q: (commands.append(np.array(q)), robot.q.__setitem__(arm, np.array(q)))

    executor = TrajectoryExecutor(robot)
    assert executor.execute_path("psm1", path)
    steps = np.abs(np.diff(np.vstack([path[:1], commands]), axis=0))
    assert np.all(steps <= executor.max_velocity * executor.dt + 1e-12)
    assert np.allclose(commands[-1], path[-1])

    robot.q["psm1"] = path[1].copy() # not where the path starts
    assert not executor.execute_path("psm1", path)
