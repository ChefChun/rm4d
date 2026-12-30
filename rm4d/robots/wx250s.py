from itertools import combinations

import numpy as np

from .assets import WX250S_URDF
from .base import RobotBase


class WX250S(RobotBase):
    """LoCoBot's arm and gripper, with FK and IK in the arm-base frame."""

    arm_joint_names = ('waist', 'shoulder', 'elbow', 'forearm_roll', 'wrist_angle', 'wrist_rotate')
    end_effector_name = 'locobot/rm4d_tcp_link'

    def __init__(self, simulator, base_pos=None, base_orn=None):
        super().__init__(simulator, base_pos, base_orn)
        client = self.sim.bullet_client
        self._robot_id = client.loadURDF(WX250S_URDF, self.base_pos, self.base_orn, useFixedBase=True)
        self._arm_from_world = client.invertTransform(self.base_pos, self.base_orn)

        joint_info = [client.getJointInfo(self.robot_id, i) for i in range(client.getNumJoints(self.robot_id))]
        joint_ids = {info[1].decode(): info[0] for info in joint_info}
        self._arm_joint_ids = [joint_ids[name] for name in self.arm_joint_names]
        self._end_effector_link_id = next(info[0] for info in joint_info if info[12].decode() == self.end_effector_name)
        self._joint_limits = np.array([joint_info[i][8:10] for i in self.arm_joint_ids])

        # Keep the fingers open and leave their actuator at its neutral angle.
        for name, value in (('gripper', 0.0), ('left_finger', 0.037), ('right_finger', -0.037)):
            client.resetJointState(self.robot_id, joint_ids[name], value)
        self.reset_joint_pos([0.0, -0.75, 1.396263, 0.0, 0.5, 0.0])

        # PyBullet's IK result indexes movable joints by DOF order, skipping fixed links.
        movable = sorted((info for info in joint_info if info[3] >= 0), key=lambda info: info[3])
        dof_index = {info[0]: i for i, info in enumerate(movable)}
        self._arm_dof_indices = [dof_index[joint] for joint in self.arm_joint_ids]
        self._collision_pairs = self._get_collision_pairs(joint_info)

    @property
    def range_radius(self):
        return 0.75

    @property
    def range_z(self):
        return 0.85

    @property
    def z_limits(self):
        # The isolated arm can reach below its mounting plane.
        return [-0.75, self.range_z]

    @property
    def robot_id(self):
        return self._robot_id

    @property
    def arm_joint_ids(self):
        return self._arm_joint_ids

    @property
    def joint_limits(self):
        return self._joint_limits

    @property
    def end_effector_link_id(self):
        return self._end_effector_link_id

    def forward_kinematics(self, joint_pos=None):
        if joint_pos is not None:
            self.reset_joint_pos(joint_pos)
        client = self.sim.bullet_client
        state = client.getLinkState(self.robot_id, self.end_effector_link_id, computeForwardKinematics=True)
        # Use the URDF link frame rather than Bullet's inertial frame.
        return client.multiplyTransforms(*self._arm_from_world, state[4], state[5])

    def _do_inverse_kinematics(self, pos, quat, start_q, rest_q, n_iterations, threshold):
        self.reset_joint_pos(start_q)
        client = self.sim.bullet_client
        pos, quat = client.multiplyTransforms(self.base_pos, self.base_orn, pos, quat)
        result = client.calculateInverseKinematics(
            self.robot_id, self.end_effector_link_id, pos, quat,
            maxNumIterations=n_iterations, residualThreshold=threshold,
        )
        return np.clip(np.asarray(result)[self._arm_dof_indices], *self.joint_limits.T)

    def _get_collision_pairs(self, joint_info):
        # Treat fixed links and the held gripper as rigid groups. Neighboring
        # groups share a joint housing, so their intended contact is ignored.
        groups = {-1: -1}
        adjacent = set()
        for info in joint_info:
            link, parent = info[0], info[16]
            groups[link] = groups[parent]
            if link in self.arm_joint_ids:
                groups[link] = link
                adjacent.add(frozenset((groups[parent], link)))

        client = self.sim.bullet_client
        collidable = [link for link in groups if client.getCollisionShapeData(self.robot_id, link)]
        return [(a, b) for a, b in combinations(collidable, 2)
                if groups[a] != groups[b] and frozenset((groups[a], groups[b])) not in adjacent]

    def in_self_collision(self):
        return any(self.sim.links_in_collision(self.robot_id, a, self.robot_id, b)
                   for a, b in self._collision_pairs)

    def in_collision_with_plane(self):
        # The simulator plane has no physical meaning at the isolated mount.
        return False
