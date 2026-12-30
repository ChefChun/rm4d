"""Count candidate grasps for an explicit set of base poses."""

import numpy as np


def _pose_array(poses, name):
    poses = np.asarray(poses, dtype=float)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
        raise ValueError(f'{name} must be a finite array of shape (N, 4, 4)')
    return poses


def _reachability_mask(rmap, base_from_tcp):
    """Look up a batch of TCP poses with the map's canonical coordinates."""
    p = base_from_tcp[:, :3, 3]
    approach = base_from_tcp[:, :3, 2]
    theta = np.arccos(np.clip(approach[:, 2], -1, 1))
    psi = np.arctan2(approach[:, 1], approach[:, 0])
    cos, sin = np.cos(psi), np.sin(psi)
    x_star = -cos * p[:, 0] - sin * p[:, 1]
    y_star = sin * p[:, 0] - cos * p[:, 1]

    z = (p[:, 2] - rmap.z_limits[0]) / rmap.voxel_res
    x = (x_star - rmap.xy_limits[0]) / rmap.voxel_res
    y = (y_star - rmap.xy_limits[0]) / rmap.voxel_res
    valid = ((z >= 0) & (z < rmap.n_bins_z)
             & (x >= 0) & (x < rmap.n_bins_xy)
             & (y >= 0) & (y < rmap.n_bins_xy))

    reachable = np.zeros(len(p), dtype=bool)
    # Include the downward endpoint in the last tilt bin.
    theta_idx = np.minimum((theta[valid] / rmap.theta_res).astype(int), rmap.n_bins_theta - 1)
    reachable[valid] = rmap.map[z[valid].astype(int), theta_idx,
                                x[valid].astype(int), y[valid].astype(int)]
    return reachable


def count_grasps_forward(rmap, world_from_base, world_from_tcp):
    """For each base pose, count the world-frame TCP candidates that it can reach.

    Both inputs are (N, 4, 4) arrays. The base and TCP frames must match the map.
    Counts are returned in the order of the supplied base poses.
    """
    bases = _pose_array(world_from_base, 'world_from_base')
    grasps = _pose_array(world_from_tcp, 'world_from_tcp')
    base_from_world = np.linalg.inv(bases)
    return np.array([np.count_nonzero(_reachability_mask(rmap, transform @ grasps))
                     for transform in base_from_world], dtype=np.int64)


def count_grasps_inverse(rmap, world_from_base, world_from_tcp):
    """For each TCP candidate, give one vote to each reachable supplied base pose.

    This is an inverse query restricted to the supplied base poses. It uses
    their original coordinates, so every vote is an integer and no projection
    of canonical cell centres onto a second grid is needed.
    """
    bases = _pose_array(world_from_base, 'world_from_base')
    grasps = _pose_array(world_from_tcp, 'world_from_tcp')
    base_from_world = np.linalg.inv(bases)
    counts = np.zeros(len(bases), dtype=np.int64)
    for grasp in grasps:
        counts += _reachability_mask(rmap, base_from_world @ grasp)
    return counts
