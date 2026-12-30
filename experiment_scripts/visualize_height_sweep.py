"""Animate forward or inverse reachability height slices in PyBullet."""

import argparse
from pathlib import Path
import time

import numpy as np
import pybullet as p

from rm4d import ReachabilityMap4D
from third_party.rm4d.rm4d.robots import Simulator, WX250S

from third_party.rm4d.experiment_scripts.exp_utils import robot_types


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, help='Path to rmap.npy; default: latest checkpoint for --robot.')
    parser.add_argument('--robot', choices=robot_types, default='franka')
    parser.add_argument('--mode', choices=('forward', 'inverse'), default='forward',
                        help='Show reachable TCP positions (default), or feasible base positions.')
    parser.add_argument('--interval', type=float, default=1.0, help='Seconds per height layer (default: 1).')
    parser.add_argument('--x', type=float, default=0.5, help='Inverse mode: target TCP x in metres.')
    parser.add_argument('--y', type=float, default=0.0, help='Inverse mode: target TCP y in metres.')
    parser.add_argument('--theta', type=float, default=180.0, help='Approach tilt from +z in degrees; 180 points down.')
    parser.add_argument('--azimuth', type=float, default=0.0, help='Approach azimuth in degrees.')
    parser.add_argument('--z-min', type=float, help='Minimum displayed TCP height in metres.')
    parser.add_argument('--z-max', type=float, help='Maximum displayed TCP height in metres.')
    parser.add_argument('--show-unsampled', action='store_true', help='Draw unobserved cells in gray.')
    parser.add_argument('--coverage', action='store_true',
                        help='Forward mode: color each position by its fraction of occupied approach directions.')
    parser.add_argument('--cycles', type=int, default=0, help='Number of sweeps; 0 repeats until Q or window close.')
    parser.add_argument('--headless', action='store_true', help='Check the sweep without a GUI; defaults to one cycle.')
    args = parser.parse_args()
    if not np.isfinite(args.interval) or args.interval <= 0:
        parser.error('--interval must be finite and positive')
    if not np.isfinite(args.theta) or not 0 <= args.theta <= 180:
        parser.error('--theta must be between 0 and 180 degrees')
    for name in ('x', 'y', 'azimuth', 'z_min', 'z_max'):
        value = getattr(args, name)
        if value is not None and not np.isfinite(value):
            parser.error(f'--{name.replace("_", "-")} must be finite')
    if args.cycles < 0:
        parser.error('--cycles must be nonnegative')
    if args.coverage and args.mode != 'forward':
        parser.error('--coverage requires forward mode')
    if args.headless and args.cycles == 0:
        args.cycles = 1
    return args


def latest_map(robot):
    directory = Path(__file__).resolve().parent / 'data' / f'rm4d_{robot}_joint_42'
    checkpoints = [path for path in directory.glob('*/rmap.npy') if path.parent.name.isdigit()]
    if not checkpoints:
        raise FileNotFoundError(f'No map checkpoints in {directory}; specify --map /path/to/rmap.npy')
    return max(checkpoints, key=lambda path: int(path.parent.name))


def target_pose(x, y, theta, azimuth):
    theta, azimuth = np.deg2rad([theta, azimuth])
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(azimuth), np.sin(azimuth)
    pose = np.eye(4)
    pose[:3, :3] = [[ca * ct, -sa, ca * st],
                       [sa * ct, ca, sa * st],
                       [-st, 0, ct]]
    pose[:2, 3] = [x, y]
    return pose


def layer_points(rmap, pose, mode):
    scored_points = rmap.get_base_positions(pose, as_3d=True)
    points = scored_points[:, :3].copy()
    occupied = scored_points[:, 3] > 0
    if mode == 'forward':
        # At fixed orientation, p_xy = -R(psi) @ [x*, y*] for a base at xy=0.
        # get_base_positions() supplies R(psi) @ [x*, y*] + target_xy.
        points[:, :2] = pose[:2, 3] - points[:, :2]
        points[:, 2] = pose[2, 3]
    else:
        points[:, 2] = 0.015  # Lift base candidates above the reference plane for visibility.
    return points, occupied


def coverage_queries(rmap):
    """Map each XY centre and approach azimuth to a canonical XY index."""
    xy_min = rmap.xy_limits[0]
    centres = xy_min + (np.arange(rmap.n_bins_xy) + 0.5) * rmap.voxel_res
    x, y = (axis.ravel() for axis in np.meshgrid(centres, centres, indexing='ij'))
    azimuth = (np.arange(2 * rmap.n_bins_theta) + 0.5) * rmap.theta_res
    cos, sin = np.cos(azimuth), np.sin(azimuth)
    x_star = -x[:, None] * cos - y[:, None] * sin
    y_star = x[:, None] * sin - y[:, None] * cos
    ix = np.floor((x_star - xy_min) / rmap.voxel_res).astype(int)
    iy = np.floor((y_star - xy_min) / rmap.voxel_res).astype(int)
    valid = (ix >= 0) & (ix < rmap.n_bins_xy) & (iy >= 0) & (iy < rmap.n_bins_xy)
    # Use safe indices for gathering. Out-of-grid directions count as unobserved.
    return np.column_stack((x, y, np.zeros_like(x))), np.where(valid, ix, 0), np.where(valid, iy, 0), valid


def coverage_layer(rmap, height, queries):
    points, ix, iy, valid = queries
    points = points.copy()
    points[:, 2] = height
    z_idx = rmap.get_z_index(height)
    occupied = rmap.map[z_idx][:, ix, iy] & valid
    return points, occupied.mean(axis=(0, 2))


def draw_layer(client, points, scores, pose, marker, label, map_origin, show_unsampled):
    points = points + map_origin
    occupied = scores > 0
    client.removeAllUserDebugItems()
    if show_unsampled and np.any(~occupied):
        empty_points = points[~occupied].tolist()
        client.addUserDebugPoints(empty_points, [[0.55, 0.55, 0.55]] * len(empty_points), pointSize=3)
    if np.any(occupied):
        occupied_points = points[occupied].tolist()
        low_color = np.array([1.0, 0.56, 0.04])
        high_color = np.array([0.1, 0.9, 0.2])
        colors = low_color + scores[occupied, None] * (high_color - low_color)
        client.addUserDebugPoints(occupied_points, colors.tolist(), pointSize=6)
    pos, quat = Simulator.tf_to_pos_quat(pose)
    pos = pos + map_origin
    if marker is not None:
        client.resetBasePositionAndOrientation(marker, pos, quat)
        for axis, color in enumerate(([1, 0, 0], [0, 1, 0], [0, 0, 1])):
            tip = pos + 0.15 * pose[:3, axis]
            client.addUserDebugLine(pos, tip.tolist(), color, lineWidth=3)
    client.addUserDebugText(label, [pos[0], pos[1], pos[2] + 0.2], textColorRGB=[0, 0, 0], textSize=1.3)
    print(label, flush=True)


def main(args):
    map_path = args.map if args.map is not None else latest_map(args.robot)
    rmap = ReachabilityMap4D.from_file(str(map_path))
    # Bin centres avoid the excluded upper map boundary and show every stored height layer.
    heights = rmap.z_limits[0] + (np.arange(rmap.n_bins_z) + 0.5) * rmap.voxel_res
    if args.z_min is not None:
        heights = heights[heights >= args.z_min]
    if args.z_max is not None:
        heights = heights[heights <= args.z_max]
    if not len(heights):
        raise ValueError('The selected height range contains no map bin centres.')

    x, y = (args.x, args.y) if args.mode == 'inverse' else (0.0, 0.0)
    pose = target_pose(x, y, args.theta, args.azimuth)
    queries = coverage_queries(rmap) if args.coverage else None
    sim = Simulator(with_gui=not args.headless)
    client = sim.bullet_client
    try:
        robot = robot_types[args.robot](sim)
        map_origin = np.zeros(3)
        camera_distance, camera_z = 2.6, 0.4
        if isinstance(robot, WX250S):
            # The WX250s map is mount-relative and includes points below the mount.
            map_origin = np.asarray(robot.base_pos)
            client.removeBody(sim.plane_id)
            camera_distance, camera_z = 1.8, map_origin[2] + (heights[0] + heights[-1]) / 2
            print('Heights are relative to the WX250s arm mounting frame.')
        if not args.headless:
            client.resetDebugVisualizerCamera(camera_distance, 45, -35, [x, y, camera_z])
        marker = None
        if not args.coverage:
            shape = client.createVisualShape(p.GEOM_SPHERE, radius=0.025, rgbaColor=[1, 0.3, 0, 1])
            marker = client.createMultiBody(baseMass=0, baseVisualShapeIndex=shape)
        if args.coverage:
            print('Orange to green: fewer to more occupied approach directions per position.')
        elif args.mode == 'forward':
            print('Green points: occupied TCP cells at the current height and approach tilt.')
            print('Orange marker and axes: reference orientation at the height slice centre.')
        else:
            base = 'arm mount' if isinstance(robot, WX250S) else 'base'
            print(f'Green points: feasible {base} positions. Orange marker: target TCP.')
        if args.show_unsampled:
            print('Gray points: cells with no accepted sample.')
        print('The robot stays at its reference base pose; it does not execute IK or a trajectory.')
        print('SPACE: pause/resume | Q or ESC: quit | heights repeat from low to high')

        def show_layer(layer):
            pose[2, 3] = heights[layer]
            if args.coverage:
                points, scores = coverage_layer(rmap, heights[layer], queries)
                detail = f'max direction coverage: {scores.max():.1%}'
            else:
                points, scores = layer_points(rmap, pose, args.mode)
                detail = f'tilt: {args.theta:g} deg'
            label = (f'TCP z={heights[layer]:.3f} m | {layer + 1}/{len(heights)} | '
                     f'{np.count_nonzero(scores)}/{len(scores)} occupied | {detail}')
            draw_layer(client, points, scores, pose, marker, label, map_origin, args.show_unsampled)

        layer, completed, paused = 0, 0, False
        show_layer(layer)
        next_update = time.monotonic() + args.interval
        while client.isConnected():
            events = client.getKeyboardEvents()
            if any(events.get(key, 0) & p.KEY_WAS_TRIGGERED for key in (ord('q'), ord('Q'), 27)):
                break
            if events.get(ord(' '), 0) & p.KEY_WAS_TRIGGERED:
                paused = not paused
                print('Paused' if paused else 'Playing', flush=True)
                next_update = time.monotonic() + args.interval
            if not paused and time.monotonic() >= next_update:
                layer += 1
                if layer == len(heights):
                    completed += 1
                    if args.cycles and completed >= args.cycles:
                        break
                    layer = 0
                show_layer(layer)
                next_update = time.monotonic() + args.interval
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    except p.error:
        # Closing the GUI can disconnect Bullet between the connection check and a drawing call.
        if client.isConnected():
            raise
    finally:
        if client.isConnected():
            sim.disconnect()


if __name__ == '__main__':
    main(parse_args())
