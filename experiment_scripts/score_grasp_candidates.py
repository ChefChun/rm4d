"""Score the same base and grasp candidates with forward and inverse RM4D queries."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from rm4d import ReachabilityMap4D, count_grasps_forward, count_grasps_inverse


def demo_poses():
    """Mount poses on a small XY grid and 12 synthetic world-frame TCP targets."""
    xy_grid = np.linspace(-0.2, 0.2, 5)
    x, y = np.meshgrid(xy_grid, xy_grid, indexing='ij')
    bases = np.repeat(np.eye(4)[None], x.size, axis=0)
    bases[:, 0, 3], bases[:, 1, 3] = x.ravel(), y.ravel()

    heights = [0.12, 0.24, 0.36]
    tilts = [85, 115, 150, 178]
    grasps = np.repeat(np.eye(4)[None], len(heights) * len(tilts), axis=0)
    grasps[:, :3, :3] = Rotation.from_euler('y', np.tile(tilts, len(heights)), degrees=True).as_matrix()
    grasps[:, 0, 3] = 0.42
    grasps[:, 2, 3] = np.repeat(heights, len(tilts))
    return bases, grasps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('map', type=Path, help='Path to rmap.npy.')
    parser.add_argument('--bases', type=Path, help='NumPy file of world-from-map-base matrices, shape (N, 4, 4).')
    parser.add_argument('--grasps', type=Path, help='NumPy file of world-from-map-TCP matrices, shape (M, 4, 4).')
    parser.add_argument('--demo', action='store_true', help='Use a small set of synthetic base and TCP poses.')
    parser.add_argument('--output', type=Path, help='Save per-base counts, fractions and coordinates as CSV.')
    args = parser.parse_args()
    if args.demo:
        if args.bases is not None or args.grasps is not None:
            parser.error('--demo cannot be combined with --bases or --grasps')
        bases, grasps = demo_poses()
    else:
        if args.bases is None or args.grasps is None:
            parser.error('pass both --bases and --grasps, or use --demo')
        bases = np.load(args.bases, allow_pickle=False)
        grasps = np.load(args.grasps, allow_pickle=False)
    if len(bases) == 0 or len(grasps) == 0:
        parser.error('provide at least one base pose and one grasp')

    rmap = ReachabilityMap4D.from_file(args.map)
    forward = count_grasps_forward(rmap, bases, grasps)
    inverse = count_grasps_inverse(rmap, bases, grasps)
    if not np.array_equal(forward, inverse):
        raise RuntimeError('Forward and inverse counts differ for the supplied poses.')

    best = int(np.argmax(forward))
    print(f'Forward and inverse agree for {len(bases)} bases and {len(grasps)} grasp candidates.')
    print(f'Best base #{best} at {bases[best, :3, 3]} can reach {forward[best]}/{len(grasps)} candidates.')
    if args.output is not None:
        with args.output.open('w', newline='') as out:
            writer = csv.writer(out)
            writer.writerow(['base_index', 'x_m', 'y_m', 'z_m', 'forward_count', 'inverse_count',
                             'candidate_count', 'reachable_fraction'])
            for i, xyz in enumerate(bases[:, :3, 3]):
                writer.writerow([i, *xyz, forward[i], inverse[i], len(grasps), forward[i] / len(grasps)])
        print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
