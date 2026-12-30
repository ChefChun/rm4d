# rm4d

This is the implementation of the paper "RM4D: A Combined Reachability and Inverse Reachability Map for Common 6-/7-axis Robot Arms by Dimensionality Reduction to 4D",
which has been presented at ICRA 2025. 
A preprint is available on [arxiv](https://arxiv.org/abs/2410.06968).
Please also check out our [project webpage](https://mrudorfer.github.io/rm4d).

## Abstract

Knowledge of a manipulator's workspace is fundamental for a variety of tasks including robot design, grasp planning and robot base placement.
Consequently, workspace representations are well studied in robotics.
Two important representations are reachability maps and inverse reachability maps.
The former predicts whether a given end-effector pose is reachable from where the robot currently is, and the latter suggests suitable base positions for a desired end-effector pose.
Typically, the reachability map is built by discretizing the 6D space containing the robot's workspace and determining, for each cell, whether it is reachable or not.
The reachability map is subsequently inverted to build the inverse map.
This is a cumbersome process which restricts the applications of such maps.
In this work, we exploit commonalities of existing six and seven axis robot arms to reduce the dimension of the discretization from 6D to 4D.
We propose Reachability Map 4D (RM4D), a map that only requires a single 4D data structure for both forward and inverse queries.
This gives a much more compact map that can be constructed by an order of magnitude faster than existing maps, with no inversion overheads and no loss in accuracy.
Our experiments showcase the usefulness of RM4D for grasp planning with a mobile manipulator.

Using RM4D as forward map, we can visualize the reachable workspace:

<img src="media/forward_map.gif" width="400" alt="RM4D as forward map"/>

Using RM4D as inverse map, we can visualize suitable base positions. 
E.g. for a given end-effector position (aggregated over all possible orientations),
or for a particular pose with orientation.

<img src="media/inverse_map_pos.gif" width="400" alt="RM4D as inverse map"/>
<img src="media/inverse_map_rot.gif" width="400" alt="RM4D as inverse map"/>

## Installation

The `RM4D` package can be installed as follows:

```
git clone git@github.com:mrudorfer/rm4d.git
cd rm4d/
conda env create -n rm4d -f environment.yml
conda activate rm4d
```

This also allows to run all the experiment scripts, except the two scripts for
the base position example:
- `create_base_position_scenario.py`
- `find_base_position_example.py`

To run these, we need to additionally install the [BURG Toolkit](https://mrudorfer.github.io/burg-toolkit/)
for scene/object handling and grasp sampling. This can be done as follows:
```
pip install git+https://github.com/mrudorfer/burg-toolkit@dev
```

## Usage

All experiment scripts are provided in the `experiment_scripts` folder.
The experiment data will be stored in `experiment_scripts/data`.

First, RM4D needs to be constructed by sampling robot configurations:
```commandline
python create_map.py -r franka
```
Per default, we create RM4D with 10M samples and save a checkpoint every 1M samples.

To build a map for the WX250s arm extracted from the Kobuki LoCoBot, run from `experiment_scripts`:
```commandline
PYTHONPATH=.. python create_map.py -r wx250s -n 100000 -e 100000
```
The map uses `locobot/arm_base_link` as its reference and `locobot/rm4d_tcp_link` as its TCP.
The TCP shares the origin of `locobot/ee_gripper_link` and has its +Z along the gripper's +X.
For a target in `base_footprint`, first apply the inverse of the arm mounting transform, then convert the local TCP axes.
In the bundled Kobuki model the arm mounting transform is a translation of `(0.097277, 0, 0.10795)` metres.
Sampling holds the gripper open and checks arm self-collision. Verify candidate poses against the assembled LoCoBot and its surroundings before using them for planning.

To visualize successive height slices in a PyBullet window, run from `experiment_scripts`:
```commandline
python visualize_height_sweep.py
```
This loads the latest Franka checkpoint and shows reachable TCP positions from low to high,
with a fixed approach direction (downward by default). Press Space to pause/resume or Q to quit.
Use `--interval 2` to slow playback, `--theta 90` for a horizontal approach,
or `--z-min 0.3 --z-max 1.0` to restrict the height range.
For feasible base positions at each target height, use `--mode inverse --x 0.5 --y 0`.
Use `--map /path/to/rmap.npy` and `--robot ur5e` to select another map and robot.
For the extracted WX250s arm, run `PYTHONPATH=.. python visualize_height_sweep.py --robot wx250s`.
WX250s heights are relative to `arm_base_link`, and inverse mode shows arm mounting positions.
In a fixed tilt slice, green cells contain at least one accepted sample.
Use `--coverage` in forward mode to sweep across all tilt bins and azimuths.
Positions with fewer occupied approach directions appear orange and positions with more appear green.
The color represents the fraction of discretized approach directions present in the map at that position.
Add `--show-unsampled` to see unobserved cells in gray.

To score a set of candidate base poses by how many grasps they can reach, run from `experiment_scripts`:
```commandline
PYTHONPATH=.. python score_grasp_candidates.py data/rm4d_wx250s_joint_42/1000000/rmap.npy --demo
```
Replace `--demo` with `--bases bases.npy --grasps grasps.npy` to use your poses, and add
`--output scores.csv` to save each base's counts and reachable fraction. Both input files
contain `(N, 4, 4)` transforms expressed in the same world frame. For the WX250s, the base
matrices describe `arm_base_link` and the grasp matrices describe `rm4d_tcp_link`.
If the input base poses describe `base_footprint`, right-multiply each by the fixed
footprint-to-arm mounting transform. If the target poses describe `ee_gripper_link`,
right-multiply each by the fixed gripper-to-RM4D TCP transform.
Forward counting tests all grasps from each base. Inverse counting adds one vote per grasp
to each reachable base in the same supplied set, which gives the same integer counts.

To evaluate accuracy, we need to build a number of evaluation poses:
```commandline
python eval_poses.py -r franka -n 100000
```
This will sample n poses and use IK to determine whether they are reachable or not.
IK number of trials and threshold can be adjusted.
To reproduce the ablation studies for Franka, we can pass the argument `--degrees {150,160,166,180}`,
which will artificially adjust the joint limits of axes 1 and 7.

Subsequently, we can calculate the accuracy of the map:
```commandline
python calculate_accuracy.py data/rm4d_franka_joint_42 data/eval_poses_franka166_n1000000_t25_i100
```
And with `draw_plots.py` we can create the plots as in the paper.
You may need to adjust the paths in the script itself.
