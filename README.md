# SO-101 Pick

The previous experiment drove the same pick-and-place task with MolmoAct-2 coarse-to-fine control. It is preserved in [baseline/](baseline/README.md), including the original demo, the observed grasp failure that motivated the handoff, research references, and a guided setup/run path.

This repository is a continuous experiment: every new approach, whether hand-written code or a learned model, gets its own attempt at the same pick-and-place task, building on what the earlier attempts showed.

A two-camera experiment in picking up 25 mm cubes and dropping them in a gray bowl. The overhead camera locates the cube and bowl. The wrist camera aligns the jaws and verifies the lift. LeRobot moves the arm using joint targets calculated from the SO-101 model.

**Live result.** The arm picked the selected cube from four on the mat and dropped it in the bowl. The other three stayed in place. The grasp started working when the jaws lowered far enough to surround the cube.

## Run

From this repo, with the calibrated follower powered and holding steady:

```bash
~/miniforge3/envs/lerobot/bin/python robot_cli.py
```

- `scan` lists cubes and their pickup status.
- `pick` picks one cube and folds the arm after a verified drop. Use `pick 2` to select cube 2.
- `rest` folds the arm. `quit` exits the CLI.
- `wake` enables torque in place wherever the arm rests.
- `release` turns torque off on every joint (support the arm first).

**Shutdown.** Run `rest`, support the arm, then run `release`. `quit` leaves motor torque unchanged.

Bench calibration is in `.cache/robot-cli/`. Run images are saved in `outputs/robot-cli/`.
