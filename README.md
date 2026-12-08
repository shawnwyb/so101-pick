# SO-101 Pick

A two-camera experiment in picking up 25 mm cubes and dropping them in a gray bowl. The overhead camera locates the cube and bowl. The wrist camera aligns the jaws and verifies the lift. LeRobot moves the arm using joint targets calculated from the SO-101 model.

**Live result.** The arm picked the selected cube from four on the mat and dropped it in the bowl. The other three stayed in place. The grasp started working when the jaws lowered far enough to surround the cube.

## Run

From this repo, with the calibrated follower powered and holding steady:

```bash
~/miniforge3/envs/lerobot/bin/python robot_cli.py
```

- `scan` lists cubes and their pickup status.
- `pick` picks one cube and folds the arm after a verified drop. Use `pick 2` to select cube 2.
- `all` repeats for reachable cubes, then folds the arm.
- `rest` folds the arm. `quit` exits the CLI.
- `wake supported` enables torque and lifts clear from a supported fold.
- `release supported` turns torque off after you support the wrist and forearm.

**Shutdown.** Run `rest`, support the arm, then run `release supported`. `quit` leaves motor torque unchanged.

Bench calibration is in `.cache/robot-cli/`. Run images are saved in `outputs/robot-cli/`. [Earlier experiment](baseline/README.md)
