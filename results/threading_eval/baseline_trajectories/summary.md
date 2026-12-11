## Threading

| perception error | trials | task success (95% CI) | eyes threaded | off-centre mean / max (mm) | worst margin (mm) | jaw tilt to eye axis mean / max (deg) | worst tool-ring clearance at handoff (mm) | worst tool-ring clearance in motion (mm) | time (min) |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 mm, 0 deg | 3 | 0/3 (0–56%) | 4/9 | 0.16 / 0.21 | 4.44 | 20.1 / 20.3 | 2.69 | -1.21 | 6.0 |

Failures:
- trial 1 (0.0 mm, 0 deg): action 17 {'action': 'move-back-receiving', 'parameters': ['psm1', 'needle2']}: Step execution failed or goal was not reached
- trial 2 (0.0 mm, 0 deg): action 1 {'action': 'move-entry', 'parameters': ['psm1', 'needle3']}: No collision-free path for move-entry (psm1)
- trial 3 (0.0 mm, 0 deg): action 15 {'action': 'thread-needle-through', 'parameters': ['psm2', 'psm1', 'needle2']}: Step execution failed or goal was not reached

## Where the time goes (mean per trial)

| planning | ik | command | settle | jaw | other | total |
|---|---|---|---|---|---|---|
| 149 s (41%) | 33 s (9%) | 138 s (38%) | 3 s (1%) | 1 s (0%) | 38 s (10%) | 362 s |

## Executed moves (medians over all trials; jerk and smoothness from the measured tip path)

| action | moves | command (s) | settle (s) | tip path (mm) | path efficiency | peak speed (mm/s) | peak jerk (mm/s^3) | LDLJ | SPARC | commanded peak jerk (mm/s^3) | commanded LDLJ | tip lag RMS / max (mm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| home | 6 | 5.73 | 0.045 | 44.8 | 1.1 | 12 | 690 | -15.5 | -2.08 | 1.57e+03 | -15.7 | 0.75 / 1.58 |
| move-back-pushing | 3 | 3.71 | 0.0871 | 17.5 | 1 | 5.9 | 269 | -11.1 | -2.2 | 940 | -12 | 0.93 / 1.10 |
| move-back-receiving | 3 | 17.7 | 0.0684 | 7.13 | 1.43 | 2.37 | 112 | -15.8 | -2.58 | 101 | -16.5 | 0.24 / 0.28 |
| move-entry | 4 | 34.5 | 0.0652 | 148 | 1.57 | 10.9 | 590 | -18.3 | -2.3 | 1.65e+03 | -18.6 | 0.69 / 1.60 |
| move-exit | 4 | 17.4 | 0.0473 | 89.7 | 1.08 | 7.91 | 526 | -16.9 | -2.28 | 981 | -16.3 | 0.77 / 1.19 |
| push | 4 | 18.1 | 0.0457 | 33.6 | 11.4 | 6.82 | 779 | -18.9 | -3.25 | 935 | -12.6 | 0.81 / 1.72 |
| thread-needle-through | 3 | 0.819 | 0.0974 | 8.78 | 1.01 | 12.6 | 290 | -4.76 | -1.85 | 2.13e+03 | -8.34 | 1.98 / 2.38 |
| all | 27 | 15.8 | 0.0459 | 44.9 | 1.08 | 9.18 | 520 | -16.3 | -2.24 | 1.3e+03 | -16.1 | 0.88 / 1.55 |
