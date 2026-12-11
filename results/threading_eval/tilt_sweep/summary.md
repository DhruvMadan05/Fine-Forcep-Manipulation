## Threading

| perception error | trials | task success (95% CI) | eyes threaded | off-centre mean / max (mm) | worst margin (mm) | jaw tilt to eye axis mean / max (deg) | worst tool-ring clearance at handoff (mm) | worst tool-ring clearance in motion (mm) | time (min) |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 mm, 5 deg | 2 | 1/2 (9–91%) | 5/6 | 0.24 / 0.35 | 4.29 | 20.4 / 24.5 | 2.43 | -2.40 | 9.3 |
| 0.0 mm, 10 deg | 2 | 0/2 (0–66%) | 3/6 | 0.44 / 0.46 | 4.19 | 20.1 / 26.4 | 2.36 | -1.52 | 6.3 |

Failures:
- trial 1 (0.0 mm, 5 deg): action 19 {'action': 'move-entry', 'parameters': ['psm1', 'needle1']}: No IK solution for move-entry (psm1)
- trial 3 (0.0 mm, 10 deg): action 11 {'action': 'move-exit', 'parameters': ['psm1', 'needle2']}: No IK solution for move-exit (psm1)
- trial 4 (0.0 mm, 10 deg): action 20 {'action': 'move-exit', 'parameters': ['psm2', 'needle1']}: No IK solution for move-exit (psm2)

## Where the time goes (mean per trial)

| planning | ik | command | settle | jaw | other | total |
|---|---|---|---|---|---|---|
| 129 s (28%) | 28 s (6%) | 282 s (61%) | 1 s (0%) | 2 s (0%) | 23 s (5%) | 466 s |

## Executed moves (medians over all trials; jerk and smoothness from the measured tip path)

| action | moves | command (s) | settle (s) | tip path (mm) | path efficiency | peak speed (mm/s) | peak jerk (mm/s^3) | LDLJ | SPARC | commanded peak jerk (mm/s^3) | commanded LDLJ | tip lag RMS / max (mm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| home | 8 | 44.5 | 0.0419 | 156 | 1.38 | 11.3 | 427 | -18.3 | -1.93 | 1.59e+03 | -19.8 | 0.75 / 1.54 |
| move-back-pushing | 7 | 3.84 | 0.0419 | 17.5 | 1 | 5.53 | 79.1 | -8.95 | -2.16 | 822 | -12.4 | 0.94 / 1.02 |
| move-back-receiving | 7 | 16.9 | 0.0423 | 6.36 | 1.28 | 2.13 | 106 | -14.7 | -2.27 | 107 | -16.5 | 0.24 / 0.26 |
| move-entry | 10 | 29.2 | 0.0449 | 109 | 1.24 | 8.06 | 367 | -17.3 | -2.18 | 1.19e+03 | -18.3 | 0.80 / 1.21 |
| move-exit | 8 | 17.2 | 0.0436 | 97.5 | 1.09 | 8.08 | 216 | -15 | -2.24 | 1.29e+03 | -16.5 | 0.94 / 1.11 |
| push | 8 | 0.507 | 0.0485 | 2.28 | 1.02 | 4 | 73.8 | -10.1 | -2.23 | 1.09e+03 | -7.31 | 0.71 / 1.18 |
| thread-needle-through | 8 | 0.79 | 0.108 | 8.87 | 1.01 | 12.6 | 308 | -5.05 | -1.77 | 2.07e+03 | -8.4 | 1.90 / 2.23 |
| all | 56 | 17.1 | 0.044 | 60.7 | 1.12 | 7.93 | 283 | -15.3 | -2.1 | 1.25e+03 | -16.5 | 0.80 / 1.18 |
