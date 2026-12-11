## Threading

| perception error | trials | task success (95% CI) | eyes threaded | off-centre mean / max (mm) | worst margin (mm) | jaw tilt to eye axis mean / max (deg) | worst tool-ring clearance at handoff (mm) | worst tool-ring clearance in motion (mm) | time (min) |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 mm, 0 deg | 2 | 2/2 (34–100%) | 6/6 | 0.15 / 0.19 | 4.46 | 20.1 / 20.3 | 2.73 | -1.73 | 9.2 |

## Where the time goes (mean per trial)

| planning | ik | command | settle | jaw | other | total |
|---|---|---|---|---|---|---|
| 186 s (34%) | 37 s (7%) | 303 s (55%) | 1 s (0%) | 3 s (1%) | 20 s (4%) | 551 s |

## Executed moves (medians over all trials; jerk and smoothness from the measured tip path)

| action | moves | command (s) | settle (s) | tip path (mm) | path efficiency | peak speed (mm/s) | peak jerk (mm/s^3) | LDLJ | SPARC | commanded peak jerk (mm/s^3) | commanded LDLJ | tip lag RMS / max (mm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| home | 4 | 48.6 | 0.0453 | 161 | 1.4 | 11.7 | 588 | -18.6 | -2 | 1.66e+03 | -20 | 0.76 / 1.52 |
| move-back-pushing | 4 | 3.64 | 0.0422 | 17.3 | 1 | 5.31 | 69.9 | -8.34 | -2.14 | 877 | -12.2 | 0.82 / 0.90 |
| move-back-receiving | 4 | 10.8 | 0.0423 | 6 | 1.21 | 1.93 | 96.1 | -12.9 | -2.31 | 163 | -14.5 | 0.24 / 0.27 |
| move-entry | 6 | 31.4 | 0.0479 | 117 | 1.27 | 13 | 596 | -16.8 | -2.09 | 1.23e+03 | -18.4 | 0.76 / 2.52 |
| move-exit | 6 | 17 | 0.0441 | 76.3 | 1.22 | 7.82 | 153 | -15.7 | -2.22 | 662 | -16.5 | 0.70 / 1.11 |
| push | 6 | 0.308 | 0.0522 | 1.98 | 1.01 | 7.15 | 837 | -19 | -3.18 | 1.47e+03 | -6.53 | 0.91 / 1.60 |
| thread-needle-through | 6 | 0.799 | 0.127 | 8.96 | 1.01 | 12.1 | 393 | -5.52 | -1.83 | 2.11e+03 | -8.34 | 1.93 / 2.27 |
| all | 36 | 16.3 | 0.0455 | 36.1 | 1.07 | 7.82 | 323 | -14.8 | -2.08 | 1.27e+03 | -16.3 | 0.84 / 1.51 |
