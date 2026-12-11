## Threading

| perception error | trials | task success (95% CI) | eyes threaded | off-centre mean / max (mm) | worst margin (mm) | jaw tilt to eye axis mean / max (deg) | worst tool-ring clearance at handoff (mm) | worst tool-ring clearance in motion (mm) | time (min) |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 mm, 0 deg | 2 | 1/2 (9–91%) | 3/6 | 0.40 / 0.48 | 4.17 | 20.1 / 20.3 | 2.64 | -3.75 | 6.2 |
| 1.5 mm, 0 deg | 2 | 2/2 (34–100%) | 6/6 | 1.23 / 1.49 | 3.15 | 20.1 / 20.3 | 1.66 | -1.50 | 8.2 |
| 2.5 mm, 0 deg | 2 | 1/2 (9–91%) | 5/6 | 1.64 / 2.45 | 2.20 | 20.0 / 20.2 | 0.69 | -1.85 | 7.0 |

Failures:
- trial 1 (0.5 mm, 0 deg): action 2 {'action': 'move-exit', 'parameters': ['psm2', 'needle3']}: No collision-free path for move-exit (psm2)
- trial 6 (2.5 mm, 0 deg): action 15 {'action': 'thread-needle-through', 'parameters': ['psm2', 'psm1', 'needle2']}: Step execution failed or goal was not reached

## Where the time goes (mean per trial)

| planning | ik | command | settle | jaw | other | total |
|---|---|---|---|---|---|---|
| 134 s (31%) | 30 s (7%) | 234 s (55%) | 1 s (0%) | 2 s (1%) | 25 s (6%) | 426 s |

## Executed moves (medians over all trials; jerk and smoothness from the measured tip path)

| action | moves | command (s) | settle (s) | tip path (mm) | path efficiency | peak speed (mm/s) | peak jerk (mm/s^3) | LDLJ | SPARC | commanded peak jerk (mm/s^3) | commanded LDLJ | tip lag RMS / max (mm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| home | 12 | 48.2 | 0.0445 | 170 | 1.42 | 11 | 547 | -18.6 | -1.99 | 1.6e+03 | -20.3 | 0.79 / 1.49 |
| move-back-pushing | 9 | 3.43 | 0.0452 | 17.1 | 1 | 5.59 | 65.8 | -8.43 | -2.15 | 939 | -12 | 0.97 / 1.07 |
| move-back-receiving | 9 | 4.43 | 0.0425 | 5.03 | 1.04 | 2.05 | 90.4 | -10.7 | -2.19 | 225 | -12.6 | 0.23 / 0.27 |
| move-entry | 15 | 33 | 0.0512 | 118 | 1.37 | 9.37 | 362 | -16.7 | -2.07 | 1.56e+03 | -18.4 | 0.74 / 1.39 |
| move-exit | 14 | 17 | 0.0466 | 65.9 | 1.07 | 7.14 | 145 | -14.5 | -2.23 | 661 | -16.4 | 0.72 / 1.15 |
| push | 14 | 0.293 | 0.0464 | 1.87 | 1.01 | 7.09 | 301 | -5.56 | -2.08 | 1.47e+03 | -6.53 | 1.16 / 1.56 |
| thread-needle-through | 13 | 0.813 | 0.124 | 8.78 | 1 | 11.9 | 311 | -4.66 | -1.81 | 2.11e+03 | -8.34 | 1.93 / 2.26 |
| all | 86 | 15.5 | 0.0459 | 34.2 | 1.05 | 7.93 | 224 | -14.3 | -2.06 | 1.37e+03 | -16.1 | 0.95 / 1.45 |
