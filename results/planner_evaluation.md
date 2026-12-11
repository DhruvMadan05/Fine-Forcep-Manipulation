# Motion planner evaluation (2026-12-11)

How well the task and motion planner threads the three needles in AMBF, measured four ways: repeated full runs in the
simulator (with errors added to the eye poses), the trajectories those runs executed, an offline benchmark of the joint
planner on the task's own planning problems, and an offline check of how many eye placements the motion layer can
reach. All runs are without the thread in hand, so a threading is judged virtually (below).

## Summary

1. **The planner does not keep the jaws out of the eye rings.** Jaws cut into a ring (by the capsule model) in 13 of
   15 instrumented runs (the other two stopped at their first move), up to 3.75 mm, mostly on approach moves; one push put a wrist 5.4 mm into a ring. In AMBF
   such contact jams the arm, and it caused the task failures at 0 mm error. Two causes: the scene check leaves the
   jaw out of the hook check altogether, and the hooks it does check are placed from the yaml, 0.9 to 4.1 mm from
   where the hooks are in the simulator.
2. **With exact eye poses the planner usually completes the task, but not reliably:** 5 of 8 clean runs (plus the
   recorded video run). Every handoff that was reached threaded the eye, 0.1 to 0.2 mm off centre with 4.4 mm to spare.
3. **It tolerates position errors up to about 2.5 mm and fails on tilted eyes.** The off-centre error grows with
   the position error, but stays inside the opening (2.5 mm left at 2.5 mm error). Tilting the eyes 5 to 10 degrees
   pushes targets out of the IK's 20 degree cone (3 of 4 tilted runs failed on IK).
4. **The IK sometimes picks the mirrored wrist** (roll changes by about pi) for a 3 mm push, so the jaw sweeps about
   65 mm right at the eye. It happened at needle2 in 3 of 6 runs.
5. **The planner is slow because of path simplification, and the arms are slow because of the speed caps, not lag.**
   Each run is about 7.4 min: 54% commanding the arms, 32% planning, 7% IK, under 1% waiting for the arm to settle.
   Trying the straight joint path first, then RRT-Connect with a few cheap shortcuts, plans 10x faster (0.45 s vs
   4.5 s mean) with 100% success and every path valid, on the same 80 problems.
6. **Motion is far from smooth.** Measured tip moves have a log dimensionless jerk of about -15 (a minimum-jerk move
   is -5.2) and SPARC about -2.1 (minimum-jerk -1.4); the executor's constant-speed straight joint segments jerk at
   every start, stop and corner. The arm lags the commanded tip by 0.9 mm RMS (1.5 mm max).
7. **The motion layer can reach 35% of the bracket's 1684 eye placements** with the task's targets and cones (the
   placement study's looser 45/60 degree cones gave 70%). This is a lower bound; see the coverage section.

## How a threading is scored

At each handoff (receiving arm closing its jaws, pushing arm at its insertion point) the line between the two jaw tips
stands in for the thread. The eye counts as threaded when the tips are on opposite sides of the eye, the line crosses
both faces of the eye at least one thread radius (1 mm) inside the 5.65 mm opening, and neither tool cuts into the
ring. Eye poses are the true ones from AMBF; the planner may be given shifted or tilted ones. A run succeeds when the
whole plan completes and all three eyes are threaded.

## 1. Full runs in the simulator

`scripts/evaluate_threading.py`. Each run homes the arms, plans the task and executes all 24 actions. A position error
shifts each eye by a fixed distance in a random direction; a tilt turns it about a random axis through its centre.

| eye error | runs | succeeded | eyes threaded | off-centre mean / max (mm) | jaw tilt to eye axis (deg) | failures |
|---|---|---|---|---|---|---|
| none | 8 | 5 | 19/24 | 0.16 / 0.21 | 20 | 2 arm jammed after ring contact at needle2, 1 planner timeout* |
| 0.5 mm | 2 | 1 | 3/6 | 0.40 / 0.48 | 20 | 1 planner timeout* |
| 1 mm | 3 | 3 | 9/9 | 0.88 / 1.15 | | |
| 1.5 mm | 2 | 2 | 6/6 | 1.23 / 1.49 | 20 | |
| 2 mm | 3 | 1 | 5/9 | 1.72 / 2.12 | | 2 arm jammed or pushed past its limits |
| 2.5 mm | 2 | 1 | 5/6 | 1.64 / 2.45 | 20 | 1 arm jammed at needle2 |
| 5 deg tilt | 2 | 1 | 5/6 | 0.24 / 0.35 | 20 / 24.5 max | 1 no IK solution |
| 10 deg tilt | 2 | 0 | 3/6 | 0.44 / 0.46 | 20 / 26.4 max | 2 no IK solution |

\* While these ran, the offline benchmark was using most of the CPU, which roughly doubled planning time (mean RRT
solve 2.7 s against 1.5 s) and caused the timeouts. They should be counted as planner-speed failures, not geometry.

With 2 or 3 runs per condition the success rates are rough (for example 1 of 2 has a 95% interval of 9 to 91%); the
handoff precision numbers are much tighter. Run folders: `threading_eval/run1` (1 and 2 mm rows, part of none),
`baseline_trajectories`, `baseline_clean`, `position_sweep`, `tilt_sweep`.

### Ring contact

`scripts/ring_contacts.py` replays every logged move (measured joints) against the true rings
(`threading_eval/ring_contacts.md`). Moves that cut into a ring:

| move | ring | moves with contact | worst (mm) |
|---|---|---|---|
| psm1 move-exit | needle2 | 11 of 12 | -1.79 |
| psm2 push | needle2 | 7 of 12 | -1.21 |
| psm2 move-entry | needle3 | 6 of 13 | -1.88 |
| psm1 move-entry | needle1 | 5 of 22 | -3.75 |
| psm2 move-entry | needle2 | 3 of 13 | -1.32 |
| psm1 push | needle1 | 1 of 20 | -5.43 (wrist) |

Everything except the last row is the jaw, which `SceneObstacles.is_clear` never checks against hooks. The planner's
hook positions are 2.6 mm (needle1), 0.9 mm (needle2) and 4.1 mm (needle3) from the simulator's.

## 2. Executed trajectories

Every move was logged at 25 Hz (commanded and measured joints) and scored with `scripts/trajectory_metrics.py`. Jaw tip,
medians over 205 moves from 15 runs:

| move | count | time (s) | tip path (mm) | path / straight | peak speed (mm/s) | peak jerk (mm/s^3) | LDLJ | SPARC | commanded LDLJ | tip lag RMS / max (mm) |
|---|---|---|---|---|---|---|---|---|---|---|
| move-entry | 35 | 32.1 | 113 | 1.32 | 9.4 | 383 | -17.1 | -2.08 | -18.4 | 0.77 / 1.57 |
| move-exit | 32 | 17.2 | 78 | 1.08 | 7.9 | 189 | -14.8 | -2.24 | -16.5 | 0.75 / 1.13 |
| push | 32 | 0.3 | 2.0 | 1.01 | 6.4 | 334 | -13.8 | -2.46 | -6.5 | 1.13 / 1.57 |
| thread-needle-through | 30 | 0.8 | 8.8 | 1.01 | 12.2 | 313 | -4.9 | -1.81 | -8.3 | 1.93 / 2.28 |
| move-back-pushing | 23 | 3.7 | 17 | 1.00 | 5.6 | 77 | -8.8 | -2.16 | -12.1 | 0.94 / 1.07 |
| move-back-receiving | 23 | 4.5 | 5.0 | 1.04 | 2.1 | 106 | -11.2 | -2.28 | -12.6 | 0.24 / 0.27 |
| home | 30 | 41.5 | 121 | 1.39 | 11.4 | 493 | -18.6 | -1.99 | -19.7 | 0.77 / 1.52 |
| all | 205 | 15.9 | 45 | 1.07 | 8.0 | 292 | -14.7 | -2.10 | -16.3 | 0.91 / 1.45 |

For reference, a minimum-jerk move scores LDLJ -5.2 and SPARC -1.4 (closer to 0 is smoother for both). The commanded
peak jerk is about 1300 mm/s^3 against 290 measured: AMBF's joint controllers smooth the executor's corners. The
settle wait after each move is about 0.05 s, so the arms keep up with the current speed caps; the caps could be
raised (with a smooth time profile, such as quintic, so the jerk does not grow).

Time per run (mean of 15 runs, 441 s): planning 143 s (32%), IK 31 s (7%), commanding the arms 237 s (54%), settling
1 s, jaws 2 s, other 26 s.

## 3. Planner benchmark (offline)

`scripts/planner_benchmark.py` replays the task against a stand-in robot (joints move instantly) and logs every
planning problem: 80 problems from 5 replays, with the eye hooks shifted 0, 1, 1, 2 and 2 mm. Each planner setup
solved each problem 3 times. "Path valid" re-checks every edge of the returned path 5x finer than OMPL does.

| setup | success | path valid | time mean / p95 / max (s) | joint path / straight | tip path / straight | turning (deg) |
|---|---|---|---|---|---|---|
| **current: RRT-Connect 5 s, full simplify** | 99.6% | 99.6% | 4.47 / 11.46 / 24.47 | 1.03 | 1.76 | 11 |
| RRT-Connect, no simplify | 99.6% | 98.7% | 0.68 / 1.24 / 5.20 | 20.9 | 21.1 | 140 |
| RRT-Connect, simplify given 1 s | 100% | 97.5% | 4.73 / 11.77 / 21.51 | 1.02 | 1.74 | 11 |
| RRT-Connect, reduce vertices only | 100% | 99.2% | 0.94 / 2.07 / 6.42 | 1.07 | 1.92 | 17 |
| **straight line first, then RRT-Connect + reduce vertices** | 100% | 100% | 0.45 / 1.81 / 3.89 | 1.08 | 1.95 | 19 |
| RRT-Connect, 1 s budget | 90.4% | 98.6% | 0.68 / 1.23 / 1.50 | 21.7 | 20.6 | 137 |
| RRT-Connect, 0.25 s budget | 36.2% | 98.9% | 0.52 / 0.97 / 1.06 | 25.5 | 21.5 | 150 |
| RRT* 2 s | 36.2% | 100% | 2.18 / 2.39 / 2.66 | 1.14 | 6.08 | 40 |
| BIT* 2 s | 89.2% | 100% | 0.58 / 2.15 / 2.44 | 1.04 | 1.88 | 12 |
| PRM 2 s | 94.6% | 99.1% | 1.22 / 3.26 / 4.94 | 1.14 | 2.07 | 20 |
| LBKPIECE 5 s | 27.9% | 98.5% | 4.97 / 5.91 / 7.48 | 79.6 | 108.8 | 913 |

- The straight joint path is collision-free for 65 of the 80 problems.
- Simplification is 85% of the current planning time, and passing it a 1 s limit does not shorten it (each collision
  check costs about 2 ms in Python, and the simplifier checks long edges finely).
- Without simplification RRT-Connect's paths are 20x longer than needed.
- A few returned paths fail the finer re-check (1 of 240 for the current setup, all on psm1's move-entry). OMPL checks
  edges every 0.025 (scaled joint units), which can step over a thin obstacle; a finer resolution or a final dense
  check would catch them.
- Nothing in this benchmark covers the jaw-ring problem: the planner's collision model is what is being tested.

## 4. Eye coverage (offline)

`scripts/eye_coverage.py` takes each of the 1684 eye cases in `config/task1_eye_targets.yaml` and, for each split of
the arms, solves the six IK targets the task would use (entry, insertion and retreat for the pushing arm; exit,
pull-through and retreat for the receiving arm) with the task's cones (20 degrees, 45 for retreats), then checks joint
limits, the wrist-in-cannula rule, the bracket and that case's hook, and the two arms against each other at the handoff
and the pull-through. Paths between the poses are not planned.

| | covered |
|---|---|
| all cases | 588 of 1684 (35%) |
| horizontal eyes / vertical eyes | 45% / 24% |
| holes below 80 mm / 80 mm and up | 24% / 53% |

Almost every miss is the IK (entry or exit out of reach within the 20 degree cone); collisions decide only about 30
cases. The estimate is conservative: it seeds the IK from the home pose instead of the arm's current pose, and it
misses needle2's eye, which the simulator runs thread every time. The placement study (`reachability/two_psm`) found
70% with 45 and 60 degree cones, so the cone is what limits coverage.

## Suggested next steps (not done)

1. Check the jaws against the rings during approach moves, using the hook poses from the simulator rather than the
   yaml (allowing the jaw only inside the opening along the threading axis).
2. Make the IK prefer the solution nearest the arm's current joints, so short moves never flip the wrist.
3. Plan the straight joint path first and replace the full simplification with a few vertex reductions; add a final
   dense check of the returned path.
4. Raise the executor's speed caps with a smooth time profile, then re-measure jerk and tracking.
5. Widen the IK cone (or let it fall back to a wider one) to recover tilted eyes and more of the bracket.

## Reproducing

    scripts/launch_sim.sh                                                 # simulator, for 1
    python3 scripts/evaluate_threading.py --noise-mm 0 0.5 1.5 2.5 --tilt-deg 0 --trials 2
    python3 scripts/ring_contacts.py results/threading_eval/<run folders>
    python3 scripts/planner_benchmark.py record                           # once, simulator running
    python3 scripts/planner_benchmark.py collect --perturb-mm 0 1 1 2 2
    python3 scripts/planner_benchmark.py bench --repeats 3
    python3 scripts/eye_coverage.py

Run the simulator trials on an otherwise idle machine: planning time doubles under load and the 5 s budget runs out.
The raw 25 Hz move logs (`moves_trial*.json`, about 20 MB) are kept locally, not in git.
