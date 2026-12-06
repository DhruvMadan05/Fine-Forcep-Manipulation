# Fine Forcep Manipulation

Simulation-side dev environment for a class project built around the IROS
2026 Forceps-Based Fine Manipulation (FFM) Challenge Task 1 (needle
threading). The official FFM challenge is hardware-only (no dVRK/sim
requirement), but without hardware access this project uses AMBF +
simulated dVRK PSMs/MTMs as a stand-in to develop and test motion/task
planning for a modified version of the needle-threading task before (if
ever) porting to real hardware.

This repo does **not** vendor AMBF. It expects a separate, already-built
AMBF ROS 2 workspace (https://github.com/WPI-AIM/ambf, branch `ambf-3.0`)
and points at it via an environment variable, so each team member can keep
their own workspace at whatever path they like.

## Prerequisites

- Ubuntu 24.04 + ROS 2 Jazzy (or adjust `ROS_DISTRO` below)
- A built AMBF workspace: clone `WPI-AIM/ambf` into `<ws>/src/ambf` and
  `colcon build` it. See the AMBF repo's own README for build deps.
- Python 3 with `pyyaml` (`pip install pyyaml` if not already present)

## Setup

```bash
cp .env.example .env
```

Edit `.env` and set `AMBF_WS` to the absolute path of your built
`ros_ambf_ws` (the workspace containing `src/ambf` and `install/`).
`.env` is gitignored — every teammate sets their own path and nothing
machine-specific gets committed.

## What's here

- `config/arms.yaml` — declares the 4 arms spawned for dev/testing: `psm1`,
  `psm2`, `mtm1`, `mtm2`. Each entry names the stock AMBF model it's based
  on (`psm` or `mtm`), a unique ROS namespace, and a world-space offset so
  the two copies of each model don't spawn on top of each other.
- `scripts/env.sh` — source this (`source scripts/env.sh`) to load `.env`
  and source ROS 2 + the AMBF workspace it points at. Every other script
  below assumes this has been sourced, or sources it itself.
- `scripts/generate_adfs.py` — reads `config/arms.yaml` and the stock
  `blender-psm.yaml` / `blender-mtm.yaml` ADFs from `$AMBF_WS`, and writes
  out `adf/generated/{psm1,psm2,mtm1,mtm2}.yaml`: copies with a unique
  namespace, an offset world position, and mesh paths rewritten to go
  through an `adf/generated/ambf_models` symlink that points at
  `$AMBF_WS/src/ambf/core/ambf_models`. AMBF resolves mesh paths relative
  to the ADF and doesn't expand env vars, so this keeps the generated YAML
  free of machine-specific paths: `AMBF_WS` in `.env` is the only place
  your workspace location lives, and the symlink is recreated from it on
  every run. `adf/generated/` is gitignored and regenerated per machine.
- `adf/task1/needle_bracket.yaml` — static-body ADF for the FFM Task 1
  needle L-bracket. Committed (not generated): its mesh path
  (`../../meshes/task1/`) is relative to the ADF file itself, which is how
  AMBF resolves it, so it works from any clone. The STL is authored in mm,
  so the ADF uses `scale: 0.001`. It's placed under psm1's tool tip; edit
  `location` in the ADF to move it.
- `meshes/task1/` — Task 1 meshes (currently
  `IROS_FFM_Needle_L_Bracket.stl`).
- `scripts/launch_sim.sh` — regenerates the ADFs and launches
  `ambf_simulator` with all 4 arms plus the Task 1 scene ADFs loaded. To add
  more scene objects, append their ADF to `SCENE_ADFS` in that script. Extra args are passed through to
  `ambf_simulator` (e.g. `-g 0` to run headless).
- `scripts/joint_sweep_test.py` — the joint-moving smoke test: connects to
  a running simulator, finds each of the 4 arms, and for every joint it
  reports, commands a small sweep (+delta, -delta, back to its starting
  position) and logs commanded vs. measured position. This only checks
  that comms and joint control are wired up correctly for all 4 arms — it
  is not a task or teleoperation script.

## PSM reachability analysis (pure math)

`scripts/reachability/` finds where to put a PSM so it can reach the Task 1
bracket: the inside corner and every hole, approached from the inside. It
uses only the bracket geometry and the dVRK kinematics — no simulator.

- `extract_bracket_targets.py` — reads the bracket STL and writes
  `config/task1_targets.yaml`: the 421 holes (centre on the inner face +
  outward hole axis), points along the inside corner edge, and box
  collision proxies for the two plates.
- `psm_kinematics.py` — dVRK PSM + Large Needle Driver kinematics from
  the DH table and joint limits in `config/psm_kinematics.yaml` (values from
  jhu-dvrk/sawIntuitiveResearchKit), with batched IK for "jaw tip on a point,
  jaw axis within a cone of a direction". Run it for a self-check.
- `place_psm.py` — searches the RCM position + yaw + tilt (differential
  evolution) to maximise corner/hole coverage, then joint-limit margin,
  with tool-vs-plate/table collision checks. Parameters (approach cone,
  minimum insertion, margins, search bounds) are in `config/reachability.yaml`.
  Results go to `results/reachability/<name>/` (`placement.yaml`,
  per-target `targets.csv`, `coverage.png`).

```bash
python3 scripts/reachability/place_psm.py --name psm1 --max-tilt-deg 30
```

`place_psm.py` only collision-checks the tool shaft and wrist; the two-PSM
analysis below models the whole arm.

### Two PSMs on the same bracket

Threading a hole needs both arms at once: the inserting arm at the hole on
the inner face of the L, the receiving arm on the same hole axis just outside
the outer face. `two_psm.py` searches both RCM poses so that as many holes
as possible can be threaded this way (either arm may insert): both arms
reach their targets and a point 20 mm back along the hole axis (so each can
come in straight along the axis), clear of the bracket, the table and each
other. Optionally the parked arms must clear each other too, and the arm
bodies must keep a margin above the table (which is what makes a placement
tolerate a few degrees of mounting error).

**Start at `results/reachability/two_psm/README.md`**: it compares every
placement searched so far and says which one to use.

- `arm_geometry.py` — whole-arm collision model: each PSM link as a capsule
  sized from the AMBF PSM meshes, moving with the joints that move it.
- `two_psm.py` — the search (both arms together, then one at a time);
  settings in the `two_psm:` section of `config/reachability.yaml`, or on
  the command line (`--require-home`, `--max-tilt-deg`, `--set key=value`, ...).
  Results in `results/reachability/two_psm/<name>/` — start with its
  `README.md`, which explains the result in plain language with figures.
- `two_psm_sensitivity.py` — how many holes survive if the arms are placed
  a few mm or degrees off (`<name>/sensitivity/README.md`).
- `validate_two_psm_sim.py` — re-checks a result in AMBF: places both stock
  PSMs at the computed poses, drives them through the holes (backing out,
  then approaching along each hole axis) and measures joint tracking, tip
  error and real mesh-to-mesh distances (`<name>/sim_validation/README.md`).
- `two_psm_compare.py` — regenerates the comparison page.

```bash
# the recommended placement (~2 h)
python3 scripts/reachability/two_psm.py --name table_clear --require-home --joint-margin 0.15 \
    --insertion-headroom 0.03 --set receive_standoff_m=0.005 --set table_clearance_m=0.05
python3 scripts/reachability/two_psm_sensitivity.py --name table_clear
source scripts/env.sh
python3 scripts/reachability/validate_two_psm_sim.py --name table_clear --every 3
python3 scripts/reachability/two_psm_compare.py
python3 scripts/reachability/validate_two_psm_sim.py --name table_clear --scene-only --gui   # look at it
```

## Running the smoke test

Terminal 1 — launch the simulator (GUI on by default):

```bash
./scripts/launch_sim.sh
```

Terminal 2 — once the simulator window is up, run the sweep:

```bash
source scripts/env.sh
python3 scripts/joint_sweep_test.py
```

Useful flags on the test script:

- `--delta` — sweep amplitude in rad or m (default `0.05`, deliberately
  small/safe around each joint's current position)
- `--settle-time` — seconds to wait after each commanded move before
  reading back (default `0.5`)
- `--discovery-timeout` — seconds to wait for each arm to appear on the ROS
  graph (default `5.0`)

The script exits non-zero and lists which arm/joint failed if anything
doesn't respond.

### Known harmless noise

- `Watch Dog Expired, Resetting ... command` from `ambf_simulator` is
  AMBF's own joint-command watchdog firing between sweeps (expected since
  this test sends one command and waits, rather than streaming
  continuously like a real controller would) — not an error.
- A `Traceback` from `threading.py` may print after
  "All joints swept successfully..." on exit. That's a known thread-safety
  race in AMBF's own `ambf_client` (`Client.clean_up()` clears a dict that
  its background publisher thread may be mid-iteration over) firing during
  shutdown, in a daemon thread, after the script's real work and exit code
  are already done. Harmless; not something to fix in this repo.

## Next steps (not done yet)

- Teleoperation mapping: wire `mtm1 -> psm1` and `mtm2 -> psm2` Cartesian
  pose so real/simulated MTMs can drive the PSMs (the user eventually wants
  to use real MTM hardware as input into this sim).
- Modified Task 1 environment: the needle L-bracket is in; still needed
  are the needle ADF(s) for the simulated version of needle threading, and
  the motion/task planning on top of it.
