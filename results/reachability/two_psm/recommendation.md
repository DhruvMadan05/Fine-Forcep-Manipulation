## Recommendation: use `eye_table_clear`

**Put the arms where [`eye_table_clear`](eye_table_clear/README.md) says.** This is for the
real Task 1: a thread passed through the eyes of needles standing in the bracket holes.
Here the needles are the sim's eye hooks, with the bracket at the sim's 2x scale.

- It threads **1179 of 1684 needle-eye cases (70%)**. A case is one hole, with the eye turned
  horizontal or vertical, threaded in either direction.
- A challenge trial puts three needles in random holes, with random turns and directions.
  About **34%** of such trials can be threaded completely. Counting only needles in holes 40 mm
  or more above the table, it is 56%.
- It keeps the safety margins of last night's plate-hole recommendation:
  - parked at the home pose, the arms are 67 mm apart;
  - every rotary joint stays at least 9° inside its limits;
  - insertion stays 30 mm short of its maximum;
  - the bulky parts of both arms stay at least 50 mm above the table.
- It survives placement error. With both arms moved 20 mm in random directions, the median
  setup still threads 67% of the cases. Turned 5° about their RCMs, it threads 70%. It only
  breaks down at 10°, where 8 of 40 disturbed setups put an arm body on the table.
- In AMBF, 234 of 236 sampled cases were reached cleanly. In one other case an arm's mesh
  came within 0.2 mm of the needle.

| arm | RCM x | RCM y | RCM height | tool tilt at zero joints | arm body extends toward |
|---|---:|---:|---:|---:|---:|
| psm1 | 44 mm | -54 mm | 200 mm | 24° | 166° (roughly -x) |
| psm2 | 156 mm | -59 mm | 109 mm | 37° | 78° (roughly +y) |

Positions are in the bracket's frame: the STL's frame, at the sim's scale, with z = 0 on the
table. Exact poses are in [`eye_table_clear/placement.yaml`](eye_table_clear/placement.yaml).
Screenshots of the arms in AMBF at a typical case:
[close-up](eye_table_clear/sim_closeup.png),
[overview](eye_table_clear/sim_overview.png) and
[top-down](eye_table_clear/sim_top.png).

### Before mounting it on a real dVRK

The follow-up analyses are summarised in [`workspace_summary.md`](workspace_summary.md). For
this placement:

- **Real dVRK cart.** The Classic patient cart can hold this placement only if psm1's last Setup
  Joint turns to 94°. AMBF's model allows ±69°, and the real range isn't public, so check it
  on the cart.
- **Endoscope.** With the 30° up scope, a fixed endoscope sees about half of the threadable
  eyes.
- **Full trials.** With the other needles in the way, 26% of random trials can be threaded
  completely. That compares with 34% when each eye is judged on its own.
- **Ceiling.** No placement could do better than 44% under the same rules.

### Why not `eye_default`

[`eye_default`](eye_default/README.md) has no extra margins. It threads more cases: 1236
(73%), or 40% of random trials. But it is not usable as it stands:

- with every joint at 0, its two arms overlap by 53 mm;
- an arm body passes 0 mm above the table;
- turned 5°, 7 of its 40 disturbed setups put an arm body on the table.

### What was learned

1. **Most of the missing cases are a geometric limit, not a placement problem.**
   - In the two lowest rows of holes (under 40 mm), an eye lying flat can't be threaded in
     either direction. With `eye_table_clear`, 0 and 5 of 116 cases work, and no placement
     searched did better than 12. One jaw would have to sit under a ring only 10-30 mm above
     the table.
   - Higher up, every eye turn and direction mostly works: 73-99% of cases, depending on
     the turn and direction.
2. **The inserting jaw need not point exactly along the thread.** The eye is 11.3 mm wide and
   5 mm thick, so a straight thread fits through at up to about 60° off the eye's axis. The
   analysis allows 45°.
   - With the 20° used for plate holes, threading a flat eye upward worked only for eyes
     above 80 mm, and only 11-22% of random trials could be completed.
   - The receiving jaw only has to catch the thread end, so it is allowed 60°.
3. **The roles change from case to case.** For plate holes, one arm always inserted. Here,
   which arm inserts depends on the eye's turn, direction and position:
   - psm1 inserts in 448 cases;
   - psm2 inserts in 429;
   - either arm can in 302.

   The task plan needs to look the role up per case, in
   [`eye_table_clear/holes.csv`](eye_table_clear/holes.csv).
4. **The arms work close together.** With nothing between the two jaws, the closest the arms
   come is set by the eye:
   - the jaw tips are about 9 mm apart, on either side of the ring;
   - the capsule model keeps every part of one arm at least 5 mm from the other;
   - in AMBF the real meshes came within 7 mm (median 8 mm).

   The capsule model ignores the last few millimetres of the jaw. In 61 of 236 cases, the
   real gap was slightly smaller than the model said.
5. **The simulator agrees with the model.**
   - The jaw tips land within 0.05 mm (median) of their targets.
   - AMBF's tool is 7.3 mm shorter than the dVRK one. The validation adds this to the
     insertion; real code driving AMBF must do the same.
   - Every case stays within AMBF's stock joint limits.
   - Two visited cases did not settle: `plate_x_hole_209_v+` and `plate_x_hole_149_v-`.
     The joints were pushed far off, which points to the jaws catching on the bracket.

### Before relying on this

- **Scale.** The bracket and hooks are as built in the sim: the bracket at 2x, so that the
  hooks' 5 mm shanks fit its holes. The real challenge bracket is 1x, with 70 mm sewing
  needles. The real eye is smaller, so the 45° allowance would need checking against it.
  Re-running for the real geometry needs a needle model and
  `scripts/reachability/extract_eye_targets.py`.
- **The thread** is not simulated. A case counts as threadable when both jaws can be at the
  eye, pointing the right way. The thread itself is not modelled: its stiffness, sag and
  grasp are not included.
- **The table** is modelled as a 60 cm square centred on the bracket. On a larger table, set
  `two_psm.table_half_size_m` and re-run.

### Earlier: threading the bracket holes

Before the needles were added, the analysis threaded the bracket holes themselves.
[`table_clear`](table_clear/README.md) was recommended for that: it threads all 421 holes.
That placement threads **none** of the needle-eye cases, so it does not apply to the real
task. The plate-hole placements stay below for reference.
