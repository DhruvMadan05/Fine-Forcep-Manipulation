## Recommendation: use `table_clear`

**Put the arms where [`table_clear`](table_clear/README.md) says.** It threads all 421 holes
and reaches the whole inside corner. It also has the most margin of any placement searched:

- the arms never come closer than 21 mm to each other while threading;
- parked at the home pose they are 189 mm apart;
- every rotary joint stays at least 9° inside its limits, and insertion stays 30 mm short
  of its maximum;
- the bulky parts of both arms stay at least 58 mm above the table.

It survives placement error best. With both arms moved 20 mm, or turned 5° about their
RCMs, in random directions, every disturbed setup still threaded 98% or more of the holes.
In AMBF, 140 of 141 sampled holes were reached cleanly, and the real meshes stayed at least
23 mm apart.

| arm | role | RCM x | RCM y | RCM height | tool tilt at zero joints | arm body extends toward |
|---|---|---:|---:|---:|---:|---:|
| psm1 | receives, behind the plates | -120 mm | 71 mm | 94 mm | 36° | 35° (roughly +x+y) |
| psm2 | inserts, from inside the L | 103 mm | -108 mm | 108 mm | 33° | -138° (roughly -x-y) |

Positions are in the bracket's frame: the STL's frame, with z = 0 on the table. Exact
poses are in [`table_clear/placement.yaml`](table_clear/placement.yaml).

### What was learned

1. **The bulky parts of the arm, not the tool, limit the setup.** The single-arm
   placement (`psm1_tilt30`) only checked the tool, and it is invalid once the whole arm is
   modelled. Every two-PSM placement puts the RCMs low (60-110 mm above the table) with the
   tools steeply tilted. That brings the arm bodies close to the table top.
2. **How close the arm bodies come to the table sets how much placement error a setup
   tolerates.** Turning an arm a few degrees about its RCM moves its base, 300-400 mm
   away, by tens of mm. In `default`, `home` and `conservative`, the bodies passed only
   15-35 mm above the table. A 5-10° error then made a whole arm unusable: losses were all
   or nothing. Requiring a 50 mm margin (`table_clearance_m: 0.05`) removed this, at no
   cost in coverage. `tilt45` tolerates angle error but not position error, which costs it
   holes through reach rather than collisions.
3. **The roles are fixed.** In every placement, one arm sits on the open side of the L and
   inserts at every hole; the other sits behind the plates and receives at every hole. No
   hole works the other way round. That is psm2 inserting everywhere except in `home`,
   where the arms swapped sides. With `table_clear`, the task plan should hand the needle
   from psm2 to psm1 at every hole.
4. **The first placement (`first_try`) is not usable.** It "threaded" 421 holes only
   because it ignored how the jaws come in. Once each arm must also reach a point 20 mm back
   along the hole axis, only 55 holes remain, and its parked arms overlap by 27 mm.
5. **The simulator agrees with the model.**
   - With the arms placed in AMBF at the computed poses, the jaw tips land within about
     0.5 mm (median) of their targets.
   - Wherever the capsule model said the arms were apart, the real meshes were at least as
     far apart.
   - AMBF's tool is 7.3-7.6 mm shorter than the dVRK one. The validation adds this to
     insertion; real code driving AMBF must do the same.
   - `home` needs pitch beyond AMBF's stock limit at 80 of 141 holes. The other
     placements stay within stock limits.
6. **The few unclean holes in the simulator are jaw-plate contacts, not reach problems.**
   The jaws are solid and the holes are narrower than the closed jaws. Touching the plate
   or rim pushes a joint, so the plan should approach along the axis and stop just short.

### Before relying on this

- **The table** is modelled as a 60 cm square centred on the bracket. The arm bases
  overhang its edge, because the robot stands beside the table. On a larger table, set
  `two_psm.table_half_size_m` and re-run.
- **The collision model** is capsules that enclose the AMBF meshes. It is slightly
  conservative, but it is not the real dVRK hardware.
- **Mount accuracy**: a setup within about 2 cm and 5° of these poses is expected to keep
  essentially every hole.
