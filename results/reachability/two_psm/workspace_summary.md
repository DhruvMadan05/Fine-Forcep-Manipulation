# Beyond the placement: what the two-PSM setup can and can't do on Task 1

The placement search (`two_psm.py`, recommended run: [`eye_table_clear`](eye_table_clear/README.md)) finds two RCM poses that thread as many needle eyes as possible. Five follow-up analyses ask what that number means for the real task. All are pure geometry and kinematics (no simulator), use the same arm, bracket and needle models, and read the joint values the placement search already found.

All the numbers in one table: [`results_table.md`](results_table.md).

| question | answer, for `eye_table_clear` | details |
|---|---|---|
| Which eye cases can **no** placement thread? | 58 of 1684 are physically blocked, 349 more are blocked by the analysis' rules, 1277 are reachable in principle. `eye_table_clear` threads 1179 of those 1277 (92%) | [eye_feasibility](eye_feasibility/README.md) |
| How comfortably are the eyes reached? | No singular pose and no joint within 5% of a limit. The wrist sits at least 79 mm past the RCM. Both arms can tilt the jaw 15° in every direction at 1097 of 1179 cases | [dexterity](eye_table_clear/dexterity/README.md) |
| How often is a whole trial (three needles) threadable? | 26% of random trials, with the other needles in the way and thread handoffs allowed. 12% need no handoff | [trials](eye_table_clear/trials/README.md) |
| Can a real dVRK Classic cart hold the placement? | Only if one Setup Joint goes to 94°, past the ±69° that AMBF's model uses (the real ranges are not public). Within ±69°, psm1 is off by 21 mm and 14° | [suj](eye_table_clear/suj/README.md) |
| Where should the endoscope go? | One fixed pose sees about 50% of the threadable eyes with any scope. Two poses (one move between needles) see 69% | [camera](eye_table_clear/camera/README.md) |

## 1. Eyes no placement can thread

[`eye_feasibility.py`](../../../scripts/reachability/eye_feasibility.py) drops the arms. It asks whether *any* pair of dVRK instruments (jaw, 80° wrist and shaft) can be posed at each eye, one jaw just before the ring and one just past it, clear of the plates, the table and the needle. Anything it rules out is out of reach for every placement.

| ruling | cases |
|---|---:|
| physically blocked: no instrument pose at all | 58 |
| blocked by the rules (45°/60° jaw cones, 20 mm straight run-in, 5 mm gap) | 349 |
| reachable in principle | 1277 |

- **Where cases are blocked**:
  - **Horizontal eyes within about 40 mm of the inside corner of the L.** The eye points into the other plate.
  - **Eyes lying flat in the bottom two rows** (under about 35 mm). Threading upward from the lowest row (10 mm) is physically impossible because one jaw would have to sit between the ring and the table.
- **Ceiling for a random trial.** Even if every reachable-in-principle case were threaded, a random trial would be fully threadable only 44% of the time.
- **How `eye_table_clear` compares.** It threads 1179 of the 1277 reachable-in-principle cases, and none outside them. Most of the missing coverage is the task's geometry, not the placement.

## 2. Dexterity

[`two_psm_dexterity.py`](../../../scripts/reachability/two_psm_dexterity.py) measures dexterity in physical terms. The usual manipulability index is dominated by units on a remote-centre arm, so it isn't used.

- **No singularities in reach.** The PSM's only singular poses are with the wrist at the RCM, and with wrist pitch at 90°, which is past its 80° limit. The wrist stays at least 79 mm (psm1) and 80 mm (psm2) past the RCM.
- **Jaw bend off the shaft.** Median 19° (psm1) and 42° (psm2); largest 70° and 76°.
- **Joint headroom.** The median headroom of the tightest joint is 30% (psm1) and 20% (psm2). No case has a joint within 5% of its limit.
- **Orientation slack.** With the tip held still, each arm can tilt the jaw 15° in every direction at 1160 cases (psm1) and 1116 (psm2), and both at once at 1097. Eyes lying flat with the thread going up have the least slack.

## 3. Full trials

[`two_psm_trials.py`](../../../scripts/reachability/two_psm_trials.py) simulates 20,000 random Task 1 trials: three needles in random holes, turns and thread directions, threaded in order. The arms must also clear the other two needles, and the thread may be handed from one arm to the other between eyes.

| | share of trials |
|---|---:|
| every eye threadable on its own | 34% |
| ... and with the other needles in place | **26%** |
| ... with no thread handoff | 12% |
| 1 handoff needed / 2 handoffs needed | 11% / 3% |
| fails: an eye can't be threaded even on its own | 66% |
| fails: an arm hits one of the other needles | 8% |

The arm never hits the needle it is threading. Most trial failures come from the single-case coverage, which the feasibility ruling shows is mostly geometric.

## 4. A real dVRK cart (Setup Joints)

[`suj_check.py`](../../../scripts/reachability/suj_check.py) uses the public dVRK Classic Setup Joint kinematics, copied into [`config/dvrk_suj_classic.yaml`](../../../config/dvrk_suj_classic.yaml) from sawIntuitiveResearchKit. It looks for a cart position, a cart heading and SUJ joint values that put both RCMs exactly where each placement wants them. It runs no new reach or collision tests: the placement's poses are taken as given.

| placement | exact, any SUJ angle | within ±69° (best cart) |
|---|---|---|
| `eye_table_clear` (recommended) | yes, with psm1's tilt 2 at **94°** | psm1 off 21 mm / 14°, psm2 exact |
| `eye_default` | yes, with psm1's tilt 2 at **136°** | psm1 off 23 mm / 22°, psm2 off 39 mm / 30° |
| `table_clear` (plate holes) | yes, with psm2's tilt 2 at **137°** | psm1 off 69 mm / 46°, psm2 exact |

- **Every placement fails on the same joint, and the recommended one fails least.** In each placement, one arm needs a "tilt 2" Setup Joint (the last one, which turns the PSM) well past its indicative range, and `eye_table_clear` is the closest to fitting. Its other joints and its column height (443 mm and 339 mm of 1.22 m travel) are ordinary. The implied table top is 0.96 m above the cart origin.
- **Whether 94° is possible is unknown.** The real Classic SUJ joint ranges are not in the public files. The ±69° comes from AMBF's model and is a guide, not a spec.
- **What to do next.**
  - Check that joint's range on the real cart.
  - If it falls short, re-run the placement search with the SUJ as a constraint. psm2's pose already fits, and psm1 needs about a 14° change.
- **Not checked.** Collisions between the SUJ arms, the cart, the PSMs and the table edge.

## 5. Endoscope (ECM)

[`camera_visibility.py`](../../../scripts/reachability/camera_visibility.py) searches for one fixed endoscope pose per scope: the pose that sees the most threadable eyes past both arms at their threading poses.

An eye counts as seen when:
- its centre and rim are in view and not edge-on;
- the line of sight is not blocked by the arms, the plates or the needle's shank;
- the scope itself is clear.

The field of view is assumed to be 60° and the working distance 20 to 200 mm, because neither is public.

| scope | eyes seen (of 1183) | ECM reaches it from the cart? |
|---|---:|---|
| straight | 596 (50%) | no: 24 mm off even with any SUJ angle |
| 30° up | 595 (50%) | with any SUJ angle, yes (largest SUJ joint 130°). Within ±69°, 2.0 mm / 1.0° off: effectively yes |
| 30° down | 594 (50%) | no: 3 mm / 2° off with any SUJ angle, 26 mm within ±69° |

- **A fixed camera sees half the eyes, whichever scope.** All three scopes end up at almost the same spot, about 0.2 m from the bracket on the open side and looking down 35 to 40°. The hidden eyes are mostly the horizontal eyes on `plate_x`: only 50 of its 338 are seen.
- **Moving the camera once helps.** With one endoscope move between needles, a second pose brings the straight scope to **813 of 1183 (69%)**. The ECM can't reach that second pose from the PSM-optimised cart, so it would need the cart, or the ECM's setup arm, positioned with the camera in mind.
- **Field of view.** From 40° to 80° the single-pose figure runs from 37% to 54%.
- **Suggested setup.** The 30° up scope at the pose in [`camera_poses.yaml`](eye_table_clear/camera/camera_poses.yaml) is the one the cart's ECM can actually reach.

## Caveats common to all

- **Models, not the real setup.** The bracket and needles are the simulator's models at 2× the real bracket's size. The arms are capsule models of the AMBF PSM meshes.
- **dVRK limits that aren't public.** The Classic SUJ joint ranges and the scope field of view are not public. Where they matter, the reports show results with and without assumed values.
- **What the trials and camera skip.** They model the threading pose only, not the motion between poses, and the camera check leaves out the other two needles of a trial.

## Regenerating

```bash
python3 scripts/reachability/eye_feasibility.py --workers 9            # ~2 h
python3 scripts/reachability/two_psm_dexterity.py --name eye_table_clear
python3 scripts/reachability/two_psm_trials.py --name eye_table_clear
python3 scripts/reachability/suj_check.py --name eye_table_clear        # ~1 h
python3 scripts/reachability/camera_visibility.py --name eye_table_clear   # ~2 h, after suj_check
```
