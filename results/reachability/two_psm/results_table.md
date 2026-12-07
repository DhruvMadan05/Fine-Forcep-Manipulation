# Two-PSM needle-eye results at a glance

Recommended placement: [`eye_table_clear`](eye_table_clear/README.md). Numbers are for that placement unless a row says otherwise. The full write-up is in [`workspace_summary.md`](workspace_summary.md).

| area | question | result | main caveat | details |
|---|---|---|---|---|
| Placement | How many eye cases does it thread? | **1179 of 1684 (70%)** | Bracket and needles are the sim's models at 2× scale | [README](eye_table_clear/README.md) |
| Safety margins | How much room do the arms leave? | Parked arms 67 mm apart; rotary joints ≥ 9° inside their limits; insertion 30 mm short of its maximum; arm bodies ≥ 50 mm above the table | Capsule model of the AMBF arm meshes | [README](eye_table_clear/README.md) |
| Placement error | Does it survive mounting error? | 20 mm off: median 67% of cases still threaded. 5° off: 70%. 10° off: 8 of 40 setups put an arm on the table | Random disturbances, 40 per level | [sensitivity](eye_table_clear/sensitivity/README.md) |
| Simulator check | Does it work in AMBF? | 234 of 236 sampled cases reached cleanly | One case comes within 0.2 mm of the needle | [sim_validation](eye_table_clear/sim_validation/README.md) |
| Feasibility | Which cases can no placement thread? | **58 physically blocked**, 349 blocked by the rules, 1277 reachable in principle. This placement threads 92% of the 1277 | Arms behind the shaft not modelled, so "reachable" is optimistic | [eye_feasibility](eye_feasibility/README.md) |
| Where blocked | Which eyes are out of reach? | Horizontal eyes within ~40 mm of the inside corner of the L; flat eyes under ~35 mm (threading up from the lowest row is impossible) | — | [eye_feasibility](eye_feasibility/README.md) |
| Ceiling | Best possible share of random trials | **44%**, for any placement under these rules | Each eye judged on its own | [eye_feasibility](eye_feasibility/README.md) |
| Dexterity | How comfortably are eyes reached? | No singular pose; no joint within 5% of a limit; wrist ≥ 79 mm past the RCM; jaw can tilt 15° in every direction for both arms at 1097 of 1179 cases | Slack checked against bracket and table only | [dexterity](eye_table_clear/dexterity/README.md) |
| Full trials | Share of random three-needle trials completed | **26%** with the other needles in place (34% if each eye is judged on its own) | Threading poses only, not the motion between them | [trials](eye_table_clear/trials/README.md) |
| Handoffs | How many thread handoffs do trials need? | 0 handoffs: 12%; 1: 11%; 2: 3% | — | [trials](eye_table_clear/trials/README.md) |
| Trial failures | Why do trials fail? | An eye can't be threaded at all: 66%; an arm hits another needle: 8%. An arm never hits the needle it is threading | — | [trials](eye_table_clear/trials/README.md) |
| dVRK cart | Can a Classic cart's Setup Joints hold it? | Only with psm1's last Setup Joint at **94°** (AMBF's model allows ±69°). Within ±69°, psm1 is off by 21 mm / 14°; psm2 is exact | The real Setup Joint ranges are not public; collisions between Setup Joints not checked | [suj](eye_table_clear/suj/README.md) |
| dVRK cart, other placements | Same check | `eye_default`: 136° needed. `table_clear`: 137° needed | Same as above | [eye_default](eye_default/suj/README.md), [table_clear](table_clear/suj/README.md) |
| Endoscope, one pose | How many eyes can a fixed camera see? | **~50%** with any scope (straight 596, 30° up 595, 30° down 594 of 1183) | Field of view not public; assumed 60° (40–80° gives 37–54%) | [camera](eye_table_clear/camera/README.md) |
| Endoscope, two poses | With one camera move between needles? | **69%** (813 of 1183) | The cart's ECM can't reach the second pose | [camera](eye_table_clear/camera/README.md) |
| Endoscope reach | Can the cart's ECM reach the best pose? | 30° up scope: yes (within 2 mm with Setup Joints inside ±69°). Straight and 30° down: no | Same Setup Joint range caveat | [camera](eye_table_clear/camera/README.md) |
