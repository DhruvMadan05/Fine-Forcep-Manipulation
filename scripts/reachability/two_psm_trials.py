#!/usr/bin/env python3
"""Simulated FFM Task 1 trials for a two-PSM placement.

two_psm.py judges each needle eye on its own. A real trial has three needles
standing at once - in random holes, eyes turned at random, each to be
threaded in a given direction and order - and one thread passing from arm to
arm. This samples many random trials and, for each, asks:

  1. Can each eye be threaded at all (two_psm.py's rules), now also checking
     both arms - at the threading pose and 20 mm back on the approach -
     against all three needles (ring and shank), not just the bracket?
  2. Who holds the thread? After an eye, the receiving arm has it. If the
     next eye needs the other arm to insert, the arms must hand the thread
     over first. The best role at each eye is chosen to need the fewest
     handoffs (the thread may start in either hand).

Moving between eyes is assumed to be done as in the simulator check: back
both tools out along their shafts, swing over, come in along the approach.
The thread itself (its stiffness and the part already threaded) is not
modelled.

Usage:
    python3 scripts/reachability/two_psm_trials.py --name eye_table_clear
Writes results/reachability/two_psm/<name>/trials/.
"""
import argparse
import collections
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_geometry import segment_distance  # noqa: E402
from eye_feasibility import needle_capsules  # noqa: E402
from place_psm import PARAM_NAMES  # noqa: E402
from psm_kinematics import PSMKinematics  # noqa: E402
from two_psm import ARMS, REPO_ROOT, ROLES, evaluate_pair, load_targets  # noqa: E402

RESULTS = REPO_ROOT / "results" / "reachability" / "two_psm"
NEEDLE_GAP = 0.001          # m an arm must keep from a needle


def hook_dims(doc):
    """Ring outer radius and shank half-width (m), as eye_feasibility.py."""
    from extract_eye_targets import HOOK_STL, hook_geometry
    from stl_mesh import TriMesh
    g = hook_geometry(HOOK_STL)
    s = doc["eye_hook"]["scale"]
    v = TriMesh.from_stl(HOOK_STL).tri.reshape(-1, 3)
    su = (g["shank_end"] - g["centre"]) / np.linalg.norm(g["shank_end"] - g["centre"])
    across = np.cross(g["axis"], su)
    hook = dict(doc["eye_hook"])
    hook["ring_outer_radius"] = float(np.abs((v[np.abs((v - g["centre"]) @ su) < 3.0]
                                              - g["centre"]) @ across).max() * s)
    hook["shank_half_width"] = float(np.abs((v[(v - g["centre"]) @ su > 20.0]
                                             - g["centre"]) @ across).max() * s)
    return hook


def caps_dist(capsA, capsB):
    """Smallest surface gap between two capsule lists [(a, b, r)]."""
    A1 = np.array([c[0] for c in capsA])
    B1 = np.array([c[1] for c in capsA])
    R1 = np.array([c[2] for c in capsA])
    A2 = np.array([c[0] for c in capsB])
    B2 = np.array([c[1] for c in capsB])
    R2 = np.array([c[2] for c in capsB])
    d = segment_distance(A1[:, None], B1[:, None], A2[None], B2[None]) - R1[:, None] - R2[None]
    return float(d.min())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="eye_table_clear")
    ap.add_argument("--trials", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run = RESULTS / args.name
    out = run / "trials"
    out.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((REPO_ROOT / "config" / "reachability.yaml").read_text())
    pl = yaml.safe_load((run / "placement.yaml").read_text())
    for k, v in pl.get("settings", {}).items():
        (cfg if k in cfg else cfg["two_psm"])[k] = v
    doc = load_targets(cfg["two_psm"])
    model = PSMKinematics.load()
    poses = {a: [pl["arms"][a]["bracket_frame"][k] for k in PARAM_NAMES] for a in ARMS}
    print("Evaluating the placement on every eye case...", flush=True)
    _, info, r, idx, cases, _ = evaluate_pair(cfg, doc, model, poses)
    H = len(cases)
    feas = {role: info["roles"][role]["feasible"][0] for role in ROLES}
    print(f"  {int((feas[ROLES[0]] | feas[ROLES[1]]).sum())}/{H} cases threadable on their own",
          flush=True)
    hook = hook_dims(doc)

    # needle geometry per (hole, orientation)
    by_hole = collections.defaultdict(dict)
    for i, c in enumerate(cases):
        by_hole[c["hole"]].setdefault(c["orientation"], i)
    holes = sorted(by_hole)
    hole_pos = {h: np.asarray(cases[by_hole[h]["horizontal"]]["hole_position"]) for h in holes}
    needle = {}

    def needle_of(i):
        key = (cases[i]["hole"], cases[i]["orientation"])
        if key not in needle:
            needle[key] = needle_capsules(cases[i], hook)
        return needle[key]

    # both arms' capsules for case i and role (threading pose and 20 mm back)
    def arm_caps(i, role):
        ins, rec = (ARMS if role == ROLES[0] else ARMS[::-1])
        out_caps = []
        for arm, keys in ((ins, ("in", "in_pre")), (rec, ("out", "out_pre"))):
            for k in keys:
                j = idx[k][i]
                for _, (a, b, rad) in r[arm]["caps"].items():
                    out_caps.append((a[0, j], b[0, j], rad))
        return out_caps

    caps_cache, block_cache = {}, {}

    def blocked(i, role, needle_case):
        """Does needle `needle_case`'s needle get in the arms' way at case i?"""
        key = (i, role, cases[needle_case]["hole"], cases[needle_case]["orientation"])
        if key not in block_cache:
            if (i, role) not in caps_cache:
                caps_cache[(i, role)] = arm_caps(i, role)
            block_cache[key] = caps_dist(caps_cache[(i, role)], needle_of(needle_case)) < NEEDLE_GAP
        return block_cache[key]

    def clash(i, j):
        return caps_dist(needle_of(i), needle_of(j)) < 0.0005

    rng = np.random.default_rng(args.seed)
    case_of = {(c["hole"], c["orientation"], c["direction"]): i for i, c in enumerate(cases)}
    dirs = collections.defaultdict(list)
    for c in cases:
        dirs[(c["hole"], c["orientation"])].append(c["direction"])

    stats = collections.Counter()
    handoff_hist = collections.Counter()
    fail_reason = collections.Counter()
    n_done = 0
    while n_done < args.trials:
        hs = rng.choice(len(holes), 3, replace=False)
        trial = []
        for k in hs:
            h = holes[k]
            o = ("horizontal", "vertical")[rng.integers(2)]
            dsel = dirs[(h, o)][rng.integers(2)]
            trial.append(case_of[(h, o, dsel)])
        if any(clash(trial[a], trial[b]) for a, b in ((0, 1), (0, 2), (1, 2))):
            stats["rejected_needles_clash"] += 1
            continue
        n_done += 1
        # roles that work at each eye, alone and with all needles present
        alone = [[role for role in ROLES if feas[role][i]] for i in trial]
        withn = [[role for role in alone[k]
                  if not any(blocked(i, role, j) for j in trial)]
                 for k, i in enumerate(trial)]
        ok_alone = all(alone)
        ok_needles = all(withn)
        stats["ok_alone"] += ok_alone
        stats["ok_needles"] += ok_needles
        if not ok_alone:
            fail_reason["an eye can't be threaded even on its own"] += 1
            continue
        if not ok_needles:
            own = any(not [role for role in alone[k] if not blocked(i, role, i)]
                      for k, i in enumerate(trial))
            fail_reason["an arm hits the needle it is threading" if own
                        else "an arm hits one of the other needles"] += 1
            continue
        # fewest handoffs: holder after each eye = the receiving arm
        best = {None: 0}
        for opts in withn:
            nxt = {}
            for holder, n in best.items():
                for role in opts:
                    ins = ARMS[ROLES.index(role)]
                    rec = ARMS[1 - ROLES.index(role)]
                    cost = n + (0 if holder in (None, ins) else 1)
                    nxt[rec] = min(nxt.get(rec, 99), cost)
            best = nxt
        h_min = min(best.values())
        handoff_hist[h_min] += 1
    N = args.trials
    p_case = np.mean([np.mean([(feas[ROLES[0]][i] | feas[ROLES[1]][i])
                               for i in range(H) if cases[i]["hole"] == h]) for h in holes])
    res = {"trials": N, "independent_estimate": float(p_case ** 3),
           "ok_alone": stats["ok_alone"] / N, "ok_with_needles": stats["ok_needles"] / N,
           "ok_no_handoff": handoff_hist[0] / N,
           "handoffs": {int(k): v / N for k, v in sorted(handoff_hist.items())},
           "fail_reasons": {k: v / N for k, v in fail_reason.most_common()},
           "rejected_for_needle_clash": stats["rejected_needles_clash"],
           "needle_gap_m": NEEDLE_GAP}
    (out / "summary.yaml").write_text(yaml.safe_dump(res, sort_keys=False))
    write_report(out, args.name, res)
    print(yaml.safe_dump(res, sort_keys=False))
    print(f"Wrote {out.relative_to(REPO_ROOT)}/ (start with README.md)")


def write_report(out, name, s):
    import matplotlib.pyplot as plt
    N = s["trials"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    labels = ["each eye alone,\ncubed (p³)", "each eye alone,\nsame trial", "with all 3 needles\nas obstacles",
              "...and no\nhandoffs"]
    vals = [s["independent_estimate"], s["ok_alone"], s["ok_with_needles"], s["ok_no_handoff"]]
    axes[0].bar(labels, [100 * v for v in vals], color=["#bbbbbb", "#9ecae1", "#3182bd", "#08519c"])
    for k, v in enumerate(vals):
        axes[0].text(k, 100 * v + 1, f"{100 * v:.0f}%", ha="center")
    axes[0].set_ylabel("random trials fully threadable (%)")
    axes[0].set_ylim(0, 100)
    axes[0].grid(axis="y", alpha=0.25)
    h = s["handoffs"]
    axes[1].bar([str(k) for k in h], [100 * v for v in h.values()], color="#3182bd")
    axes[1].set_xlabel("thread handoffs needed (fewest possible)")
    axes[1].set_ylabel("% of all trials")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle(f"`{name}`: {N:,} simulated Task 1 trials", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "trials.png", dpi=100)
    plt.close(fig)
    ok = s["ok_with_needles"]
    L = [f"# Simulated Task 1 trials - `{name}`", "",
         "*Generated by `scripts/reachability/two_psm_trials.py`. Geometry and kinematics, no "
         "simulator.*", "",
         f"{N:,} random trials, each like the challenge: three needles in three random holes, "
         "each eye turned horizontal or vertical at random, each to be threaded in a random "
         "direction, in a random order. Trials where two needles would overlap are redrawn "
         f"({s['rejected_for_needle_clash']:,} were).", "",
         "## Result", "",
         "| | trials fully threadable |", "|---|---:|",
         f"| estimate from single eyes (each eye's chance, cubed - the number in the main README) "
         f"| {100 * s['independent_estimate']:.0f}% |",
         f"| every eye threadable on its own, in the same trial | {100 * s['ok_alone']:.0f}% |",
         f"| ... with all three needles present as obstacles (arms kept {s['needle_gap_m'] * 1000:.0f} mm "
         f"from every ring and shank, at the threading pose and 20 mm back) | **{100 * ok:.0f}%** |",
         f"| ... and without handing the thread from one arm to the other | {100 * s['ok_no_handoff']:.0f}% |",
         "", "### Thread handoffs", "",
         "After an eye the receiving arm holds the thread; if the next eye needs the other arm "
         "to push it through, the arms hand it over first. With the roles chosen to need the "
         "fewest handoffs (the thread may start in either hand):", "",
         "| handoffs | share of all trials |", "|---:|---:|"]
    for k, v in s["handoffs"].items():
        L.append(f"| {k} | {100 * v:.0f}% |")
    L += ["", "### Why trials fail", "", "| reason | share of all trials |", "|---|---:|"]
    for k, v in s["fail_reasons"].items():
        L.append(f"| {k} | {100 * v:.0f}% |")
    L += ["", "![trials](trials.png)", "",
          "## Assumptions", "",
          "- Each eye uses two_psm.py's rules and joint solutions. The arms are checked against "
          "all three needles here (the placement search checked only the bracket and table).",
          "- Between eyes both tools back out along their shafts, swing over and come in along "
          "the approach, as in the simulator check; those moves are not collision-checked "
          "against the needles.",
          "- The thread is not modelled: neither its stiffness nor the length already pulled "
          "through earlier eyes.", ""]
    (out / "README.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
