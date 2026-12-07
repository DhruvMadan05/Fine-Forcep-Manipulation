#!/usr/bin/env python3
"""How much does a two-PSM placement suffer if the arms are not put exactly
where two_psm.py says?

For each error size, both arms' RCM poses are disturbed at random - each arm
moved by exactly that distance in a random direction, or turned by exactly
that angle about a random axis - many times over. The joints are re-solved
for every disturbed placement (a real arm would just aim differently), and
the holes that are still threadable under the same rules are counted.

Outputs in results/reachability/two_psm/<name>/sensitivity/:
  README.md             - plain-language summary
  coverage_vs_error.png - threadable holes vs position / angle error
  fragile_holes.png     - per hole: how often it survives a typical error
  sensitivity.csv       - every sample

Usage:
    python3 scripts/reachability/two_psm_sensitivity.py --name default
    python3 scripts/reachability/two_psm_sensitivity.py --name default --samples 20   # quicker
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from place_psm import DEFAULT_CFG, DEFAULT_TARGETS, PARAM_NAMES, RESULTS_DIR  # noqa: E402
from psm_kinematics import PSMKinematics  # noqa: E402
from two_psm import ARMS, ArmModel, build_targets, home_check, load_targets, pair_holes  # noqa: E402

POS_MM = [2, 5, 10, 20]
ANG_DEG = [1, 2, 5, 10]
TYPICAL = ("pos", 5)   # the error used for the per-hole map


def perturb(params, kind, size, rng, n):
    """n disturbed copies of params (6,): moved `size` mm or turned `size` deg."""
    out = np.repeat(np.asarray(params, float)[None], n, axis=0)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    if kind == "pos":
        out[:, :3] += v * size / 1000.0
    else:
        R0 = Rotation.from_euler("ZYX", np.deg2rad(params[3:6]))
        R = Rotation.from_rotvec(v * np.deg2rad(size)) * R0      # turn about the RCM
        out[:, 3:6] = np.rad2deg(R.as_euler("ZYX"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="default")
    ap.add_argument("--samples", type=int, default=40, help="Random placements per error size")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run_dir = RESULTS_DIR / "two_psm" / args.name
    out_dir = run_dir / "sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(DEFAULT_CFG).read_text())
    placement = yaml.safe_load((run_dir / "placement.yaml").read_text())
    for k, v in placement.get("settings", {}).items():
        (cfg if k in cfg else cfg["two_psm"])[k] = v
    cfg2 = cfg["two_psm"]
    # A required clearance above the table is a design margin, there to absorb
    # placement error; what matters here is whether a misplaced arm actually
    # touches the table, so judge the disturbed placements without it.
    cfg2["table_clearance_m"] = 0.0
    targets_doc = load_targets(cfg2)
    model = PSMKinematics.load()
    poses = {a: np.array([placement["arms"][a]["bracket_frame"][k] for k in PARAM_NAMES])
             for a in ARMS}
    targets, idx, holes = build_targets(targets_doc, cfg2["receive_standoff_m"], 1,
                                        cfg2.get("approach_check_m", 0.0),
                                        receive_cone_deg=cfg2.get("receive_cone_deg"),
                                        insert_cone_deg=cfg2.get("insert_cone_deg"))
    arm = ArmModel(cfg, targets_doc, model, targets)
    rng = np.random.default_rng(args.seed)

    def evaluate(p1, p2):
        r1, r2 = arm.evaluate(p1, 60), arm.evaluate(p2, 60)
        home = home_check(model, cfg, arm.prob, p1, p2)
        _, info = pair_holes(r1, r2, idx, cfg2, home)
        # which arm, if any, can no longer reach anything because its body
        # (base, column, ...) now hits the table or bracket
        lost = []
        for a, r in zip(ARMS, (r1, r2)):
            body = (r["reason"] == "arm_body_collision").sum(axis=1)
            lost.append(np.where((r["ok"].sum(axis=1) == 0) & (body > 0), a, ""))
        info["body_hit"] = np.array(["+".join(x for x in pair if x) for pair in zip(*lost)])
        return info, home

    t0 = time.time()
    base_info, _ = evaluate(poses["psm1"][None], poses["psm2"][None])
    base = float(base_info["hole_frac"][0])
    rows, per_hole = [], None
    for kind, sizes in (("pos", POS_MM), ("ang", ANG_DEG)):
        for size in sizes:
            p = {a: perturb(poses[a], kind, size, rng, args.samples) for a in ARMS}
            info, home = evaluate(p["psm1"], p["psm2"])
            for i in range(args.samples):
                rows.append({"kind": kind, "size": size, "sample": i,
                             "holes_threadable": int(info["any"][i].sum()),
                             "hole_fraction": round(float(info["hole_frac"][i]), 4),
                             "corner_fraction": round(float(info["corner_frac"][i]), 4),
                             "home_gap_mm": round(float(home[0][i]) * 1000, 1),
                             "arm_body_hits_scene": info["body_hit"][i]})
            if (kind, size) == TYPICAL:
                per_hole = info["any"].mean(axis=0)
            fr = info["hole_frac"]
            print(f"  {kind} {size:>3}: median {np.median(fr) * 100:5.1f}% "
                  f"(10th pct {np.percentile(fr, 10) * 100:5.1f}%)  [{time.time() - t0:.0f}s]",
                  flush=True)

    with open(out_dir / "sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plots(out_dir, rows, base, holes, per_hole)
    readme(out_dir, args.name, rows, base, len(holes), per_hole, args.samples,
           unit="needle-eye cases" if "eye_direction" in holes[0] else "holes")
    print(f"Wrote {out_dir.relative_to(RESULTS_DIR.parents[1])}/ (start with README.md)")


def _stats(rows, kind, sizes):
    med, lo, hi = [], [], []
    for s in sizes:
        v = np.array([r["hole_fraction"] for r in rows if r["kind"] == kind and r["size"] == s]) * 100
        med.append(np.median(v)); lo.append(np.percentile(v, 10)); hi.append(np.percentile(v, 90))
    return np.array(med), np.array(lo), np.array(hi)


def plots(out_dir, rows, base, holes, per_hole):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (kind, sizes, xlabel, title) in zip(axes, (
            ("pos", POS_MM, "distance each arm's RCM is moved (mm, random direction)",
             "Arms put in the wrong place"),
            ("ang", ANG_DEG, "angle each arm is turned about its RCM (deg, random axis)",
             "Arms put at the wrong angle"))):
        med, lo, hi = _stats(rows, kind, sizes)
        x = np.r_[0, sizes]
        ax.fill_between(x, np.r_[base * 100, lo], np.r_[base * 100, hi], color="#2f6db3", alpha=0.18,
                        label="10th-90th percentile")
        ax.plot(x, np.r_[base * 100, med], "-o", color="#2f6db3", label="median")
        for s in sizes:
            v = [r["hole_fraction"] * 100 for r in rows if r["kind"] == kind and r["size"] == s]
            ax.scatter(np.full(len(v), s) + np.random.default_rng(s).uniform(-0.15, 0.15, len(v)) * s / 5,
                       v, s=8, color="0.4", alpha=0.4)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel(("eye cases" if "eye_direction" in holes[0] else "holes")
                       + " still threadable (%)")
    axes[0].legend(loc="lower left")
    fig.suptitle("How much placement error the arms can tolerate "
                 "(joints re-solved for every disturbed placement)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "coverage_vs_error.png", dpi=120)
    plt.close(fig)

    if per_hole is None:
        return
    if "eye_direction" in holes[0]:
        # needle eyes: one dot per bracket hole, averaged over its eye cases
        ids = list(dict.fromkeys(h["hole"] for h in holes))
        hid = np.array([h["hole"] for h in holes])
        per_hole = np.array([per_hole[hid == i].mean() for i in ids])
        first = {h["hole"]: h for h in reversed(holes)}
        holes = [dict(first[i], position=first[i]["hole_position"]) for i in ids]
    plates = sorted({h["plate"] for h in holes})
    fig, axes = plt.subplots(1, len(plates), figsize=(13, 5.8))
    pos = np.array([h["position"] for h in holes]) * 1000
    for ax, plate in zip(np.atleast_1d(axes), plates):
        sel = np.array([h["plate"] == plate for h in holes])
        along = 1 if plate == "plate_x" else 0
        sc = ax.scatter(pos[sel, along], pos[sel, 2], c=per_hole[sel] * 100, cmap="RdYlGn",
                        vmin=0, vmax=100, s=36, edgecolors="0.3", linewidths=0.3)
        ax.set_title(f"{'Plate facing -x' if plate == 'plate_x' else 'Plate facing +y'} ({plate})")
        ax.set_xlabel(f"position along the plate, {'y' if along == 1 else 'x'} (mm)")
        ax.set_ylabel("height above table (mm)")
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
    cb = fig.colorbar(sc, ax=axes, shrink=0.8)
    cb.set_label("% of disturbed placements where the hole still works")
    fig.suptitle(f"Which holes are fragile: both arms misplaced by {TYPICAL[1]} mm "
                 "in random directions", fontsize=12)
    fig.savefig(out_dir / "fragile_holes.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def readme(out_dir, name, rows, base, n_holes, per_hole, samples, unit="holes"):
    pm, pl, _ = _stats(rows, "pos", POS_MM)
    am, al, _ = _stats(rows, "ang", ANG_DEG)
    lines = [f"# Placement error tolerance - `{name}`", "",
             "*Generated by `scripts/reachability/two_psm_sensitivity.py`.*", "",
             f"Both arms' RCM poses were disturbed at random, {samples} times per error size: "
             "each arm moved by exactly the stated distance in a random direction, or turned by "
             "exactly the stated angle about a random axis through its RCM. The joints were "
             f"re-solved each time and the threadable {unit} counted with the same rules as the "
             "main analysis, except that the arm bodies only have to stay clear of the table, "
             "not keep any required margin above it (that margin exists to absorb this error).", "",
             f"Exact placement: **{base * n_holes:.0f} of {n_holes} {unit}** "
             f"({base * 100:.0f}%).", "",
             f"| error | median {unit} threadable | worst 10% of placements | "
             "placements where an arm body hits the table or bracket |",
             "|---|---:|---:|---:|"]

    def body(kind, size):
        v = [r for r in rows if r["kind"] == kind and r["size"] == size]
        n = sum(1 for r in v if r.get("arm_body_hits_scene"))
        return f"{n}/{len(v)}"

    for s, m, lo in zip(POS_MM, pm, pl):
        lines.append(f"| moved {s} mm | {m:.0f}% | {lo:.0f}% | {body('pos', s)} |")
    for s, m, lo in zip(ANG_DEG, am, al):
        lines.append(f"| turned {s}° | {m:.0f}% | {lo:.0f}% | {body('ang', s)} |")
    lines += ["", f"*Worst 10%*: one in ten disturbed placements threads this share of {unit} or "
              "fewer. Losses tend to be all or nothing: when an arm's base, column or carriage "
              "ends up touching the table or the bracket, that arm can't be used at all, which "
              "the last column counts. The margin that protects against this is the "
              "*bulky parts above the table* figure in the main README.", "",
              "![coverage vs error](coverage_vs_error.png)", ""]
    if per_hole is not None:
        lines += ["![fragile holes](fragile_holes.png)", "",
                  f"Each hole coloured by how often it still works"
                  + (" (averaged over its eye turns and thread directions)" if unit != "holes" else "")
                  + " when both arms are "
                  f"{TYPICAL[1]} mm off. Red holes are the first to go - typically where an arm "
                  "already works near a joint limit or close to the plate.", ""]
    lines += ["Raw numbers: [`sensitivity.csv`](sensitivity.csv).", ""]
    (out_dir / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
