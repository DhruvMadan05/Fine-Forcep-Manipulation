#!/usr/bin/env python3
"""Side-by-side comparison of every two-PSM placement in
results/reachability/two_psm/*/ - writes results/reachability/two_psm/README.md
with a table, a bar chart and top views of each placement.

If results/reachability/two_psm/recommendation.md exists, it is included at
the top (hand-written conclusions; everything else is generated).

Usage:
    python3 scripts/reachability/two_psm_compare.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from place_psm import DEFAULT_CFG, DEFAULT_TARGETS, PARAM_NAMES, RESULTS_DIR  # noqa: E402
from psm_kinematics import PSMKinematics  # noqa: E402

ROOT = RESULTS_DIR / "two_psm"
ARMS = ("psm1", "psm2")
ORDER = ["first_try", "default", "home", "conservative", "table_clear", "tilt45"]
DESCRIPTION = {
    "first_try": "first search, before the approach-along-the-axis rule (kept for comparison)",
    "default": "approach along the hole axis required",
    "home": "+ parked arms must clear each other",
    "conservative": "+ parked arms clear, joints 9° inside limits, 30 mm insertion "
                    "headroom, receiving jaw 5 mm off the plate",
    "table_clear": "conservative + arm bodies at least 50 mm above the table",
    "tilt45": "+ parked arms clear, base tilt up to 45° per axis (30° elsewhere)",
}


def load_runs():
    runs = []
    names = sorted((p.name for p in ROOT.iterdir() if (p / "placement.yaml").exists()),
                   key=lambda n: (ORDER.index(n) if n in ORDER else 99, n))
    for n in names:
        d = ROOT / n
        pl = yaml.safe_load((d / "placement.yaml").read_text())
        run = {"name": n, "pl": pl, "dir": d}
        sens = d / "sensitivity" / "sensitivity.csv"
        if sens.exists():
            rows = list(csv.DictReader(open(sens)))
            # share of disturbed placements that still thread (almost) everything
            for kind, size in (("pos", "20"), ("ang", "5")):
                v = np.array([float(r["hole_fraction"]) for r in rows
                              if r["kind"] == kind and r["size"] == size])
                run[f"sens_{kind}"] = (v >= 0.95).mean() * 100 if len(v) else None
        sim = d / "sim_validation" / "samples.csv"
        if sim.exists():
            rows = list(csv.DictReader(open(sim)))
            tip = np.array([max(float(r["psm1_tip_err_mm"]), float(r["psm2_tip_err_mm"])) for r in rows])
            jerr = np.array([max(float(r["psm1_joint_err_deg"]), float(r["psm2_joint_err_deg"]))
                             for r in rows])
            run["sim"] = {"n": len(rows), "ok": int(((tip <= 2) & (jerr <= 5)).sum()),
                          "gap": min(float(r["mesh_gap_mm"]) for r in rows)}
        runs.append(run)
    return runs


def table_gap(cov):
    t = cov.get("arm_body_above_table_mm")
    return min(v["min"] for v in t.values()) if t else None


def fmt(v, f="{:.0f}", none="-"):
    return none if v is None else f.format(v)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from two_psm_report import ARM_COLOR, _caps_at_rest, _draw_arm, _draw_boxes

    runs = load_runs()
    cfg = yaml.safe_load(Path(DEFAULT_CFG).read_text())
    targets_doc = yaml.safe_load(Path(DEFAULT_TARGETS).read_text())
    model = PSMKinematics.load()

    # bar chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    names = [r["name"] for r in runs]
    y = np.arange(len(runs))
    holes = [int(r["pl"]["coverage"]["holes_threadable"].split("/")[0]) for r in runs]
    total = int(runs[0]["pl"]["coverage"]["holes_threadable"].split("/")[1])
    axes[0].barh(y, holes, color="#2a9d4b")
    for yi, h in zip(y, holes):
        axes[0].text(h + 3, yi, f"{h}", va="center")
    axes[0].set_xlim(0, total * 1.12)
    axes[0].set_title(f"Holes threadable (of {total})")
    for k, (key, col, lab) in enumerate((("sens_pos", "#2f6db3", "moved 20 mm"),
                                         ("sens_ang", "#8fb3e0", "turned 5°"))):
        vals = [r.get(key) for r in runs]
        yy = y - 0.2 + 0.4 * k
        axes[1].barh(yy, [v if v is not None else 0 for v in vals], height=0.38, color=col, label=lab)
        for yi, v in zip(yy, vals):
            axes[1].text((v or 0) + 1, yi, fmt(v, "{:.0f}%", "not run"), va="center", fontsize=8)
    axes[1].set_xlim(0, 118)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8, frameon=False)
    axes[1].set_title("% of randomly misplaced setups still\nthreading 95%+ of the holes")
    home = [r["pl"]["coverage"]["home_pose"]["arm_gap_mm"] for r in runs]
    axes[2].barh(y, home, color=["#c9302c" if h < 5 else "#2a9d4b" for h in home])
    axes[2].axvline(0, color="k", lw=0.8)
    for yi, h in zip(y, home):
        axes[2].text(h + (2 if h >= 0 else -2), yi, f"{h:.0f} mm", va="center",
                     ha="left" if h >= 0 else "right")
    axes[2].set_title("Gap between the arms when parked\n(negative = they overlap)")
    for ax in axes:
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.grid(alpha=0.25, axis="x")
    lim = max(abs(min(home)), max(home)) * 1.4 + 10
    axes[2].set_xlim(-lim, lim)
    fig.tight_layout()
    fig.savefig(ROOT / "comparison.png", dpi=120)
    plt.close(fig)

    # top views
    from place_psm import PlacementProblem
    prob = PlacementProblem(cfg, targets_doc, model, hole_subsample=1)
    ncol = min(3, len(runs))
    nrow = int(np.ceil(len(runs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 5.4 * nrow), squeeze=False)
    for ax, r in zip(axes.flat, runs):
        half = r["pl"]["settings"]["table_half_size_m"] * 1000
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((-half, -half), 2 * half, 2 * half, fc="#f3ead8", ec="#b59a6a", zorder=0))
        for a in ARMS:
            p = [r["pl"]["arms"][a]["bracket_frame"][k] for k in PARAM_NAMES]
            caps = {k: (A[0], B[0], rr) for k, (A, B, rr) in _caps_at_rest(model, cfg, p).items()}
            _draw_arm(ax, caps, (0, 1), ARM_COLOR[a], alpha=0.3)
            ax.plot(p[0] * 1000, p[1] * 1000, "k+", ms=10, mew=2)
            ax.annotate(a, (p[0] * 1000, p[1] * 1000), xytext=(5, 5), textcoords="offset points",
                        fontsize=9)
        _draw_boxes(ax, prob, (0, 1))
        ax.set_xlim(-800, 800)
        ax.set_ylim(-800, 800)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
        ax.set_title(f"{r['name']}: {r['pl']['coverage']['holes_threadable']} holes", fontsize=11)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
    for ax in list(axes.flat)[len(runs):]:
        ax.axis("off")
    fig.suptitle("Each placement from above, arms parked (tools straight, 40 mm in); "
                 "+ = RCM, grey = bracket, beige = table", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "top_views.png", dpi=110)
    plt.close(fig)

    # README
    lines = ["# Two-PSM placements on the Task 1 bracket - comparison", "",
             "*Tables and figures generated by `scripts/reachability/two_psm_compare.py`; each "
             "placement's own folder has the full report (start with its README.md).*", ""]
    rec = ROOT / "recommendation.md"
    if rec.exists():
        lines += [rec.read_text().strip(), ""]
    lines += ["## The placements", "",
              "| placement | what's different | holes threadable | either arm can insert | "
              "corner | closest the arms get | parked arms gap | arm bodies above table | "
              "tolerance: 20 mm / 5° off | simulator check |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in runs:
        c = r["pl"]["coverage"]
        gap = c["arm_gap_mm"]["min"] if c.get("arm_gap_mm") else None
        sim = r.get("sim")
        simtxt = (f"{sim['ok']}/{sim['n']} holes reached cleanly" if sim else "not run")
        lines.append(
            f"| [`{r['name']}`]({r['name']}/README.md) | {DESCRIPTION.get(r['name'], '')} | "
            f"{c['holes_threadable']} | {c['either_arm_can_insert']} | {c['corner_points']['either']} | "
            f"{fmt(gap, '{:.0f} mm')} | {c['home_pose']['arm_gap_mm']:.0f} mm | "
            f"{fmt(table_gap(c), '{:.0f} mm')} | "
            f"{fmt(r.get('sens_pos'), '{:.0f}%')} / {fmt(r.get('sens_ang'), '{:.0f}%')} | {simtxt} |")
    lines += ["",
              "- *holes threadable*: both arms reach the hole (inserting arm on the inner face, "
              "receiving arm just outside the outer face) and a point 20 mm back along the hole "
              "axis, clear of the bracket, the table and each other.",
              "- *arm bodies above table*: how low the bulky parts (everything but the tool) "
              "come over the table top. Small values are why a few degrees of placement error "
              "can make an arm unusable.",
              "- *tolerance*: share of random disturbed placements - both arms moved 20 mm, or "
              "turned 5° about their RCM - that still thread at least 95% of the holes. At "
              "5 mm / 2° every placement keeps 100%; see each `sensitivity/README.md`.",
              "- *simulator check*: holes where both simulated AMBF arms ended within 5° on every "
              "joint and 2 mm of the target - see each `sim_validation/README.md`.", "",
              "![comparison](comparison.png)", "", "![top views](top_views.png)", "",
              "## Where to put the arms", "",
              "RCM position in mm in the bracket frame (z = height above the table), tool tilt "
              "from vertical with all joints at 0, and the compass heading the arm body extends "
              "toward (0° = +x, 90° = +y).", "",
              "| placement | arm | RCM x | RCM y | RCM z | tool tilt | arm body toward |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in runs:
        for a in ARMS:
            p = r["pl"]["arms"][a]["plain"]
            lines.append(f"| {r['name']} | {a} | {p['rcm_mm'][0]:.0f} | {p['rcm_mm'][1]:.0f} | "
                         f"{p['rcm_mm'][2]:.0f} | {p['tool_tilt_from_vertical_deg']:.0f}° | "
                         f"{p['arm_body_heading_deg']:.0f}° |")
    lines += ["", "## Reproduce", "", "```bash"]
    for r in runs:
        cmd = r["pl"].get("search", {}).get("command")
        if cmd and f"--name {r['name']}" not in cmd:
            lines.append(f"# {r['name']}: found by an older version of the search "
                         "(different rules), not reproducible as is")
        elif cmd:
            lines.append(cmd)
    lines += ["python3 scripts/reachability/two_psm_sensitivity.py --name <placement>",
              "source scripts/env.sh && python3 scripts/reachability/validate_two_psm_sim.py "
              "--name <placement> --every 3",
              "python3 scripts/reachability/two_psm_compare.py", "```", ""]
    (ROOT / "README.md").write_text("\n".join(lines))
    print(f"Wrote {ROOT.relative_to(RESULTS_DIR.parents[1])}/README.md")


if __name__ == "__main__":
    main()
