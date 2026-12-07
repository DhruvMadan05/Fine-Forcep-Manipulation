#!/usr/bin/env python3
"""How comfortably does a two-PSM placement thread each needle eye?

two_psm.py says yes or no per case. This measures, for every threadable case
and both arms at the joint values two_psm.py found (holes.csv):

  - distance from singularity. The PSM is a remote-centre (spherical) arm
    plus a 3-joint wrist; inside its joint limits it has no singular pose
    except with the wrist at the RCM itself, and the wrist's own singular
    pose (pitch at 90 deg) is past its 80 deg limits. A single condition
    number mostly measures the 20:1 size ratio of arm and wrist, so instead:
    how deep the wrist is past the RCM (insertion; small = near the RCM
    singularity) and how far the jaw is bent off the shaft (near 80 deg in
    one plane = at the wrist limits).
  - joint headroom: how far the closest joint is from its limit (degrees, or
    mm for insertion), and which joint it is.
  - orientation slack: with the jaw tip held at the same point, can the jaw
    also point 15 deg / 30 deg off the nominal direction (8 directions each)?
    Checked with IK and the bracket/table collision check of the search (the
    other arm and the needle are not checked here). A case that only works at
    one exact angle is fragile to calibration and thread-angle error.

Usage:
    python3 scripts/reachability/two_psm_dexterity.py --name eye_table_clear
Writes results/reachability/two_psm/<name>/dexterity/.
"""
import argparse
import copy
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from place_psm import PARAM_NAMES, PlacementProblem, placement_R  # noqa: E402
from psm_kinematics import PSMKinematics  # noqa: E402
from two_psm import REPO_ROOT, load_targets  # noqa: E402

RESULTS = REPO_ROOT / "results" / "reachability" / "two_psm"
ARMS = ("psm1", "psm2")
JOINTS = ("yaw", "pitch", "insertion", "roll", "wrist_pitch", "jaw")
TILTS = (15.0, 30.0)
N_AZ = 8


def tilted(d, deg, n):
    """n unit vectors `deg` off d, evenly around it."""
    d = d / np.linalg.norm(d)
    e1 = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    a = np.radians(deg)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.cos(a) * d + np.sin(a) * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="eye_table_clear")
    args = ap.parse_args()
    run = RESULTS / args.name
    out = run / "dexterity"
    out.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((REPO_ROOT / "config" / "reachability.yaml").read_text())
    pl = yaml.safe_load((run / "placement.yaml").read_text())
    for k, v in pl.get("settings", {}).items():
        (cfg if k in cfg else cfg["two_psm"])[k] = v
    cfg2 = cfg["two_psm"]
    doc = load_targets(cfg2)
    by_id = {t["id"]: t for t in doc["targets"]}
    model = PSMKinematics.load()
    poses = {a: np.array([pl["arms"][a]["bracket_frame"][k] for k in PARAM_NAMES]) for a in ARMS}
    standoff = cfg2["receive_standoff_m"]

    rows = [r for r in csv.DictReader(open(run / "holes.csv")) if r["best_role"]]
    lim = model.limits
    out_rows = []
    # dexterity + joint headroom at the found joints
    for a in ARMS:
        Q = np.array([[float(r[f"{a}_{j}"]) for j in JOINTS] for r in rows])
        T = model.fk(Q)
        _, wp, _ = model.shaft_points(Q)
        shaft = wp / np.linalg.norm(wp, axis=1, keepdims=True)
        bend = np.degrees(np.arccos(np.clip((T[:, :3, 1] * shaft).sum(1), -1, 1)))
        depth = np.linalg.norm(wp, axis=1)
        lo, hi = lim[:, 0], lim[:, 1]
        dist = np.minimum(Q - lo, hi - Q)
        dist_disp = np.where(np.arange(6) == 2, dist * 1000, np.degrees(dist))   # mm / deg
        # compare joints on a common scale: fraction of the range
        frac = dist / (hi - lo)
        worst = frac.argmin(axis=1)
        for i, r in enumerate(rows):
            if a == ARMS[0]:
                out_rows.append({"case": r["hole"], "inserting": r["best_role"].split("_")[0]})
            o = out_rows[i]
            o[f"{a}_role"] = "inserts" if o["inserting"] == a else "receives"
            o[f"{a}_wrist_depth_mm"] = round(float(depth[i]) * 1000, 1)
            o[f"{a}_wrist_bend_deg"] = round(float(bend[i]), 1)
            o[f"{a}_closest_joint"] = JOINTS[worst[i]]
            o[f"{a}_closest_joint_headroom"] = round(float(dist_disp[i, worst[i]]), 1)
            o[f"{a}_headroom_frac"] = round(float(frac[i, worst[i]]), 4)

    # orientation slack: IK at the same tip, jaw tilted off the nominal direction
    pcfg = copy.deepcopy(cfg)
    pcfg["approach_cone_deg"] = 3.0
    for a in ARMS:
        # tilt around the jaw direction the arm actually uses (within the
        # role's cone of the thread direction), at the same tip point
        Q = np.array([[float(r[f"{a}_{j}"]) for j in JOINTS] for r in rows])
        tip_b, axis_b = model.tip_and_axis(Q)
        Rb = placement_R(poses[a][None])[0]
        tips = tip_b @ Rb.T + poses[a][:3]
        used = axis_b @ Rb.T
        tg, owner = [], []
        for i, (r, o) in enumerate(zip(rows, out_rows)):
            tip, nominal = tips[i], used[i]
            for t_i, deg in enumerate(TILTS):
                for v in tilted(nominal, deg, N_AZ):
                    tg.append({"id": f"{r['hole']}_{a}_{deg}", "type": "hole",
                               "position": tip.tolist(), "approach": v.tolist()})
                    owner.append((i, t_i))
        prob = PlacementProblem(pcfg, {"targets": tg, "collision_boxes": doc["collision_boxes"],
                                       "bracket": doc["bracket"]}, model)
        _, info = prob.evaluate(poses[a][None], iters=100, detail=True)
        ok = info["ok"][0]
        owner = np.array(owner)
        for t_i, deg in enumerate(TILTS):
            for i in range(len(rows)):
                m = (owner[:, 0] == i) & (owner[:, 1] == t_i)
                out_rows[i][f"{a}_slack_{deg:.0f}deg"] = round(float(ok[m].mean()), 3)
        print(f"{a}: orientation slack checked at {len(tg)} tilted targets", flush=True)

    with open(out / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    write_report(out, args.name, out_rows, [by_id[r["hole"]] for r in rows], len(doc["targets"]))
    print(f"Wrote {out.relative_to(REPO_ROOT)}/ (start with README.md)")


def write_report(out, name, rows, cases, n_all):
    import matplotlib.pyplot as plt
    from eye_maps import CASE_NAMES, case_kind, case_maps
    depth = np.array([[r[f"{a}_wrist_depth_mm"] for a in ARMS] for r in rows])
    bend = np.array([[r[f"{a}_wrist_bend_deg"] for a in ARMS] for r in rows])
    head = np.array([[r[f"{a}_headroom_frac"] for a in ARMS] for r in rows])
    s15 = np.array([[r[f"{a}_slack_15deg"] for a in ARMS] for r in rows])
    s30 = np.array([[r[f"{a}_slack_30deg"] for a in ARMS] for r in rows])
    slack = np.minimum(s15[:, 0], s15[:, 1])
    case_maps(out / "slack_maps.png", cases,
              f"`{name}`: share of jaw directions 15° off the one used that both arms can still reach",
              values=slack, cmap="RdYlGn", vmin=0, vmax=1, cbar_label="share of 8 directions")
    case_maps(out / "headroom_maps.png", cases,
              f"`{name}`: headroom of the joint closest to its limit (worse of the two arms)",
              values=100 * head.min(1), cmap="RdYlGn", vmin=0, vmax=30,
              cbar_label="% of that joint's range")

    fig, axes = plt.subplots(1, 4, figsize=(19, 4))
    for k, a in enumerate(ARMS):
        axes[0].hist(depth[:, k], bins=40, alpha=0.5, label=a)
        axes[1].hist(bend[:, k], bins=40, range=(0, 120), alpha=0.5, label=a)
        axes[2].hist(100 * head[:, k], bins=40, range=(0, 50), alpha=0.5, label=a)
        axes[3].hist([s15[:, k], s30[:, k]], bins=9, range=(0, 1.0001), alpha=0.6,
                     label=[f"{a}, 15° off", f"{a}, 30° off"])
    axes[0].set_xlabel("wrist distance past the RCM (mm)")
    axes[1].set_xlabel("jaw bend off the shaft (deg)")
    axes[2].set_xlabel("closest joint's headroom (% of its range)")
    axes[3].set_xlabel("share of tilted jaw directions still reachable")
    for ax in axes:
        ax.set_ylabel("cases")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.suptitle(f"`{name}`: how comfortably each threadable case is reached", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "distributions.png", dpi=100)
    plt.close(fig)

    jc = {a: {} for a in ARMS}
    for a in ARMS:
        for r in rows:
            jc[a][r[f"{a}_closest_joint"]] = jc[a].get(r[f"{a}_closest_joint"], 0) + 1
    kind = [case_kind(c) for c in cases]
    tight = head.min(1) < 0.05
    L = [f"# How comfortably `{name}` threads each needle eye", "",
         "*Generated by `scripts/reachability/two_psm_dexterity.py`, from the joint values in "
         "`../holes.csv`. Pure kinematics, no simulator.*", "",
         f"Of the {len(rows)} threadable cases (of {n_all}), how well placed is each arm?", "",
         "## Singularities: none in reach", "",
         "The PSM is a remote-centre arm (yaw, pitch and insertion move the shaft like "
         "spherical coordinates about the RCM) carrying a 3-joint wrist. Inside its joint limits "
         "it has no singular pose except with the wrist at the RCM itself, and the wrist's own "
         "singular pose (pitch at 90°) is past its 80° limits. So the useful questions are how "
         "far each arm stays from those, and from its joint limits:", "",
         "| | psm1 | psm2 |", "|---|---:|---:|",
         f"| wrist distance past the RCM, smallest / median | {depth[:, 0].min():.0f} / "
         f"{np.median(depth[:, 0]):.0f} mm | {depth[:, 1].min():.0f} / {np.median(depth[:, 1]):.0f} mm |",
         f"| jaw bend off the shaft, median / largest | {np.median(bend[:, 0]):.0f}° / "
         f"{bend[:, 0].max():.0f}° | {np.median(bend[:, 1]):.0f}° / {bend[:, 1].max():.0f}° |",
         f"| headroom of the joint closest to its limit, median (% of its range) | "
         f"{100 * np.median(head[:, 0]):.0f}% | {100 * np.median(head[:, 1]):.0f}% |",
         f"| that joint, most often | {max(jc['psm1'], key=jc['psm1'].get)} | "
         f"{max(jc['psm2'], key=jc['psm2'].get)} |",
         f"| cases with a joint within 5% of its limit | {(head[:, 0] < 0.05).sum()} | "
         f"{(head[:, 1] < 0.05).sum()} |", "",
         "The search kept every rotary joint 9° inside its limits, so no case is right at a "
         "limit; the headroom shows how much is left beyond that.", "",
         "## Orientation slack", "",
         "With the jaw tip held still, can the jaw also point 15° or 30° off the direction it "
         "uses at that case (8 directions each)? A case that only works at one exact angle is fragile to "
         "calibration error and to the thread not leaving the jaws straight. Only the bracket "
         "and the table are checked here, not the other arm or the needle.", "",
         "| | psm1 | psm2 |", "|---|---:|---:|",
         f"| cases where every direction 15° off works | {(s15[:, 0] == 1).sum()} | "
         f"{(s15[:, 1] == 1).sum()} |",
         f"| cases where no direction 15° off works | {(s15[:, 0] == 0).sum()} | "
         f"{(s15[:, 1] == 0).sum()} |",
         f"| median share of directions 30° off that work | {np.median(s30[:, 0]):.2f} | "
         f"{np.median(s30[:, 1]):.2f} |", "",
         "### By eye case", "",
         "| eye case | cases | both arms keep every 15° tilt | either arm keeps none | "
         "a joint within 5% of its limit |", "|---|---:|---:|---:|---:|"]
    for kk in CASE_NAMES:
        m = np.array([x == kk for x in kind])
        if not m.any():
            continue
        L.append(f"| {CASE_NAMES[kk]} | {m.sum()} | {((s15.min(1) == 1) & m).sum()} | "
                 f"{((s15.min(1) == 0) & m).sum()} | {(tight & m).sum()} |")
    L += ["", "![slack maps](slack_maps.png)", "", "![headroom maps](headroom_maps.png)", "",
          "![distributions](distributions.png)", "",
          "Per case and arm: [`cases.csv`](cases.csv).", ""]
    (out / "README.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
