"""Figures, CSV and a plain-language README for two_psm.py results.

Kept separate from two_psm.py so the search itself doesn't need matplotlib.
"""
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from arm_geometry import arm_capsules
from place_psm import PARAM_NAMES, placement_R
from psm_kinematics import JOINT_LABELS

REPO_ROOT = Path(__file__).resolve().parents[2]
ARMS = ("psm1", "psm2")
ROLES = ("psm1_inserts", "psm2_inserts")
ARM_COLOR = {"psm1": "#2f6db3", "psm2": "#e07b1a"}
CAT_STYLE = {   # hole category -> (label, colour, marker)
    "both": ("either arm can insert", "#2a9d4b", "o"),
    "psm1": ("only psm1 inserts (psm2 receives)", ARM_COLOR["psm1"], "o"),
    "psm2": ("only psm2 inserts (psm1 receives)", ARM_COLOR["psm2"], "o"),
    "none": ("not possible with this placement", "#c9302c", "x"),
}
REASON_TEXT = {
    "out_of_range": "target out of reach",
    "ik_fail": "no joint solution within limits / approach cone",
    "shaft_collision": "tool shaft hits the bracket",
    "wrist_collision": "wrist hits the bracket",
    "below_table": "tool goes below the table",
    "arm_body_collision": "arm body hits the bracket or table",
    "rcm_clearance": "RCM too close to the bracket/table",
}
JOINT_UNITS = {"insertion": ("mm", 1000.0)}
# what one target is called in figures and text; write_all switches it to
# needle-eye cases when the targets are eyes (config/task1_eye_targets.yaml)
UNIT = "holes"
EYE_CASES = (("horizontal", 1), ("horizontal", -1), ("vertical", 1), ("vertical", -1))


# ----------------------------------------------------------------------------
# Derived numbers
# ----------------------------------------------------------------------------
def _combined_tilt(per_axis_deg):
    """Tilt from vertical when both horizontal tilts are at their limit."""
    t = np.radians(per_axis_deg)
    return float(np.degrees(np.arccos(np.cos(t) * np.cos(t))))


def hole_categories(info):
    f1 = info["roles"][ROLES[0]]["feasible"][0]
    f2 = info["roles"][ROLES[1]]["feasible"][0]
    return np.where(f1 & f2, "both", np.where(f1, "psm1", np.where(f2, "psm2", "none")))


def role_outcome(info, r, idx, role):
    """Per hole: 'works' or the first thing that fails for this role."""
    d = info["roles"][role]
    ins, rec = ("psm1", "psm2") if role == ROLES[0] else ("psm2", "psm1")
    ri, rr = r[ins]["reason"][0][idx["in"]], r[rec]["reason"][0][idx["out"]]
    pre = "in_pre" in idx
    if pre:
        rip, rrp = r[ins]["reason"][0][idx["in_pre"]], r[rec]["reason"][0][idx["out_pre"]]
    out = []
    for h in range(len(idx["in"])):
        if not d["ok_ins"][0, h]:
            if ri[h] != "ok" or not pre:
                out.append(f"{ins} (inserting): {REASON_TEXT.get(ri[h], ri[h])}")
            else:
                out.append(f"{ins} (inserting): can't come in along the hole axis "
                           f"({REASON_TEXT.get(rip[h], rip[h])} at the approach point)")
        elif not d["ok_rec"][0, h]:
            if rr[h] != "ok" or not pre:
                out.append(f"{rec} (receiving): {REASON_TEXT.get(rr[h], rr[h])}")
            else:
                out.append(f"{rec} (receiving): can't come in along the hole axis "
                           f"({REASON_TEXT.get(rrp[h], rrp[h])} at the approach point)")
        elif not d["feasible"][0, h]:
            out.append("arms come too close to each other")
        else:
            out.append("works")
    return np.array(out)


def near_limits(model, r, idx, info, frac=0.10):
    """Per arm and joint: share of threadable holes where the joint is
    within `frac` of its range from a dVRK limit (only those above 10%)."""
    chosen = info["chosen"][0]
    feas = np.flatnonzero(chosen >= 0)
    out = {}
    for arm in ARMS:
        q = np.array([r[arm]["q"][0][idx["in"][h] if (chosen[h] == 0) == (arm == "psm1")
                                     else idx["out"][h]] for h in feas])
        if not len(q):
            continue
        lo, hi = model.limits[:, 0], model.limits[:, 1]
        near = (q - lo < frac * (hi - lo)) | (hi - q < frac * (hi - lo))
        for j, jn in enumerate(JOINT_LABELS):
            share = float(near[:, j].mean())
            if share > 0.10:
                out.setdefault(arm, {})[jn] = round(share, 3)
    return out


def pose_description(params):
    """Plain-language numbers for one RCM pose."""
    R = placement_R(np.asarray(params)[None])[0]
    tool = R @ np.array([0, 0, -1.0])                 # tool direction at q = 0
    body = R @ np.array([0, -1.0, 0])                 # arm body (yaw axis) direction
    return {
        "rcm_mm": [round(float(v) * 1000, 1) for v in params[:3]],
        "rcm_height_above_table_mm": round(float(params[2]) * 1000, 1),
        "tool_tilt_from_vertical_deg": round(float(np.degrees(np.arccos(-tool[2]))), 1),
        "arm_body_heading_deg": round(float(np.degrees(np.arctan2(body[1], body[0]))), 1),
    }


# ----------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------
def _stadium(a, b, r, n=16):
    """2D outline of a capsule's projection (exact: a stadium)."""
    d = b - a
    th = np.arctan2(d[1], d[0]) if np.linalg.norm(d) > 1e-9 else 0.0
    t1 = np.linspace(th - np.pi / 2, th + np.pi / 2, n)
    t2 = np.linspace(th + np.pi / 2, th + 3 * np.pi / 2, n)
    return np.r_[np.c_[b[0] + r * np.cos(t1), b[1] + r * np.sin(t1)],
                 np.c_[a[0] + r * np.cos(t2), a[1] + r * np.sin(t2)]]


def _draw_arm(ax, caps, dims, color, alpha=0.28, scale=1000.0):
    from matplotlib.patches import Polygon
    for name, (a, b, r) in caps.items():
        poly = _stadium(a[list(dims)] * scale, b[list(dims)] * scale, r * scale)
        ax.add_patch(Polygon(poly, closed=True, fc=color, ec=color, alpha=alpha, lw=0.8))


def _draw_boxes(ax, prob, dims, scale=1000.0):
    from matplotlib.patches import Rectangle
    for lo, hi in zip(prob.bmin, prob.bmax):
        ax.add_patch(Rectangle((lo[dims[0]] * scale, lo[dims[1]] * scale),
                               (hi[dims[0]] - lo[dims[0]]) * scale,
                               (hi[dims[1]] - lo[dims[1]]) * scale,
                               fc="0.55", ec="0.2", lw=0.8, zorder=3))


def _caps_for(model, cfg, pose, q):
    R = placement_R(np.asarray(pose)[None])
    return arm_capsules(model, np.asarray(q)[None], R, np.asarray(pose)[None, :3], cfg)


def _caps_at_rest(model, cfg, pose):
    q = np.zeros(6)
    q[2] = cfg["min_insertion_m"]
    return _caps_for(model, cfg, pose, q)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def fig_plate_maps(path, prob, holes, idx, cats, info, r):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plates = sorted({h["plate"] for h in holes})
    fig, axes = plt.subplots(1, len(plates), figsize=(13, 6.2))
    pos = np.array([h["position"] for h in holes]) * 1000
    corner = prob.pts[idx["corner"]] * 1000
    c_ok = {a: r[a]["ok"][0][idx["corner"]] for a in ARMS}
    for ax, plate in zip(np.atleast_1d(axes), plates):
        sel = np.array([h["plate"] == plate for h in holes])
        along = 1 if plate == "plate_x" else 0
        for cat, (label, col, mk) in CAT_STYLE.items():
            m = sel & (cats == cat)
            ax.scatter(pos[m, along], pos[m, 2], c=col, marker=mk, s=34 if mk == "o" else 30,
                       lw=1.4 if mk == "x" else 0.4, edgecolors="white" if mk == "o" else None)
        cc = np.where(c_ok["psm1"] & c_ok["psm2"], "both",
                      np.where(c_ok["psm1"], "psm1", np.where(c_ok["psm2"], "psm2", "none")))
        for cat, (label, col, mk) in CAT_STYLE.items():
            m = cc == cat
            ax.scatter(corner[m, along], corner[m, 2], marker="s", s=48, c=col, edgecolors="k", lw=0.8)
        n = int(sel.sum())
        k = int((sel & (cats != "none")).sum())
        ax.set_title(f"{'Plate facing -x' if plate == 'plate_x' else 'Plate facing +y'} "
                     f"({plate}): {k}/{n} holes threadable", fontsize=11)
        ax.set_xlabel(f"position along the plate, {'y' if along == 1 else 'x'} (mm)")
        ax.set_ylabel("height above table (mm)")
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
    handles = [Line2D([], [], ls="", marker=mk, color=col, ms=8, mec="white" if mk == "o" else col,
                      label=label) for label, col, mk in CAT_STYLE.values()]
    handles.append(Line2D([], [], ls="", marker="s", color="0.85", mec="k", ms=8,
                          label="square = inside-corner point (one arm is enough; colour = who reaches it)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Which holes can be threaded, and which arm has to do the inserting\n"
                 "(each plate seen from inside the L; the inserting arm works from this side, "
                 "the receiving arm waits behind the plate)", fontsize=12)
    fig.tight_layout(rect=(0, 0.09, 1, 0.93))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _eye_case(h):
    """(orientation, +1/-1) of a needle-eye case: +1 = the first horizontal
    direction / up."""
    d = np.asarray(h["eye_direction"])
    if h["orientation"] == "vertical":
        return "vertical", 1 if d[2] > 0 else -1
    ax = -np.asarray(h["position"]) + np.asarray(h["hole_position"])      # outward
    horiz = np.cross([0.0, 0.0, 1.0], ax / np.linalg.norm(ax))
    return "horizontal", 1 if d @ horiz > 0 else -1


def _case_title(plate, orient, sign):
    if orient == "vertical":
        return "eye vertical, thread going " + ("up" if sign > 0 else "down")
    d = {"plate_x": ("-y", "+y"), "plate_y": ("-x", "+x")}[plate][0 if sign > 0 else 1]
    return f"eye horizontal, thread going toward {d}"


def fig_eye_maps(path, holes, cats):
    """One panel per plate and eye case: which holes can be threaded."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plates = sorted({h["plate"] for h in holes})
    case = [_eye_case(h) for h in holes]
    pos = np.array([h["hole_position"] for h in holes]) * 1000
    fig, axes = plt.subplots(len(EYE_CASES), len(plates), figsize=(13, 4.3 * len(EYE_CASES)),
                             squeeze=False)
    for i, (orient, sign) in enumerate(EYE_CASES):
        for j, plate in enumerate(plates):
            ax = axes[i, j]
            sel = np.array([h["plate"] == plate and c == (orient, sign) for h, c in zip(holes, case)])
            along = 1 if plate == "plate_x" else 0
            for cat, (label, col, mk) in CAT_STYLE.items():
                m = sel & (cats == cat)
                ax.scatter(pos[m, along], pos[m, 2], c=col, marker=mk, s=22 if mk == "o" else 20,
                           lw=1.2 if mk == "x" else 0.3, edgecolors="white" if mk == "o" else None)
            k, n = int((sel & (cats != "none")).sum()), int(sel.sum())
            ax.set_title(f"{plate}: {_case_title(plate, orient, sign)} - {k}/{n}", fontsize=10)
            ax.set_xlabel(f"position along the plate, {'y' if along == 1 else 'x'} (mm)")
            ax.set_ylabel("hole height (mm)")
            ax.set_aspect("equal")
            ax.grid(alpha=0.25)
    handles = [Line2D([], [], ls="", marker=mk, color=col, ms=8, mec="white" if mk == "o" else col,
                      label=label) for label, col, mk in CAT_STYLE.values()]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("Which needle positions can be threaded, and which arm inserts the thread\n"
                 "(each dot is a bracket hole with a needle in it; each plate seen from inside "
                 "the L; one row per eye orientation and thread direction)", fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _draw_eye(ax, hole, dims, scale=1000.0):
    """The needle: ring (outer radius ~8 mm) in the plane containing the
    shank, and the shank back to the hole."""
    c = np.asarray(hole["position"])
    d = np.asarray(hole["eye_direction"])
    shank = np.asarray(hole["hole_position"]) - c
    L = np.linalg.norm(shank)
    u = shank / L
    w = np.cross(d, u)
    t = np.linspace(0, 2 * np.pi, 60)
    for rad in (0.0081, 0.0056):
        ring = c + rad * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * w)
        ax.plot(ring[:, dims[0]] * scale, ring[:, dims[1]] * scale, color="#7a3fb0", lw=1.2, zorder=7)
    seg = np.array([c + 0.0081 * u, c + (L + 0.012) * u])
    ax.plot(seg[:, dims[0]] * scale, seg[:, dims[1]] * scale, color="#7a3fb0", lw=2.5, zorder=7)
    a = np.array([c - 0.012 * d, c + 0.012 * d])
    ax.annotate("", xy=a[1][list(dims)] * scale, xytext=a[0][list(dims)] * scale,
                arrowprops=dict(arrowstyle="->", color="#c9302c", lw=1.6), zorder=8)


def fig_layout(path, model, cfg, poses, prob, info, r, idx, holes, cats, example):
    """Top / front / side views of both arms at one example hole, whole-arm
    and close-up."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    h, role = example
    ins, rec = ("psm1", "psm2") if role == ROLES[0] else ("psm2", "psm1")
    caps = {ins: {k: (a[0, idx["in"][h]], b[0, idx["in"][h]], rr)
                  for k, (a, b, rr) in r[ins]["caps"].items()},
            rec: {k: (a[0, idx["out"][h]], b[0, idx["out"][h]], rr)
                  for k, (a, b, rr) in r[rec]["caps"].items()}}
    views = [((0, 1), "Top view (looking down)", "x (mm)", "y (mm)"),
             ((0, 2), "Front view (looking along +y)", "x (mm)", "z, height (mm)"),
             ((1, 2), "Side view (looking along -x)", "y (mm)", "z, height (mm)")]
    half = cfg["two_psm"]["table_half_size_m"] * 1000
    fig, axes = plt.subplots(2, 3, figsize=(17, 11))
    for row, close in enumerate((False, True)):
        for ax, (dims, title, xl, yl) in zip(axes[row], views):
            if dims == (0, 1):
                ax.add_patch(Rectangle((-half, -half), 2 * half, 2 * half, fc="#f3ead8",
                                       ec="#b59a6a", lw=1, zorder=0))
            else:
                ax.plot([-half, half], [0, 0], color="#b59a6a", lw=2.5, zorder=0)
                ax.axhspan(-1e4, 0, color="#f3ead8", zorder=-1)
            for arm in ARMS:
                _draw_arm(ax, caps[arm], dims, ARM_COLOR[arm], alpha=0.30 if not close else 0.22)
                rcm = np.asarray(poses[arm])[list(dims)] * 1000
                ax.plot(*rcm, marker="+", ms=12, mew=2, color="k", zorder=5)
                if not close:
                    ax.annotate(f"{arm} RCM", rcm, textcoords="offset points", xytext=(6, 6),
                                fontsize=9)
            _draw_boxes(ax, prob, dims)
            if "eye_direction" in holes[h]:
                _draw_eye(ax, holes[h], dims)
            else:
                tgt_in = prob.pts[idx["in"][h]][list(dims)] * 1000
                ax.plot(*tgt_in, "*", color="#c9302c", ms=12, zorder=6)
            ax.set_aspect("equal")
            ax.grid(alpha=0.25)
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
            if close:
                c = np.array([np.mean([prob.bmin[:, d].min(), prob.bmax[:, d].max()]) for d in dims]) * 1000
                w = max(110, 0.8 * 1000 * max(prob.bmax[:, d].max() - prob.bmin[:, d].min()
                                               for d in dims))
                ax.set_xlim(c[0] - w, c[0] + w)
                ax.set_ylim(c[1] - w, c[1] + w)
                ax.set_title(f"{title} - close-up", fontsize=11)
            else:
                pts = np.vstack([np.vstack([a, b]) for arm in ARMS for a, b, _ in caps[arm].values()])
                lo = pts[:, list(dims)].min(0) * 1000 - 230
                hi = pts[:, list(dims)].max(0) * 1000 + 230
                ax.set_xlim(lo[0], hi[0])
                ax.set_ylim(lo[1], hi[1])
                ax.set_title(title, fontsize=11)
    hole = holes[h]
    gap = info["roles"][role]["gap"][0, h] * 1000
    eye = "eye_direction" in hole
    legend = [Patch(fc=ARM_COLOR[ins], alpha=0.5,
                    label=f"{ins} - inserting" + (" (pushes the thread through)" if eye
                                                  else " (from inside the L)")),
              Patch(fc=ARM_COLOR[rec], alpha=0.5,
                    label=f"{rec} - receiving" + (" (catches it on the far side)" if eye
                                                  else " (behind the plate)")),
              Patch(fc="0.55", ec="0.2", label="bracket plates"),
              Patch(fc="#f3ead8", ec="#b59a6a", label="table (modelled extent)"),
              (Line2D([], [], color="#7a3fb0", lw=2, label="needle (eye hook); arrow = thread direction")
               if eye else Line2D([], [], ls="", marker="*", color="#c9302c", ms=12,
                                  label="the hole being threaded")),
              Line2D([], [], ls="", marker="+", color="k", ms=12, mew=2, label="remote centre of motion (RCM)")]
    fig.legend(handles=legend, loc="lower center", ncol=3, fontsize=10, frameon=False)
    what = (f"needle eye in {hole['hole']}, {_case_title(hole['plate'], *_eye_case(hole))}"
            if eye else f"hole {hole['id']}")
    fig.suptitle(f"Both arms threading {what} "
                 f"(height {hole['position'][2] * 1000:.0f} mm) - closest approach between "
                 f"the arms {gap:.0f} mm\nShapes are the collision model: each link drawn as a "
                 f"rounded cylinder that encloses it", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94), h_pad=3.0)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_clearance(path, info, cfg):
    import matplotlib.pyplot as plt
    need = cfg["two_psm"]["arm_clearance_m"] * 1000
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.4, 1]})
    every = np.concatenate([info["roles"][ro]["gap"][0][info["roles"][ro]["ok_ins"][0]
                                                         & info["roles"][ro]["ok_rec"][0]]
                            for ro in ROLES]) * 1000
    hi = max(need, every.max()) + 5 if len(every) else 50
    lo = min(0, every.min() - 2) if len(every) else 0
    bins = np.linspace(lo, hi, 40)
    allgap = []
    for role in ROLES:
        d = info["roles"][role]
        both = d["ok_ins"][0] & d["ok_rec"][0]
        g = d["gap"][0][both] * 1000
        allgap.append(g)
        arm = role.split("_")[0]
        if len(g):
            ax1.hist(g, bins=bins, alpha=0.55,
                     color=ARM_COLOR[arm], label=f"{arm} inserts ({len(g)} {UNIT} where both arms reach)")
    ax1.axvline(need, color="#c9302c", ls="--", lw=1.5, label=f"required gap ({need:.0f} mm)")
    ax1.set_xlabel("closest distance between the two arms' surfaces (mm)")
    ax1.set_ylabel(f"number of {UNIT}")
    ax1.set_title("How close do the arms come to each other?")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.25)
    labels, counts = [], []
    for role in ROLES:
        d = info["roles"][role]
        both = d["ok_ins"][0] & d["ok_rec"][0]
        u, c = np.unique(d["closest"][0][both], return_counts=True)
        for ui, ci in zip(u, c):
            labels.append(f"{role.split('_')[0]} inserts: {ui.replace('~', ' vs ')}")
            counts.append(ci)
    order = np.argsort(counts)[-10:]
    ax2.barh(np.array(labels)[order], np.array(counts)[order], color="0.45")
    ax2.set_xlabel(f"number of {UNIT}")
    ax2.set_title("Which parts are closest\n(inserting arm part vs receiving arm part)")
    ax2.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_failures(path, outcomes):
    import matplotlib.pyplot as plt
    cats = sorted({o for v in outcomes.values() for o in v}, key=lambda s: (s != "works", s))
    cmap = plt.get_cmap("tab20")
    colors = {c: ("#2a9d4b" if c == "works" else cmap((i * 2 + 1) % 20)) for i, c in enumerate(cats)}
    fig, ax = plt.subplots(figsize=(13, 3.6 + 0.25 * len(cats)))
    for y, role in enumerate(ROLES):
        left = 0
        for c in cats:
            n = int((outcomes[role] == c).sum())
            if n:
                ax.barh(y, n, left=left, color=colors[c], label=c if y == 0 or c not in
                        outcomes[ROLES[0]] else None, edgecolor="white")
                if n >= 12:
                    ax.text(left + n / 2, y, str(n), ha="center", va="center", fontsize=9,
                            color="white")
                left += n
    ax.set_yticks(range(len(ROLES)))
    ax.set_yticklabels([f"{r.split('_')[0]} inserts,\n{'psm2' if r == ROLES[0] else 'psm1'} receives"
                        for r in ROLES])
    ax.invert_yaxis()
    ax.set_xlabel(f"number of {UNIT} (out of {len(outcomes[ROLES[0]])})")
    ax.set_title("For each way of splitting the roles: does it work, and if not, what stops it first?")
    h, l = ax.get_legend_handles_labels()
    seen = dict(zip(l, h))
    ax.legend(seen.values(), seen.keys(), loc="upper center", bbox_to_anchor=(0.5, -0.28),
              ncol=2, fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_joint_usage(path, model, cfg, r, idx, info, cats):
    import matplotlib.pyplot as plt
    chosen = info["chosen"][0]
    lim = model.limits
    fig, axes = plt.subplots(len(JOINT_LABELS), 1, figsize=(12, 9.5), sharex=False)
    for j, (ax, jn) in enumerate(zip(axes, JOINT_LABELS)):
        unit, sc = JOINT_UNITS.get(jn, ("deg", 180 / np.pi))
        lo, hi = lim[j] * sc
        ax.axvspan(lo, hi, color="0.92")
        for y, arm in enumerate(ARMS):
            q = r[arm]["q"][0]
            vals = []
            for h in np.flatnonzero(chosen >= 0):
                inserting = (chosen[h] == 0) == (arm == "psm1")
                vals.append(q[idx["in"][h] if inserting else idx["out"][h], j])
            vals = np.array(vals) * sc
            jitter = np.random.default_rng(j).uniform(-0.18, 0.18, len(vals))
            ax.scatter(vals, y + jitter, s=6, color=ARM_COLOR[arm], alpha=0.5)
        ax.axvline(lo, color="0.3", lw=1)
        ax.axvline(hi, color="0.3", lw=1)
        if jn == "insertion":
            ax.axvline(cfg["min_insertion_m"] * sc, color="#c9302c", ls="--", lw=1)
        pad = 0.05 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(ARMS)
        ax.set_ylim(-0.6, 1.6)
        ax.set_title(f"{jn.replace('_', ' ')} ({unit}); grey band = joint limits"
                     + (", dashed = minimum insertion" if jn == "insertion" else ""),
                     fontsize=10, loc="left")
    fig.suptitle("Joint values used across all threadable holes "
                 "(dots near a limit = little room to spare)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_search(path, history):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.2))
    stages = []
    for hst in history:
        if not stages or stages[-1][0] != hst["stage"]:
            stages.append([hst["stage"], []])
        stages[-1][1].append(hst)
    for k, (stage, pts) in enumerate(stages):
        x = [p["evals"] for p in pts]
        ax.plot(x, [p["score"] for p in pts], "-o", ms=3, label=stage)
        ax.axvspan(x[0], x[-1], color=f"C{k}", alpha=0.06)
    ax.set_xlabel("placements evaluated")
    ax.set_ylabel("score (best so far)")
    ax.set_title("Search progress (stage 1 moves both arms; refine stages move one arm)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main entry
# ----------------------------------------------------------------------------
def write_all(out_dir, name, cfg, poses, info, r, idx, holes, prob, history, search_info):
    import matplotlib
    matplotlib.use("Agg")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    global UNIT
    model = prob.model
    eye = any("eye_direction" in h for h in holes)
    UNIT = "eye cases" if eye else "holes"
    cats = hole_categories(info)
    outcomes = {role: role_outcome(info, r, idx, role) for role in ROLES}
    H = len(holes)
    n_cat = {c: int((cats == c).sum()) for c in CAT_STYLE}
    c_ok = {a: r[a]["ok"][0][idx["corner"]] for a in ARMS}
    gaps = np.concatenate([info["roles"][ro]["gap"][0][info["roles"][ro]["feasible"][0]]
                           for ro in ROLES]) * 1000

    summary = {
        "_comment": "Generated by scripts/reachability/two_psm.py (pure math). 'bracket_frame' "
                    "is each PSM's RCM-frame pose relative to the bracket STL frame (m, deg): "
                    "R = Rz(yaw) Ry(tilt_y) Rx(tilt_x), untilted = z up, tool pointing down. "
                    "'plain' restates it: RCM position in mm, tool tilt from vertical at zero "
                    "joint angles, and the compass heading the arm body extends toward "
                    "(0 = +x, 90 = +y).",
        "name": name,
        "arms": {a: {"bracket_frame": {k: round(float(v), 5) for k, v in zip(PARAM_NAMES, poses[a])},
                     "plain": pose_description(poses[a])} for a in ARMS},
        "coverage": {
            "holes_threadable": f"{H - n_cat['none']}/{H}",
            "either_arm_can_insert": n_cat["both"],
            "only_psm1_inserts": n_cat["psm1"],
            "only_psm2_inserts": n_cat["psm2"],
            "not_threadable": n_cat["none"],
            "corner_points": {"psm1": f"{int(c_ok['psm1'].sum())}/{len(idx['corner'])}",
                              "psm2": f"{int(c_ok['psm2'].sum())}/{len(idx['corner'])}",
                              "either": f"{int((c_ok['psm1'] | c_ok['psm2']).sum())}/{len(idx['corner'])}"},
            "arm_gap_mm": ({"min": round(float(gaps.min()), 1),
                            "median": round(float(np.median(gaps)), 1)} if len(gaps) else None),
            "mean_pair_joint_margin": round(float(info["mean_margin"][0]), 4),
            "home_pose": {"arm_gap_mm": round(info["home"]["gap_m"] * 1000, 1),
                          "closest_parts": info["home"]["parts"],
                          "arm_hits_bracket_or_table": info["home"]["hits_scene"]},
            "arm_body_above_table_mm": {
                a: {"min": round(info["table_clearance"][a][0] * 1000, 1),
                    "part": info["table_clearance"][a][1]} for a in ARMS},
        },
        "search": search_info,
        "settings": {k: cfg["two_psm"][k] for k in ("receive_standoff_m", "arm_clearance_m",
                                                   "table_half_size_m", "max_tilt_deg",
                                                   "insertion_headroom_m", "home_insertion_m",
                                                   "approach_check_m", "table_clearance_m",
                                                   "home_clearance_required")}
        | {k: cfg["two_psm"].get(k, d) for k, d in (("targets_file", "config/task1_targets.yaml"),
                                                    ("receive_cone_deg", None),
                                                    ("insert_cone_deg", None))}
        | {k: cfg[k] for k in ("approach_cone_deg", "min_insertion_m", "joint_limit_margin_rad")},
    }
    if eye:
        works = cats != "none"
        case = [_eye_case(h) for h in holes]
        by_case = {}
        for orient, sign in EYE_CASES:
            m = np.array([c == (orient, sign) for c in case])
            key = f"{orient}_{'up' if sign > 0 else 'down'}" if orient == "vertical" \
                else f"{orient}_{'a' if sign > 0 else 'b'}"
            by_case[key] = f"{int((works & m).sum())}/{int(m.sum())}"
        hole_ids = np.array([h["hole"] for h in holes])
        per_hole = {hid: works[hole_ids == hid].sum() for hid in dict.fromkeys(hole_ids)}
        p_case = float(works.mean())
        summary["coverage"]["needle_eyes"] = {
            "by_case": by_case,
            "holes_where_every_case_works": f"{sum(v == 4 for v in per_hole.values())}/{len(per_hole)}",
            "holes_where_no_case_works": f"{sum(v == 0 for v in per_hole.values())}/{len(per_hole)}",
            # a trial: 3 needles in random holes, random eye turn and direction
            "chance_random_trial_fully_threadable": round(p_case ** 3, 3),
        }
    (out_dir / "placement.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))

    with open(out_dir / "holes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hole", "plate", "height_mm", "category", "best_role",
                    "psm1_inserts", "psm1_inserts_gap_mm", "psm2_inserts", "psm2_inserts_gap_mm"]
                   + [f"{a}_{j}" for a in ARMS for j in JOINT_LABELS])
        chosen = info["chosen"][0]
        for h, hole in enumerate(holes):
            row = [hole["id"], hole["plate"], round(hole["position"][2] * 1000, 1), cats[h],
                   ROLES[chosen[h]] if chosen[h] >= 0 else ""]
            if eye:
                row[0] = f"{hole['id']}"
                row[1] = f"{hole['plate']} ({_case_title(hole['plate'], *_eye_case(hole))})"
            for ro in ROLES:
                row += [outcomes[ro][h], round(float(info["roles"][ro]["gap"][0, h]) * 1000, 1)]
            for a in ARMS:
                if chosen[h] < 0:
                    row += [""] * 6
                    continue
                inserting = (chosen[h] == 0) == (a == "psm1")
                q = r[a]["q"][0][idx["in"][h] if inserting else idx["out"][h]]
                row += [round(float(v), 4) for v in q]
            w.writerow(row)

    # example hole for the layout figure: median arm gap among threadable holes
    chosen = info["chosen"][0]
    feas = np.flatnonzero(chosen >= 0)
    if len(feas):
        g = np.array([info["roles"][ROLES[chosen[h]]]["gap"][0, h] for h in feas])
        h = feas[np.argsort(g)[len(g) // 2]]
        example = (h, ROLES[chosen[h]])
        fig_layout(out_dir / "layout.png", model, cfg, poses, prob, info, r, idx, holes, cats, example)
        hmin = feas[np.argmin(g)]
        fig_layout(out_dir / "layout_tightest.png", model, cfg, poses, prob, info, r, idx, holes,
                   cats, (hmin, ROLES[chosen[hmin]]))
        fig_joint_usage(out_dir / "joint_usage.png", model, cfg, r, idx, info, cats)
    if eye:
        fig_eye_maps(out_dir / "plate_maps.png", holes, cats)
    else:
        fig_plate_maps(out_dir / "plate_maps.png", prob, holes, idx, cats, info, r)
    fig_clearance(out_dir / "clearance.png", info, cfg)
    fig_failures(out_dir / "failures.png", outcomes)
    if history:
        (out_dir / "search_history.json").write_text(json.dumps(history, indent=0))
        fig_search(out_dir / "search_progress.png", history)
    summary["near_limits"] = near_limits(model, r, idx, info)
    (out_dir / "placement.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    write_readme(out_dir, summary, outcomes, holes, cats, history, len(feas) > 0)
    return summary


def write_readme(out_dir, s, outcomes, holes, cats, history, any_feasible):
    cov = s["coverage"]
    H = len(holes)
    ok = H - cov["not_threadable"]
    lines = [f"# Two-PSM reachability on the Task 1 bracket - `{s['name']}`", ""]
    lines += ["*Generated by `scripts/reachability/two_psm.py`. Pure geometry and kinematics, "
              "no simulator. Re-run the script to regenerate everything in this folder.*", ""]
    st = s["settings"]
    eye = "needle_eyes" in cov
    if eye:
        lines += ["## The question", "",
                  "FFM Task 1: needles stand in randomly chosen holes of the L-bracket, their eyes "
                  "turned one of two ways 90° apart, and a thread has to go through each eye in a "
                  "given direction. Here the needles are the sim's eye hooks (a ring on a shank, "
                  "the eye standing inside the L), the bracket is at the sim's scale, and every "
                  "combination is checked: each hole, eye horizontal or vertical, thread going "
                  "either way - "
                  f"{H} cases. Threading one eye needs both arms at the same time:", "",
                  "- the **inserting** arm holds the thread and pushes it through: jaw tip "
                  f"{st['receive_standoff_m'] * 1000:.0f} mm before the ring, pointing along the "
                  f"thread's direction (within "
                  f"{st.get('insert_cone_deg') or st['approach_cone_deg']:.0f}°);",
                  f"- the **receiving** arm waits {st['receive_standoff_m'] * 1000:.0f} mm past "
                  "the ring and catches the end, its jaws pointing back at the eye (within "
                  f"{st.get('receive_cone_deg') or st['approach_cone_deg']:.0f}°).", "",
                  "A case is **threadable** if, with either arm inserting, both arms reach their "
                  + (f"targets - and a point {st['approach_check_m'] * 1000:.0f} mm further back "
                     "along their approach, so each can come straight in - "
                     if st.get("approach_check_m") else "targets ")
                  + "within joint limits, neither arm hits the bracket or the table, and every "
                  "part of one arm stays at least "
                  f"{st['arm_clearance_m'] * 1000:.0f} mm from every part of the other "
                  "(jaws included: nothing sits between them).", ""]
    lines += [] if eye else ["## The question", "",
              "Where should psm1 and psm2 be placed so that **together** they can thread the "
              "bracket's holes? Threading one hole needs both arms at the same time:", "",
              "- the **inserting** arm holds the needle/thread at the hole from *inside* the L, "
              "jaws pointing out through the hole;",
              f"- the **receiving** arm waits at the other end of the same hole, "
              f"{s['settings']['receive_standoff_m'] * 1000:.0f} mm outside the outer face, "
              "pointing back into the hole to catch it.", "",
              "A hole is **threadable** if, with either arm inserting, both arms reach their "
              + (f"targets - and a point {s['settings']['approach_check_m'] * 1000:.0f} mm back "
                 "along the hole axis, so each can come in straight along the axis - "
                 if s["settings"].get("approach_check_m") else "targets ")
              + "within joint limits and a "
              f"{s['settings']['approach_cone_deg']:.0f}° approach cone, neither arm hits the "
              "bracket or the table, and the two arms stay at least "
              f"{s['settings']['arm_clearance_m'] * 1000:.0f} mm apart.", ""]
    if eye:
        ne = cov["needle_eyes"]
        bc = ne["by_case"]
        lines += ["## Result", "",
                  f"**{ok} of {H} needle-eye cases are threadable** with the placement below "
                  f"({ok / H * 100:.0f}%). "
                  f"For {cov['either_arm_can_insert']} of them either arm can insert; "
                  f"{cov['only_psm1_inserts']} need psm1 to insert and "
                  f"{cov['only_psm2_inserts']} psm2.", "",
                  "| eye | thread direction | cases threadable |", "|---|---|---:|",
                  f"| horizontal | one way along the plate | {bc['horizontal_a']} |",
                  f"| horizontal | the other way | {bc['horizontal_b']} |",
                  f"| vertical | upward | {bc['vertical_up']} |",
                  f"| vertical | downward | {bc['vertical_down']} |", "",
                  f"Holes where every eye turn and direction works: {ne['holes_where_every_case_works']}; "
                  f"where none does: {ne['holes_where_no_case_works']}. "
                  "A challenge trial puts three needles in random holes with random turns and "
                  "directions, so roughly "
                  f"**{ne['chance_random_trial_fully_threadable'] * 100:.0f}%** of random trials "
                  "can be threaded completely with this placement.", ""]
    else:
        lines += ["## Result", "",
              f"**{ok} of {H} holes are threadable** with the placement below. "
              f"For {cov['either_arm_can_insert']} of them either arm can do the inserting; "
              f"{cov['only_psm1_inserts']} need psm1 to insert, "
              f"{cov['only_psm2_inserts']} need psm2 to insert, and "
              f"{cov['not_threadable']} can't be threaded. "
              f"The inside corner is reached at {cov['corner_points']['either']} points "
              f"(psm1 {cov['corner_points']['psm1']}, psm2 {cov['corner_points']['psm2']}).", ""]
    if cov["arm_gap_mm"]:
        lines += [f"Across the threadable {UNIT} the arms never come closer than "
                  f"**{cov['arm_gap_mm']['min']:.0f} mm** to each other "
                  f"(median {cov['arm_gap_mm']['median']:.0f} mm).", ""]
    hp = cov["home_pose"]
    if hp["arm_gap_mm"] < s["settings"]["arm_clearance_m"] * 1000 or hp["arm_hits_bracket_or_table"]:
        lines += [f"**Caution - parked arms collide.** With both arms parked at the home pose "
                  f"(every joint 0, tools {s['settings'].get('home_insertion_m', 0.04) * 1000:.0f} mm "
                  f"inserted) the arms "
                  + (f"overlap by {-hp['arm_gap_mm']:.0f} mm ({hp['closest_parts'].replace('~', ' vs ')})"
                     if hp["arm_gap_mm"] < 0 else f"are only {hp['arm_gap_mm']:.0f} mm apart")
                  + (" and an arm hits the bracket or table" if hp["arm_hits_bracket_or_table"] else "")
                  + ". The working poses are fine, but the arms can't both start from or return "
                    "to that pose; they have to be set up already bent away from each other.", ""]
    else:
        lines += [f"Parked at the home pose (every joint 0) the arms are {hp['arm_gap_mm']:.0f} mm "
                  "apart and clear of the bracket and table.", ""]
    tc = cov["arm_body_above_table_mm"]
    low = min(ARMS, key=lambda a: tc[a]["min"])
    lines += [f"The bulky parts of the arms (everything but the tool) pass as low as "
              f"**{tc[low]['min']:.0f} mm above the table** ({low} {tc[low]['part'].replace('_', ' ')}; "
              f"the other arm {tc[[a for a in ARMS if a != low][0]]['min']:.0f} mm)"
              + (f", against a required {s['settings']['table_clearance_m'] * 1000:.0f} mm"
                 if s["settings"].get("table_clearance_m") else "")
              + ". This is what sets how far the arms can be turned off their computed angle: "
                "a few degrees about the RCM moves a part 400 mm away by tens of mm.", ""]
    lines += ["### Where to put the arms", "",
              "Positions are of each arm's remote centre of motion (RCM, the fixed pivot the "
              "tool passes through), in the bracket's frame - the frame the bracket STL is "
              "drawn in, with z = 0 on the table.", "",
              "| | RCM x (mm) | RCM y (mm) | RCM height (mm) | tool tilt from vertical | "
              "arm body points toward | yaw / tilt_y / tilt_x (deg) |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for a, d in s["arms"].items():
        p, bf = d["plain"], d["bracket_frame"]
        lines.append(f"| **{a}** | {p['rcm_mm'][0]:.0f} | {p['rcm_mm'][1]:.0f} | "
                     f"{p['rcm_mm'][2]:.0f} | {p['tool_tilt_from_vertical_deg']:.0f}° | "
                     f"{p['arm_body_heading_deg']:.0f}° (0° = +x, 90° = +y) | "
                     f"{bf['yaw_deg']:.1f} / {bf['tilt_y_deg']:.1f} / {bf['tilt_x_deg']:.1f} |")
    lines += ["", "Exact values: [`placement.yaml`](placement.yaml).", ""]
    if s.get("near_limits"):
        lines += ["### Worth knowing", "",
                  "Joints that work within 10% of their range from a dVRK limit at many holes "
                  "(little room for error there; see the joint usage figure):", ""]
        for arm, d in s["near_limits"].items():
            for jn, share in d.items():
                lines.append(f"- **{arm} {jn.replace('_', ' ')}**: at {share * 100:.0f}% of the "
                             f"holes it works on")
        lines += ["", "Bending the wrist far is expected for the receiving arm: its tool comes "
                  f"down tilted only so far ({s['settings']['max_tilt_deg']}° about each horizontal "
                  "axis), so the jaws "
                  "have to turn sideways to point into a vertical plate.", ""]
    lines += ["## Figures", ""]
    if eye:
        lines += ["### Which needle positions work", "", "![plate maps](plate_maps.png)", "",
                  "One row per eye turn and thread direction, one column per plate; each dot is "
                  "a bracket hole with a needle in it, the plate seen from inside the L. Green: "
                  "either arm can insert; blue/orange: only that arm; red crosses: not at all.", ""]
    else:
        lines += ["### Which holes work", "", "![plate maps](plate_maps.png)", "",
              "Each plate is drawn as seen from inside the L. Green holes can be threaded with "
              "either arm inserting; blue/orange only with that arm inserting; red crosses not "
              "at all. Squares are points along the inside corner, which only need one arm.", ""]
    if any_feasible:
        lines += ["### What it looks like", "", "![layout](layout.png)", "",
                  f"Both arms at a typical {'needle eye' if eye else 'hole'} (median spacing between "
                  "the arms), from above, "
                  "the front and the side; top row whole arms, bottom row close-up of the "
                  "bracket. Each link is drawn as the rounded cylinder that encloses it in the "
                  "collision model, so the real arm is slightly slimmer.", "",
                  f"The {'case' if eye else 'hole'} where the arms come closest:", "",
                  "![tightest](layout_tightest.png)", ""]
    lines += ["### How close the arms get", "", "![clearance](clearance.png)", "",
              f"Left: for every {'case' if eye else 'hole'} where both arms reach their targets, "
              "the smallest distance between the two arms' surfaces. Right: which pair of parts "
              "is closest most often. "
              + ("Every pair counts, jaws included: the two jaw tips face each other across "
                 f"the ring, about {5 + 2 * st['receive_standoff_m'] * 1000:.0f} mm apart."
                 if eye else
                 "The two wrists are left out: they sit on opposite faces of the same hole with "
                 "the plate between them, about 7 mm apart, at every hole."), ""]
    lines += ["### What stops the rest", "", "![failures](failures.png)", "",
              "Each bar is one way of splitting the roles. Green = works; other colours name "
              "the first check that fails.", ""]
    if any_feasible:
        lines += ["### Joint usage", "", "![joints](joint_usage.png)", "",
                  "Joint values each arm uses across the threadable holes (with the role split "
                  "that leaves the most joint margin). Grey band = joint limits.", ""]
    if history:
        lines += ["### Search", "", "![search](search_progress.png)", "",
                  f"{s['search']['evaluations']} candidate placement pairs evaluated in "
                  f"{s['search']['seconds'] / 60:.0f} min.", ""]
    lines += [f"## Per-{'case' if eye else 'hole'} detail", "",
              f"[`holes.csv`](holes.csv): one row per {'needle-eye case' if eye else 'hole'} - "
              "its category, the role split used, "
              "what happens with each role split (and the arm gap), and the joint values of "
              "both arms.", ""]
    lines += ["## Assumptions and limits", "",
              "- Arm geometry: each PSM link is a capsule sized from the AMBF PSM meshes "
              "(`scripts/reachability/arm_geometry.py`), always slightly larger than the link. "
              "The parallelogram bars are approximated; the simulator check re-tests the result "
              "with the real meshes.",
              f"- Table: a {2 * st['table_half_size_m'] * 100:.0f} cm square centred on the "
              "bracket, at the bracket's base. Arm parts past its edge may hang lower (the "
              "robot stands beside the table).",
              f"- Each arm's base may be tilted at most {st['max_tilt_deg']}° about each of the two "
              "horizontal axes (same limit as the single-arm `psm1_tilt30` result), so the tool "
              f"at zero joint angles can lean up to about {_combined_tilt(st['max_tilt_deg']):.0f}° "
              "from vertical in total.",
              f"- Insertion between {st['min_insertion_m'] * 1000:.0f} mm and "
              f"{240 - st['insertion_headroom_m'] * 1000:.0f} mm (dVRK maximum 240 mm); "
              f"rotary joints kept {st['joint_limit_margin_rad']} rad "
              f"({np.degrees(st['joint_limit_margin_rad']):.0f}°) inside their dVRK limits.",
              *(["- Needles are the sim's eye hooks (`meshes/task1/eye hook.STL`, about 11 mm "
                 "opening, 5 mm thick ring): geometry from the STL, how far the eye stands off "
                 "the plate from where the eye hook ADFs put them, bracket at its sim scale "
                 f"(`{st.get('targets_file')}`, written by `extract_eye_targets.py`). The real "
                 "challenge uses 70 mm plastic sewing needles in a bracket half this size.",
                 "- The thread is not modelled, nor the needles as obstacles: the arms are only "
                 "kept clear of the bracket, the table and each other. The other two needles of "
                 "a trial are ignored.",
                 "- Both arms work one eye at a time; motion between eyes is not checked."]
                if eye else
                ["- The needle and thread are not modelled: the inserting jaw tip sits at the "
                 "hole on the inner face, the receiving jaw tip on the hole axis just outside "
                 "the outer face.",
                 "- Both arms work one hole at a time; motion between holes is not checked."]),
              ""]
    lines += ["## Reproduce", "", "```bash",
              s["search"].get("command", "python3 scripts/reachability/two_psm.py --name "
                              + s["name"]) + "        # search",
              f"python3 scripts/reachability/two_psm.py --name {s['name']} "
              f"--evaluate results/reachability/two_psm/{s['name']}/placement.yaml",
              "```", ""]
    (Path(out_dir) / "README.md").write_text("\n".join(lines))
