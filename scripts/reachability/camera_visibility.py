#!/usr/bin/env python3
"""Where should the dVRK endoscope (ECM) go so it sees the needle eyes?

For a two-PSM placement, both arms at each threadable case (joint values
from two_psm.py), this searches for ONE endoscope pose - kept fixed for a
whole trial - that sees as many threadable eyes as possible, for each scope
the dVRK Classic ECM can carry: straight (0 deg), 30 deg up and 30 deg down
(config/dvrk_suj_classic.yaml).

An eye counts as seen when:
  - its centre and four points on its rim are inside the field of view and
    within the working distance;
  - the line of sight is not edge-on to the ring (within 70 deg of its axis),
    so the opening shows;
  - no line of sight is blocked by either arm (capsule model, at the
    threading pose), the bracket plates or the needle's shank;
and the endoscope itself (shaft and the 20 cm behind its RCM) stays clear of
both arms, the bracket and the table at that case.

The search is over the camera tip position, the shaft direction and, for the
angled scopes, the roll. The best pose found is then checked against the ECM
and its Setup Joint arm on the same cart as the PSMs (suj_check.py's cart
pose, if present): can the ECM's joints reach it?

FOV and working distance of the Classic scopes are not public; the defaults
(60 deg full field, 20-200 mm) are typical endoscope values. --fov and
--far change them; the README shows how the result moves with the FOV.

It then searches a second pose for the best scope, chosen to see the eyes the
first misses: what moving the endoscope once between needles would add.

Usage:
    python3 scripts/reachability/camera_visibility.py --name eye_table_clear
    # keep the single-pose results of an earlier run, redo the rest
    python3 scripts/reachability/camera_visibility.py --name eye_table_clear --reuse
Writes results/reachability/two_psm/<name>/camera/.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import differential_evolution, least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_geometry import segment_distance  # noqa: E402
from place_psm import PARAM_NAMES, segment_hits_boxes  # noqa: E402
from psm_kinematics import PSMKinematics  # noqa: E402
from two_psm import ARMS, REPO_ROOT, ROLES, evaluate_pair, load_targets  # noqa: E402

RESULTS = REPO_ROOT / "results" / "reachability" / "two_psm"
SCOPE_R = 0.006          # m, endoscope shaft radius (Classic stereo scope ~12 mm)
BODY_BEHIND = 0.20       # m of ECM modelled behind the RCM
EDGE_ON_DEG = 70.0
SCOPES = {"straight": 0.0, "30_up": -30.0, "30_down": 30.0}


def view_dir(shaft, roll, tilt_deg):
    """Optical axis: the shaft direction tilted by tilt_deg, toward the
    direction set by roll about the shaft."""
    e1 = np.cross(shaft, [0, 0, 1.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.array([1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(shaft, e1)
    side = np.cos(roll) * e1 + np.sin(roll) * e2
    t = np.radians(tilt_deg)
    return np.cos(t) * shaft + np.sin(t) * side


def unpack(x, tilt_deg, ins):
    """x = tip (3), shaft azimuth, shaft elevation (down from horizontal), roll."""
    tip = np.asarray(x[:3])
    az, el, roll = x[3], x[4], x[5]
    shaft = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), -np.sin(el)])
    v = view_dir(shaft, roll, tilt_deg)
    rcm = tip - ins * shaft
    return tip, shaft, v, rcm


class Scene:
    def __init__(self, cases, feas_role, r, idx, doc, hook, cfg):
        self.cases = cases
        n = len(cases)
        sel = np.array([feas_role[i] is not None for i in range(n)])
        self.ids = np.flatnonzero(sel)
        C = np.array([cases[i]["position"] for i in self.ids])
        D = np.array([cases[i]["eye_direction"] for i in self.ids])
        U = np.array([np.asarray(cases[i]["hole_position"]) - cases[i]["position"] for i in self.ids])
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        V = np.cross(D, U)
        rr = hook["opening_diameter_m"] / 2
        self.pts = np.stack([C, C + rr * U, C - rr * U, C + rr * V, C - rr * V], 1)   # (M, 5, 3)
        self.axis = D
        # occluders per case: both arms' capsules at the threading pose, the shank
        occ = []
        for i in self.ids:
            role = feas_role[i]
            ins, rec = (ARMS if role == ROLES[0] else ARMS[::-1])
            caps = []
            for arm, key in ((ins, "in"), (rec, "out")):
                j = idx[key][i]
                for name, (a, b, rad) in r[arm]["caps"].items():
                    caps.append((a[0, j], b[0, j], rad))
            c = np.asarray(cases[i]["position"])
            u = np.asarray(cases[i]["hole_position"]) - c
            u /= np.linalg.norm(u)
            caps.append((c + hook["ring_outer_radius"] * u, np.asarray(cases[i]["hole_position"]),
                         hook["shank_half_width"] * np.sqrt(2)))
            occ.append(caps)
        K = max(len(o) for o in occ)
        self.oa = np.zeros((len(occ), K, 3))
        self.ob = np.zeros((len(occ), K, 3))
        self.orad = np.full((len(occ), K), -1.0)
        for m, caps in enumerate(occ):
            for k, (a, b, rad) in enumerate(caps):
                self.oa[m, k], self.ob[m, k], self.orad[m, k] = a, b, rad
        self.bmin = np.array([b["min"] for b in doc["collision_boxes"]])
        self.bmax = np.array([b["max"] for b in doc["collision_boxes"]])
        self.half = cfg["two_psm"]["table_half_size_m"]

    def seen(self, tip, shaft, v, rcm, fov_deg, near, far):
        """(M,) bool: eye seen (and the endoscope clear) at each case."""
        P = self.pts                                         # (M, 5, 3)
        los = P - tip                                        # camera -> point
        dist = np.linalg.norm(los, axis=-1)
        cosang = (los @ v) / np.maximum(dist, 1e-9)
        in_fov = (cosang >= np.cos(np.radians(fov_deg / 2))) & (dist >= near) & (dist <= far)
        ok = in_fov.all(1)
        face = np.abs(((los[:, 0] / dist[:, :1]) * self.axis).sum(1)) >= np.cos(np.radians(EDGE_ON_DEG))
        ok &= face
        # occlusion: line of sight vs occluders (stop 2 mm short of the point)
        end = P - 0.002 * los / np.maximum(dist[..., None], 1e-9)
        d = segment_distance(np.broadcast_to(tip, end.shape)[:, :, None], end[:, :, None],
                             self.oa[:, None], self.ob[:, None])               # (M, 5, K)
        blocked = (d < self.orad[:, None]) & (self.orad[:, None] > 0)
        ok &= ~blocked.any((1, 2))
        # bracket plates in the way of the centre's line of sight
        ok &= ~segment_hits_boxes(np.broadcast_to(tip, end[:, 0].shape), end[:, 0],
                                  self.bmin, self.bmax, 0.0)
        # endoscope body vs arms at each case
        back = rcm - BODY_BEHIND * shaft
        dd = segment_distance(tip[None, None], back[None, None], self.oa, self.ob)
        hit = ((dd < self.orad + SCOPE_R) & (self.orad > 0)).any(1)
        ok &= ~hit
        return ok

    def clear_static(self, tip, shaft, rcm):
        """Endoscope vs bracket and table."""
        back = rcm - BODY_BEHIND * shaft
        if segment_hits_boxes(tip[None], back[None], self.bmin, self.bmax, SCOPE_R)[0]:
            return False
        for s in np.linspace(0, 1, 15):
            p = tip + s * (back - tip)
            if abs(p[0]) <= self.half and abs(p[1]) <= self.half and p[2] < SCOPE_R:
                return False
        return True


def search(scene, tilt, fov, near, far, ins, seed, maxiter, already=None):
    """Best fixed pose; with `already` (cases seen from another pose), the pose that
    adds the most cases to those."""
    def cost(x):
        tip, shaft, v, rcm = unpack(x, tilt, ins)
        if not scene.clear_static(tip, shaft, rcm):
            return 1.0
        seen = scene.seen(tip, shaft, v, rcm, fov, near, far)
        return -(seen | already).mean() if already is not None else -seen.mean()
    bounds = [(-0.30, 0.40), (-0.40, 0.30), (0.02, 0.40),
              (-np.pi, np.pi), (np.radians(10), np.radians(89)), (-np.pi, np.pi)]
    if tilt == 0:
        bounds[5] = (0.0, 0.0)
    r = differential_evolution(cost, bounds, maxiter=maxiter, popsize=20, seed=seed, tol=1e-6,
                               polish=False)
    return r.x, -r.fun


# ----------------------------------------------------------------------------
# ECM + SUJ reach of a camera pose
# ----------------------------------------------------------------------------
def ecm_reach(spec, cart_x, tip, v, shaft, tilt_deg, suj_limit=np.pi):
    """Least-squares for SUJ-ECM (6) + ECM (yaw, pitch, insertion, roll) to put
    the scope tip at `tip` looking along `v`. Returns (q_suj, q_ecm, pos err, ang err)."""
    from suj_check import COLUMN_TRAVEL, SUJArm, cart_T, dh, hom
    suj = SUJArm(spec["suj"]["ECM"])
    E = spec["ecm"]
    C = cart_T(*cart_x)
    Ci = np.linalg.inv(C)
    tip_c = (Ci @ np.r_[tip, 1])[:3]
    v_c = Ci[:3, :3] @ v
    Toff = hom(E["tool_offset_rotation"], [0, 0, 0]) @ hom(
        Rotation.from_euler("x", tilt_deg, degrees=True).as_matrix(), [0, 0, 0])

    def fk(q):
        T = suj.fk(q[:6])
        for L, qi in zip(E["links"], q[6:]):
            if L["type"] == "prismatic":
                T = T @ dh(L["alpha"], L["A"], L["offset"], L["D"] + qi)
            else:
                T = T @ dh(L["alpha"], L["A"], qi + L["offset"], L["D"])
        return T @ Toff

    lo = np.r_[[0.0] + [-suj_limit] * 5, [L["qmin"] for L in E["links"]]]
    hi = np.r_[[COLUMN_TRAVEL] + [suj_limit] * 5, [L["qmax"] for L in E["links"]]]

    def res(q):
        T = fk(q)
        return np.r_[T[:3, 3] - tip_c, 0.2 * (T[:3, 2] - v_c), 1e-3 * q[1:6]]
    best = None
    rng = np.random.default_rng(0)
    for _ in range(20):
        q0 = rng.uniform(lo, hi)
        r = least_squares(res, q0, bounds=(lo, hi), xtol=1e-12, ftol=1e-12, max_nfev=600)
        T = fk(r.x)
        pe = np.linalg.norm(T[:3, 3] - tip_c)
        ae = np.degrees(np.arccos(np.clip(T[:3, 2] @ v_c, -1, 1)))
        if best is None or pe + 0.002 * ae < best[2] + 0.002 * best[3]:
            best = (r.x[:6], r.x[6:], pe, ae)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="eye_table_clear")
    ap.add_argument("--fov", type=float, default=60.0, help="Full field of view (deg)")
    ap.add_argument("--near", type=float, default=0.02)
    ap.add_argument("--far", type=float, default=0.20)
    ap.add_argument("--insertion", type=float, default=0.10,
                    help="Scope tip distance in front of the ECM's RCM (m)")
    ap.add_argument("--maxiter", type=int, default=80)
    ap.add_argument("--reuse", action="store_true",
                    help="Take the single-pose results from an earlier run's camera_poses.yaml "
                         "instead of searching again (the second-pose search still runs)")
    args = ap.parse_args()
    run = RESULTS / args.name
    out = run / "camera"
    out.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((REPO_ROOT / "config" / "reachability.yaml").read_text())
    pl = yaml.safe_load((run / "placement.yaml").read_text())
    for k, v in pl.get("settings", {}).items():
        (cfg if k in cfg else cfg["two_psm"])[k] = v
    doc = load_targets(cfg["two_psm"])
    model = PSMKinematics.load()
    poses = {a: [pl["arms"][a]["bracket_frame"][k] for k in PARAM_NAMES] for a in ARMS}
    print("Evaluating the placement...", flush=True)
    _, info, r, idx, cases, _ = evaluate_pair(cfg, doc, model, poses)
    f1, f2 = (info["roles"][ro]["feasible"][0] for ro in ROLES)
    chosen = info["chosen"][0]
    feas_role = [ROLES[chosen[i]] if (f1[i] or f2[i]) else None for i in range(len(cases))]
    from two_psm_trials import hook_dims
    hook = hook_dims(doc)
    scene = Scene(cases, feas_role, r, idx, doc, hook, cfg)
    M = len(scene.ids)
    print(f"{M} threadable cases", flush=True)

    spec = yaml.safe_load((REPO_ROOT / "config" / "dvrk_suj_classic.yaml").read_text())
    cart = None
    sj = run / "suj" / "cart.yaml"
    if sj.exists():
        cart = yaml.safe_load(sj.read_text())["cart_x"]

    lim = spec["indicative_limits"]["revolute_rad"]
    prev = yaml.safe_load((out / "camera_poses.yaml").read_text()) if args.reuse else None
    results = {}
    for name, tilt in SCOPES.items():
        if prev is not None:
            P = prev[name]  # noqa: N806
            tip, shaft, v, rcm = (np.array(P[k]) for k in ("tip_m", "shaft_dir", "view_dir", "rcm_m"))
            x = None
        else:
            x, _ = search(scene, tilt, args.fov, args.near, args.far, args.insertion, 1,
                          args.maxiter)
            tip, shaft, v, rcm = unpack(x, tilt, args.insertion)
        seen = scene.seen(tip, shaft, v, rcm, args.fov, args.near, args.far)
        frac = float(seen.mean())
        fov_sweep = {f: float(scene.seen(tip, shaft, v, rcm, f, args.near, args.far).mean())
                     for f in (40, 50, 60, 70, 80)}
        reach = ecm_reach(spec, cart, tip, v, shaft, tilt) if cart is not None else None
        reach_lim = (ecm_reach(spec, cart, tip, v, shaft, tilt, suj_limit=lim)
                     if cart is not None else None)
        results[name] = {"x": x, "frac": frac, "tip": tip, "shaft": shaft, "v": v, "rcm": rcm,
                         "seen": seen, "fov_sweep": fov_sweep, "reach": reach,
                         "reach_lim": reach_lim, "tilt": tilt}
        print(f"{name}: sees {seen.sum()}/{M} threadable eyes ({100 * frac:.0f}%)"
              + (f"; ECM reach error {reach[2] * 1000:.1f} mm / {reach[3]:.1f} deg" if reach else ""),
              flush=True)
    # a second pose for the best scope: what one endoscope move between needles adds
    best = max(results, key=lambda k: results[k]["frac"])
    B = results[best]
    x2, frac2 = search(scene, B["tilt"], args.fov, args.near, args.far, args.insertion, 2,
                       args.maxiter, already=B["seen"])
    tip2, shaft2, v2, rcm2 = unpack(x2, B["tilt"], args.insertion)
    seen2 = scene.seen(tip2, shaft2, v2, rcm2, args.fov, args.near, args.far)
    second = {"scope": best, "tip": tip2, "shaft": shaft2, "v": v2, "rcm": rcm2, "seen": seen2,
              "either": seen2 | B["seen"],
              "reach": ecm_reach(spec, cart, tip2, v2, shaft2, B["tilt"]) if cart is not None else None,
              "reach_lim": (ecm_reach(spec, cart, tip2, v2, shaft2, B["tilt"], suj_limit=lim)
                            if cart is not None else None)}
    print(f"second {best} pose: sees {seen2.sum()}; either pose {second['either'].sum()}/{M}",
          flush=True)
    write_report(out, args.name, results, scene, cases, args, cart is not None, r, idx, feas_role,
                 second, lim)
    print(f"Wrote {out.relative_to(REPO_ROOT)}/ (start with README.md)")


def _reach_cell(reach, reach_lim, lim):
    """'yes'/'no' for the ECM reaching a camera pose, with and without the SUJ ranges."""
    def ok(rr):
        return rr[2] < 0.002 and rr[3] < 1
    q_suj, q_ecm, pe, ae = reach
    big = np.degrees(np.abs(q_suj[1:])).max()
    cell = (f"any SUJ angles: {'yes' if ok(reach) else 'no'} ({pe * 1000:.1f} mm, {ae:.1f}° off; "
            f"largest SUJ joint {big:.0f}°)")
    q2, _, pe2, ae2 = reach_lim
    cell += (f"; SUJ within ±{np.degrees(lim):.0f}°: {'yes' if ok(reach_lim) else 'no'} "
             f"({pe2 * 1000:.1f} mm, {ae2:.1f}° off)")
    return cell


def write_report(out, name, results, scene, cases, args, have_cart, r, idx, feas_role,
                 second, lim):
    import matplotlib.pyplot as plt
    from eye_maps import CASE_NAMES, case_kind, case_maps
    M = len(scene.ids)
    best = max(results, key=lambda k: results[k]["frac"])
    B = results[best]
    sub = [cases[i] for i in scene.ids]
    case_maps(out / "visibility_maps.png", sub,
              f"`{name}`: threadable eyes the {best.replace('_', ' ')} endoscope sees from its best "
              "fixed pose", categories=np.where(B["seen"], "seen", "hidden"),
              styles={"seen": ("seen", "#2ca02c", "o"), "hidden": ("not seen", "#d62728", "x")},
              counts=lambda sel: f"{int((sel & B['seen']).sum())}/{int(sel.sum())} seen")
    # layout figure: top + side, arms at a typical case, scope
    from two_psm_report import ARM_COLOR, _draw_arm
    k = M // 2
    i = scene.ids[k]
    role = feas_role[i]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, dims, lab in zip(axes, ((0, 1), (0, 2)), ("top view", "side view")):
        for arm, key in zip(ARMS if role == ROLES[0] else ARMS[::-1], ("in", "out")):
            j = idx[key][i]
            caps = {n: (a[0, j], b[0, j], rad) for n, (a, b, rad) in r[arm]["caps"].items()}
            _draw_arm(ax, caps, dims, ARM_COLOR[arm], alpha=0.25)
        for nm, res in results.items():
            seg = np.array([res["rcm"] - BODY_BEHIND * res["shaft"], res["rcm"], res["tip"]]) * 1000
            ax.plot(seg[:, dims[0]], seg[:, dims[1]], lw=3, label=f"{nm} scope ({100 * res['frac']:.0f}%)")
            tv = (res["tip"] + 0.05 * res["v"]) * 1000
            ax.annotate("", xy=(tv[dims[0]], tv[dims[1]]),
                        xytext=(res["tip"][dims[0]] * 1000, res["tip"][dims[1]] * 1000),
                        arrowprops=dict(arrowstyle="->"))
        seg = np.array([second["rcm"] - BODY_BEHIND * second["shaft"], second["rcm"],
                        second["tip"]]) * 1000
        ax.plot(seg[:, dims[0]], seg[:, dims[1]], lw=2, ls="--", color="k",
                label=f"second {second['scope'].replace('_', ' ')} pose")
        for lo_, hi_ in zip(scene.bmin, scene.bmax):
            ax.add_patch(plt.Rectangle((lo_[dims[0]] * 1000, lo_[dims[1]] * 1000),
                                       (hi_ - lo_)[dims[0]] * 1000, (hi_ - lo_)[dims[1]] * 1000,
                                       fc="#888888", ec="k"))
        ax.set_xlim(-400, 500)
        ax.set_ylim(-450, 450) if dims[1] == 1 else ax.set_ylim(-50, 600)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
        ax.set_title(lab)
        ax.legend(fontsize=8)
    fig.suptitle(f"`{name}`: best fixed endoscope pose per scope (arrow = view direction); "
                 "arms at a typical case", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "camera_layout.png", dpi=100)
    plt.close(fig)

    kind = np.array([str(case_kind(c)) for c in sub])
    L = [f"# Where to put the endoscope - `{name}`", "",
         "*Generated by `scripts/reachability/camera_visibility.py`. Geometry only, no "
         "simulator.*", "",
         f"For each dVRK Classic endoscope (straight, 30° up, 30° down), the single camera pose - "
         f"kept fixed for a whole trial - that sees the most of the {M} threadable needle eyes, "
         "with both arms in place at each case.", "",
         "## Result", "",
         "| scope | eyes seen | camera tip (x, y, z mm) | looking toward | "
         + ("ECM on the cart reaches it? |" if have_cart else "|"),
         "|---|---:|---|---|" + ("---|" if have_cart else "")]
    for nm, res in results.items():
        v = res["v"]
        az = np.degrees(np.arctan2(v[1], v[0]))
        el = np.degrees(np.arcsin(-v[2]))
        row = (f"| {nm.replace('_', ' ')} | {res['seen'].sum()}/{M} ({100 * res['frac']:.0f}%) | "
               f"{', '.join(f'{c * 1000:.0f}' for c in res['tip'])} | heading {az:.0f}°, "
               f"{el:.0f}° below horizontal |")
        if have_cart:
            row += f" {_reach_cell(res['reach'], res['reach_lim'], lim)} |"
        L.append(row)
    S2 = second
    v = S2["v"]
    L += ["", "### Two poses: moving the endoscope once between needles", "",
          f"The {S2['scope'].replace('_', ' ')} scope's best fixed pose sees "
          f"{B['seen'].sum()}/{M}. A second pose for the same scope, chosen to see the eyes the "
          f"first one misses, sees {S2['seen'].sum()} on its own; **between the two, "
          f"{S2['either'].sum()}/{M} ({100 * S2['either'].mean():.0f}%)** are seen from at least "
          "one. Second pose: tip at "
          f"{', '.join(f'{c * 1000:.0f}' for c in S2['tip'])} mm, heading "
          f"{np.degrees(np.arctan2(v[1], v[0])):.0f}°, {np.degrees(np.arcsin(-v[2])):.0f}° below "
          "horizontal"
          + (f"; ECM reach: {_reach_cell(S2['reach'], S2['reach_lim'], lim)}." if have_cart else "."),
          ""]
    L += ["", f"### Best: {best.replace('_', ' ')} scope, by eye case", "",
          "| eye case | seen |", "|---|---:|"]
    for kk, nm in CASE_NAMES.items():
        m = kind == str(kk)
        if m.any():
            L.append(f"| {nm} | {(B['seen'] & m).sum()}/{m.sum()} |")
    L += ["", "### How much the field of view matters", "",
          "The Classic scopes' field of view isn't public; the search assumed "
          f"{args.fov:.0f}°. The same camera poses with other fields of view:", "",
          "| scope | " + " | ".join(f"{f}°" for f in B["fov_sweep"]) + " |",
          "|---|" + "---:|" * len(B["fov_sweep"])]
    for nm, res in results.items():
        L.append(f"| {nm.replace('_', ' ')} | "
                 + " | ".join(f"{100 * v:.0f}%" for v in res["fov_sweep"].values()) + " |")
    L += ["", "![camera layout](camera_layout.png)", "", "![visibility](visibility_maps.png)", "",
          "## What counts as seen", "",
          f"- The eye's centre and four rim points are inside a {args.fov:.0f}° field of view, "
          f"{args.near * 1000:.0f}-{args.far * 1000:.0f} mm from the scope tip.",
          f"- The line of sight is within {EDGE_ON_DEG:.0f}° of the ring's axis, so the opening "
          "shows (an edge-on ring hides it).",
          "- No line of sight is blocked by either arm (capsule model, at the threading pose), "
          "the bracket plates or the needle's shank. The other two needles of a trial are not "
          "included.",
          f"- The endoscope (a {2 * SCOPE_R * 1000:.0f} mm shaft, the tip {args.insertion * 1000:.0f} mm in "
          f"front of its RCM, and {BODY_BEHIND * 1000:.0f} mm behind it) clears both arms, the bracket and "
          "the table at every case it counts.",
          "- ECM reach: the dVRK Classic ECM (yaw, pitch, insertion, roll, with its joint "
          "limits) on the cart's ECM Setup Joint arm, at the cart pose from `../suj/`, must put "
          "the scope tip there looking the same way. Checked twice: with the ECM's SUJ revolute "
          "joints at any angle, and kept within AMBF's indicative ±69° (the real ranges are not "
          "public). The column stays within its travel in both.", ""]
    (out / "README.md").write_text("\n".join(L))
    yaml.safe_dump({nm: {"tip_m": res["tip"].round(4).tolist(), "view_dir": res["v"].round(4).tolist(),
                         "shaft_dir": res["shaft"].round(4).tolist(), "rcm_m": res["rcm"].round(4).tolist(),
                         "eyes_seen": int(res["seen"].sum()), "of": M}
                    for nm, res in results.items()}
                   | {f"second_{second['scope']}": {
                       "tip_m": second["tip"].round(4).tolist(),
                       "view_dir": second["v"].round(4).tolist(),
                       "shaft_dir": second["shaft"].round(4).tolist(),
                       "rcm_m": second["rcm"].round(4).tolist(),
                       "eyes_seen": int(second["seen"].sum()),
                       "eyes_seen_with_first": int(second["either"].sum()), "of": M}},
                   open(out / "camera_poses.yaml", "w"), sort_keys=False)


if __name__ == "__main__":
    main()
