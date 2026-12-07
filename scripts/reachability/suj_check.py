#!/usr/bin/env python3
"""Can a dVRK Classic patient cart hold the PSMs at a placement's poses?

The placement search puts each PSM's RCM frame anywhere. On a real dVRK, each
PSM hangs from a Setup Joint (SUJ) arm of one shared patient cart. This
script takes the RCM poses a placement found (placement.yaml) - no new reach
or collision tests - and asks whether one cart, with the public Classic SUJ
kinematics (config/dvrk_suj_classic.yaml), can put both PSMs exactly there:

  - the cart's position and heading on the floor, and its height relative to
    the table top (i.e. the table height the setup implies), are free;
  - each PSM can hang from any of the cart's PSM SUJ arms (PSM1, PSM2, PSM3);
  - for every cart pose and arm assignment, the six SUJ joints of each arm are
    solved (inverse kinematics) to match the RCM pose exactly.

It reports the best cart pose (smallest SUJ joint angles, cart clear of the
table), the SUJ joint values, and how they compare with the indicative joint
ranges of AMBF's Classic SUJ model (the real ranges are not public).

Usage:
    python3 scripts/reachability/suj_check.py --name eye_table_clear
Writes results/reachability/two_psm/<name>/suj/.
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import differential_evolution, least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from place_psm import PARAM_NAMES, placement_R  # noqa: E402
from two_psm import REPO_ROOT  # noqa: E402

RESULTS = REPO_ROOT / "results" / "reachability" / "two_psm"
SUJ_CFG = REPO_ROOT / "config" / "dvrk_suj_classic.yaml"
# the column (prismatic) joint's travel, m; the only SUJ limit applied in every search
COLUMN_TRAVEL = float(yaml.safe_load(SUJ_CFG.read_text())["indicative_limits"]["column_travel_m"])
ARMS = ("psm1", "psm2")
ROT_W = 0.2           # m per rad when mixing rotation into the IK residual


def dh(alpha, a, theta, d):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a],
                     [st * ca, ct * ca, -sa, -sa * d],
                     [st * sa, ct * sa, ca, ca * d],
                     [0, 0, 0, 1.0]])


def hom(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(R, float), np.asarray(t, float)
    return T


class SUJArm:
    def __init__(self, spec):
        self.links = spec["links"]
        self.base = hom(spec["world_origin_to_SUJ"]["rotation"],
                        spec["world_origin_to_SUJ"]["translation"])
        self.tip = hom(spec["SUJ_tip_to_tool_origin"]["rotation"],
                       spec["SUJ_tip_to_tool_origin"]["translation"])

    def frames(self, q):
        """Cart-frame transforms after the base, each link, and the tool origin."""
        T = self.base.copy()
        out = [T]
        for L, qi in zip(self.links, q):
            if L["type"] == "prismatic":
                T = T @ dh(L["alpha"], L["A"], L["offset"], L["D"] + qi)
            else:
                T = T @ dh(L["alpha"], L["A"], qi + L["offset"], L["D"])
            out.append(T)
        out.append(T @ self.tip)
        return out

    def fk(self, q):
        return self.frames(q)[-1]

    def ik(self, T_goal, seeds=12, rng=None, column_travel=COLUMN_TRAVEL):
        """Best joint solution: (q, position error m, rotation error rad). The column
        (prismatic) joint stays within its travel; the revolute joints are free."""
        rng = rng or np.random.default_rng(0)

        def res(q):
            T = self.fk(q)
            dR = Rotation.from_matrix(T_goal[:3, :3].T @ T[:3, :3]).as_rotvec()
            return np.r_[T[:3, 3] - T_goal[:3, 3], ROT_W * dR, 1e-3 * q[1:]]
        best = None
        for k in range(seeds):
            q0 = np.r_[rng.uniform(0.02, column_travel - 0.02), rng.uniform(-np.pi, np.pi, 5)]
            r = least_squares(res, q0, xtol=1e-12, ftol=1e-12, max_nfev=400,
                              bounds=([0.0] + [-np.inf] * 5, [column_travel] + [np.inf] * 5))
            q = r.x.copy()
            q[1:] = (q[1:] + np.pi) % (2 * np.pi) - np.pi
            T = self.fk(q)
            pe = np.linalg.norm(T[:3, 3] - T_goal[:3, 3])
            re = np.linalg.norm(Rotation.from_matrix(T_goal[:3, :3].T @ T[:3, :3]).as_rotvec())
            score = pe + ROT_W * re + 1e-3 * np.abs(q[1:]).sum()
            if best is None or score < best[3]:
                best = (q, pe, re, score)
        return best[:3]


def cart_T(x, y, yaw, z):
    """Cart world frame in the bracket frame."""
    return hom(Rotation.from_euler("z", yaw).as_matrix(), [x, y, z])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="eye_table_clear")
    ap.add_argument("--maxiter", type=int, default=60)
    args = ap.parse_args()
    run = RESULTS / args.name
    out = run / "suj"
    out.mkdir(parents=True, exist_ok=True)
    spec = yaml.safe_load(SUJ_CFG.read_text())
    suj = {k: SUJArm(v) for k, v in spec["suj"].items() if k.startswith("PSM")}
    lim = spec["indicative_limits"]
    pl = yaml.safe_load((run / "placement.yaml").read_text())
    half = pl["settings"]["table_half_size_m"]
    goals = {}
    for a in ARMS:
        p = np.array([pl["arms"][a]["bracket_frame"][k] for k in PARAM_NAMES])
        goals[a] = hom(placement_R(p[None])[0], p[:3])

    modes = {}
    # exact: any SUJ joint values (a mild pull toward small angles);
    # in_range: joints past the indicative range are heavily penalised
    for mode, range_w in (("exact", 1.0), ("in_range", 20.0)):
        results = []
        for arm_pair in itertools.permutations(suj, 2):
            assign = dict(zip(ARMS, arm_pair))

            def cost(x, assign=assign, detail=False, range_w=range_w):
                C = cart_T(*x)
                Ci = np.linalg.inv(C)
                tot, info = 0.0, {}
                for a in ARMS:
                    q, pe, re = suj[assign[a]].ik(Ci @ goals[a], seeds=4 if not detail else 24,
                                                  rng=np.random.default_rng(7))
                    over = np.clip(np.abs(q[1:]) - lim["revolute_rad"], 0, None).sum()
                    tot += 50 * (pe + ROT_W * re) + range_w * over + 0.05 * np.abs(q[1:]).sum()
                    info[a] = (q, pe, re)
                # the cart (a ~0.6 m square around its origin) must not be under the table
                gap = max(abs(x[0]), abs(x[1])) - (half + 0.3)
                tot += 10 * max(0.0, -gap)
                return (tot, info) if detail else tot

            # cart beside the table, any side; z = cart origin height vs the table top
            bounds = [(-1.6, 1.6), (-1.6, 1.6), (-np.pi, np.pi), (-1.3, -0.3)]
            r = differential_evolution(cost, bounds, maxiter=args.maxiter, popsize=12, seed=3,
                                       tol=1e-8, polish=False)
            tot, info = cost(r.x, detail=True)
            results.append({"assign": assign, "x": r.x, "cost": tot, "info": info})
            print(f"[{mode}] {assign}: cost {tot:.3f}; " + "; ".join(
                f"{a} err {info[a][1] * 1000:.2f} mm / {np.degrees(info[a][2]):.2f} deg"
                for a in ARMS), flush=True)
        results.sort(key=lambda r: r["cost"])
        modes[mode] = results

    best = modes["exact"][0]
    (out / "cart.yaml").write_text(yaml.safe_dump({
        "cart_x": [float(v) for v in best["x"]],
        "cart_x_meaning": "x, y (m), heading (rad), height of the cart origin vs the table top (m)",
        "assignment": best["assign"],
        "suj_joints": {a: [float(v) for v in best["info"][a][0]] for a in ARMS},
        "rcm_error_m": {a: float(best["info"][a][1]) for a in ARMS},
        "rcm_error_rad": {a: float(best["info"][a][2]) for a in ARMS}}, sort_keys=False))
    write_report(out, args.name, modes, suj, goals, lim, half, pl)
    print(f"Wrote {out.relative_to(REPO_ROOT)}/ (start with README.md)")


JOINT_NAMES = ["column (m)", "shoulder", "elbow", "wrist", "tilt 1", "tilt 2"]


def _joint_table(best, lim):
    L = ["| arm | SUJ arm | " + " | ".join(JOINT_NAMES) + " | RCM error |",
         "|---|---|" + "---:|" * (len(JOINT_NAMES) + 1)]
    for a in ARMS:
        q, pe, re = best["info"][a]
        cells = [f"{q[0] * 1000:.0f} mm"] + [
            (f"**{np.degrees(v):.0f}°**" if abs(v) > lim["revolute_rad"] + 1e-3
             else f"{np.degrees(v):.0f}°") for v in q[1:]]
        L.append(f"| {a} | {best['assign'][a]} | " + " | ".join(cells)
                 + f" | {pe * 1000:.1f} mm, {np.degrees(re):.1f}° |")
    return L


def _exact(r):
    return all(r["info"][a][1] < 1e-3 and r["info"][a][2] < np.radians(0.5) for a in ARMS)


def _in_range(r, lim):
    return all(np.all(np.abs(r["info"][a][0][1:]) <= lim["revolute_rad"] + 1e-3) for a in ARMS)


def write_report(out, name, modes, suj, goals, lim, half, pl):
    import matplotlib.pyplot as plt
    ex, ir = modes["exact"][0], modes["in_range"][0]
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    for row, (mode, best) in enumerate((("exact", ex), ("within ±69°", ir))):
        C = cart_T(*best["x"])
        for ax, (i, j, lab) in zip(axes[row], ((0, 1, "top view (x, y)"), (0, 2, "side view (x, z)"))):
            ax.add_patch(plt.Rectangle((-half * 1000, -half * 1000 if j == 1 else -40),
                                       2 * half * 1000, 2 * half * 1000 if j == 1 else 40,
                                       fc="#f3ead8", ec="#b59a6a"))
            for a, col in zip(ARMS, ("#1f77b4", "#ff7f0e")):
                q = best["info"][a][0]
                Fs = [C @ F for F in suj[best["assign"][a]].frames(q)]
                P = np.array([F[:3, 3] for F in Fs]) * 1000
                ax.plot(P[:, i], P[:, j], "-o", color=col, ms=3, lw=2,
                        label=f"{a} on SUJ {best['assign'][a]}")
                g = goals[a][:3, 3] * 1000
                ax.plot(g[i], g[j], "k+", ms=12, mew=2)
                ax.annotate(f"{a} RCM (target)", (g[i], g[j]), xytext=(4, 4),
                            textcoords="offset points", fontsize=8)
            co = C[:3, 3] * 1000
            ax.plot(co[i], co[j], "ks", ms=8)
            ax.annotate("cart origin", (co[i], co[j]), xytext=(4, -10), textcoords="offset points",
                        fontsize=8)
            ax.set_aspect("equal")
            ax.grid(alpha=0.25)
            ax.set_title(f"{mode}: {lab}")
            ax.set_xlabel("x (mm)")
            ax.set_ylabel("y (mm)" if j == 1 else "z (mm, 0 = table top)")
            ax.legend(fontsize=8)
    fig.suptitle(f"`{name}` on a dVRK Classic patient cart: Setup Joint chains (cart -> RCM), "
                 "bracket frame", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "suj_layout.png", dpi=90)
    plt.close(fig)

    L = [f"# Can a dVRK Classic patient cart hold `{name}`?", "",
         "*Generated by `scripts/reachability/suj_check.py`. Kinematics only: no new reach or "
         "collision tests - it takes the RCM poses in `../placement.yaml` as given.*", "",
         "On a real dVRK, each PSM hangs from a Setup Joint (SUJ) arm of one patient cart. "
         "This looks for a cart position and heading on the floor, a table height, and the SUJ "
         "joint values that put both PSMs' RCMs at the placement's poses, using the public "
         "Classic SUJ kinematics (`config/dvrk_suj_classic.yaml`, from "
         "jhu-dvrk/sawIntuitiveResearchKit). Each PSM may hang from any of the cart's three "
         "PSM SUJ arms. Two searches:", "",
         "- **exact**: any angle on the revolute SUJ joints - what do the poses demand?",
         "- **within ±69°**: SUJ joints kept inside AMBF's indicative range (the real Classic "
         "ranges are not public) - how close can the cart get?", "",
         f"In both, the column (the one prismatic joint) stays within its {COLUMN_TRAVEL:.2f} m "
         "travel.", "",
         "## Verdict", ""]
    if _exact(ex) and _in_range(ex, lim):
        L.append("**Possible.** One cart reaches both poses exactly with every SUJ joint inside "
                 "the indicative range.")
    elif _exact(ex) and _exact(ir):
        L.append("**Possible.** Both poses are reached exactly, within the indicative ranges "
                 "(second search).")
    elif _exact(ex):
        worst = max((abs(v), a, k) for a in ARMS for k, v in enumerate(ex["info"][a][0][1:]))
        errs = ", ".join(f"{a} {ir['info'][a][1] * 1000:.0f} mm / {np.degrees(ir['info'][a][2]):.0f}°"
                         for a in ARMS)
        n_over = sum(int((np.abs(ex["info"][a][0][1:]) > lim["revolute_rad"] + 1e-3).sum())
                     for a in ARMS)
        L.append(f"**Reachable exactly only with {n_over} SUJ joint{'s' if n_over > 1 else ''} "
                 f"past the indicative ±69°** (the furthest: {worst[1]}'s "
                 f"{JOINT_NAMES[worst[2] + 1]} joint at {np.degrees(worst[0]):.0f}°). "
                 f"Kept within ±69°, the best cart leaves the RCMs off by {errs}. Whether the "
                 "real Classic SUJ joint goes that far is not public: check it on the cart, or "
                 "re-search the placement with the SUJ as a constraint.")
    else:
        L.append("**Not reachable.** No cart pose puts both RCMs where the placement wants them, "
                 "even with unlimited SUJ joints.")
    x, y, yaw, z = ex["x"]
    L += ["", "### Exact", "",
          f"- Cart origin at x = {x * 1000:.0f} mm, y = {y * 1000:.0f} mm from the bracket corner, "
          f"cart heading {np.degrees(yaw):.0f}°; the cart origin {-z * 1000:.0f} mm below the "
          "table top (the table height, if the origin is the floor - the files don't say).", ""]
    L += _joint_table(ex, lim)
    x, y, yaw, z = ir["x"]
    L += ["", "### Within ±69°", "",
          f"- Cart origin at x = {x * 1000:.0f} mm, y = {y * 1000:.0f} mm, heading "
          f"{np.degrees(yaw):.0f}°, {-z * 1000:.0f} mm below the table top.", ""]
    L += _joint_table(ir, lim)
    L += ["", "Bold: past the indicative ±69°. Joints: the column (prismatic), three joints about "
          "vertical axes (shoulder, elbow, wrist) that place the arm in the horizontal plane, "
          "then two that orient the PSM: tilt 1 leans it, tilt 2 turns it about the direction "
          "its shaft points at rest (an axis about 0.49 m from the RCM, so it also moves the "
          "RCM).",
          "", "![SUJ layout](suj_layout.png)", "",
          "### Every arm assignment", "",
          "| search | psm1 on | psm2 on | RCM errors (psm1 / psm2) | largest revolute SUJ joint |",
          "|---|---|---|---|---:|"]
    for mode, results in modes.items():
        for r in results:
            big = max(np.degrees(np.abs(r["info"][a][0][1:])).max() for a in ARMS)
            L.append(f"| {mode} | {r['assign']['psm1']} | {r['assign']['psm2']} | "
                     + " / ".join(f"{r['info'][a][1] * 1000:.1f} mm, "
                                  f"{np.degrees(r['info'][a][2]):.1f}°" for a in ARMS)
                     + f" | {big:.0f}° |")
    L += ["", "## Caveats", "",
          "- The public dVRK files give the Classic SUJ geometry but not its joint ranges; the "
          "±69° figure is AMBF's model, used only as a guide. AMBF's joint zeros may not match "
          "the dVRK's.",
          "- Not checked: collisions between the SUJ arms, the cart and the PSMs, or with the "
          "table edge; the cart footprint is taken as a 0.6 m square kept clear of the table.",
          "- The cart origin is the SUJ files' world origin; the files don't state whether it "
          "is the floor, so the implied table height is approximate.", ""]
    (out / "README.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
