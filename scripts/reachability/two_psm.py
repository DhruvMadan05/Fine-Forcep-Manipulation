#!/usr/bin/env python3
"""Two-PSM reachability on the Task 1 bracket: where to put psm1 and psm2 so
that they can thread the holes together.

For every hole there are two roles:
  inserting arm - jaw tip at the hole centre on the INNER face, jaws pointing
                  out through the hole (the single-arm target)
  receiving arm - jaw tip just outside the OUTER face, on the hole axis,
                  pointing back into the hole, ready to catch what comes through

A hole is covered by a placement when, for at least one role assignment
(psm1 inserts / psm2 receives, or the reverse), both arms reach their target
and a point `approach_check_m` back from it along the hole axis (so each
can come in straight along the axis)
(IK within joint limits, approach cone, minimum insertion), neither arm hits
the bracket or the table, and the two arms stay `arm_clearance_m` apart
(whole-arm capsule model, arm_geometry.py). The inside corner only needs one
arm, so it counts when either arm reaches it.

Search (differential evolution over each arm's RCM pose: position, yaw, two
tilts): first both arms together (12 parameters), starting from the
single-arm placement (two_psm.initial_placement) for psm1 and its mirror
image across the corner bisector for psm2; then refine one arm at a time
with the other held fixed. Every stage starts from the current best, so the
score never goes down.

Outputs in results/reachability/two_psm/<name>/ (see README.md there):
  README.md          - plain-language summary with every figure
  placement.yaml     - both RCM poses (bracket frame) + coverage numbers
  holes.csv          - per hole: which role assignment works, or why not
  plate_maps.png, layout.png, clearance.png, failures.png,
  joint_usage.png, search_progress.png

Usage:
    python3 scripts/reachability/two_psm.py                    # search
    python3 scripts/reachability/two_psm.py --rounds 0 --joint-maxiter 10   # quick
    python3 scripts/reachability/two_psm.py --evaluate results/reachability/two_psm/default/placement.yaml
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import differential_evolution

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_geometry import (NEAR_FIELD, TIP_PAIRS, arm_arm_clearance, arm_capsules,  # noqa: E402
                          capsule_below)
from place_psm import (DEFAULT_CFG, DEFAULT_MODEL, DEFAULT_TARGETS, PARAM_NAMES,  # noqa: E402
                       RESULTS_DIR, PlacementProblem, placement_R, segment_hits_boxes)
from psm_kinematics import PSMKinematics  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
ARMS = ("psm1", "psm2")
ROLES = ("psm1_inserts", "psm2_inserts")


# ----------------------------------------------------------------------------
# Targets
# ----------------------------------------------------------------------------
def build_targets(targets_doc, standoff, hole_subsample=1, approach=0.0, receive_cone_deg=None,
                  insert_cone_deg=None):
    """Corner + inserting (inner face) + receiving (outer face) targets, and,
    with approach > 0, for each of those a pre-approach target `approach`
    back from it along the jaw's travel direction (the hole axis): the arm
    must reach both to come in straight along the axis.
    Returns (targets list for PlacementProblem, index dict, hole meta)."""
    tg = targets_doc["targets"]
    boxes = {b["name"]: b for b in targets_doc["collision_boxes"]}
    corner = [t for t in tg if t["type"] == "corner"]
    holes = [t for t in tg if t["type"] == "hole"]
    if hole_subsample > 1 and any("eye_direction" in h for h in holes):
        # needle-eye cases come 4 per hole; a step sharing a factor with 4
        # would only ever pick some of the eye turns / directions
        while np.gcd(hole_subsample, 4) > 1:
            hole_subsample += 1
    holes = holes[::hole_subsample]
    ins, rec = [], []
    for h in holes:
        if "eye_direction" in h:
            # needle eye: thread travels along d through a ring centred at
            # `position`; the inserting jaw stops `standoff` before the ring
            # pointing along d, the receiving jaw `standoff` past it pointing
            # back (within its own, usually wider, cone - it only has to catch
            # the thread end)
            c = np.asarray(h["position"], float)
            d = np.asarray(h["eye_direction"], float)
            off = h["eye_half_thickness"] + standoff
            i = dict(h, id=h["id"] + "_in", position=(c - off * d).tolist(), approach=d.tolist())
            if insert_cone_deg is not None:
                i["cone_deg"] = float(insert_cone_deg)
            ins.append(i)
            r = dict(h, id=h["id"] + "_out", position=(c + off * d).tolist(), approach=(-d).tolist())
            if receive_cone_deg is not None:
                r["cone_deg"] = float(receive_cone_deg)
            rec.append(r)
            continue
        a = np.asarray(h["approach"], float)
        box = boxes[h["plate"]]
        ax = int(np.argmax(np.abs(a)))
        thickness = box["max"][ax] - box["min"][ax]
        ins.append(dict(h, id=h["id"] + "_in"))
        rec.append({"id": h["id"] + "_out", "type": "hole", "plate": h["plate"],
                    "position": (np.asarray(h["position"]) + (thickness + standoff) * a).tolist(),
                    "approach": (-a).tolist()})
    targets = corner + ins + rec
    nc, nh = len(corner), len(holes)
    idx = {"corner": np.arange(nc), "in": nc + np.arange(nh), "out": nc + nh + np.arange(nh),
           "eye": any("eye_direction" in h for h in holes)}
    if approach > 0:
        pre = [dict(t, id=t["id"] + "_pre",
                    position=(np.asarray(t["position"]) - approach * np.asarray(t["approach"])).tolist())
               for t in ins + rec]
        targets += pre
        idx["in_pre"] = nc + 2 * nh + np.arange(nh)
        idx["out_pre"] = nc + 3 * nh + np.arange(nh)
    return targets, idx, holes


# ----------------------------------------------------------------------------
# One arm: every target, every candidate placement
# ----------------------------------------------------------------------------
class ArmModel:
    def __init__(self, cfg, targets_doc, model, targets):
        doc = dict(targets_doc, targets=targets)
        self.prob = PlacementProblem(cfg, doc, model, hole_subsample=1)
        # optional headroom below the maximum insertion (conservative variants)
        self.prob.limits[2, 1] -= cfg["two_psm"].get("insertion_headroom_m", 0.0)
        self.cfg, self.model = cfg, model
        assert [t["id"] for t in self.prob.targets] == [t["id"] for t in targets]

    def evaluate(self, params, iters):
        """params (P, 6) -> dict of (P, N[, ...]) arrays incl. capsules."""
        params = np.atleast_2d(params)
        P, N = len(params), len(self.prob.targets)
        _, info = self.prob.evaluate(params, iters=iters, seeds=[0.0, np.pi / 2], detail=True)
        q = info["q"].reshape(P * N, 6)
        R = np.repeat(placement_R(params), N, axis=0)
        t = np.repeat(params[:, :3], N, axis=0)
        caps = arm_capsules(self.model, q, R, t, self.cfg)
        # the bulky links (not checked by place_psm) vs bracket and table
        far_hit = np.zeros(P * N, dtype=bool)
        for name, (a, b, r) in caps.items():
            if name not in NEAR_FIELD:
                far_hit |= segment_hits_boxes(a, b, self.prob.bmin, self.prob.bmax, r)
        # optional extra clearance between the bulky links and the table top
        far_hit |= capsule_below(caps, self.prob.base_z + self.cfg["two_psm"].get("table_clearance_m", 0.0),
                                 names=[n for n in caps if n not in NEAR_FIELD],
                                 half_size=self.cfg["two_psm"]["table_half_size_m"])
        a, b, r = caps["cannula"]
        far_hit |= segment_hits_boxes(a, b, self.prob.bmin, self.prob.bmax, r)
        far_hit = far_hit.reshape(P, N)
        ok, reason = info["ok"].copy(), info["reason"].copy()
        reason[ok & far_hit] = "arm_body_collision"
        ok &= ~far_hit
        caps = {k: (a.reshape(P, N, 3), b.reshape(P, N, 3), r) for k, (a, b, r) in caps.items()}
        return {"ok": ok, "reason": reason, "q": info["q"], "margin": info["margin"],
                "caps": caps, "rcm": params[:, :3], "params": params}


def home_check(model, cfg, prob, params1, params2):
    """Both arms parked at the home pose (all joints 0, insertion
    two_psm.home_insertion_m): smallest gap between the arms (P,), the pair
    of parts, and whether either arm then hits the bracket or table (P,)."""
    P = max(len(params1), len(params2))
    params1 = np.broadcast_to(params1, (P, 6))
    params2 = np.broadcast_to(params2, (P, 6))
    q = np.zeros((P, 6))
    q[:, 2] = cfg["two_psm"]["home_insertion_m"]
    caps = [arm_capsules(model, q, placement_R(p), p[:, :3], cfg) for p in (params1, params2)]
    gap, pair = arm_arm_clearance(caps[0], caps[1], skip=())
    hit = np.zeros(P, dtype=bool)
    for c in caps:
        for name, (a, b, r) in c.items():
            hit |= segment_hits_boxes(a, b, prob.bmin, prob.bmax, r)
        hit |= capsule_below(c, prob.base_z, half_size=cfg["two_psm"]["table_half_size_m"])
    return gap, pair, hit


# ----------------------------------------------------------------------------
# Pairing
# ----------------------------------------------------------------------------
def pair_holes(r1, r2, idx, cfg2, home=None):
    """r1 / r2: ArmModel results for psm1 / psm2 (P1 or P2 placements; one of
    them must have P = 1 so they broadcast). Returns per-placement scores and
    per-hole detail arrays (P, H)."""
    P = max(len(r1["ok"]), len(r2["ok"]))
    H = len(idx["in"])
    res = {}
    for role, (ins, rec) in zip(ROLES, ((r1, r2), (r2, r1))):
        ok_i = ins["ok"][:, idx["in"]]
        ok_r = rec["ok"][:, idx["out"]]
        if "in_pre" in idx:          # must also reach the pre-approach point
            ok_i = ok_i & ins["ok"][:, idx["in_pre"]]
            ok_r = ok_r & rec["ok"][:, idx["out_pre"]]
        both = np.broadcast_to(ok_i & ok_r, (P, H))
        ci = {k: (a[:, idx["in"]], b[:, idx["in"]], r) for k, (a, b, r) in ins["caps"].items()}
        cr = {k: (a[:, idx["out"]], b[:, idx["out"]], r) for k, (a, b, r) in rec["caps"].items()}
        ci = {k: (np.broadcast_to(a, (P, H, 3)), np.broadcast_to(b, (P, H, 3)), r)
              for k, (a, b, r) in ci.items()}
        cr = {k: (np.broadcast_to(a, (P, H, 3)), np.broadcast_to(b, (P, H, 3)), r)
              for k, (a, b, r) in cr.items()}
        # at a plate hole the plate sits between the two wrists, so they are
        # not checked against each other; at a needle eye nothing does
        gap, pair = arm_arm_clearance(ci, cr, skip=() if idx.get("eye") else TIP_PAIRS)
        feasible = both & (gap >= cfg2["arm_clearance_m"])
        margin = np.minimum(np.broadcast_to(ins["margin"][:, idx["in"]], (P, H)),
                            np.broadcast_to(rec["margin"][:, idx["out"]], (P, H)))
        res[role] = {"ok_ins": np.broadcast_to(ok_i, (P, H)), "ok_rec": np.broadcast_to(ok_r, (P, H)),
                     "gap": gap, "closest": pair, "feasible": feasible, "margin": margin}
    f1, f2 = res[ROLES[0]]["feasible"], res[ROLES[1]]["feasible"]
    any_ok, both_ok = f1 | f2, f1 & f2
    m1 = np.where(f1, res[ROLES[0]]["margin"], -1.0)
    m2 = np.where(f2, res[ROLES[1]]["margin"], -1.0)
    pair_margin = np.maximum(m1, m2)
    corner = np.broadcast_to(r1["ok"][:, idx["corner"]] | r2["ok"][:, idx["corner"]],
                             (P, len(idx["corner"])))
    corner_frac = corner.mean(1) if corner.shape[1] else np.zeros(P)
    hole_frac, both_frac = any_ok.mean(1), both_ok.mean(1)
    mean_margin = np.where(any_ok.any(1), (pair_margin * any_ok).sum(1) / np.maximum(any_ok.sum(1), 1), 0)
    # shaping: how many of their own targets each arm reaches, ignoring the
    # other arm - gives the search a slope to climb before any pair works
    reach = 0.5 * (r1["ok"].mean(1) + r2["ok"].mean(1))
    # room between the arms at the role split used, saturating at gap_saturation_m
    g1 = np.where(f1, res[ROLES[0]]["gap"], -np.inf)
    g2 = np.where(f2, res[ROLES[1]]["gap"], -np.inf)
    gap_used = np.where(m1 >= m2, g1, g2)
    sat = cfg2["gap_saturation_m"]
    gap_term = np.where(any_ok, np.minimum(gap_used, sat) / sat, 0).mean(1)
    score = (hole_frac + cfg2["corner_weight"] * corner_frac
             + cfg2["both_roles_weight"] * both_frac + cfg2["margin_weight"] * mean_margin
             + cfg2["reach_weight"] * np.broadcast_to(reach, hole_frac.shape)
             + cfg2["gap_weight"] * gap_term)
    if home is not None and cfg2.get("home_clearance_required"):
        # parked arms must clear each other and the bracket/table: a penalty
        # larger than any achievable score, growing with the overlap
        gap_h, _, hit_h = home
        short = cfg2["arm_clearance_m"] - gap_h
        penalty = np.where(short > 0, 1.5 + 1.5 * np.clip(short / 0.2, 0, 1), 0.0)
        score = score - penalty - 3.0 * hit_h
    return score, {"roles": res, "any": any_ok, "both": both_ok, "corner": corner,
                   "hole_frac": hole_frac, "both_frac": both_frac, "corner_frac": corner_frac,
                   "pair_margin": pair_margin, "mean_margin": mean_margin,
                   "chosen": np.where(f1 & (~f2 | (m1 >= m2)), 0, np.where(f2, 1, -1))}


# ----------------------------------------------------------------------------
# Search
# ----------------------------------------------------------------------------
def search(cfg, targets_doc, model, init, log):
    """Stage 1: both arms together (12 parameters). Stage 2: alternate -
    one arm moves, the other is fixed - for two_psm.rounds rounds."""
    cfg2 = cfg["two_psm"]
    sc = cfg["search"]
    tilt = cfg2["max_tilt_deg"]
    bounds6 = list(zip(sc["position_min"], sc["position_max"])) + \
        [tuple(sc["yaw_deg"]), (-tilt, tilt), (-tilt, tilt)]
    lo6, hi6 = np.array([b[0] for b in bounds6]), np.array([b[1] for b in bounds6])
    targets, idx, _ = build_targets(targets_doc, cfg2["receive_standoff_m"], cfg2["hole_subsample"],
                                    cfg2["approach_check_m"],
                                    receive_cone_deg=cfg2.get("receive_cone_deg"),
                                    insert_cone_deg=cfg2.get("insert_cone_deg"))
    arm = ArmModel(cfg, targets_doc, model, targets)
    iters = 30
    poses = {a: np.clip(np.asarray(init[a], float), lo6, hi6) for a in ARMS}
    history = []
    t0 = time.time()
    n_eval = 0

    def run(stage, moving, score_of, x0, bounds, popsize, maxiter, seed):
        nonlocal n_eval
        start = float(score_of(x0[None])[0])
        log(f"{stage}: moving {' + '.join(moving)} (start score {start:.4f})")
        best = [start]

        def objective(X):
            nonlocal n_eval
            n_eval += X.shape[1]
            return -score_of(X.T)

        def progress(xk, convergence=0.0):
            best[0] = max(best[0], float(score_of(xk[None])[0]))
            history.append({"stage": stage, "evals": n_eval,
                            "seconds": round(time.time() - t0, 1), "score": round(best[0], 5)})
            log(f"  [{time.time() - t0:6.0f}s, {n_eval} evals] best {best[0]:.4f}")

        res = differential_evolution(objective, bounds, popsize=popsize, maxiter=maxiter,
                                     seed=seed, vectorized=True, updating="deferred",
                                     polish=False, tol=1e-6, x0=x0, callback=progress)
        return (res.x, -res.fun) if -res.fun >= start else (x0, start)

    # stage 1: both arms
    def joint_score(X):
        r1, r2 = arm.evaluate(X[:, :6], iters), arm.evaluate(X[:, 6:], iters)
        home = home_check(model, cfg, arm.prob, X[:, :6], X[:, 6:])
        return pair_holes(r1, r2, idx, cfg2, home)[0]

    x, s = run("joint", ARMS, joint_score, np.r_[poses["psm1"], poses["psm2"]], bounds6 * 2,
               cfg2["joint_popsize"], cfg2["joint_maxiter"], cfg2["seed"])
    poses = {"psm1": x[:6], "psm2": x[6:]}

    # stage 2: alternate
    for rnd in range(cfg2["rounds"]):
        moving = "psm2" if rnd % 2 == 0 else "psm1"
        fixed = "psm1" if moving == "psm2" else "psm2"
        rf = arm.evaluate(poses[fixed][None], iters)

        def one_score(X, moving=moving, rf=rf):
            rm = arm.evaluate(X, iters)
            r1, r2 = (rf, rm) if moving == "psm2" else (rm, rf)
            home = home_check(model, cfg, arm.prob, r1["params"], r2["params"])
            return pair_holes(r1, r2, idx, cfg2, home)[0]

        poses[moving], s = run(f"refine {rnd + 1}", (moving,), one_score, poses[moving], bounds6,
                               cfg2["popsize"], cfg2["maxiter"], cfg2["seed"] + rnd + 1)
    return poses, history, {"evaluations": n_eval, "seconds": round(time.time() - t0, 1),
                            "search_score": round(float(s), 5)}


# ----------------------------------------------------------------------------
# Full evaluation of one pair of placements
# ----------------------------------------------------------------------------
def body_table_clearance(res, base_z, half_size, samples=21):
    """Lowest height (m) of any bulky link above the table top, over every pose
    the arm uses (first placement in `res`), counting only parts over the table.
    Returns (height, part name)."""
    ok = res["ok"][0]
    best = (np.inf, "")
    s = np.linspace(0, 1, samples)[:, None, None]
    for n, (A, B, r) in res["caps"].items():
        if n in NEAR_FIELD or not ok.any():
            continue
        A, B = A[0][ok], B[0][ok]
        pts = A[None] + s * (B - A)[None]
        over = (np.abs(pts[..., 0]) <= half_size + r) & (np.abs(pts[..., 1]) <= half_size + r)
        if over.any():
            z = float((pts[..., 2] - r - base_z)[over].min())
            if z < best[0]:
                best = (z, n)
    return best


def evaluate_pair(cfg, targets_doc, model, poses):
    cfg2 = cfg["two_psm"]
    targets, idx, holes = build_targets(targets_doc, cfg2["receive_standoff_m"], 1,
                                        cfg2["approach_check_m"],
                                        receive_cone_deg=cfg2.get("receive_cone_deg"),
                                    insert_cone_deg=cfg2.get("insert_cone_deg"))
    arm = ArmModel(cfg, targets_doc, model, targets)
    r = {a: arm.evaluate(np.asarray(poses[a], float)[None], iters=100) for a in ARMS}
    home = home_check(model, cfg, arm.prob, r["psm1"]["params"], r["psm2"]["params"])
    score, info = pair_holes(r["psm1"], r["psm2"], idx, cfg2, home)
    info["home"] = {"gap_m": float(home[0][0]), "parts": str(home[1][0]), "hits_scene": bool(home[2][0])}
    info["table_clearance"] = {a: body_table_clearance(r[a], arm.prob.base_z, cfg2["table_half_size_m"])
                               for a in ARMS}
    return float(score[0]), info, r, idx, holes, arm.prob


def load_targets(cfg2):
    """The targets document named by two_psm.targets_file (repo-relative).
    The needle-eye file is generated, not kept in git: written here on first
    use by extract_eye_targets.py."""
    path = REPO_ROOT / cfg2.get("targets_file", "config/task1_targets.yaml")
    import extract_eye_targets
    if path.resolve() == extract_eye_targets.OUT.resolve() and not path.exists():
        extract_eye_targets.main()
    return yaml.safe_load(path.read_text())


def load_pose(path):
    doc = yaml.safe_load(Path(path).read_text())
    if "arms" in doc:
        return {a: [doc["arms"][a]["bracket_frame"][k] for k in PARAM_NAMES] for a in ARMS}
    return [doc["bracket_frame"][k] for k in PARAM_NAMES]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="default", help="Results folder name")
    ap.add_argument("--config", default=str(DEFAULT_CFG))
    ap.add_argument("--targets", help="Targets file (default: two_psm.targets_file, e.g. "
                                      "config/task1_eye_targets.yaml for needle eyes)")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--rounds", type=int, help="Override two_psm.rounds")
    ap.add_argument("--joint-maxiter", dest="joint_maxiter", type=int,
                    help="Override two_psm.joint_maxiter")
    ap.add_argument("--maxiter", type=int, help="Override two_psm.maxiter")
    ap.add_argument("--max-tilt-deg", dest="max_tilt_deg", type=float,
                    help="Override two_psm.max_tilt_deg")
    ap.add_argument("--joint-margin", dest="joint_limit_margin_rad", type=float,
                    help="Override joint_limit_margin_rad (keep rotary joints this far "
                         "inside their limits)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="Override any setting in config/reachability.yaml or its two_psm "
                         "section, e.g. --set receive_standoff_m=0.005 (repeatable)")
    ap.add_argument("--require-home", dest="home_clearance_required", action="store_const",
                    const=True, help="Set two_psm.home_clearance_required")
    ap.add_argument("--insertion-headroom", dest="insertion_headroom_m", type=float,
                    help="Override two_psm.insertion_headroom_m (stay this far below the "
                         "maximum insertion)")
    ap.add_argument("--evaluate", help="Skip the search; evaluate the two placements in this "
                                       "two-PSM placement.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg2 = cfg["two_psm"]
    model = PSMKinematics.load(args.model)
    out_dir = RESULTS_DIR / "two_psm" / args.name

    # settings: config file < the evaluated placement's own settings < CLI
    if args.evaluate:
        prev = yaml.safe_load(Path(args.evaluate).read_text())
        for k, v in prev.get("settings", {}).items():
            (cfg if k in cfg else cfg2)[k] = v
    for k in ("max_tilt_deg", "insertion_headroom_m", "home_clearance_required"):
        if getattr(args, k) is not None:
            cfg2[k] = getattr(args, k)
    if args.joint_limit_margin_rad is not None:
        cfg["joint_limit_margin_rad"] = args.joint_limit_margin_rad
    for kv in args.set:
        k, v = kv.split("=", 1)
        if k not in cfg and k not in cfg2:
            sys.exit(f"ERROR: unknown setting {k}")
        (cfg if k in cfg else cfg2)[k] = yaml.safe_load(v)

    if args.targets:
        cfg2["targets_file"] = str(Path(args.targets).resolve().relative_to(REPO_ROOT))
    targets_doc = load_targets(cfg2)

    if args.evaluate:
        poses = load_pose(args.evaluate)
        search_info = dict(prev.get("search", {}), evaluated_from=str(args.evaluate))
        search_info.pop("final_score", None)
        hist_file = Path(args.evaluate).parent / "search_history.json"
        history = json.loads(hist_file.read_text()) if hist_file.exists() else []
    else:
        p1 = load_pose(REPO_ROOT / cfg2["initial_placement"])
        # psm2 starts mirrored across the bracket's diagonal plane (x <-> y),
        # i.e. on the other side of the corner bisector; the search moves it.
        mirror = [p1[1], p1[0], p1[2], -90.0 - p1[3], p1[5], p1[4]]
        init = {"psm1": p1, "psm2": mirror}
        for k in ("rounds", "joint_maxiter", "maxiter"):
            if getattr(args, k) is not None:
                cfg2[k] = getattr(args, k)
        poses, history, search_info = search(cfg, targets_doc, model, init,
                                             log=lambda s: print(s, flush=True))
        search_info.update({"command": "python3 scripts/reachability/two_psm.py "
                                       + " ".join(sys.argv[1:]),
                            "initial_psm1": str(cfg2["initial_placement"]),
                            "max_tilt_deg": cfg2["max_tilt_deg"]})

    score, info, r, idx, holes, prob = evaluate_pair(cfg, targets_doc, model, poses)
    search_info["final_score"] = round(score, 5)
    from two_psm_report import write_all  # noqa: E402  (matplotlib only when writing)
    summary = write_all(out_dir, args.name, cfg, poses, info, r, idx, holes, prob,
                        history, search_info)
    print(yaml.safe_dump({k: summary[k] for k in ("arms", "coverage")}, sort_keys=False))
    print(f"Wrote {out_dir.relative_to(REPO_ROOT)}/ (start with README.md)")


if __name__ == "__main__":
    main()
