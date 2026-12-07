#!/usr/bin/env python3
"""Which needle-eye cases can no two-PSM placement thread?

two_psm.py asks "can THIS placement thread this eye?". This script asks the
placement-free question: is there ANY pose of two dVRK instruments - jaws,
wrist and shaft - that puts one jaw before the ring and the other past it,
with nothing in the way? If not, the case is out of reach whatever the arms'
placement, and no amount of searching will recover it.

Only the instruments are modelled (the parts that go near the bracket): the
jaw, the wrist clevis and the first 40 cm of shaft, with the dVRK wrist's
joint ranges. Everything behind that (the RCM, the arm bodies, the arm's own
joint limits) is assumed to be wherever it needs to be, so a case judged
reachable here may still be out of reach for real arms; a case judged
unreachable is unreachable for any placement.

Obstacles: the bracket plates, the table (z = 0, within its modelled extent),
and the needle being threaded (ring as a torus of capsules, shank to the
hole). Each case gets one of:

  physically_blocked  - no instrument pose at all, even with the widest angle
                        a straight thread can take through the ring (inserting
                        jaw) and any catching angle past the ring (receiving
                        jaw), and the two instruments merely not touching
  blocked_by_rules    - physically possible, but not under the analysis' rules
                        (45 / 60 deg cones, a 20 mm straight run-in, 5 mm
                        between the instruments)
  reachable_in_principle - some instrument pose satisfies the rules; whether
                        a placement of two real arms can also do it is what
                        two_psm.py searches

Usage:
    python3 scripts/reachability/eye_feasibility.py [--compare eye_table_clear]
Writes results/reachability/two_psm/eye_feasibility/ (README.md, cases.csv,
figures).
"""
import argparse
import csv
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_geometry import segment_distance  # noqa: E402
from place_psm import segment_hits_boxes  # noqa: E402
from psm_kinematics import PSMKinematics  # noqa: E402
from two_psm import REPO_ROOT, load_targets  # noqa: E402

OUT = REPO_ROOT / "results" / "reachability" / "two_psm" / "eye_feasibility"
SHAFT_LEN = 0.40         # instrument shaft modelled behind the wrist (m)
CLEVIS = 0.0091          # wrist-pitch axis -> jaw pivot (dVRK LND, DH a)
THREAD = 0.0008          # thread diameter (m)


# ----------------------------------------------------------------------------
# Instrument poses, relative to the jaw tip
# ----------------------------------------------------------------------------
def fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def tool_poses(wrist_max, n_axis=400, n_w=18, n_ang=9):
    """Instrument poses with the jaw tip at the origin: jaw direction j, jaw
    pivot, wrist point and shaft end. dVRK wrist: the clevis is pitched off
    the shaft by p about axis a_p, the jaws yawed off the clevis by y about
    an axis perpendicular to both (|p|, |y| <= wrist_max)."""
    A = fibonacci_sphere(n_axis)
    ang = np.linspace(-wrist_max, wrist_max, n_ang)
    out = []
    for a in A:
        e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        th = np.linspace(0, 2 * np.pi, n_w, endpoint=False)
        W = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2       # clevis dirs, perp to a
        n = np.cross(a, W)                                            # in shaft/clevis plane
        for p in ang:
            S = np.cos(p) * W - np.sin(p) * n                         # shaft forward dir
            for y in ang:
                J = np.cos(y) * W + np.sin(y) * a                     # jaw dir
                out.append(np.concatenate([J, W, S], 1))
    X = np.concatenate(out)
    J, W, S = X[:, :3], X[:, 3:6], X[:, 6:]
    return J, W, S


# ----------------------------------------------------------------------------
# Obstacles
# ----------------------------------------------------------------------------
def needle_capsules(case, hook):
    """The needle of one case as capsules (a, b, r): ring as 10 chords of a
    torus, shank from the ring to the hole (and through the plate)."""
    c = np.asarray(case["position"], float)
    d = np.asarray(case["eye_direction"], float)
    hole = np.asarray(case["hole_position"], float)
    u = hole - c
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    ro = hook["ring_outer_radius"]
    ri = hook["opening_diameter_m"] / 2
    rmaj, rmin = (ro + ri) / 2, max((ro - ri) / 2, hook["ring_thickness_m"] / 2)
    th = np.linspace(0, 2 * np.pi, 11)
    pts = c + rmaj * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)
    caps = [(pts[k], pts[k + 1], rmin) for k in range(10)]
    caps.append((c + ro * u, hole + 0.003 * u, hook["shank_half_width"] * np.sqrt(2)))
    return caps


def tool_segments(tip, J, W, S, jaw_len, tip_clear):
    """(name, a, b, radius) for the jaw, clevis and shaft of tool poses."""
    piv = tip - jaw_len * J
    wp = piv - CLEVIS * W
    return [("jaw", piv, tip - tip_clear * J),
            ("clevis", wp, piv),
            ("shaft", wp, wp - SHAFT_LEN * S)]


def clear_of_scene(segs, radii, bmin, bmax, base_z, half, needle):
    """(K,) True where no tool segment hits the bracket, table or needle."""
    ok = np.ones(len(segs[0][1]), bool)
    for (name, a, b), r in zip(segs, radii):
        ok &= ~segment_hits_boxes(a, b, bmin, bmax, r)
        for s in np.linspace(0, 1, 9):                    # table (within its extent)
            p = a + s * (b - a)
            on_table = (np.abs(p[:, 0]) <= half) & (np.abs(p[:, 1]) <= half)
            ok &= ~(on_table & (p[:, 2] < base_z + r))
        for na, nb, nr in needle:
            ok &= segment_distance(a, b, na[None], nb[None]) > nr + r
    return ok


def pair_exists(segA, segB, radii, clearance, rng, n=400):
    """Is there a pair (one pose from each set) with the instruments at least
    `clearance` apart? Checks up to n x n random pairs."""
    ia = rng.permutation(len(segA[0][1]))[:n]
    ib = rng.permutation(len(segB[0][1]))[:n]
    if not len(ia) or not len(ib):
        return False
    gap = np.full((len(ia), len(ib)), np.inf)
    for (_, a1, b1), r1 in zip(segA, radii):
        for (_, a2, b2), r2 in zip(segB, radii):
            g = segment_distance(a1[ia][:, None], b1[ia][:, None], a2[ib][None], b2[ib][None])
            gap = np.minimum(gap, g - r1 - r2)
    return bool((gap >= clearance).any())


_CTX = {}


def judge_case(case):
    """Ruling for one eye case (uses the module-level _CTX set up in main)."""
    X = _CTX
    J, W, S = X["J"], X["W"], X["S"]
    radii = X["radii"]
    rng = np.random.default_rng(zlib.crc32(case["id"].encode()))
    c = np.asarray(case["position"], float)
    d = np.asarray(case["eye_direction"], float)
    off = case["eye_half_thickness"] + X["standoff"]
    needle = needle_capsules(case, X["hook"])
    row = {"case": case["id"], "plate": case["plate"], "hole": case["hole"],
           "orientation": case["orientation"], "direction": case["direction"],
           "eye_height_mm": round(c[2] * 1000, 1)}
    for tier, T in X["tiers"].items():
        sets = {}
        for role, tip, travel, cone in (("in", c - off * d, d, T["in"]),
                                        ("out", c + off * d, -d, T["out"])):
            sel = J @ travel >= np.cos(np.radians(cone))
            segs = tool_segments(tip, J[sel], W[sel], S[sel], X["jaw_len"], X["tip_clear"])
            ok = clear_of_scene(segs, radii, X["bmin"], X["bmax"], X["base_z"], X["half"], needle)
            if T["run_in"] > 0:               # and the same pose 20 mm further back
                back = tool_segments(tip - T["run_in"] * travel, J[sel], W[sel], S[sel],
                                     X["jaw_len"], X["tip_clear"])
                ok &= clear_of_scene(back, radii, X["bmin"], X["bmax"], X["base_z"], X["half"],
                                     needle)
            row[f"{tier}_{role}_poses"] = int(ok.sum())
            sets[role] = [(n, a[ok], b[ok]) for n, a, b in segs]
        row[f"{tier}_pair"] = (row[f"{tier}_in_poses"] > 0 and row[f"{tier}_out_poses"] > 0
                               and pair_exists(sets["in"], sets["out"], radii, T["gap"], rng))
    row["ruling"] = ("physically_blocked" if not row["physical_pair"] else
                     "blocked_by_rules" if not row["rules_pair"] else "reachable_in_principle")
    return row


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", default="eye_table_clear",
                    help="two_psm.py result to compare against (its holes.csv)")
    ap.add_argument("--limit", type=int, help="Only the first N cases (testing)")
    ap.add_argument("--workers", type=int, default=6, help="Parallel processes")
    ap.add_argument("--report-only", action="store_true",
                    help="Rewrite README and figures from the existing cases.csv")
    args = ap.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / "config" / "reachability.yaml").read_text())
    cfg2 = cfg["two_psm"]
    doc = load_targets({"targets_file": "config/task1_eye_targets.yaml"})
    model = PSMKinematics.load()
    from extract_eye_targets import HOOK_STL, hook_geometry
    g = hook_geometry(HOOK_STL)
    s = doc["eye_hook"]["scale"]
    hook = dict(doc["eye_hook"])
    # outer ring radius and shank width from the STL: the ring's extent across
    # the shank direction, and the shank's thickness
    from stl_mesh import TriMesh
    v = TriMesh.from_stl(HOOK_STL).tri.reshape(-1, 3)
    su = (g["shank_end"] - g["centre"]) / np.linalg.norm(g["shank_end"] - g["centre"])
    across = np.cross(g["axis"], su)
    near_ring = np.abs((v - g["centre"]) @ su) < 3.0
    hook["ring_outer_radius"] = float(np.abs((v[near_ring] - g["centre"]) @ across).max() * s)
    far = (v - g["centre"]) @ su > 20.0
    hook["shank_half_width"] = float(np.abs((v[far] - g["centre"]) @ across).max() * s)

    bmin = np.array([b["min"] for b in doc["collision_boxes"]])
    bmax = np.array([b["max"] for b in doc["collision_boxes"]])
    base_z = doc["bracket"]["base_z"]
    half = cfg2["table_half_size_m"]
    wrist_max = float(model.limits[4, 1])
    radii = (cfg["wrist_radius_m"], cfg["shaft_radius_m"], cfg["shaft_radius_m"])
    standoff = cfg2["receive_standoff_m"]
    run_in = cfg2["approach_check_m"]
    gap_rule = cfg2["arm_clearance_m"]
    # the widest angle a straight thread can take through the ring
    phys_in = np.degrees(np.arctan((hook["opening_diameter_m"] - THREAD) / hook["ring_thickness_m"]))
    tiers = {"physical": {"in": phys_in, "out": 90.0, "run_in": 0.0, "gap": 0.0},
             "rules": {"in": float(cfg2.get("insert_cone_deg") or 45.0),
                       "out": float(cfg2.get("receive_cone_deg") or 60.0),
                       "run_in": run_in, "gap": gap_rule}}

    if args.report_only:
        rows = list(csv.DictReader(open(OUT / "cases.csv")))
        for r in rows:
            r["eye_height_mm"] = float(r["eye_height_mm"])
        from eye_feasibility_report import write_report
        write_report(OUT, rows, tiers, hook, args.compare, 583200, doc)
        print(f"Rewrote {OUT.relative_to(REPO_ROOT)}/README.md")
        return
    J, W, S = tool_poses(wrist_max)
    print(f"{len(J)} instrument poses; ring outer radius {hook['ring_outer_radius'] * 1000:.1f} mm, "
          f"shank half-width {hook['shank_half_width'] * 1000:.1f} mm; widest thread angle "
          f"through the ring {phys_in:.0f} deg", flush=True)
    cases = doc["targets"][:args.limit] if args.limit else doc["targets"]
    global _CTX
    _CTX = dict(J=J, W=W, S=S, tiers=tiers, hook=hook, bmin=bmin, bmax=bmax, base_z=base_z,
                half=half, radii=radii, standoff=standoff, jaw_len=model.jaw_length,
                tip_clear=cfg["tip_clearance_m"])
    import multiprocessing as mp
    t0 = time.time()
    rows = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for k, row in enumerate(pool.imap(judge_case, cases, chunksize=4)):
            rows.append(row)
            if (k + 1) % 100 == 0:
                el = time.time() - t0
                print(f"  {k + 1}/{len(cases)}  {el:.0f}s  (~{el / (k + 1) * (len(cases) - k - 1) / 60:.0f}"
                      " min left)", flush=True)

    # compare with a placement's result
    placed = {}
    hc = REPO_ROOT / "results" / "reachability" / "two_psm" / args.compare / "holes.csv"
    if hc.exists():
        placed = {r["hole"]: r["category"] != "none" for r in csv.DictReader(open(hc))}
    for r in rows:
        r[f"threadable_with_{args.compare}"] = placed.get(r["case"], "")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    try:
        from eye_feasibility_report import write_report
    except ImportError:
        print("(no report module yet)")
        return
    write_report(OUT, rows, tiers, hook, args.compare, len(J), doc)
    print(f"Wrote {OUT.relative_to(REPO_ROOT)}/ (start with README.md)")


if __name__ == "__main__":
    main()
