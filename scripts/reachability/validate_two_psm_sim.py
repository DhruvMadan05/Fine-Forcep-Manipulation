#!/usr/bin/env python3
"""Check a two-PSM placement (two_psm.py) in the AMBF simulator, with the
real PSM link meshes instead of the capsule model.

What it does:
  1. Builds a validation scene: the bracket (at the scale in the placement's
     targets file - 1:1 for plate holes, the sim's 2x for needle eyes) on a
     table, and
     psm1 / psm2 copies of the stock AMBF PSM whose base link (= RCM) sits at
     the poses in the placement's placement.yaml.
  2. Launches ambf_simulator (headless unless --gui), then for each
     threadable hole commands both arms to the joint values in holes.csv,
     lets them settle, and records measured joints and every link's pose.
  3. Offline: transforms each link's mesh to its recorded pose and measures
     - how closely each arm follows the commanded joints,
     - where the jaw tip ends up vs the target (from the measured joints),
     - the smallest real distance between the two arms' meshes, and between
       each arm and the bracket / table (and, for needle eyes, the eye hook
       at that case, placed in the analysis rather than the sim),
     and compares the real arm-to-arm distance with the capsule model's.
  4. Writes sim_validation/README.md with figures (incl. mesh renderings of
     both arms at the typical and the tightest hole).

Tool length: the stock AMBF tool's wrist sits ~7 mm further back along the
shaft than in the dVRK DH model used by the analysis, so at equal joint
values its jaw tip stops short. The offset is measured at start-up and added
to every commanded insertion (and removed again when computing where the
model puts the tip from the measured joints).

Joint ranges: the AMBF PSM model is stricter than the dVRK on pitch
(-0.61..0.77 rad vs +-0.925) and roll (+-3.05 vs +-4.54). The validation
scene widens pitch to the dVRK range (the analysis' assumption); roll is
wrapped into (-pi, pi] (same pose: the jaws are closed and symmetric), and
clamped to +-3.05 if it falls in the last 5 degrees. The README counts how
many holes would fall outside the stock AMBF limits.

Collisions: each arm is in its own collision group, so in the sim the arms
never push each other (both still collide with the bracket and the table).
Whether they overlap is measured afterwards on the meshes, and reported.

Usage (from the repo root; needs the AMBF workspace in .env):
    source scripts/env.sh
    python3 scripts/reachability/validate_two_psm_sim.py --name default
    python3 scripts/reachability/validate_two_psm_sim.py --name default --gui   # watch it
    python3 scripts/reachability/validate_two_psm_sim.py --name default --analyse-only
    python3 scripts/reachability/validate_two_psm_sim.py --name default --scene-only --gui
        # just place the arms and the bracket, then leave the simulator open
"""
import argparse
import copy
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from place_psm import PARAM_NAMES, placement_R  # noqa: E402
from psm_kinematics import JOINT_LABELS, PSMKinematics  # noqa: E402
from stl_mesh import TriMesh  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results" / "reachability" / "two_psm"
# Distances beyond this are reported as this value (keeps the KD-tree fast).
FAR = 0.15
ARMS = ("psm1", "psm2")
# World position of the bracket frame: where AMBF's default camera looks.
WORLD_BRACKET = np.array([0.0, 0.0, -0.5])
TABLE_THICKNESS = 0.01
# Between holes both tools back out this far along their shafts.
RETRACT = 0.08
# Final approach: straight in along the hole axis over this distance.
APPROACH = 0.02
# In the sim the inserting jaw tip stops this short of the plate.
INSERT_GAP = 0.001
# set by main() from the targets file: the bracket's scale in the sim (its
# STL is in mm) and whether the targets are needle eyes
BRACKET_SCALE = 0.001
EYE = False

# AMBF joint names (spaces removed) for the model's joint order, closed jaws.
JOINTS = ["baselink-yawlink", "yawlink-pitchbacklink", "pitchendlink-maininsertionlink",
          "maininsertionlink-toolrolllink", "toolrolllink-toolpitchlink",
          "toolpitchlink-toolgripper1link"]
JAW2 = "toolpitchlink-toolgripper2link"
LINKS = ["base link", "yaw link", "pitch back link", "pitch bottom link", "pitch end link",
         "pitch front link", "pitch top link", "main insertion link", "tool roll link",
         "tool pitch link", "tool gripper1 link", "tool gripper2 link"]
WRIST_LINKS = {"tool pitch link", "tool gripper1 link", "tool gripper2 link"}
AMBF_STOCK_LIMITS = {"pitch": (-0.6109, 0.7679), "roll": (-3.0543, 3.0543)}
DVRK_PITCH = 0.925025
ROLL_SIM_MAX = 3.0543


# ----------------------------------------------------------------------------
# Frames
# ----------------------------------------------------------------------------
def ambf_T(loc):
    p, o = loc["position"], loc["orientation"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [o["r"], o["p"], o["y"]]).as_matrix()
    T[:3, 3] = [p["x"], p["y"], p["z"]]
    return T


def ambf_loc(T):
    r, p, y = Rotation.from_matrix(T[:3, :3]).as_euler("xyz")
    x, yy, z = T[:3, 3]
    return {"position": {"x": float(x), "y": float(yy), "z": float(z)},
            "orientation": {"r": float(r), "p": float(p), "y": float(y)}}


def rcm_world_T(params):
    T = np.eye(4)
    T[:3, :3] = placement_R(np.asarray(params)[None])[0]
    T[:3, 3] = np.asarray(params[:3]) + WORLD_BRACKET
    return T


# ----------------------------------------------------------------------------
# Scene
# ----------------------------------------------------------------------------
def build_scene(poses, out_dir, table_half):
    """Write psm1/psm2/bracket/table ADFs into out_dir; return their paths."""
    import generate_adfs as ga
    ambf_ws = ga.get_ambf_ws()
    ga.link_ambf_models(ambf_ws, out_dir)
    stock_path = ga.stock_model_path(ambf_ws, "psm")
    stock = yaml.safe_load(stock_path.read_text())
    models_root = ga.ambf_models_dir(ambf_ws).resolve()
    paths = []
    for arm in ARMS:
        doc = copy.deepcopy(stock)
        for key in ("high resolution path", "low resolution path"):
            mesh_dir = (stock_path.parent / doc[key]).resolve()
            doc[key] = f"{ga.MODELS_LINK_NAME}/{mesh_dir.relative_to(models_root).as_posix()}/"
        ga.overwrite_namespaces(doc, f"/ambf/env/{arm}/")
        T_move = rcm_world_T(poses[arm]) @ np.linalg.inv(ambf_T(doc["BODY base link"]["location"]))
        for b in doc["bodies"]:
            if "target" in b:
                continue
            doc[b]["location"] = ambf_loc(T_move @ ambf_T(doc[b]["location"]))
            doc[b]["passive"] = False      # so the parallelogram links publish their poses
            # each arm in its own collision group: the arms never push each
            # other in the sim (their overlap is measured on the meshes instead)
            doc[b]["collision groups"] = [ARMS.index(arm) + 1]
        lim = doc["JOINT yaw link-pitch back link"]["joint limits"]
        lim["low"], lim["high"] = -DVRK_PITCH, DVRK_PITCH
        p = out_dir / f"{arm}.yaml"
        p.write_text(yaml.safe_dump(doc, sort_keys=False))
        paths.append(p)

    bracket = yaml.safe_load((REPO_ROOT / "adf" / "task1" / "needle_bracket.yaml").read_text())
    body = bracket[bracket["bodies"][0]]
    body["scale"] = BRACKET_SCALE
    body["location"] = ambf_loc(np.r_[np.c_[np.eye(3), WORLD_BRACKET], [[0, 0, 0, 1]]])
    body["collision groups"] = [0, 1, 2]
    for key in ("high resolution path", "low resolution path"):
        bracket[key] = str((REPO_ROOT / "meshes" / "task1").resolve()) + "/"
    bracket["namespace"] = "/ambf/env/validation/"
    p = out_dir / "bracket.yaml"
    p.write_text(yaml.safe_dump(bracket, sort_keys=False))
    paths.append(p)

    table = {"bodies": ["BODY table"], "joints": [], "namespace": "/ambf/env/validation/",
             "BODY table": {
                 "name": "table", "mass": 0.0, "scale": 1.0, "shape": "BOX",
                 "geometry": {"x": 2 * table_half, "y": 2 * table_half, "z": TABLE_THICKNESS},
                 "location": {"position": {"x": float(WORLD_BRACKET[0]), "y": float(WORLD_BRACKET[1]),
                                           "z": float(WORLD_BRACKET[2] - TABLE_THICKNESS / 2 - 1e-4)},
                              "orientation": {"r": 0.0, "p": 0.0, "y": 0.0}},
                 "collision groups": [0, 1, 2],
                 "color components": {"ambient": {"level": 1.0},
                                      "diffuse": {"r": 0.85, "g": 0.78, "b": 0.62},
                                      "specular": {"r": 0.2, "g": 0.2, "b": 0.2},
                                      "transparency": 1.0}}}
    p = out_dir / "table.yaml"
    p.write_text(yaml.safe_dump(table, sort_keys=False))
    paths.append(p)
    return paths


# ----------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------
def sim_joint_cmd(q):
    """Model q -> AMBF command (roll wrapped/clamped, jaws closed)."""
    q = np.array(q, dtype=float)
    q[3] = (q[3] + np.pi) % (2 * np.pi) - np.pi
    q[3] = np.clip(q[3], -ROLL_SIM_MAX, ROLL_SIM_MAX)
    return q


def load_plan(run_dir, every):
    rows = list(csv.DictReader(open(run_dir / "holes.csv")))
    plan = []
    for k, row in enumerate(rows):
        if not row["best_role"]:
            continue
        q = {a: [float(row[f"{a}_{j}"]) for j in JOINT_LABELS] for a in ARMS}
        plan.append({"hole": row["hole"], "role": row["best_role"], "q": q,
                     "capsule_gap_mm": float(row[f"{row['best_role']}_gap_mm"])})
    return plan[::every]


def hole_targets(hole, boxes, standoff, inserting):
    """Jaw-tip target and jaw travel direction (bracket frame) for one role."""
    if "eye_direction" in hole:     # needle eye: either side of the ring
        c, d = np.asarray(hole["position"], float), np.asarray(hole["eye_direction"], float)
        off = hole["eye_half_thickness"] + standoff
        return (c - off * d, d) if inserting else (c + off * d, -d)
    a_ = np.asarray(hole["approach"], float)
    if inserting:
        return np.asarray(hole["position"], float), a_
    ax = int(np.argmax(np.abs(a_)))
    box = boxes[hole["plate"]]
    thick = box["max"][ax] - box["min"][ax]
    return np.asarray(hole["position"], float) + (thick + standoff) * a_, -a_


def add_approach(plan, poses, cfg, targets_doc, dist):
    """For every step and arm, a pre-approach configuration with the jaw tip
    `dist` back from its target along the jaw's travel direction (the hole
    axis), so the final move is straight in along the axis. Falls back to
    backing out along the shaft if IK lands on a different branch."""
    model = PSMKinematics.load()
    targets = {t["id"]: t for t in targets_doc["targets"]}
    boxes = {b["name"]: b for b in targets_doc["collision_boxes"]}
    lim = model.limits.copy()
    m = cfg["joint_limit_margin_rad"]
    for i in (0, 1, 3, 4, 5):
        lim[i] = [lim[i, 0] + m, lim[i, 1] - m]
    def solve_near(tip, app, R, t, qf, cone):
        # The wrist has several equivalent solutions (roll a quarter turn and
        # swap wrist pitch / jaw yaw); ik() keeps the best over all seeds, which
        # is often another branch. Try one roll seed at a time, the final
        # pose's own roll first, and keep the first that stays on its branch.
        for roll0 in (qf[3], qf[3] + np.pi / 2, qf[3] - np.pi / 2):
            r = model.ik((tip - t) @ R, (app @ R)[None], cone_deg=cone,
                         limits=lim, iters=100, seeds=[roll0])
            q = r["q"][0]
            same_branch = np.abs(np.delete(q - qf, 2)).max() < 0.5
            if r["pos_err"][0] < 5e-4 and r["ang_err"][0] < 1e-3 and same_branch:
                return q
        return None

    n_fallback = 0
    for step in plan:
        step["q_pre"], step["q_sim"], step["tip_gap"] = {}, {}, {}
        for a in ARMS:
            inserting = (step["role"] == "psm1_inserts") == (a == "psm1")
            tip, app = hole_targets(targets[step["hole"]], boxes,
                                    cfg["two_psm"]["receive_standoff_m"], inserting)
            R = placement_R(np.asarray(poses[a])[None])[0]
            t = np.asarray(poses[a][:3])
            qf = np.asarray(step["q"][a])
            # the inserting jaw stops INSERT_GAP short of the plate in the sim,
            # so it doesn't press on the rim of a hole narrower than the jaws
            step["q_sim"][a], step["tip_gap"][a] = qf.tolist(), 0.0
            in_cone = (cfg["two_psm"].get("insert_cone_deg") if EYE else None) \
                or cfg["approach_cone_deg"]
            if inserting:
                q = solve_near(tip - INSERT_GAP * app, app, R, t, qf, in_cone)
                if q is not None:
                    step["q_sim"][a], step["tip_gap"][a] = q.tolist(), INSERT_GAP
            cone = in_cone if inserting else \
                (cfg["two_psm"].get("receive_cone_deg") or cfg["approach_cone_deg"])
            qp = solve_near(tip - dist * app, app, R, t, qf, cone)
            if qp is not None:
                step["q_pre"][a] = qp.tolist()
            else:
                n_fallback += 1
                qb = qf.copy()
                qb[2] = max(cfg["min_insertion_m"], qb[2] - dist)
                step["q_pre"][a] = qb.tolist()
    return n_fallback


def run_sim(paths, plan, poses, settle, gui, log):
    env = dict(os.environ)
    cmd = ["ambf_simulator", "-a", ",".join(str(p) for p in paths), "-g", "1" if gui else "0"]
    log("Launching: " + " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env=env, start_new_session=True)
    try:
        from ambf_client import Client
        client = Client("two_psm_validation")
        client.connect()
        handles = {}
        t0 = time.time()
        while time.time() - t0 < 60:
            try:
                handles = {a: {l: client.get_obj_handle(f"{a}/{l.replace(' ', '')}") for l in LINKS}
                           for a in ARMS}
            except Exception:
                handles = {}
            if handles and all(h is not None for a in ARMS for h in handles[a].values()):
                break
            time.sleep(1.0)
        else:
            raise RuntimeError("simulator objects did not appear within 60 s")
        base = {a: handles[a]["base link"] for a in ARMS}
        for a in ARMS:
            t0 = time.time()
            while set(JOINTS + [JAW2]) - set(base[a].get_joint_names() or []):
                if time.time() - t0 > 20:
                    raise RuntimeError(f"{a} joints not reported")
                time.sleep(0.2)
        log(f"Simulator up; {len(plan)} holes to visit, {settle:.1f} s each")

        def command(qs, seconds):
            for _ in range(max(1, int(seconds / 0.04))):
                for a in ARMS:
                    for n, v in zip(JOINTS, qs[a]):
                        base[a].set_joint_pos(n, float(v))
                    base[a].set_joint_pos(JAW2, float(-qs[a][5]))
                time.sleep(0.04)

        def move(q_from, q_to, seconds=0.8):
            """Stream a straight joint-space interpolation (no step jumps)."""
            n = max(2, int(seconds / 0.04))
            for k in range(1, n + 1):
                f = 0.5 - 0.5 * np.cos(np.pi * k / n)        # smooth start/stop
                command({a: q_from[a] + f * (q_to[a] - q_from[a]) for a in ARMS}, 0.04)

        def command_until(qs, timeout, tol=0.01):
            """Stream the command until every joint is within tol (rad / m),
            then hold it for `settle` seconds. Returns the time it took."""
            t0 = time.time()
            while time.time() - t0 < timeout:
                command(qs, 0.2)
                err = max(np.abs(np.array([base[a].get_joint_pos(n) for n in JOINTS], float)
                                 - qs[a]).max() for a in ARMS)
                if err < tol:
                    break
            command(qs, settle)
            return time.time() - t0

        # The AMBF tool's wrist sits further back along the shaft than the
        # dVRK DH model's, so at equal joints its jaw tip stops short. Measure
        # that offset with the tool straight and add it to every insertion.
        model = PSMKinematics.load()
        # Wait until the arms have actually got there (a fixed wait read a
        # still-moving arm under CPU load and came out ~1 mm off), then
        # compare against the model at the *measured* joints, several times.
        q0 = np.array([0.0, 0.0, 0.10, 0.0, 0.0, 0.0])
        command_until({a: q0 for a in ARMS}, 30.0, tol=0.002)
        reads = {a: [] for a in ARMS}
        for _ in range(10):
            command({a: q0 for a in ARMS}, 0.2)
            for a in ARMS:
                T = rcm_world_T(poses[a])
                qm = np.array([base[a].get_joint_pos(n) for n in JOINTS], float)
                rcm, wp, _ = model.shaft_points(qm)
                u = T[:3, :3] @ ((wp - rcm) / np.linalg.norm(wp - rcm))
                w_model = T[:3, :3] @ wp + T[:3, 3]
                w_sim = np.asarray(_pose(handles[a]["tool pitch link"])[:3])
                reads[a].append(float((w_model - w_sim) @ u))
        offsets = [float(np.median(reads[a])) for a in ARMS]
        offset = float(np.mean(offsets))
        log(f"AMBF wrist is {offset * 1000:.2f} mm behind the DH model's "
            f"(psm1 {offsets[0] * 1000:.2f}, psm2 {offsets[1] * 1000:.2f}); "
            "adding it to every insertion")

        def to_sim(q):
            q = sim_joint_cmd(q)
            q[2] = min(q[2] + offset, 0.24)
            return q

        samples, prev = [], None
        for k, step in enumerate(plan):
            qs = {a: to_sim(step["q_sim"][a]) for a in ARMS}
            clamped = {a: bool(step["q_sim"][a][2] + offset > 0.24) for a in ARMS}
            pre = {a: to_sim(step["q_pre"][a]) for a in ARMS}
            # Leave the last hole: back both tools out along their shafts
            # (tips well above the 65 mm bracket). Swing over to the next
            # hole's approach pose, still backed out, move in to 20 mm from
            # the target on the hole axis, then straight in along the axis.
            cur = prev if prev is not None else {a: np.zeros(6) for a in ARMS}
            out = {a: np.r_[cur[a][:2], max(0.0, cur[a][2] - RETRACT), cur[a][3:]] for a in ARMS}
            over = {a: np.r_[pre[a][:2], max(0.0, pre[a][2] - RETRACT), pre[a][3:]] for a in ARMS}
            for q_from, q_to in ((cur, out), (out, over), (over, pre)):
                move(q_from, q_to)
            command_until(pre, 3.0)
            move(pre, qs, 1.0)
            took = command_until(qs, 4.0)
            rec = {"hole": step["hole"], "role": step["role"], "insertion_clamped": clamped,
                   "tip_gap_m": step["tip_gap"],
                   "settle_seconds": round(took, 2),
                   "capsule_gap_mm": step["capsule_gap_mm"],
                   "q_cmd": {a: qs[a].tolist() for a in ARMS},
                   "q_meas": {a: [base[a].get_joint_pos(n) for n in JOINTS] for a in ARMS},
                   "poses": {a: {l: _pose(h) for l, h in handles[a].items()} for a in ARMS}}
            samples.append(rec)
            prev = qs
            err = max(np.abs(np.array(rec["q_meas"][a]) - qs[a]).max() for a in ARMS)
            log(f"  [{k + 1}/{len(plan)}] {step['hole']:20s} max joint error {err:.4f}")
        client.clean_up()
        return samples, offset
    finally:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)


def _pose(h):
    p, q = h.get_pos(), h.get_rot()
    return [p.x, p.y, p.z, q.x, q.y, q.z, q.w]


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def _surface_points(mesh, spacing):
    """Points spread over a mesh surface, about `spacing` apart."""
    tri = mesh.tri
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    n = np.maximum(1, np.ceil(area / spacing ** 2)).astype(int)
    rng = np.random.default_rng(0)
    idx = np.repeat(np.arange(len(tri)), n)
    u, v = rng.random(len(idx)), rng.random(len(idx))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[idx]
    pts = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
    return np.vstack([pts, tri.reshape(-1, 3)])


def load_meshes():
    ws = os.environ.get("AMBF_WS")
    if not ws:
        env = (REPO_ROOT / ".env").read_text()
        ws = [ln.split("=", 1)[1].strip() for ln in env.splitlines() if ln.startswith("AMBF_WS=")][0]
    ws = Path(ws).expanduser()
    d = ws / "src/ambf/core/ambf_models/meshes/blender_afmb/psm/low_res"
    return {l: TriMesh.from_stl(d / f"{l}.STL") for l in LINKS}


_HOOK = None


def needle_tri(hole):
    """The eye hook standing in this case's hole, as triangles (m, bracket
    frame): ring centred on the eye, ring axis along the thread, shank
    toward the hole."""
    global _HOOK
    if _HOOK is None:
        from extract_eye_targets import HOOK_STL, hook_geometry
        _HOOK = (hook_geometry(HOOK_STL), TriMesh.from_stl(HOOK_STL))
    g, m = _HOOK
    c = np.asarray(hole["position"], float)
    d = np.asarray(hole["eye_direction"], float)
    u = np.asarray(hole["hole_position"], float) - c
    u /= np.linalg.norm(u)
    su = g["shank_end"] - g["centre"]
    su /= np.linalg.norm(su)
    A = np.stack([su, g["axis"], np.cross(su, g["axis"])], 1)      # STL axes
    B = np.stack([u, d, np.cross(u, d)], 1)                          # where they go
    pts = (m.tri.reshape(-1, 3) - g["centre"]) * 0.001 @ (B @ A.T).T + c
    return pts.reshape(-1, 3, 3)


def to_world(pose, pts):
    R = Rotation.from_quat(pose[3:]).as_matrix()
    return pts @ R.T + np.asarray(pose[:3])


def analyse(samples, poses, cfg, targets_doc, offset, spacing=0.003):
    model = PSMKinematics.load()
    meshes = load_meshes()
    surf = {l: _surface_points(m, spacing) for l, m in meshes.items()}
    br = TriMesh.from_stl(REPO_ROOT / "meshes/task1/IROS_FFM_Needle_L_Bracket.stl")
    br.tri = br.tri * BRACKET_SCALE
    bracket_tree = cKDTree(_surface_points(br, 0.002) + WORLD_BRACKET)
    targets = {t["id"]: t for t in targets_doc["targets"]}
    boxes = {b["name"]: b for b in targets_doc["collision_boxes"]}
    half = cfg["two_psm"]["table_half_size_m"]
    standoff = cfg["two_psm"]["receive_standoff_m"]

    rows = []
    for s in samples:
        hole = targets[s["hole"]]
        tgt = {}
        for a in ARMS:
            tip, app = hole_targets(hole, boxes, standoff, (s["role"] == "psm1_inserts") == (a == "psm1"))
            tgt[a] = tip - s.get("tip_gap_m", {}).get(a, 0.0) * app
        row = {"hole": s["hole"], "role": s["role"], "capsule_gap_mm": s["capsule_gap_mm"]}
        world = {}
        needle_tree = (cKDTree(_surface_points(TriMesh(needle_tri(hole)), 0.0007) + WORLD_BRACKET)
                       if "eye_direction" in hole else None)
        for a in ARMS:
            qc, qm = np.array(s["q_cmd"][a]), np.array(s["q_meas"][a], dtype=float)
            e = np.abs(qm - qc)
            qm = qm.copy()
            qm[2] -= offset           # back to the DH model's insertion
            row[f"{a}_joint_err_deg"] = float(np.degrees(e[[0, 1, 3, 4, 5]].max()))
            row[f"{a}_insertion_err_mm"] = float(e[2] * 1000)
            tip_b, _ = model.tip_and_axis(qm)
            T = rcm_world_T(poses[a])
            tip_w = T[:3, :3] @ tip_b + T[:3, 3]
            row[f"{a}_tip_err_mm"] = float(np.linalg.norm(tip_w - (tgt[a] + WORLD_BRACKET)) * 1000)
            # model wrist vs sim tool pitch link origin (checks the frame mapping)
            _, wp, _ = model.shaft_points(qm)
            row[f"{a}_wrist_vs_sim_mm"] = float(np.linalg.norm(
                T[:3, :3] @ wp + T[:3, 3] - np.asarray(s["poses"][a]["tool pitch link"][:3])) * 1000)
            world[a] = {l: to_world(s["poses"][a][l], surf[l]) for l in LINKS}
            allp = np.vstack(list(world[a].values()))
            d, _ = bracket_tree.query(allp, distance_upper_bound=FAR, workers=-1)
            row[f"{a}_bracket_gap_mm"] = float(min(d.min(), FAR) * 1000)
            body = np.vstack([world[a][l] for l in LINKS if l not in WRIST_LINKS])
            dbody, _ = bracket_tree.query(body, distance_upper_bound=FAR, workers=-1)
            row[f"{a}_body_bracket_gap_mm"] = float(min(dbody.min(), FAR) * 1000)
            if needle_tree is not None:
                dn, _ = needle_tree.query(allp, distance_upper_bound=FAR, workers=-1)
                row[f"{a}_needle_gap_mm"] = float(min(dn.min(), FAR) * 1000)
            on_table = (np.abs(allp[:, 0] - WORLD_BRACKET[0]) <= half) & \
                       (np.abs(allp[:, 1] - WORLD_BRACKET[1]) <= half)
            row[f"{a}_lowest_over_table_mm"] = float(
                (allp[on_table, 2].min() - WORLD_BRACKET[2]) * 1000) if on_table.any() else None
        # arm-arm: all links, and without the wrist-vs-wrist pair
        A_all = {l: world["psm1"][l] for l in LINKS}
        B_tree_all = cKDTree(np.vstack([world["psm2"][l] for l in LINKS]))
        B_tree_body = cKDTree(np.vstack([world["psm2"][l] for l in LINKS if l not in WRIST_LINKS]))
        best, best_pair = np.inf, ""
        eye = needle_tree is not None      # no plate between the jaws: every pair counts
        for l, pts in A_all.items():
            tree = B_tree_body if (l in WRIST_LINKS and not eye) else B_tree_all
            d, j = tree.query(pts, distance_upper_bound=FAR, workers=-1)
            if d.min() < best and np.isfinite(d.min()):
                best = d.min()
                names = [m for m in LINKS
                         if (eye or l not in WRIST_LINKS or m not in WRIST_LINKS)]
                sizes = np.cumsum([len(world["psm2"][m]) for m in names])
                best_pair = f"psm1 {l} ~ psm2 {names[int(np.searchsorted(sizes, j[d.argmin()], 'right'))]}"
        row["_hole"] = hole
        row["mesh_gap_mm"] = float(min(best, FAR) * 1000)
        row["mesh_gap_parts"] = best_pair
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# Figures + README
# ----------------------------------------------------------------------------
def _shaded(tri, rgb, light=(0.3, -0.5, 0.8)):
    """Per-face colours with simple Lambert shading (two-sided)."""
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    L = np.asarray(light) / np.linalg.norm(light)
    k = 0.35 + 0.65 * np.abs(n @ L)
    return np.clip(np.asarray(rgb)[None] * k[:, None], 0, 1)


def _split_long(tri, max_edge):
    """Bisect each triangle's longest edge until every edge is <= max_edge,
    so clipping to a small box doesn't drop long thin faces (tool shaft)."""
    out = []
    while len(tri):
        e = np.stack([np.linalg.norm(tri[:, (i + 1) % 3] - tri[:, i], axis=1) for i in range(3)], 1)
        long = e.max(1) > max_edge
        out.append(tri[~long])
        t, k = tri[long], e[long].argmax(1)
        a = t[np.arange(len(t)), k]
        b = t[np.arange(len(t)), (k + 1) % 3]
        c = t[np.arange(len(t)), (k + 2) % 3]
        m = 0.5 * (a + b)
        tri = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
    return np.concatenate(out) if out else tri.reshape(0, 3, 3)


def render_arms(path, row, meshes, title):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    colors = {"psm1": "#2f6db3", "psm2": "#e07b1a"}
    br = TriMesh.from_stl(REPO_ROOT / "meshes/task1/IROS_FFM_Needle_L_Bracket.stl")
    parts = []      # (triangles in mm, bracket frame; rgb)
    for a in ARMS:
        for l in LINKS:
            tri = to_world(row["_poses"][a][l], meshes[l].tri.reshape(-1, 3)).reshape(-1, 3, 3)
            parts.append(((tri - WORLD_BRACKET) * 1000, to_rgb(colors[a])))
    parts.append((br.tri.astype(float) * BRACKET_SCALE * 1000, to_rgb("0.5")))
    if "eye_direction" in row.get("_hole", {}):
        parts.append((needle_tri(row["_hole"]) * 1000, to_rgb("#7a3fb0")))
    h = 300
    ks = BRACKET_SCALE / 0.001          # close-up grows with the bracket
    table = np.array([[[-h, -h, 0], [h, -h, 0], [h, h, 0]], [[-h, -h, 0], [h, h, 0], [-h, h, 0]]], float)
    fig = plt.figure(figsize=(17, 7))
    views = [(22, -60, "Whole arms", [(-700, 700), (-700, 700), (-150, 900)]),
             (22, 120, "Whole arms, other side", [(-700, 700), (-700, 700), (-150, 900)]),
             (35, -45, "Close-up of the bracket",
              [(-80 * ks, 80 * ks), (-80 * ks, 80 * ks), (-5, 120 * ks)])]
    for k, (elev, azim, name, lim) in enumerate(views):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        lo = np.array([l[0] for l in lim])
        hi = np.array([l[1] for l in lim])
        tri_all = [table * (1 if k < 2 else lim[0][1] / h)]
        col_all = [np.tile(to_rgb("#e8dcc0"), (2, 1))]
        for tri, rgb in parts:
            if k == 2:
                near = np.any(np.all((tri >= lo - 400) & (tri <= hi + 400), axis=2), axis=1)
                tri = _split_long(tri[near], 8.0)
                tri = tri[np.all((tri >= lo) & (tri <= hi), axis=(1, 2))]
            tri_all.append(tri)
            keep = slice(None)
            col_all.append(_shaded(tri[keep], rgb))
        pc = Poly3DCollection(np.concatenate(tri_all), facecolors=np.concatenate(col_all),
                              edgecolor="none")
        ax.add_collection3d(pc)
        ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_zlim(*lim[2])
        ax.set_box_aspect([l[1] - l[0] for l in lim])
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_zlabel("z (mm)")
        ax.set_title(name)
    fig.legend(handles=[Patch(color=colors["psm1"], label="psm1"),
                        Patch(color=colors["psm2"], label="psm2"),
                        Patch(color="0.5", label="bracket"),
                        Patch(color="#e8dcc0", label="table")],
               loc="lower center", ncol=4, frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_report(rows, out_dir, name, n_threadable, stock_limit_violations, settle, every,
                 offset, n_clamped):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    meshes = load_meshes()
    cap = np.array([r["capsule_gap_mm"] for r in rows])
    mesh = np.array([r["mesh_gap_mm"] for r in rows])
    jerr = {a: np.array([r[f"{a}_joint_err_deg"] for r in rows]) for a in ARMS}
    ierr = {a: np.array([r[f"{a}_insertion_err_mm"] for r in rows]) for a in ARMS}
    tip = {a: np.array([r[f"{a}_tip_err_mm"] for r in rows]) for a in ARMS}
    wrist = {a: np.array([r[f"{a}_wrist_vs_sim_mm"] for r in rows]) for a in ARMS}
    body_br = {a: np.array([r[f"{a}_body_bracket_gap_mm"] for r in rows]) for a in ARMS}
    needle = ({a: np.array([r[f"{a}_needle_gap_mm"] for r in rows]) for a in ARMS}
              if f"{ARMS[0]}_needle_gap_mm" in rows[0] else None)
    low = {a: np.array([np.nan if r[f"{a}_lowest_over_table_mm"] is None
                        else r[f"{a}_lowest_over_table_mm"] for r in rows]) for a in ARMS}

    # 1. capsule vs mesh gap
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.scatter(cap, mesh, s=14, c="#2a9d4b", alpha=0.7)
    m = max(cap.max(), mesh.max()) * 1.05
    ax.plot([0, m], [0, m], "k--", lw=1, label="real = model")
    ax.set_xlabel("arm-to-arm gap in the capsule model (mm)")
    ax.set_ylabel("arm-to-arm gap between the real meshes in the sim (mm)")
    ax.set_title("Is the capsule model on the safe side?\n(points above the line: real arms "
                 "have more room than the model assumed)")
    ax.legend()
    ax.grid(alpha=0.25)
    ax.set_xlim(0, m); ax.set_ylim(0, m)
    fig.tight_layout()
    fig.savefig(out_dir / "capsule_vs_mesh_gap.png", dpi=120)
    plt.close(fig)

    # 2. tracking / tip accuracy
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    for a, c in zip(ARMS, ("#2f6db3", "#e07b1a")):
        axes[0].hist(jerr[a], bins=30, alpha=0.6, color=c, label=a)
        axes[1].hist(ierr[a], bins=30, alpha=0.6, color=c, label=a)
        axes[2].hist(tip[a], bins=30, alpha=0.6, color=c, label=a)
        axes[3].hist(wrist[a], bins=30, alpha=0.6, color=c, label=a)
    axes[0].set_xlabel("largest rotary-joint error per hole (deg)")
    axes[0].set_title("How well the sim follows the commanded joints")
    axes[1].set_xlabel("insertion error per hole (mm)")
    axes[1].set_title("... and the insertion")
    axes = axes[1:]
    axes[1].set_xlabel("jaw tip distance from its target (mm)")
    axes[1].set_title("Where the jaw tip ends up\n(model FK of the measured joints)")
    axes[2].set_xlabel("model wrist vs sim wrist link (mm)")
    axes[2].set_title("Does the sim arm match the math model?")
    for ax in fig.axes:
        ax.set_ylabel("holes")
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "tracking.png", dpi=120)
    plt.close(fig)

    # 3. renderings
    typical = rows[int(np.argsort(mesh)[len(mesh) // 2])]
    tight = rows[int(np.argmin(mesh))]
    render_arms(out_dir / "sim_typical.png", typical, meshes,
                f"Real AMBF meshes at hole {typical['hole']} ({typical['role'].replace('_', ' ')}): "
                f"arms {typical['mesh_gap_mm']:.0f} mm apart")
    render_arms(out_dir / "sim_tightest.png", tight, meshes,
                f"Tightest hole {tight['hole']} ({tight['role'].replace('_', ' ')}): arms "
                f"{tight['mesh_gap_mm']:.0f} mm apart ({tight['mesh_gap_parts']})")

    with open(out_dir / "samples.csv", "w", newline="") as f:
        keys = [k for k in rows[0] if not k.startswith("_")]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 3) if isinstance(r[k], float) else r[k]) for k in keys})

    below_cap = int((mesh < cap - 0.5).sum())
    lines = [f"# Simulator check of the two-PSM placement `{name}`", "",
             "*Generated by `scripts/reachability/validate_two_psm_sim.py`: both PSMs placed in "
             "AMBF at the computed RCM poses, driven to the computed joint values at each hole, "
             "then measured using the real link meshes.*", "",
             "## Summary", "",
             f"- Holes visited: **{len(rows)}** (every {every}th of {n_threadable} threadable "
             f"holes; {settle:.1f} s to settle at each)." if every > 1 else
             f"- Holes visited: **{len(rows)}** (all threadable holes; {settle:.1f} s to settle "
             f"at each).",
             (f"- Real arm-to-arm gap (every part, jaws included): min **{mesh.min():.0f} mm**, "
              f"median {np.median(mesh):.0f} mm. " if EYE else
              f"- Real arm-to-arm gap (excluding the two wrists, which face each other through "
              f"the plate): min **{mesh.min():.0f} mm**, median {np.median(mesh):.0f} mm. ")
             +
             f"The capsule model predicted min {cap.min():.0f} mm, median {np.median(cap):.0f} mm.",
             f"- Holes where the real gap is smaller than the capsule model's: **{below_cap}** "
             "(0 means the model was on the safe side everywhere).",
             f"- Arm bodies (everything except the wrist and jaws) vs the bracket: closest "
             f"psm1 {body_br['psm1'].min():.0f} mm, psm2 {body_br['psm2'].min():.0f} mm.",
             *([f"- Each arm vs the needle it is threading (eye hook mesh placed at the case, "
                f"not simulated): closest psm1 {needle['psm1'].min():.1f} mm, psm2 "
                f"{needle['psm2'].min():.1f} mm; median psm1 {np.median(needle['psm1']):.1f} mm, "
                f"psm2 {np.median(needle['psm2']):.1f} mm. Cases where an arm would touch it: "
                f"**{int(((needle['psm1'] < 0.3) | (needle['psm2'] < 0.3)).sum())}**."]
               if needle else []),
             f"- Lowest point of each arm above the table (within the table area): "
             f"psm1 {np.nanmin(low['psm1']):.0f} mm, psm2 {np.nanmin(low['psm2']):.0f} mm."
             if not np.all(np.isnan(low["psm1"])) and not np.all(np.isnan(low["psm2"])) else
             "- Table: no arm part over the table area apart from what's reported in samples.csv.",
             f"- Joint following: median of the largest rotary-joint error per hole "
             f"psm1 {np.median(jerr['psm1']):.2f}°, psm2 {np.median(jerr['psm2']):.2f}°, worst "
             f"{max(jerr['psm1'].max(), jerr['psm2'].max()):.1f}°; insertion median "
             f"{np.median(np.r_[ierr['psm1'], ierr['psm2']]):.2f} mm, worst "
             f"{max(ierr['psm1'].max(), ierr['psm2'].max()):.1f} mm.",
             f"- Jaw tip from its target (FK of the measured joints): median psm1 "
             f"{np.median(tip['psm1']):.2f} mm, psm2 {np.median(tip['psm2']):.2f} mm; worst "
             f"{max(tip['psm1'].max(), tip['psm2'].max()):.1f} mm.",
             f"- Math model vs simulated arm (wrist position): median "
             f"{np.median(np.r_[wrist['psm1'], wrist['psm2']]):.2f} mm, after allowing for the "
             f"AMBF tool's wrist sitting {offset * 1000:.1f} mm further back along the shaft "
             "than the dVRK DH model's (measured at start-up and added to every commanded "
             "insertion, so the jaw tip lands where the analysis put it).",
             f"- Holes where the AMBF tool, {offset * 1000:.1f} mm shorter than the dVRK one, "
             f"could not insert far enough (the command hit the 240 mm limit, so the tip stops "
             f"short of its target): {n_clamped}.",
             f"- Holes whose joint values fall outside the **stock** AMBF PSM limits "
             f"(pitch -0.61..0.77 rad, roll +-3.05 rad), which this scene widened to the dVRK "
             f"ranges: {stock_limit_violations}.", "",
             "## Holes worth a look", "",
             "Holes where the simulated arms did not settle where commanded (any rotary joint "
             "off by more than 5°, or a jaw tip more than 2 mm from its target). The jaws are "
             f"solid in the sim, so the inserting jaw stops {INSERT_GAP * 1000:.0f} mm short of "
             "the plate (the hole is narrower than the jaws); any remaining contact pushes the "
             "joints. The capsule model ignores the last few mm of the jaw, so it does not see "
             "such contacts.", ""]
    flagged = [r for r in rows if max(r["psm1_joint_err_deg"], r["psm2_joint_err_deg"]) > 5
               or max(r["psm1_tip_err_mm"], r["psm2_tip_err_mm"]) > 2]
    if flagged:
        lines += ["| hole | role | psm1 joint err (deg) | psm2 joint err (deg) | psm1 tip err (mm) "
                  "| psm2 tip err (mm) | psm1 / psm2 to bracket (mm) |",
                  "|---|---|---:|---:|---:|---:|---|"]
        for r in sorted(flagged, key=lambda r: -max(r["psm1_tip_err_mm"], r["psm2_tip_err_mm"])):
            lines.append(f"| {r['hole']} | {r['role'].replace('_', ' ')} | "
                         f"{r['psm1_joint_err_deg']:.1f} | {r['psm2_joint_err_deg']:.1f} | "
                         f"{r['psm1_tip_err_mm']:.1f} | {r['psm2_tip_err_mm']:.1f} | "
                         f"{r['psm1_bracket_gap_mm']:.1f} / {r['psm2_bracket_gap_mm']:.1f} |")
        lines += ["", f"{len(flagged)} of {len(rows)} visited holes.", ""]
    else:
        lines += ["None.", ""]
    lines += ["## Real arms vs the capsule model", "",
             "![capsule vs mesh](capsule_vs_mesh_gap.png)", "",
             "Each dot is one hole: the arm-to-arm gap the search's capsule model predicted "
             "(x) against the gap between the real link meshes in the simulator (y).", "",
             "## What it looks like", "",
             "![typical](sim_typical.png)", "",
             "![tightest](sim_tightest.png)", "",
             "## Does the simulator do what was commanded?", "",
             "![tracking](tracking.png)", "",
             "Left: joint tracking. Middle: where the jaw tip lands, from the measured joints. "
             "Right: the math model's wrist position vs the simulated arm's wrist link, using "
             "the same measured joints (checks that the sim arm and the model agree).", "",
             "## Files", "",
             "- [`samples.csv`](samples.csv): one row per visited hole with every number above.",
             "- [`samples.json`](samples.json): raw recordings (commanded/measured joints, every "
             "link pose), so the analysis can be re-run with `--analyse-only`.", "",
             "## Reproduce", "", "```bash", "source scripts/env.sh",
             f"python3 scripts/reachability/validate_two_psm_sim.py --name {name}",
             f"python3 scripts/reachability/validate_two_psm_sim.py --name {name} --scene-only --gui"
             "   # look at it", "```", ""]
    (out_dir / "README.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="default", help="two_psm.py results folder name")
    ap.add_argument("--every", type=int, default=1, help="Visit every Nth threadable hole")
    ap.add_argument("--settle", type=float, default=0.5,
                    help="Seconds to hold each pose after the joints have converged")
    ap.add_argument("--gui", action="store_true", help="Show the simulator window")
    ap.add_argument("--scene-only", action="store_true",
                    help="Build the scene and launch the simulator, then exit (leaves it running)")
    ap.add_argument("--analyse-only", action="store_true",
                    help="Re-analyse the recorded samples.json without running the simulator")
    args = ap.parse_args()

    run_dir = RESULTS / args.name
    out_dir = run_dir / "sim_validation"
    cfg = yaml.safe_load((REPO_ROOT / "config" / "reachability.yaml").read_text())
    placement = yaml.safe_load((run_dir / "placement.yaml").read_text())
    for k, v in placement.get("settings", {}).items():   # use the result's own settings
        (cfg if k in cfg else cfg["two_psm"])[k] = v
    targets_doc = yaml.safe_load((REPO_ROOT / cfg["two_psm"].get(
        "targets_file", "config/task1_targets.yaml")).read_text())
    global BRACKET_SCALE, EYE
    BRACKET_SCALE = float(targets_doc["bracket"]["scale"])
    EYE = any("eye_direction" in t for t in targets_doc["targets"])
    poses = {a: [placement["arms"][a]["bracket_frame"][k] for k in PARAM_NAMES] for a in ARMS}
    log = lambda s: print(s, flush=True)  # noqa: E731

    plan_all = load_plan(run_dir, 1)
    lo_p, hi_p = AMBF_STOCK_LIMITS["pitch"]
    viol_holes = sum(1 for p in plan_all if any(
        not (lo_p <= p["q"][a][1] <= hi_p) or abs(p["q"][a][3]) > AMBF_STOCK_LIMITS["roll"][1]
        for a in ARMS))

    if not args.analyse_only:
        scene_dir = REPO_ROOT / "adf" / "generated" / f"two_psm_{args.name}"
        paths = build_scene(poses, scene_dir, cfg["two_psm"]["table_half_size_m"])
        if args.scene_only:
            cmd = ["ambf_simulator", "-a", ",".join(str(p) for p in paths)]
            log("Scene written to " + str(scene_dir.relative_to(REPO_ROOT)) + "; launching: "
                + " ".join(cmd))
            os.execvp(cmd[0], cmd)
        plan = load_plan(run_dir, args.every)
        n_fb = add_approach(plan, poses, cfg, targets_doc, APPROACH)
        log(f"Approach poses: {2 * len(plan) - n_fb} along the hole axis, {n_fb} fall back to "
            "backing out along the shaft")
        samples, offset = run_sim(paths, plan, poses, args.settle, args.gui, log)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "samples.json").write_text(json.dumps(
            {"every": args.every, "settle": args.settle, "n_threadable": len(plan_all),
             "insertion_offset_m": offset, "samples": samples}))
    rec = json.loads((out_dir / "samples.json").read_text())
    rows = analyse(rec["samples"], poses, cfg, targets_doc, rec["insertion_offset_m"])
    for r, s in zip(rows, rec["samples"]):
        r["_poses"] = s["poses"]
    n_clamped = sum(any(s.get("insertion_clamped", {}).values()) for s in rec["samples"])
    write_report(rows, out_dir, args.name, rec["n_threadable"], viol_holes, rec["settle"],
                 rec["every"], rec["insertion_offset_m"], n_clamped)
    log(f"Wrote {out_dir.relative_to(REPO_ROOT)}/ (start with README.md)")


if __name__ == "__main__":
    main()
