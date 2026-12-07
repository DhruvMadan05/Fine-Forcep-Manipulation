#!/usr/bin/env python3
"""Whole-arm collision proxy for the dVRK PSM: a few capsules per arm.

The single-arm analysis (place_psm.py) only collision-checks the tool shaft
and wrist against the bracket. With two arms working on the same bracket the
bulky parts behind the RCM (instrument carriage, parallelogram, yaw/base
block) matter too, so each arm is approximated by capsules (segment +
radius) sized from the AMBF PSM link meshes (blender-psm.yaml, low-res STL),
measured in the PSM base-link frame, which is the RCM frame used by
psm_kinematics.py (z up, tool along -z at q = 0, the arm body toward -y).

Each capsule moves with the joints that actually move that link:

    cannula, column_low, column_up  - yaw + pitch          (pitch end link)
    carriage                        - yaw + pitch + insertion (main insertion link)
    shaft                           - wrist point -> instrument back end
    wrist                           - wrist-pitch axis -> jaw pivot (the clevis)
    jaw                             - jaw pivot -> jaw tip (minus tip clearance)
    bars                            - parallelogram top/bottom bars: attached to
                                      the column, always parallel to the yaw
                                      axis (base -y)
    base                            - yaw link + base link + pitch back link,
                                      a capsule around the yaw axis covering
                                      every yaw angle (fixed in the base frame)

Capsule radii over-cover the link cross-sections, so the proxy is
conservative; the AMBF validation (validate_two_psm_sim.py) re-checks the
chosen placement with the real meshes.
"""
import numpy as np

# Zero-pose geometry in the base (RCM) frame, metres. See module docstring.
#   name: (moving frame, point a, point b, radius)
#   frame: 1 = after yaw+pitch, 2 = after yaw+pitch+insertion, None = fixed
CAPSULES_ZERO = {
    "cannula":    (1, (0.0, 0.0, -0.036), (0.0, 0.0, 0.05), 0.006),
    "column_low": (1, (0.0, -0.028, 0.08), (0.0, -0.028, 0.12), 0.056),
    "column_up":  (1, (0.0, -0.051, 0.17), (0.0, -0.051, 0.52), 0.043),
    "carriage":   (2, (0.0, -0.0065, 0.41), (0.0, -0.0065, 0.48), 0.050),
    "base":       (None, (0.0, -0.45, 0.0), (0.0, -0.70, 0.0), 0.21),
}
SHAFT_BACK_ZERO = (0.0, 0.0, 0.399)       # tool roll link end at q = 0 (frame 2)
BAR_ATTACH_ZERO = (0.0, -0.04, 0.165)     # bar/column joint (frame 1)
BAR_VECTOR = (0.0, -0.50, 0.0)            # bars run along the yaw axis
BAR_RADIUS = 0.056

# Capsules that can reach the bracket (the rest are >= 5 cm behind the RCM).
NEAR_FIELD = ("wrist", "jaw", "shaft", "cannula")
# The two arms' wrists and jaws sit on opposite faces of the same hole, with
# the plate between them, so they are not checked against each other.
TIP_PAIRS = tuple((a, b) for a in ("wrist", "jaw") for b in ("wrist", "jaw"))


def _apply(T, p):
    """T (..., 4, 4), p (3,) -> (..., 3)."""
    return T[..., :3, :3] @ np.asarray(p) + T[..., :3, 3]


def arm_capsules(model, q, R, t, cfg):
    """Capsules of one arm for joint configurations q (K, 6) with the RCM
    frame placed at rotation R (K, 3, 3), translation t (K, 3) in the
    bracket frame. Returns {name: (a (K, 3), b (K, 3), radius)}."""
    q = np.asarray(q, dtype=float)
    prods, T = model.fk_all(q)
    _, wp, tip = model.shaft_points(q)
    axis = T[..., :3, 1]
    jaw_end = tip - cfg["tip_clearance_m"] * axis
    pivot = T[..., :3, 3]
    base = {
        "wrist": (wp, pivot, cfg["shaft_radius_m"]),
        "jaw": (pivot, jaw_end, cfg["wrist_radius_m"]),
        "shaft": (wp, _apply(prods[2], SHAFT_BACK_ZERO), cfg["shaft_radius_m"]),
    }
    frames = {1: prods[1], 2: prods[2]}
    for name, (f, a, b, r) in CAPSULES_ZERO.items():
        if f is None:
            K = len(q)
            base[name] = (np.broadcast_to(np.asarray(a, float), (K, 3)),
                          np.broadcast_to(np.asarray(b, float), (K, 3)), r)
        else:
            base[name] = (_apply(frames[f], a), _apply(frames[f], b), r)
    attach = _apply(prods[1], BAR_ATTACH_ZERO)
    base["bars"] = (attach, attach + np.asarray(BAR_VECTOR), BAR_RADIUS)

    out = {}
    for name, (a, b, r) in base.items():
        out[name] = (np.einsum("kij,kj->ki", R, a) + t, np.einsum("kij,kj->ki", R, b) + t, r)
    return out


def segment_distance(p1, q1, p2, q2):
    """Minimum distance between segments p1-q1 and p2-q2 (broadcast over
    leading dims, last dim 3). Closest-point method of Ericson,
    'Real-Time Collision Detection' 5.1.9."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = np.einsum("...i,...i", d1, d1)
    e = np.einsum("...i,...i", d2, d2)
    f = np.einsum("...i,...i", d2, r)
    c = np.einsum("...i,...i", d1, r)
    b = np.einsum("...i,...i", d1, d2)
    denom = a * e - b * b
    eps = 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(denom > eps, np.clip((b * f - c * e) / denom, 0, 1), 0.0)
        s = np.where(a <= eps, 0.0, s)
        t = np.where(e <= eps, 0.0, (b * s + f) / e)
        # t outside [0, 1]: clamp and recompute s
        s = np.where(t < 0, np.where(a > eps, np.clip(-c / a, 0, 1), 0.0), s)
        s = np.where(t > 1, np.where(a > eps, np.clip((b - c) / a, 0, 1), 0.0), s)
    t = np.clip(t, 0, 1)
    c1 = p1 + s[..., None] * d1
    c2 = p2 + t[..., None] * d2
    return np.linalg.norm(c1 - c2, axis=-1)


def arm_arm_clearance(caps_a, caps_b, skip=TIP_PAIRS):
    """Smallest surface-to-surface gap between two arms' capsules (K,), and
    the (name_a, name_b) pair it comes from for each row. Pairs in `skip`
    are ignored: by default wrist/jaw vs wrist/jaw (see TIP_PAIRS)."""
    gaps, labels = [], []
    for na, (a1, b1, ra) in caps_a.items():
        for nb, (a2, b2, rb) in caps_b.items():
            if (na, nb) in skip:
                continue
            gaps.append(segment_distance(a1, b1, a2, b2) - ra - rb)
            labels.append(f"{na}~{nb}")
    gaps = np.stack(gaps, axis=-1)
    return gaps.min(axis=-1), np.array(labels)[gaps.argmin(axis=-1)]


def capsule_below(caps, z_min, names=None, half_size=None, samples=9):
    """(K,) True where any capsule (optionally only `names`) dips below the
    table plane z_min. With half_size, the table is the square
    |x|, |y| <= half_size around the bracket origin, so links hanging past
    the table edge (the robot stands beside the table) don't count."""
    s = np.linspace(0, 1, samples)[:, None, None]
    hit = None
    for n, (a, b, r) in caps.items():
        if names is not None and n not in names:
            continue
        pts = a[None] + s * (b - a)[None]                  # (S, K, 3)
        low = pts[..., 2] - r < z_min
        if half_size is not None:
            low &= (np.abs(pts[..., 0]) <= half_size + r) & (np.abs(pts[..., 1]) <= half_size + r)
        h = low.any(axis=0)
        hit = h if hit is None else hit | h
    return hit


def _self_test():
    rng = np.random.default_rng(0)
    p1, q1, p2, q2 = (rng.normal(size=(2000, 3)) for _ in range(4))
    d = segment_distance(p1, q1, p2, q2)
    s = np.linspace(0, 1, 201)
    A = p1[:, None] + s[None, :, None] * (q1 - p1)[:, None]
    B = p2[:, None] + s[None, :, None] * (q2 - p2)[:, None]
    brute = np.linalg.norm(A[:, :, None] - B[:, None], axis=-1).min(axis=(1, 2))
    err = brute - d
    print(f"segment_distance vs brute force (2000 random pairs): "
          f"max under-estimate {err.min():.2e}, max over-estimate {err.max():.2e} (grid limited)")
    assert err.min() > -1e-9 and err.max() < 2e-2


if __name__ == "__main__":
    _self_test()
