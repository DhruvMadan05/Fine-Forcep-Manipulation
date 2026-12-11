'''
Smoothness, tracking and efficiency metrics for one executed arm move, from the joint samples logged during it.

A move is a list of samples (t, q_commanded or None, q_measured): the executor logs one per 25 Hz command while it
drives the arm, then measured-only samples while it waits for the arm to settle.

Metrics (jaw tip, world frame, from the measured joints unless noted):
  - jerk: the measured tip path is resampled to 25 Hz and differentiated with a Savitzky-Golay filter (cubic, 0.36 s
    window), which smooths the sensor noise that plain differences would blow up. Reported as peak jerk, integrated
    squared jerk, and the log dimensionless jerk (LDLJ, Hogan & Sternad 2009: -ln(T^3 / v_peak^2 * integral |j|^2);
    closer to 0 is smoother, independent of the move's length and duration).
  - SPARC, spectral arc length of the speed profile (Balasubramanian et al. 2015); closer to 0 is smoother.
  - the same jerk numbers for the commanded tip path, by plain differences (the executor's straight joint segments at
    constant speed make the commanded jerk spike at every corner).
  - tracking: how far the measured joints and tip lag the commanded ones while the executor is commanding.
  - path efficiency: measured tip path length / straight distance between its ends.
  - timing: commanding time, then the time spent waiting for the arm to settle.
'''

import numpy as np
from scipy.signal import savgol_filter

DT = 0.04 #s, executor command period
SG_WINDOW = 9 #samples (0.36 s)


def sparc(speed, fs, padlevel=4, fc=10.0, amp_th=0.05):

    if len(speed) < 4 or np.max(speed) <= 0:
        return float("nan")
    nfft = int(2 ** (np.ceil(np.log2(len(speed))) + padlevel))
    f = np.arange(0, fs, fs / nfft)
    mag = np.abs(np.fft.fft(speed, nfft))
    mag = mag / mag.max()
    keep = f <= fc
    f, mag = f[keep], mag[keep]
    above = np.nonzero(mag >= amp_th)[0]
    f, mag = f[above[0]:above[-1] + 1], mag[above[0]:above[-1] + 1]
    if len(f) < 2:
        return 0.0
    return float(-np.sum(np.sqrt((np.diff(f) / (f[-1] - f[0])) ** 2 + np.diff(mag) ** 2)))


def jerk_stats(tips, dt, smooth=True): # tips (N, 3) sampled every dt

    n = len(tips)
    if n < SG_WINDOW + 2:
        return None
    if smooth:
        v, a, j = (savgol_filter(tips, SG_WINDOW, 3, deriv=k, delta=dt, axis=0) for k in (1, 2, 3))
    else:
        v = np.gradient(tips, dt, axis=0)
        a = np.gradient(v, dt, axis=0)
        j = np.gradient(a, dt, axis=0)
    speed = np.linalg.norm(v, axis=1)
    jmag = np.linalg.norm(j, axis=1)
    T = dt * (n - 1)
    isj = float(np.sum(jmag ** 2) * dt)
    vpeak = float(speed.max())
    ldlj = float(-np.log(T ** 3 / vpeak ** 2 * isj)) if vpeak > 1e-9 and isj > 0 else float("nan")
    return {"peak_speed_mm_s": 1e3 * vpeak, "peak_accel_mm_s2": 1e3 * float(np.linalg.norm(a, axis=1).max()),
            "peak_jerk_mm_s3": 1e3 * float(jmag.max()), "isj_mm2_s5": 1e6 * isj, "ldlj": ldlj,
            "sparc": sparc(speed, 1.0 / dt)}


def move_metrics(move, tip_fn): # tip_fn: (K, 6) planner joints -> (K, 3) world tip positions

    t = np.array([s[0] for s in move["samples"]])
    if len(t) < 3:
        return None
    q_meas = np.array([s[2] for s in move["samples"]])
    commanded = [s for s in move["samples"] if s[1] is not None]

    tu = np.arange(t[0], t[-1], DT)
    qu = np.stack([np.interp(tu, t, q_meas[:, k]) for k in range(6)], axis=1)
    tips = tip_fn(qu)
    out = {"arm": move["arm"], "action": move["action"], "ok": move.get("ok"),
           "command_s": move["t_cmd_end"] - move["t0"], "settle_s": move["t_end"] - move["t_cmd_end"],
           "tip_path_mm": 1e3 * float(np.linalg.norm(np.diff(tips, axis=0), axis=1).sum()),
           "tip_straight_mm": 1e3 * float(np.linalg.norm(tips[-1] - tips[0]))}
    out["path_efficiency"] = out["tip_path_mm"] / out["tip_straight_mm"] if out["tip_straight_mm"] > 0.5 else float("nan")
    measured = jerk_stats(tips, DT)
    if measured:
        out.update({f"meas_{k}": v for k, v in measured.items()})

    if len(commanded) >= 3:
        q_cmd = np.array([s[1] for s in commanded])
        q_cmd_meas = np.array([s[2] for s in commanded])
        err = np.abs(q_cmd - q_cmd_meas)
        out["track_rot_rms_rad"] = float(np.sqrt(np.mean(err[:, [0, 1, 3, 4, 5]] ** 2)))
        out["track_rot_max_rad"] = float(err[:, [0, 1, 3, 4, 5]].max())
        out["track_insertion_max_mm"] = 1e3 * float(err[:, 2].max())
        tip_err = np.linalg.norm(tip_fn(q_cmd) - tip_fn(q_cmd_meas), axis=1)
        out["track_tip_rms_mm"] = 1e3 * float(np.sqrt(np.mean(tip_err ** 2)))
        out["track_tip_max_mm"] = 1e3 * float(tip_err.max())
        cmd_tips = tip_fn(q_cmd)
        cmd_tips = np.vstack([np.repeat(cmd_tips[:1], 3, 0), cmd_tips, np.repeat(cmd_tips[-1:], 3, 0)]) #at rest before and after
        cmd = jerk_stats(cmd_tips, DT, smooth=False)
        if cmd:
            out.update({f"cmd_{k}": v for k, v in cmd.items()})
    return out
