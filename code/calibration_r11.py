"""
Square calibration: the "Calibrate" tab of arduino_gui_r11.py.

WHY. Joint 2's kinematics do not match the real robot exactly: the real pencil moves about 0.82 x as far per worm
degree as the geometry predicts (accuracy test: real reach = 0.825 x encoder reach + 8.5 mm), even though the encoder
(360 deg per worm turn), the worm (1 tooth per turn, 15 teeth) and the links (74.0 mm) all match the code. So the
calibration MEASURES joint 2 on the real 78 x 78 mm square instead.

PROCEDURE (all with JOINT jogs, because x, y are not trustworthy until the fit is done):
  1. Drag the square on the workspace plot (arduino_gui_r11.py) to where the paper is. P1..P4 are its corners
     (P1 top-left, P2 top-right, P3 bottom-right, P4 bottom-left; "top" = away from the robot), P5 its centre.
  2. Point 0 = the REFERENCE START POSE: joint 1 straight ahead, worm at its mid-stroke mark (pencil about 113 mm
     from the base axis, the model's zero pose). "Record Point 0" zeroes the encoders there ("Z") and sends a wide
     calibration range (CAL_WINDOW, "L1" / "L2") so every corner can be reached. Point 0 is NOT part of the square.
  3. Jog to P1..P5 and Record each. Finish every point with a J2 "+" jog (pencil moving OUT), so the worm's backlash
     is always on the same side. "Go near it" aims at the dragged square's corner (or at the recorded neighbours).
     Recording Point 5 makes it HOME at once (Go to (0, 0) goes to P5).
  4. FIT: fit_joint2() finds joint 2's scale and offset (fk_and_ik_r9.CAL_SCALE / CAL_OFFSET) that make the four
     recorded corners a true 78 x 78 mm square (least squares, Gauss-Newton / Levenberg-Marquardt, [L2.2 calibration
     = least-squares fit of a model to measurements]). The square's own centre and rotation are fitted at the same
     time; joint 1's zero error is absorbed into the rotation.
     Point 0 + Point 5 only (P1..P4 skipped): the corners are inferred as a 78 mm square around P5, and joint 2 uses
     the measured scale EST_SCALE with the zero at Point 0. 4 corners with P5 skipped: P5 = the fitted centre.
  5. LIMITS after calibration are centred on HOME (P5), full width: J1 = P5 +- 60 deg (the firmware's width),
     J2 = P5 +- half of CAL_WINDOW's span (+-510 worm deg), widened if the square needs more and clamped to the
     linkage geometry (straight links / fold-over). square_limits() checks that the whole square + LIMIT_MARGIN_MM
     fits inside them and warns if not. Both are sent to the Arduino ("L1,lo,hi", "L2,lo,hi").
  6. SAVED to calibration_r11.json (+ calibration_points.csv, and the report in calibration_report_r11.txt).
     "Use saved calibration" only works if the Arduino has NOT restarted since (checked with the Arduino's clock):
     a restart or "Clear fault" re-zeroes the encoders, so the calibration is cancelled and must be redone.
  Calibration can be skipped and done later from this tab.
Safety while calibrating: each jog press is capped (MAX_JOG), and a jog that stalls (motor not turning while the
reference runs away: end stop / jam) is STOPPED by the tab (STALL_S).
"""
import csv
import json
import os
import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

import fk_and_ik_r9 as fk

CALIB_FILE = "calibration_points.csv"     # the recorded points (for the report)
CALIB_REPORT = "calibration_report_r11.txt"   # every calibration report, newest at the bottom
CALIB_JSON = "calibration_r11.json"       # points + fitted scale / offset + limits + clock
NOMINAL_SIDE = 78.0           # mm: the printed square
NAMES = ("top-left corner", "top-right corner", "bottom-right corner", "bottom-left corner", "centre")
FIELDS = ("point", "name", "j1_deg", "j2_worm_deg", "x_mm", "y_mm", "recorded")
STILL_S = 0.4                 # s: the arm counts as stopped when the encoders have not changed for this long
SIDE_WARN_MM = 4.0            # side this far from NOMINAL_SIDE -> warning in the report
MIN_APART_MM = 10.0           # two points closer than this -> refused (recorded twice without moving)
FIT_WARN_MM = 3.0             # a corner this far from the fitted square -> warning (wrong corner, or arm not settled)

# ---- calibration settings ----
CAL_WINDOW = ((-60.0, 60.0), (-500.0, 520.0))   # joint ranges WHILE calibrating, from POINT 0 (= zero =
#   mid-stroke, pencil ~113 mm). With the measured ~0.82 scale: near edge 53 mm ~ -450, far corners ~137 mm ~ +315,
#   links almost straight (145 mm) ~ +510.
EST_SCALE = 0.82              # joint 2 scale used BEFORE a fit (Go near it) and for the P0 + P5 inference.
#   Measured real ~0.82 x model (accuracy test 0.825, hand jogs 1.2x more worm). 1.0 = the uncalibrated model.
#   If a corner is refused, widen CAL_WINDOW a little; the stall stop protects the end stops.
LIMIT_MARGIN_MM = 3.0         # final limits = the whole square + this much reach either side
J1_MARGIN_DEG = 2.0           #   ... and this many degrees of swing either side
MAX_JOG = (5.0, 120.0)        # largest single jog press: joint 1 (deg), joint 2 (worm deg)
STALL_S = (1.2, 0.7)          # s: motor not turning this long while the reference is ahead -> STOP (j1 sticks more)
STALL_LAG = (4.0, 10.0)       # ... "ahead" = reference this far from the measured angle (deg, worm deg)
SCALE_OK = (0.6, 1.5)         # a fitted joint 2 scale outside this is refused (wrong points / wrong order)
RMS_WARN_MM = 2.0             # fit worse than this -> warning (redo the worst point)


# ---------------- limits centred on home ----------------
J1_HALF = 60.0                                        # deg either side of home (firmware joint 1 width: -60..60)
J2_HALF = (CAL_WINDOW[1][1] - CAL_WINDOW[1][0]) / 2   # worm deg either side of home (510 = the calibration span / 2)


def home_limits(h, need=None):
    """((J1 lo, hi), (J2 lo, hi)) centred on home h = (J1, J2) encoder angles, full width, J2 clamped to the
    linkage geometry (PSI_CLIP_CAL, calibrated model: call after fk.set_calibration). need = (J1, J2) ranges the
    square needs: a half-width is widened (still centred) until it covers them, because joint 2 is not linear (the far
    corners need more worm degrees than the near edge). Returns (limits, notes)."""
    notes = []
    h1 = J1_HALF if need is None else max(J1_HALF, h[0] - need[0][0], need[0][1] - h[0])
    h2 = J2_HALF if need is None else max(J2_HALF, h[1] - need[1][0], need[1][1] - h[1])
    if h1 > J1_HALF:
        notes.append(f"joint 1 widened to home +-{h1:.0f} deg to cover the square")
    j1 = (h[0] - h1, h[0] + h1)
    geo = sorted(fk.psi_to_worm(p) for p in fk.PSI_CLIP_CAL)
    j2 = (h[1] - h2, h[1] + h2)
    if j2[0] < geo[0] or j2[1] > geo[1]:
        notes.append(f"joint 2 range {j2[0]:.0f}..{j2[1]:.0f} clamped to the linkage's {geo[0]:.0f}..{geo[1]:.0f} "
                     "(links straight / folded), so it is not exactly centred on home")
        j2 = (max(j2[0], geo[0]), min(j2[1], geo[1]))
    return (j1, j2), notes


# ---------------- the planned (dragged) square ----------------
def plan_corners(centre, side=NOMINAL_SIDE):
    """Corners P1..P4 of an axis-parallel square centred on centre (robot-base mm), in recording order:
    P1 top-left (+x, +y), P2 top-right (+x, -y), P3 bottom-right (-x, -y), P4 bottom-left (-x, +y).
    "Top" = away from the robot (+x), "left" = +y, (the robot looking out along +x)."""
    cx, cy = float(centre[0]), float(centre[1])
    h = side / 2
    return [(cx + h, cy + h), (cx + h, cy - h), (cx - h, cy - h), (cx - h, cy + h)]


def infer_square(q5):
    """Point 0 + Point 5 only. The four corners are a NOMINAL_SIDE square centred on Point 5, axis-parallel
    (like the dragged square), worked out with the CURRENT kinematics (set them before calling: apply uses
    EST_SCALE, offset 0, the CAL_WINDOW limits). Returns (corners, fit): corners = 4 dicts with xy, q (None if outside
    the limits) and inferred=True; fit = the same keys as fit_joint2 so the rest of the code treats both alike."""
    c = tuple(float(v) for v in fk.tool_xy(*q5))
    corners = []
    for xy in plan_corners(c):
        try:
            q = tuple(float(v) for v in fk.inverse_kinematics(*xy))
        except ValueError:
            q = None
        corners.append({"q": q, "xy": xy, "inferred": True, "when": "inferred"})
    fit = {"scale": fk.CAL_SCALE, "offset": fk.CAL_OFFSET, "centre": c, "rotation": 45.0, "direction": -1,
           "errors": [None, None, None, None, 0.0], "rms": 0.0, "worst": 0.0, "inferred": True}
    return corners, fit


# ---------------- the joint 2 fit (pure functions, no GUI) ----------------
def model_xy(q, scale, offset):
    """Pencil (x, y) in mm for joint angles q = (t1 deg, worm deg) with a TRIAL calibration (scale, offset).
    Same formula as fk_and_ik_r9.worm_to_psi + reach, but without touching the module's globals. NaN where the
    gear angle would be outside the geometry (straight links / fold-over)."""
    t1, w = float(q[0]), float(q[1])
    psi = fk.HOME_PSI + fk.WORM_SIGN * (scale * w + offset) / fk.WORM_REDUCTION
    if not fk.PSI_CLIP_CAL[0] <= psi <= fk.PSI_CLIP_CAL[1]:
        return np.array([np.nan, np.nan])
    r = float(fk.reach(psi))
    a = np.radians(t1)
    return np.array([r * np.cos(a), r * np.sin(a)])


def _ideal(p, k, direction):
    """Ideal point k (0..3 corners in recording order, 4 = centre) of a 78 mm square with centre (p[2], p[3]),
    rotation p[4] (rad) and corner order direction +1 / -1 (anticlockwise / clockwise, i.e. how the paper is seen)."""
    c = np.array([p[2], p[3]])
    if k == 4:
        return c
    a = p[4] + direction * k * np.pi / 2
    return c + NOMINAL_SIDE / np.sqrt(2) * np.array([np.cos(a), np.sin(a)])


def _residuals(p, qs, direction):
    """Measured (with trial scale p[0], offset p[1]) minus ideal, for every recorded point: a vector of mm."""
    out = []
    for k, q in enumerate(qs):
        if q is not None:
            out.extend(model_xy(q, p[0], p[1]) - _ideal(p, k, direction))
    return np.array(out)


def fit_joint2(qs):
    """[L2.2] least-squares calibration of joint 2 from the square.
    qs = joint angles of P1..P4 (all needed) and P5 (None if skipped). Unknowns: scale, offset (joint 2 model),
    centre x, y and rotation of the square. 8-10 equations, 5 unknowns.
      1. coarse grid over scale 0.6..1.6 and offset -720..720 (the fit has to start near the answer)
      2. Levenberg-Marquardt (Gauss-Newton with damping) from the best grid point, numerical Jacobian
    The SIDE is fixed at 78 mm: that is what pins the scale. The width of the square across joint 1 pins the absolute
    reach (r = 39 / sin(half angle)), and so the offset. Raises ValueError if it cannot fit."""
    if any(q is None for q in qs[:4]):
        raise ValueError("all four corners are needed to fit joint 2 (only Point 5 can be skipped)")
    corners = [np.asarray(q, float) for q in qs[:4]]
    if max(abs(a[1] - b[1]) for a in corners for b in corners) < 50:
        raise ValueError("the corners are all at about the same joint 2 angle: were they recorded at the real corners?")
    best = None
    for s in np.arange(0.60, 1.601, 0.02):                         # 1. grid
        for c in np.arange(-720.0, 721.0, 10.0):
            xy = [model_xy(q, s, c) for q in qs[:4]]
            if any(np.isnan(v).any() for v in xy):
                continue
            centre = sum(xy) / 4
            for d in (1, -1):
                ang = [np.arctan2(*(v - centre)[::-1]) - d * k * np.pi / 2 for k, v in enumerate(xy)]
                th = float(np.angle(np.mean(np.exp(1j * np.array(ang)))))
                p = np.array([s, c, centre[0], centre[1], th])
                cost = float(np.sum(_residuals(p, qs, d) ** 2))
                if np.isfinite(cost) and (best is None or cost < best[0]):
                    best = (cost, p, d)
    if best is None:
        raise ValueError("no joint 2 scale / offset puts these points inside the linkage's geometry")
    _, p, d = best
    lam = 1e-3                                                      # 2. Levenberg-Marquardt
    steps = np.array([1e-4, 1e-2, 1e-3, 1e-3, 1e-5])
    r = _residuals(p, qs, d)
    for _ in range(200):
        J = np.column_stack([(_residuals(p + e, qs, d) - _residuals(p - e, qs, d)) / (2 * e[i])
                             for i, e in enumerate(np.diag(steps))])
        if not np.isfinite(J).all():
            break
        A, g = J.T @ J, J.T @ r
        dp = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
        p_new = p + dp
        r_new = _residuals(p_new, qs, d)
        if np.isfinite(r_new).all() and r_new @ r_new < r @ r:
            p, r, lam = p_new, r_new, lam / 3
            if np.abs(dp).max() < 1e-9:
                break
        else:
            lam *= 5
            if lam > 1e8:
                break
    per_point = [None if q is None else float(np.hypot(*(model_xy(q, p[0], p[1]) - _ideal(p, k, d))))
                 for k, q in enumerate(qs)]
    errs = [e for e in per_point if e is not None]
    return {"scale": float(p[0]), "offset": float(p[1]), "centre": (float(p[2]), float(p[3])),
            "rotation": float(np.degrees(p[4])), "direction": d, "errors": per_point,
            "rms": float(np.sqrt(np.mean(np.square(errs)))), "worst": float(max(errs))}


def square_outline(fit, n=400):
    """Points all round the fitted 78 mm square (robot-base mm, calibrated frame)."""
    p = [0, 0, fit["centre"][0], fit["centre"][1], np.radians(fit["rotation"])]
    c = [_ideal(p, k, fit["direction"]) for k in range(4)]
    return np.array([c[k] + (c[(k + 1) % 4] - c[k]) * t for k in range(4) for t in np.linspace(0, 1, n // 4)])


def square_limits(fit, include=(), window=None):
    """Joint limits the square needs = the WHOLE square (edges, not just the corners: the near edge's middle is the closest
    point to the base) + LIMIT_MARGIN_MM of reach and J1_MARGIN_DEG of swing. Uses the CALIBRATED model, so call
    after fk.set_calibration (or it is called inside apply). Returns (j1 (lo, hi), j2 (lo, hi), notes, info)."""
    pts = square_outline(fit)
    radii = np.hypot(pts[:, 0], pts[:, 1])
    angles = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    notes = []
    r_lo, r_hi = float(radii.min()), float(radii.max())
    w = []
    for r in (r_lo - LIMIT_MARGIN_MM, r_hi + LIMIT_MARGIN_MM):
        try:
            w.append(fk.psi_to_worm(float(np.clip(fk.reach_to_psi(r), *fk.PSI_CLIP_CAL))))
        except ValueError:                                         # past straight links: use the geometry's end
            w.append(fk.psi_to_worm(fk.PSI_CLIP_CAL[0]))
            notes.append(f"the far side needs {r:.1f} mm, past the links' full stretch")
    j2 = tuple(sorted(w))
    j1 = (float(angles.min()) - J1_MARGIN_DEG, float(angles.max()) + J1_MARGIN_DEG)
    for q in include:            # every recorded point (P5 = home included) stays inside, whatever the fit
        if q is not None:
            j1 = (min(j1[0], q[0] - J1_MARGIN_DEG), max(j1[1], q[0] + J1_MARGIN_DEG))
            j2 = (min(j2[0], q[1] - 20.0), max(j2[1], q[1] + 20.0))
    win1, win2 = window or CAL_WINDOW          # check against the given limits (default CAL_WINDOW)
    if j1[0] < win1[0] - 1e-6 or j1[1] > win1[1] + 1e-6:
        notes.append(f"joint 1 needs {j1[0]:.1f}..{j1[1]:.1f} deg but is capped at {win1[0]:g}..{win1[1]:g}: "
                     "part of the square may be out of reach: drag the square nearer the middle")
    if j2[0] < win2[0] - 1e-6 or j2[1] > win2[1] + 1e-6:
        notes.append(f"joint 2 needs {j2[0]:.0f}..{j2[1]:.0f} worm deg, outside the range "
                     f"{win2[0]:.0f}..{win2[1]:.0f}: part of the square may be out of reach")
    j1 = (max(j1[0], win1[0]), min(j1[1], win1[1]))
    j2 = (max(j2[0], win2[0]), min(j2[1], win2[1]))
    info = {"r_min": r_lo, "r_max": r_hi, "w_near": fk.psi_to_worm(fk.reach_to_psi(r_lo)),
            "w_far": fk.psi_to_worm(fk.reach_to_psi(min(r_hi, 147.0)))}
    return j1, j2, notes, info


# ---------------- pure functions (no GUI) ----------------
def fit_square(points):
    """points: list of 5 entries, each None (skipped / not recorded) or a dict with "xy" (mm) and "q" (joint angles).
    Returns a dict describing the square, or raises ValueError if the points cannot define one."""
    xy = [None if p is None else np.asarray(p["xy"], float) for p in points]
    corners = xy[:4]
    have = [i for i in range(4) if corners[i] is not None]
    rec = [i for i in range(5) if xy[i] is not None]
    for n, i in enumerate(rec):                                  # the same place recorded twice = a mistake
        for j in rec[n + 1:]:
            if np.hypot(*(xy[i] - xy[j])) < MIN_APART_MM:
                raise ValueError(f"Point {i + 1} and Point {j + 1} are the same place (less than "
                                 f"{MIN_APART_MM:g} mm apart): redo one of them")
    edges = []                                                   # (i, j, vector) of recorded neighbouring corners
    for i in range(4):
        j = (i + 1) % 4
        if corners[i] is not None and corners[j] is not None:
            edges.append((i, j, corners[j] - corners[i]))
    if len(have) == 4:
        centre = sum(corners) / 4
        centre_from = "mean of the 4 corners"
    elif xy[4] is not None:
        centre = xy[4]
        centre_from = "Point 5 (a corner is missing)"
    else:
        raise ValueError("need all 4 corners, or Point 5 (the centre)")
    if edges:
        # every edge direction, folded with 4*angle: a square's edges are 90 deg apart -> all give the same value
        z = sum(np.exp(4j * np.arctan2(v[1], v[0])) for _, _, v in edges)
        rotation = float(np.degrees(np.angle(z)) / 4)            # -45 .. 45 deg
        side = float(np.mean([np.hypot(*v) for _, _, v in edges]))
    else:
        rotation, side = 0.0, NOMINAL_SIDE
        centre_from += "; no two neighbouring corners: rotation 0, side 78 assumed"
    out = {"centre": (float(centre[0]), float(centre[1])), "rotation": rotation, "side": side,
           "centre_from": centre_from, "edges": [(i + 1, j + 1, float(np.hypot(*v))) for i, j, v in edges],
           "corners": [None if c is None else (float(c[0]), float(c[1])) for c in corners], "frame": None}
    # ideal square with that centre / side / rotation, and how far each recorded corner is from it
    h = side / 2
    a = np.radians(rotation)
    ideal = [centre + np.array([dx * np.cos(a) - dy * np.sin(a), dx * np.sin(a) + dy * np.cos(a)])
             for dx, dy in ((-h, -h), (h, -h), (h, h), (-h, h))]
    out["fit"] = [None if c is None else float(min(np.hypot(*(c - p)) for p in ideal)) for c in corners]
    if len(have) == 4:
        out["diagonals"] = (float(np.hypot(*(corners[2] - corners[0]))), float(np.hypot(*(corners[3] - corners[1]))))
        angles = []
        for i in range(4):
            u, w = corners[(i + 1) % 4] - corners[i], corners[i - 1] - corners[i]
            angles.append(float(np.degrees(np.arccos(np.clip(u @ w / np.hypot(*u) / np.hypot(*w), -1, 1)))))
        out["angles"] = angles
        # square frame: u to the RIGHT (P1 -> P2), v UP (P4 -> P1), whatever way the plot is mirrored
        uu = (corners[1] - corners[0]) + (corners[2] - corners[3])
        vv = (corners[0] - corners[3]) + (corners[1] - corners[2])
        out["frame"] = (tuple(uu / np.hypot(*uu)), tuple(vv / np.hypot(*vv)))
    if xy[4] is not None:
        out["p5"] = (float(xy[4][0]), float(xy[4][1]))
        out["p5_offset"] = float(np.hypot(*(xy[4] - centre)))
    return out


def square_axes(sq):
    """Home-frame directions from a fitted square: x = towards the right edge (P1 -> P2), y = towards the top edge
    (P4 -> P1), as unit vectors in robot mm. Uses every recorded edge; with only one kind of edge the other axis is
    90 deg anticlockwise from it. No edges -> the robot's own axes."""
    c = [None if p is None else np.array(p) for p in sq["corners"]]
    right = [c[b] - c[a] for a, b in ((0, 1), (3, 2)) if c[a] is not None and c[b] is not None]
    up = [c[a] - c[b] for a, b in ((0, 3), (1, 2)) if c[a] is not None and c[b] is not None]
    if not right and not up:
        return ((1.0, 0.0), (0.0, 1.0))
    u = sum(right) / np.hypot(*sum(right)) if right else None
    v = sum(up) / np.hypot(*sum(up)) if up else None
    if u is None:
        u = np.array([v[1], -v[0]])
    elif v is None:
        v = np.array([-u[1], u[0]])
    else:
        v = v - (v @ u) * u                       # make y exactly 90 deg to x (keep its side: paper may be mirrored)
        v = v / np.hypot(*v)
    return ((float(u[0]), float(u[1])), (float(v[0]), float(v[1])))


def square_rotation_in_frame(sq, axes):
    """The fitted square's rotation measured in the home frame (about 0 when the frame follows the square)."""
    (ux, uy), (vx, vy) = axes
    rel = sq["rotation"] - np.degrees(np.arctan2(uy, ux))
    if ux * vy - uy * vx < 0:                    # mirrored frame: angles run the other way
        rel = -rel
    return float((rel + 45.0) % 90.0 - 45.0)


def report(sq):
    """Text summary of a fitted square."""
    c = sq["centre"]
    lines = [f"Square centre ({c[0]:.1f}, {c[1]:.1f}) mm  [{sq['centre_from']}]",
             f"rotation {sq['rotation']:+.1f} deg, side {sq['side']:.1f} mm (printed {NOMINAL_SIDE:g}: "
             f"{sq['side'] - NOMINAL_SIDE:+.1f})"]
    if sq["edges"]:
        lines.append("edges " + ", ".join(f"P{i}-P{j} {d:.1f}" for i, j, d in sq["edges"]) + " mm")
    if "diagonals" in sq:
        lines.append(f"diagonals {sq['diagonals'][0]:.1f} / {sq['diagonals'][1]:.1f} mm (ideal "
                     f"{NOMINAL_SIDE * np.sqrt(2):.1f}); corner angles "
                     + ", ".join(f"{a:.0f}" for a in sq["angles"]) + " deg")
    fits = [f for f in sq["fit"] if f is not None]
    if fits:
        lines.append(f"corners off the fitted square: worst {max(fits):.1f} mm")
    if "p5_offset" in sq:
        lines.append(f"Point 5 is {sq['p5_offset']:.1f} mm from the centre of the corners")
    warn = []
    if sq["edges"] and abs(sq["side"] - NOMINAL_SIDE) > SIDE_WARN_MM:
        warn.append(f"side differs from {NOMINAL_SIDE:g} mm by more than {SIDE_WARN_MM:g} mm")
    if fits and max(fits) > FIT_WARN_MM:
        warn.append("a corner is far from the fitted square (wrong order? arm still moving?)")
    if warn:
        lines.append("CHECK: " + "; ".join(warn) + ". Redo the point(s) if needed.")
    return "\n".join(lines)


def save_points(path, points):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        for i, p in enumerate(points):
            if p is None:
                w.writerow((i + 1, NAMES[i], "", "", "", "", "skipped"))
            elif p.get("q") is None:                     # an inferred corner outside the joint range
                w.writerow((i + 1, NAMES[i], "", "", f"{p['xy'][0]:.3f}", f"{p['xy'][1]:.3f}", "inferred, out of range"))
            else:
                w.writerow((i + 1, NAMES[i], f"{p['q'][0]:.3f}", f"{p['q'][1]:.3f}", f"{p['xy'][0]:.3f}",
                            f"{p['xy'][1]:.3f}", p.get("when", "")))


def save_json(path, points, fit, limits, arduino_ms):
    """Everything needed to re-apply the calibration without re-recording (only valid while the Arduino
    keeps the same encoder zero: arduino_ms lets the GUI check that it has not restarted since)."""
    data = {"saved": time.strftime("%Y-%m-%d %H:%M:%S"), "arduino_ms": arduino_ms,
            "points": [None if p is None else {"q": list(p["q"]), "when": p.get("when", "")} for p in points],
            "fit": {k: v for k, v in fit.items()}, "limits": [list(l) for l in limits]}
    with open(path, "w") as fh:
        json.dump(data, fh, indent=1)


def load_json(path):
    try:
        with open(path) as fh:
            data = json.load(fh)
        points = [None if p is None else {"q": tuple(p["q"]), "when": p.get("when", "")} for p in data["points"]]
        return data, points
    except (OSError, ValueError, KeyError, TypeError):
        return None, None


# ---------------- the tab ----------------
class CalibrationTab:
    """Step 0 = Point 0 (reference pose, zero), steps 1-5 = the five points, then the fit is applied (see the top of the file)."""

    def __init__(self, gui, notebook):
        self.gui = gui
        self.phase = "zero"               # "zero" (step 0), "points" (steps 1-5), "done"
        self.points = [None] * 5          # dict(q, xy, when, out) per point, None = not recorded / skipped
        self.done = [False] * 5           # recorded OR skipped
        self.step = 0                     # the point being asked for (0..4), 5 = all handled
        self.square = None                # fitted square once applied (fit_square format, for the GUI)
        self.p0 = None                    # Point 0 = reference start pose (where the encoders were zeroed)
        self.inferred = [None] * 4        # corners inferred from Point 5 (P0 + P5 calibration)
        self.fit = None                   # joint 2 fit (fit_joint2)
        self.last_j2 = 0                  # direction of the last joint 2 jog (+1 = out, -1 = in)
        self.watch = None                 # the jog being watched for a stall
        self.zeroing = False
        self.path = os.path.join(gui_dir(), CALIB_FILE)
        self.json_path = os.path.join(gui_dir(), CALIB_JSON)
        self.frame = f = ttk.Frame(notebook, padding=8)
        notebook.insert(0, f, text="Calibrate")
        notebook.select(f)
        self.v = {k: tk.StringVar(value=s) for k, s in (("j1", "2"), ("j2", "30"))}

        ttk.Label(f, text="Square calibration (78 x 78 mm)", style="Warn.TLabel",
                  foreground=gui_ink()).grid(row=0, column=0, columnspan=4, sticky="w")
        self.lbl_step = ttk.Label(f, text="", justify="left", wraplength=340, font=("TkDefaultFont", 10, "bold"))
        self.lbl_step.grid(row=1, column=0, columnspan=4, sticky="w", pady=(2, 6))

        ttk.Label(f, text="Jog step: J1 (deg) / J2 (worm deg)").grid(row=2, column=0, columnspan=2, sticky="w")
        steps = ttk.Frame(f)
        steps.grid(row=2, column=2, columnspan=2, sticky="w")
        ttk.Entry(steps, textvariable=self.v["j1"], width=5).pack(side="left", padx=(4, 2))
        ttk.Entry(steps, textvariable=self.v["j2"], width=5).pack(side="left")
        pad = ttk.Frame(f)
        pad.grid(row=3, column=0, columnspan=4, sticky="w", pady=2)
        for text, j, s in (("J1 -", 0, -1), ("J1 +", 0, 1), ("J2 - (in)", 1, -1), ("J2 + (out)", 1, 1)):
            ttk.Button(pad, text=text, width=9 if j else 5,
                       command=lambda j=j, s=s: self.jog_joint(j, s)).pack(side="left", padx=1)
        self.lbl_where = ttk.Label(f, text="", justify="left", wraplength=340)
        self.lbl_where.grid(row=4, column=0, columnspan=4, sticky="w", pady=(4, 2))

        b = ttk.Frame(f)
        b.grid(row=5, column=0, columnspan=4, sticky="w", pady=4)
        self.btn_zero = ttk.Button(b, text="Record Point 0", style="Accent.TButton", command=self.zero_here)
        self.btn_zero.pack(side="left")
        self.btn_rec = ttk.Button(b, text="Record", style="Accent.TButton", command=self.record)
        self.btn_rec.pack(side="left", padx=(4, 0))
        self.btn_skip = ttk.Button(b, text="Skip", command=self.skip)
        self.btn_skip.pack(side="left", padx=4)
        self.btn_near = ttk.Button(b, text="Go near it", command=self.go_near)
        self.btn_near.pack(side="left")

        # where the square is (also by dragging it on the plot)
        sqr = ttk.Frame(f)
        sqr.grid(row=6, column=0, columnspan=4, sticky="w", pady=(2, 0))
        ttk.Label(sqr, text="Square centre from base x, y (mm)").pack(side="left")
        self.v_sq = (tk.StringVar(), tk.StringVar())
        for v in self.v_sq:
            ttk.Entry(sqr, textvariable=v, width=6).pack(side="left", padx=(3, 0))
        ttk.Button(sqr, text="Move", width=5, command=self.move_square).pack(side="left", padx=3)
        ttk.Button(sqr, text="Middle", width=6, command=self.middle_square).pack(side="left")
        ttk.Label(f, text="...or drag the square on the plot (click inside it). Point 0 is NOT its centre.",
                  wraplength=340, justify="left").grid(row=7, column=0, columnspan=4, sticky="w")

        cols = (("pt", "point", 118), ("j1", "J1", 50), ("j2", "J2", 56), ("out", "last J2", 56), ("err", "fit mm", 52))
        self.table = ttk.Treeview(f, columns=[k for k, _, _ in cols], show="headings", height=6, selectmode="browse")
        for key, name, width in cols:
            self.table.heading(key, text=name)
            self.table.column(key, width=width, anchor="e" if key != "pt" else "w")
        self.table.grid(row=8, column=0, columnspan=4, sticky="w", pady=4)
        r = ttk.Frame(f)
        r.grid(row=9, column=0, columnspan=4, sticky="w")
        ttk.Button(r, text="Redo selected point", command=self.redo).pack(side="left")
        ttk.Button(r, text="Start again", command=self.restart).pack(side="left", padx=4)
        r2 = ttk.Frame(f)
        r2.grid(row=10, column=0, columnspan=4, sticky="w", pady=(4, 0))
        self.btn_saved = ttk.Button(r2, text="Use saved calibration", command=self.use_saved)
        self.btn_saved.pack(side="left")
        ttk.Button(r2, text="Skip calibration", command=self.skip_all).pack(side="left", padx=4)
        self.lbl_res = ttk.Label(f, text="", justify="left", wraplength=340)
        self.lbl_res.grid(row=11, column=0, columnspan=4, sticky="w", pady=(6, 0))

        ax = gui.ax_ws
        self.p0_mark, = ax.plot([], [], "D", color="#7c3aed", ms=6, zorder=4, label="Point 0 (reference, encoders 0)")
        self.quad, = ax.plot([], [], "-", color="#1d4ed8", lw=1.6, zorder=3, label="calibrated square (recorded)")
        self.ideal, = ax.plot([], [], "--", color="#1d4ed8", lw=0.9, zorder=3, label="fitted square (used to draw)")
        self.marks, = ax.plot([], [], "s", color="#1d4ed8", ms=5, zorder=4)
        self.texts = [ax.text(0, 0, f"P{i + 1}", color="#1d4ed8", fontsize=8, visible=False, zorder=5)
                      for i in range(5)]
        gui.ws_legend()                   # legend below the workspace plot
        data, _ = load_json(self.json_path)
        if data is None:
            self.btn_saved.state(["disabled"])
            self.saved_note = ""
        else:
            self.saved_note = (f"\n(A saved calibration exists from {data.get('saved', '?')}: 'Use saved calibration' "
                               "reloads it, ONLY if the Arduino has not been reset since.)")
        self.square_moved()
        self.refresh()

    # -------- the planned square (dragged on the plot, or typed here) --------
    def square_moved(self):
        """Called by the GUI whenever the planned square moves: show its centre here, refresh the estimates."""
        cx, cy = self.gui.sq_plan["centre"]
        self.v_sq[0].set(f"{cx:.1f}")
        self.v_sq[1].set(f"{cy:.1f}")
        if hasattr(self, "table"):
            self.refresh()

    def move_square(self):
        if self.gui.square.get("calibrated") is not None:
            self.lbl_res.config(text="The square is calibrated (blue): press Start again to move it.")
            return
        try:
            c = (float(self.v_sq[0].get()), float(self.v_sq[1].get()))
        except ValueError:
            self.lbl_res.config(text="The square centre must be two numbers (mm from the robot base).")
            return
        self.gui.move_square(c)

    def middle_square(self):
        if self.gui.square.get("calibrated") is not None:
            self.lbl_res.config(text="The square is calibrated (blue): press Start again to move it.")
            return
        best = self.gui.best_centre()
        if best is None:
            self.lbl_res.config(text="No place where the whole square is reachable with the current limits.")
            return
        self.gui.move_square(best)

    # -------- moving the arm (joint jogs only: x, y are not trustworthy until the fit) --------
    def busy(self):
        g = self.gui
        if g.runner is not None or getattr(g.accuracy, "state", None):
            self.lbl_res.config(text="A drawing or accuracy test is running: press STOP first.")
            return True
        return False

    def jog_joint(self, j, sign):
        if self.busy():
            return
        try:
            step = abs(float(self.v[("j1", "j2")[j]].get()))
        except ValueError:
            self.lbl_res.config(text="Jog steps must be numbers.")
            return
        if step > MAX_JOG[j]:                       # safety: one press never moves far
            step = MAX_JOG[j]
            self.v[("j1", "j2")[j]].set(f"{step:g}")
        q = list(self.gui.target)                  # the OTHER joint keeps its target: re-sending its measured angle
        q[j] = self.gui.theta[j] + sign * step     # could look like a reversal to the backlash compensation
        if self.gui.send_target(*q, note=f"Calibration jog joint {j + 1} by {sign * step:+g}"):
            if j == 1:
                self.last_j2 = sign
            self.start_watch(j, q[j])
        else:
            self.lbl_res.config(text=f"Jog refused: joint {j + 1} would leave its range (see the box at the top). "
                                     "If a corner really is further, widen CAL_WINDOW in calibration_r11.py.")
        self.update_where()

    # stall stop. A worm pushing against an end stop does not turn, while the reference keeps going: stop it
    # before the motor strains the gears. Uses the MOTOR angle (output + backlash offset), so crossing the dead band
    # (motor turning, output still) is not mistaken for a stall.
    def start_watch(self, j, goal):
        now = time.perf_counter()
        self.watch = {"j": j, "goal": goal, "t0": now, "moved": now, "motor": self.motor(j)}
        self.gui.root.after(100, self.check_watch)

    def motor(self, j):
        return float(self.gui.theta[j] + self.gui.off[j])

    def check_watch(self):
        w = self.watch
        if w is None:
            return
        g, j, now = self.gui, w["j"], time.perf_counter()
        m = self.motor(j)
        if abs(m - w["motor"]) >= (1.0 if j == 0 else 0.5):          # the motor turned (about one count or more)
            w["motor"], w["moved"] = m, now
        lag = abs(g.ref[j] - g.theta[j])
        arrived = abs(g.theta[j] - w["goal"]) <= (1.5 if j == 0 else 3.0) and abs(g.ref[j] - w["goal"]) < 0.5
        if arrived or now - w["t0"] > 15 or self.watch is not w:
            self.watch = None
            return
        if now - w["moved"] > STALL_S[j] and lag > STALL_LAG[j]:
            self.watch = None
            g.stop_all()
            self.lbl_res.config(text=f"STOPPED: joint {j + 1} stopped turning {lag:.0f} {('deg', 'worm deg')[j]} "
                                     "short of the jog (end stop, jam, or stiction on joint 1). If it is not at an "
                                     "end stop, jog again with a smaller step.")
            return
        g.root.after(100, self.check_watch)

    def estimate(self, i):
        """Rough joint angles of point i. from the points already recorded when possible (a parallelogram in
        JOINT space for a corner, the mean of the corners for P5: not exact because the mapping is curved, but close
        enough to save jogging); otherwise from the DRAGGED square (plan_q). None if unknown / out of range."""
        c = [None if p is None else np.array(p["q"]) for p in self.points[:4]]
        if i < 4:
            a, o, b = c[(i - 1) % 4], c[(i + 2) % 4], c[(i + 1) % 4]
            if a is not None and o is not None and b is not None:
                return tuple(a + b - o)
            return self.plan_q(plan_corners(self.gui.sq_plan["centre"])[i])
        if all(v is not None for v in c):
            return tuple(sum(c) / 4)
        return self.plan_q(self.gui.sq_plan["centre"])

    def plan_q(self, xy):
        """Joint angles of a point of the dragged square BEFORE the fit: the model with joint 2 scaled by
        EST_SCALE and the encoder zero at Point 0 (= mid-stroke). Rough. None if outside CAL_WINDOW or the geometry."""
        if self.p0 is None:
            return None
        x, y = float(xy[0]), float(xy[1])
        try:
            psi = fk.reach_to_psi(float(np.hypot(x, y)))
        except ValueError:
            return None
        q = (float(np.degrees(np.arctan2(y, x))), float(fk.WORM_SIGN * (psi - fk.HOME_PSI) * fk.WORM_REDUCTION / EST_SCALE))
        (a1, b1), (a2, b2) = CAL_WINDOW
        return q if a1 <= q[0] <= b1 and a2 <= q[1] <= b2 else None

    def go_near(self):
        if self.phase != "points" or self.step >= 5 or self.busy():
            return
        est = self.estimate(self.step)
        if est is None:
            self.lbl_res.config(text="No estimate yet: jog there.")
            return
        if self.gui.send_target(*est, note=f"Calibration: moving near Point {self.step + 1}"):
            self.last_j2 = 1 if est[1] > self.gui.theta[1] else -1
            self.start_watch(1, est[1])
            self.lbl_res.config(text="Moved near it (rough). Jog onto the real point, finish with J2 + (out), Record.")

    # -------- step 0: Point 0, the reference start pose (NOT the square's centre) --------
    def zero_here(self):
        if self.busy():
            return
        if not messagebox.askyesno("Record Point 0 (reference start pose)",
                                   "Is the arm at the REFERENCE START POSE?\n\n- joint 1 straight ahead (along the "
                                   "robot's x axis)\n- worm at its mid-stroke mark (pencil about "
                                   f"{fk.pencil_reach(0):.0f} mm from the base axis)\n\n"
                                   "The Arduino's encoders become 0 here. This is NOT the square's centre: the square "
                                   "is where you dragged it on the plot.\n\nThe calibration range is then "
                                   f"J1 {CAL_WINDOW[0][0]:g}..{CAL_WINDOW[0][1]:g} deg and J2 "
                                   f"{CAL_WINDOW[1][0]:g}..{CAL_WINDOW[1][1]:g} worm deg from here.\n\n"
                                   "Any old calibration is cancelled."):
            return
        self.zeroing = True
        try:
            self.gui.reset_zero()                           # "Z" (also cancels the old calibration, see invalidate)
        finally:
            self.zeroing = False
        self.clear_calibration(send_defaults=False)
        ok, msg = self.gui.set_joint_limits(CAL_WINDOW)     # "L1,..." "L2,..." : wide range for the corners
        self.gui.forget_calibration()                       # home = Point 0 until Point 5 is recorded
        self.p0 = {"q": (0.0, 0.0), "xy": tuple(float(v) for v in fk.tool_xy(0.0, 0.0)),
                   "when": time.strftime("%Y-%m-%d %H:%M")}
        self.phase, self.points, self.done, self.step = "points", [None] * 5, [False] * 5, 0
        self.last_j2 = 0
        self.lbl_res.config(text=f"Point 0 recorded: encoders zeroed at the reference pose. Calibration range {msg}. "
                                 "Now jog to Point 1 (top-left corner of the square), or skip all four corners and "
                                 "record only Point 5 (centre) to infer them.")
        self.refresh()

    # -------- steps 1-5: recording --------
    def record(self):
        if self.phase != "points" or self.step >= 5:
            return
        g = self.gui
        q = (float(g.theta[0]), float(g.theta[1]))
        moving = time.perf_counter() - g.theta_moved < STILL_S
        self.points[self.step] = {"q": q, "xy": tuple(float(v) for v in fk.tool_xy(*q)),
                                  "when": time.strftime("%Y-%m-%d %H:%M"), "out": self.last_j2}
        self.done[self.step] = True
        notes = []
        if moving:
            notes.append("the arm was still moving")
        if self.last_j2 < 0:
            notes.append("the last J2 jog was IN: for the same backlash side, jog in past it and finish with J2 +")
        note = (" WARNING: " + "; ".join(notes) + ". Redo it if needed.") if notes else ""
        home = ""
        if self.step == 4:                                  # Point 5 = HOME at once (Go to (0, 0) -> P5)
            g.save_home(q)
            g.apply_home_frame()
            home = " It is now HOME: Go to (0, 0) comes back here."
        self.lbl_res.config(text=f"Point {self.step + 1} recorded at J1 {q[0]:+.1f} deg, J2 {q[1]:+.1f} worm deg."
                                 + home + note)
        self.advance()

    def skip(self):
        if self.phase != "points" or self.step >= 5:
            return
        self.points[self.step] = None
        self.done[self.step] = True
        hint = ""
        if self.step < 4:                                   # corners can be skipped (all four -> inferred)
            hint = (" Skip ALL four corners to have them inferred from Point 5, or record all four to fit joint 2 "
                    "(more accurate).")
        self.lbl_res.config(text=f"Point {self.step + 1} skipped." + hint)
        self.advance()

    def advance(self):
        nxt = [i for i in range(5) if not self.done[i]]
        self.step = nxt[0] if nxt else 5
        if self.step == 5:
            self.apply(self.points, source="recorded")
        self.refresh()

    def redo(self):
        sel = self.table.selection()
        if not sel or self.phase == "zero":
            self.lbl_res.config(text="Select a recorded point in the table first.")
            return
        if sel[0] == "p0":
            self.lbl_res.config(text="To redo Point 0, jog to the reference pose and press Start again, then Record "
                                     "Point 0 (it re-zeroes the encoders, so the other points are recorded again).")
            return
        i = int(sel[0])
        self.done[i] = False
        self.step = i
        self.phase = "points"
        # A redo uses the WIDE calibration range again. The limits from the last fit are only as good as that fit;
        # with one bad point they can stop the arm short of the real corner. The encoder zero has not moved (still
        # Point 0), so CAL_WINDOW is still valid.
        ok, msg = self.gui.set_joint_limits(CAL_WINDOW)
        if fk.is_calibrated():
            fk.set_calibration(fk.CAL_SCALE, fk.CAL_OFFSET, *CAL_WINDOW[1])
        self.lbl_res.config(text=f"Redo Point {i + 1}: jog to the {NAMES[i]}, finish with J2 +, press Record. "
                                 f"Calibration range {msg}.")
        self.refresh()

    def restart(self):
        """Also forgets the fit, so the square can be dragged again. The encoders keep their zero until
        Point 0 is recorded again, so the joint range goes back to CAL_WINDOW (if Point 0 was recorded) or the
        power-up range."""
        if self.fit is not None or fk.is_calibrated():
            self.clear_calibration(send_defaults=False)
            lims = CAL_WINDOW if self.p0 is not None else ((-fk.SWING, fk.SWING), fk.WORM_LIMITS_DEFAULT)
            self.gui.set_joint_limits(lims, check=False)
            self.gui.forget_calibration()
        self.phase, self.points, self.done, self.step = "zero", [None] * 5, [False] * 5, 0
        self.lbl_res.config(text="Starting again: drag the square where the paper is, jog to the reference pose "
                                 "(Point 0) and press 'Record Point 0'.")
        self.refresh()

    def use_saved(self, tries=0):
        data, points = load_json(self.json_path)
        if data is None:
            self.lbl_res.config(text=f"No usable {CALIB_JSON}.")
            return
        ms = self.gui.last_ms
        if ms is None:                                      # no data from the Arduino yet: wait for its clock
            if tries < 8:
                self.lbl_res.config(text="Waiting for the Arduino before reloading the calibration...")
                self.gui.root.after(500, lambda: self.use_saved(tries + 1))
            else:
                self.lbl_res.config(text="No data from the Arduino: cannot check the saved calibration.")
            return
        if data.get("arduino_ms") is None or ms < data["arduino_ms"]:
            self.lbl_res.config(text="Saved calibration NOT used: the Arduino has restarted since it was made, so its "
                                     "encoder zero moved. Calibrate again (Start again).")
            return
        self.points, self.done, self.step = [dict(p, out=1) if p else None for p in points], [True] * 5, 5
        self.p0 = {"q": (0.0, 0.0), "xy": tuple(float(v) for v in fk.tool_xy(0.0, 0.0)), "when": "saved"}
        self.apply(self.points, source="saved")
        self.refresh()

    def skip_all(self):
        self.phase, self.step, self.done = "done", 5, [True] * 5
        self.lbl_res.config(text="Calibration skipped: the uncalibrated model and the power-up limits are used, and home is where "
                                 "the encoders read 0. You can use the Control and Draw tabs now and come back here "
                                 "any time: jog to the reference pose and press 'Record Point 0' to start.")
        self.refresh()
        self.gui.clear_problem("calib")

    # -------- the fit --------
    def apply(self, points, source):
        """4 corners recorded -> joint 2 fit. 0 corners + Point 5 -> corners inferred around P5.
        Anything else -> refused with what to do."""
        qs = [None if p is None else p["q"] for p in points]
        n = sum(q is not None for q in qs[:4])
        g = self.gui
        if n == 4:
            try:
                fit = fit_joint2(qs)
            except ValueError as err:
                self.lbl_res.config(text=f"Calibration NOT applied: {err}. Redo a point or Start again.")
                return
            if not SCALE_OK[0] <= fit["scale"] <= SCALE_OK[1]:
                self.lbl_res.config(text=f"Calibration NOT applied: joint 2 scale {fit['scale']:.2f} is not "
                                         f"believable (allowed {SCALE_OK[0]}..{SCALE_OK[1]}). Corners in the wrong "
                                         "order or at the wrong place? Redo them.")
                return
            fk.set_calibration(fit["scale"], fit["offset"], *CAL_WINDOW[1])      # calibrated model, window limits
            full = list(points)
            self.inferred = [None] * 4
        elif n == 0 and qs[4] is not None:                                     # P0 + P5 only
            fk.set_calibration(EST_SCALE, 0.0, *CAL_WINDOW[1])
            corners, fit = infer_square(qs[4])
            self.inferred = corners
            full = corners + [points[4]]
        else:
            what = ("Point 5 too" if n == 0 else f"only {n} of the 4 corners")
            self.lbl_res.config(text=f"Calibration NOT applied: {what} recorded. Record all four corners (joint 2 is "
                                     "then fitted), or skip all four and record Point 5 (the corners are then "
                                     "inferred around it). Redo a point or Start again.")
            return
        # limits CENTRED ON HOME (P5, or the fitted centre if P5 was skipped), full width
        if qs[4] is not None:
            h = qs[4]
        else:
            try:
                h = tuple(float(v) for v in fk.inverse_kinematics(*fit["centre"]))
            except ValueError:
                h = (0.0, 0.0)
        big = ((-1e9, 1e9), (-1e9, 1e9))
        need1, need2, _, _ = square_limits(fit, include=[q for q in qs if q is not None], window=big)
        (j1, j2), clamp = home_limits(h, (need1, need2))
        need1, need2, notes, info = square_limits(fit, include=[q for q in qs if q is not None], window=(j1, j2))
        notes = clamp + notes
        ok, msg = g.set_joint_limits((j1, j2))
        if ok:
            fk.SWING = max(J1_HALF, abs(j1[0]), abs(j1[1]))     # IK / workspace accept the whole J1 range
        if ok:
            fk.set_calibration(fit["scale"], fit["offset"], *j2)
        else:
            notes.append(msg + " - kept the calibration range for now: Go to (0, 0), then 'Use saved calibration'")
        for p in full:                                                          # x, y with the calibrated model
            if p is not None and p.get("q") is not None and not p.get("inferred"):
                p["xy"] = tuple(float(v) for v in fk.tool_xy(*p["q"]))
        try:
            sq = fit_square(full)
        except ValueError as err:
            fk.reset_calibration()
            fk.SWING = J1_HALF
            g.set_joint_limits(CAL_WINDOW, check=False)
            self.lbl_res.config(text=f"Calibration NOT applied: {err}.")
            return
        side_measured = sq["side"]
        sq["side"] = NOMINAL_SIDE                       # draw the PRINTED square (78 mm), not the measured side
        self.fit, self.square, self.phase = fit, sq, "done"
        home = points[4]["q"] if points[4] is not None else None
        home_note = g.apply_calibration(sq, home)
        saved = ""
        if source == "recorded":
            try:
                save_points(self.path, full)
                save_json(self.json_path, points, fit, (j1, j2), g.last_ms)
                saved = f" Saved to {CALIB_JSON}."
                self.btn_saved.state(["!disabled"])
            except OSError as err:
                saved = f" NOT saved ({err})."
        self.show(full, sq)
        warn = []
        if fit.get("inferred"):
            out = [i + 1 for i, c in enumerate(self.inferred) if c["q"] is None]
            if out:
                warn.append("inferred corner(s) P" + ", P".join(map(str, out)) + " are outside the joint range")
            how = (f"Corners INFERRED: a {NOMINAL_SIDE:g} mm square around Point 5 (no joint 2 fit without corners; "
                   f"joint 2 scale {fit['scale']:.2f} = EST_SCALE, zero at Point 0). Record the 4 corners for an "
                   "accurate square.")
        else:
            if fit["rms"] > RMS_WARN_MM:
                worst = int(np.nanargmax([e if e is not None else np.nan for e in fit["errors"]]))
                warn.append(f"fit RMS {fit['rms']:.1f} mm is high: redo Point {worst + 1} (worst, "
                            f"{fit['errors'][worst]:.1f} mm)")
            how = (f"Joint 2: scale {fit['scale']:.3f} (real / model), offset {fit['offset']:+.0f} worm deg. "
                   f"Corners off a perfect 78 mm square: RMS {fit['rms']:.1f} mm, worst {fit['worst']:.1f} mm. "
                   f"Side measured {side_measured:.1f} mm.")
        warn += notes
        h = g.home
        text = (f"Calibration applied ({source}).{saved}\n{how}\n"
                f"Limits now J1 {j1[0]:+.1f}..{j1[1]:+.1f} deg, J2 {j2[0]:+.0f}..{j2[1]:+.0f} worm deg (encoder) = "
                f"J1 {j1[0] - h[0]:+.1f}..{j1[1] - h[0]:+.1f}, J2 {j2[0] - h[1]:+.0f}..{j2[1] - h[1]:+.0f} from HOME "
                f"(centred on home: J1 +-{(j1[1] - j1[0]) / 2:.0f}, J2 +-{max(h[1] - j2[0], j2[1] - h[1]):.0f}"
                + (", clamped" if clamp else "") + f"). The square + {LIMIT_MARGIN_MM:g} mm needs J1 {need1[0]:+.1f}..{need1[1]:+.1f}, "
                f"J2 {need2[0]:+.0f}..{need2[1]:+.0f}: " + ("inside the range." if not notes else "see CHECK below.")
                + f" Arduino: {msg}.\n"
                f"Square: nearest point {info['r_min']:.1f} mm from the base axis, farthest corner "
                f"{info['r_max']:.1f} mm.\n{home_note}\n"
                "Do NOT press the Arduino's reset or Clear fault before the demo: both move the encoder zero.")
        if warn:
            text += "\nCHECK: " + "; ".join(warn) + "."
        try:                                     # the report is also saved (next to this file)
            with open(os.path.join(gui_dir(), CALIB_REPORT), "a") as fh:
                fh.write(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n{text}\n\n")
            text += f"\n(This report is also in {CALIB_REPORT}.)"
        except OSError:
            pass
        self.lbl_res.config(text=text)
        self.refresh()

    def clear_calibration(self, send_defaults=True):
        """Forget the fit: uncalibrated model, power-up limits (sent to the Arduino if asked), no blue square."""
        fk.reset_calibration()
        fk.SWING = J1_HALF                                   # back to +-60 about the encoder zero
        if send_defaults:                                   # after a restart / re-zero the arm is at 0: always inside
            self.gui.set_joint_limits(((-fk.SWING, fk.SWING), fk.WORM_LIMITS_DEFAULT), check=False)
        self.fit = self.square = None
        self.inferred = [None] * 4
        for artist in (self.quad, self.ideal, self.marks):
            artist.set_data([], [])
        for t in self.texts:
            t.set_visible(False)

    def invalidate(self, why):
        """Called when the encoders are re-zeroed / the Arduino restarted: the recorded angles no longer match, so
        the calibration is cancelled (model and limits back to the uncalibrated ones)."""
        if self.zeroing:
            return
        if self.fit is not None or fk.is_calibrated() or self.phase == "points" or self.p0 is not None:
            self.clear_calibration(send_defaults=True)
            self.gui.forget_calibration()               # home back to the encoder zero, planned square back
            self.p0 = None
            self.phase, self.points, self.done, self.step = "zero", [None] * 5, [False] * 5, 0
            self.refresh()
            self.gui.set_problem("calib", "WARNING", f"{why}: the square calibration was CANCELLED (encoder zero "
                                 "moved).", "Calibrate tab.", "Jog to the reference pose, 'Record Point 0', record "
                                 "the points again.")

    # -------- display --------
    def show(self, points, sq):
        corners = [p["xy"] for p in points[:4] if p is not None]
        loop = corners + corners[:1] if len(corners) == 4 else corners
        self.quad.set_data([p[0] for p in loop], [p[1] for p in loop])
        pts = square_outline(self.fit)
        pts = np.vstack([pts, pts[:1]])
        self.ideal.set_data(pts[:, 0], pts[:, 1])
        rec = [p["xy"] for p in points if p is not None and not p.get("inferred")]   # inferred corners: no marker
        self.marks.set_data([p[0] for p in rec], [p[1] for p in rec])
        for i, t in enumerate(self.texts):
            if points[i] is None:
                t.set_visible(False)
            else:
                t.set_position((points[i]["xy"][0] + 1.5, points[i]["xy"][1] + 1.5))
                t.set_visible(True)
        self.gui.canvas.draw_idle()

    def refresh(self):
        self.table.delete(*self.table.get_children())
        errs = self.fit["errors"] if self.fit else [None] * 5
        p0 = ("P0 reference", "0.0", "0.0", "", "") if self.p0 else (
            "P0 reference", "<- now" if self.phase == "zero" else "", "", "", "")
        self.table.insert("", "end", iid="p0", values=p0)                     # Point 0 row
        x0 = fk.tool_xy(0.0, 0.0)
        self.p0_mark.set_data(([x0[0]], [x0[1]]) if self.p0 else ([], []))
        for i in range(5):
            p = self.points[i]
            inf = self.inferred[i] if i < 4 else None
            if p is None and inf is not None:                                 # inferred corner
                vals = (f"P{i + 1} {NAMES[i].split()[0]}",
                        *((f"{inf['q'][0]:+.1f}", f"{inf['q'][1]:+.1f}") if inf["q"] else ("out of", "range")),
                        "inferred", "")
            elif p is not None:
                vals = (f"P{i + 1} {NAMES[i].split()[0]}", f"{p['q'][0]:+.1f}", f"{p['q'][1]:+.1f}",
                        {1: "out ok", -1: "IN !", 0: "-"}.get(p.get("out", 0), "-"),
                        "" if errs[i] is None else f"{errs[i]:.1f}")
            else:
                state = "skipped" if self.done[i] else ("<- now" if self.phase == "points" and i == self.step else "")
                vals = (f"P{i + 1} {NAMES[i].split()[0]}", state, "", "", "")
            self.table.insert("", "end", iid=str(i), values=vals)
        rec_ok = self.phase == "points" and self.step < 5
        self.btn_zero.state(["!disabled" if self.phase != "points" or self.step == 0 else "disabled"])
        for btn in (self.btn_rec, self.btn_skip):
            btn.state(["!disabled" if rec_ok else "disabled"])
        self.btn_near.state(["!disabled" if rec_ok and self.estimate(self.step) is not None else "disabled"])
        if self.phase == "zero":
            self.lbl_step.config(text="Step 0: drag the square on the plot to where the paper is. Then, with the "
                                      "J1 / J2 buttons, put the arm in the REFERENCE START POSE (joint 1 straight "
                                      "ahead, worm at its mid-stroke mark) and press 'Record Point 0'. Point 0 is "
                                      "not part of the square." + self.saved_note)
            self.btn_rec.config(text="Record")
            self.gui.set_problem("calib", "WARNING", "Calibration: step 0, record Point 0 (reference start pose).",
                                 "Calibrate tab.", "Jog to the reference pose and press 'Record Point 0', or "
                                 "Skip calibration (you can come back later).")
        elif rec_ok:
            n = self.step + 1
            extra = (" (Skipping all four corners and recording only Point 5 infers them.)" if self.step < 4 else
                     " It becomes HOME.")
            self.lbl_step.config(text=f"Step {n} of 5: jog the pencil to the {NAMES[self.step].upper()} of the "
                                      f"square (P{n} on the plot), finish with a J2 + (out) jog, then press Record "
                                      f"Point {n}." + extra)
            self.btn_rec.config(text=f"Record Point {n}")
            self.btn_skip.config(text=f"Skip Point {n}")
            self.gui.set_problem("calib", "WARNING", f"Calibration: record Point {n} ({NAMES[self.step]}).",
                                 "Calibrate tab.", "Jog onto the point and press Record.")
        else:
            self.lbl_step.config(text="Calibration finished. 'Redo selected point' changes one point and refits; "
                                      "'Start again' lets you move the square and calibrate again." if self.fit else
                                 "Calibration skipped or not applied. To calibrate now: drag the square, jog to the "
                                 "reference pose and press 'Record Point 0'.")
            self.btn_rec.config(text="Record")
            self.btn_skip.config(text="Skip")
            if self.fit is not None or self.phase == "done":
                self.gui.clear_problem("calib")
        self.update_where()

    def update_where(self):
        """Live joint angles (called from the GUI's redraw too). Before the fit, x, y are the uncalibrated model's guess."""
        g = self.gui
        side = {1: "OUT (good)", -1: "IN: finish with J2 +", 0: "-"}[self.last_j2]
        text = (f"J1 {g.theta[0]:+.1f} deg, J2 {g.theta[1]:+.1f} worm deg (encoder; 0 = Point 0 / power-up pose)\n"
                f"Last J2 jog: {side}")
        if self.fit is not None:
            hx, hy = g.to_home(*g.pencil_now())
            text += f"\nPencil from home (calibrated): ({hx:+.1f}, {hy:+.1f}) mm"
        if self.phase == "points" and self.step < 5:
            est = self.estimate(self.step)
            if est is not None:
                text += f"\nPoint {self.step + 1} roughly at J1 {est[0]:+.0f}, J2 {est[1]:+.0f}"
        self.lbl_where.config(text=text)


def gui_dir():
    return os.path.dirname(os.path.abspath(__file__))


def gui_ink():
    return "#3b1f2b"
