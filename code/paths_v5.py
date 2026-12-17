"""
Trajectory planning for the drawing robot: the four drawing modes, as PURE geometry + timing (no GUI, no serial),
so every function can be tested on its own.

  Mode 1  point to point      joint_move_curve()   both joints move together (smooth S-curve on the Arduino);
                                                    the pencil follows a CURVE, not a straight line
  Mode 2  straight line       line()                A -> B in a straight line, drawn at constant pencil speed
  Mode 3  shapes              square(), diamond(), star(), circle()
  Mode 4  sequence            the user's list of points: point to point (mode 1 in a loop) or straight lines

A drawn path is a list of (x, y) points in mm. time_path() turns it into what the Arduino follows: every 20 ms the
joint angles (analytical IK) AND the joint speeds (differential kinematics, q' = J^-1 v), streamed as "P,..." lines.

Lecture links:
  [L8.2]  linear trajectories in CARTESIAN space X(s) = X_start + s (X_end - X_start)   -> line(), time_path()
          and in JOINT space q(s) = q_start + s (q_end - q_start) (pencil path is then NOT straight) -> joint_move_curve()
  [L8.2]  trapezoidal velocity ramp (x'_max, x''_max)                                    -> trapezoid() (default)
  [L8.2]  cubic and quintic polynomial time scaling, s(0)=0, s(1)=1, zero end speed (and acceleration)
          -> cubic_profile(), quintic_profile(), time_path(profile=...)
  [L6.1 / L7.1]  every sample: analytical IK for q, differential kinematics q' = J^-1 x' for the joint speeds
  [L8.2, L2.1/2.2]  performance evaluation: absolute error, accuracy (mean error), precision (standard deviation),
          RMSE, max error, TIME-MATCHED error (measured position vs where it should be at that time)
          -> time_matched_errors(), error_stats(), repeatability()
  [L8.2]  moving-average filter (software filter for noisy signals) -> moving_average()
"""
import numpy as np

import fk_and_ik_r9 as fk

JOINT_VMAX = (120.0, 400.0)   # joint speed limits (deg/s, worm deg/s) = vmax in pid_control.ino
SPEED_MARGIN = 0.8            # use at most 80 % of a joint's speed limit (the PID needs some headroom to correct)
CORNER_DEG = 20.0             # a change of direction sharper than this is a corner: the pencil stops there
DT = 0.02                     # s: one streamed sample every 20 ms (50 Hz)


# ---------------------------------------------------------------------------------------------------------------
# Shapes and lines -> lists of corner points (straight lines between them)
# ---------------------------------------------------------------------------------------------------------------
def line(a, b):
    """Mode 2: straight line from a to b."""
    return [tuple(map(float, a)), tuple(map(float, b))]


def rotate(points, centre, deg):
    """Rotate points about centre by deg (anticlockwise)."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    cx, cy = centre
    return [(cx + c * (x - cx) - s * (y - cy), cy + s * (x - cx) + c * (y - cy)) for x, y in points]


def square(centre, side, rotation=0.0):
    """Closed square (5 points: back to the start)."""
    cx, cy = centre
    h = side / 2
    pts = [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h), (cx - h, cy - h)]
    return rotate(pts, centre, rotation)


def diamond(centre, width, height=None, rotation=0.0):
    """Closed diamond (rhombus) with the given diagonals: width along x, height along y."""
    cx, cy = centre
    w, h = width / 2, (width if height is None else height) / 2
    pts = [(cx - w, cy), (cx, cy - h), (cx + w, cy), (cx, cy + h), (cx - w, cy)]
    return rotate(pts, centre, rotation)


def star(centre, radius, n=5, rotation=0.0):
    """Closed n-pointed star drawn in ONE stroke (a pentagram for n = 5): the n tips lie on a circle of the given
    radius, and the pencil goes from each tip to the tip two further on (k -> k + 2), which visits every tip once."""
    cx, cy = centre
    tips = [(cx + radius * np.cos(np.radians(rotation + 360.0 * k / n)),
             cy + radius * np.sin(np.radians(rotation + 360.0 * k / n))) for k in range(n)]
    order = [(2 * i) % n for i in range(n)] + [0]
    return [tips[k] for k in order]


def circle(centre, radius, chord_error=0.1):
    """Closed circle as a polygon. N sides are needed so that the largest gap between chord and circle
    (the sagitta, R (1 - cos(pi / N))) is at most chord_error (mm)."""
    n = int(np.ceil(np.pi / np.arccos(1 - min(chord_error / radius, 1.0))))
    n = max(n, 24)
    cx, cy = centre
    return [(cx + radius * np.cos(2 * np.pi * k / n), cy + radius * np.sin(2 * np.pi * k / n)) for k in range(n + 1)]


def joint_move_curve(q_start, q_goal, n=60):
    """[L8.2 joint-space linear trajectory q(s) = q_start + s dq: "simpler, smooth motor control, but the spatial
    trajectory will not be linear"]  Mode 1 preview: the curve the pencil follows when both joints move together from q_start to q_goal
    (the Arduino's S-curve moves both joints by the same fraction s of their distance, so the geometric path is
    FK(q_start + s (q_goal - q_start)) for s from 0 to 1, whatever the timing)."""
    q0, q1 = np.asarray(q_start, float), np.asarray(q_goal, float)
    return [fk.tool_xy(*(q0 + s * (q1 - q0))) for s in np.linspace(0, 1, n)]


# ---------------------------------------------------------------------------------------------------------------
# Checking and timing a path
# ---------------------------------------------------------------------------------------------------------------
def densify(points, step=1.0):
    """Points every <= step mm along the straight lines between the given points (corners kept exactly)."""
    out = [tuple(points[0])]
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out += [tuple(a + (b - a) * k / n) for k in range(1, n + 1)]
    return out


def check_path(points, step=1.0):
    """Every point along the path must be reachable (inverse kinematics). Returns None if it is, otherwise
    (x, y, reason) of the FIRST point that is not. The workspace is not convex (inner arc), so a straight line
    between two reachable points can still leave it - hence every point along the lines is checked, not only corners."""
    for x, y in densify(points, step):
        try:
            fk.inverse_kinematics(x, y)
        except ValueError as err:
            return x, y, str(err)
    return None


def split_at_corners(points):
    """Split a polyline into strokes at its corners (direction change > CORNER_DEG). The pencil stops at the end of
    each stroke, so sharp corners stay sharp instead of being rounded off by the controller."""
    pts = [np.asarray(p, float) for p in points]
    pts = [p for i, p in enumerate(pts) if i == 0 or np.linalg.norm(p - pts[i - 1]) > 1e-9]   # drop repeats
    strokes, current = [], [pts[0]]
    for i in range(1, len(pts)):
        current.append(pts[i])
        if i < len(pts) - 1:
            d1, d2 = pts[i] - pts[i - 1], pts[i + 1] - pts[i]
            cosang = np.dot(d1, d2) / (np.linalg.norm(d1) * np.linalg.norm(d2))
            if np.degrees(np.arccos(np.clip(cosang, -1, 1))) > CORNER_DEG:
                strokes.append(current)
                current = [pts[i]]
    strokes.append(current)
    return strokes


def max_speed_on(stroke, speed):
    """Largest pencil speed (<= speed) that keeps both joints within SPEED_MARGIN of their limits all along the
    stroke. Differential kinematics: at each point, joint speeds per 1 mm/s of pencil speed = J^-1 u (u = direction)."""
    v = speed
    for a, b in zip(stroke[:-1], stroke[1:]):
        u = (b - a) / np.linalg.norm(b - a)
        for p in densify([a, b], 2.0):
            q = fk.inverse_kinematics(*p)
            per_mm = np.abs(fk.joint_speeds(*q, *u))
            for cap, rate in zip(JOINT_VMAX, per_mm):
                if rate > 1e-12:
                    v = min(v, SPEED_MARGIN * cap / rate)
    return v


def trapezoid(length, v, a):
    """[L8.2 trapezoidal ramps: limited speed x'_max and acceleration x''_max]  Speed profile along one stroke: accelerate at a, cruise at v, decelerate at a (triangle if too short).
    Returns (duration, function t -> (distance travelled, speed))."""
    if length < 1e-9:
        return 0.0, lambda t: (0.0, 0.0)
    if length < v * v / a:                      # never reaches cruising speed
        v = np.sqrt(a * length)
    t_acc = v / a
    T = length / v + t_acc

    def at(t):
        t = min(max(t, 0.0), T)
        if t < t_acc:
            return 0.5 * a * t * t, a * t
        if t > T - t_acc:
            tr = T - t
            return length - 0.5 * a * tr * tr, a * tr
        return 0.5 * a * t_acc ** 2 + v * (t - t_acc), v
    return T, at


def cubic_profile(length, v, a):
    """[L8.2 cubic polynomial] s(tau) = 3 tau^2 - 2 tau^3 (s(0) = 0, s(1) = 1, s'(0) = s'(1) = 0), tau = t / T.
    Peak speed 1.5 L/T <= v and peak acceleration 6 L/T^2 <= a choose the shortest T.
    Returns (duration, function t -> (distance, speed)), like trapezoid()."""
    if length < 1e-9:
        return 0.0, lambda t: (0.0, 0.0)
    T = max(1.5 * length / v, np.sqrt(6.0 * length / a))

    def at(t):
        tau = min(max(t / T, 0.0), 1.0)
        return length * (3 * tau ** 2 - 2 * tau ** 3), length * (6 * tau - 6 * tau ** 2) / T
    return T, at


def quintic_profile(length, v, a):
    """[L8.2 quintic polynomial] s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5 (also zero acceleration at both ends: the
    same minimum-jerk curve the Arduino uses for point-to-point moves). Peak speed 1.875 L/T <= v, peak acceleration
    5.774 L/T^2 <= a. Returns (duration, function t -> (distance, speed))."""
    if length < 1e-9:
        return 0.0, lambda t: (0.0, 0.0)
    T = max(1.875 * length / v, np.sqrt(5.774 * length / a))

    def at(t):
        tau = min(max(t / T, 0.0), 1.0)
        return (length * tau ** 3 * (10 - 15 * tau + 6 * tau ** 2),
                length * 30 * tau ** 2 * (1 - 2 * tau + tau ** 2) / T)
    return T, at


PROFILES = {"trapezoid": trapezoid, "cubic": cubic_profile, "quintic": quintic_profile}


def time_path(points, speed=15.0, accel=60.0, profile="trapezoid"):
    """Turn a drawn path into the samples the Arduino follows, one every DT seconds:
         (t, q1, q2, q1_dot, q2_dot, x, y)
    Each stroke (corner to corner) is drawn in a straight line at constant pencil speed (trapezoid: speed up, cruise,
    slow down to 0 at the corner). At every sample:
        position (x, y)  -> analytical IK          -> joint angles  q1, q2
        velocity (vx, vy) -> differential kinematics -> joint speeds q1', q2' = J^-1 [vx, vy]
    The speed of each stroke is reduced where needed so that no joint exceeds its limit (max_speed_on).
    profile: "trapezoid" (default), "cubic" or "quintic" [L8.2]: how the speed rises and falls on a stroke.
    With cubic/quintic the pencil speed is never constant, and the peak equals 'speed'.
    Returns (samples array, list of the speed used on each stroke)."""
    samples, used, t0 = [], [], 0.0
    for stroke in split_at_corners(points):
        seg_len = [np.linalg.norm(b - a) for a, b in zip(stroke[:-1], stroke[1:])]
        cum = np.concatenate([[0.0], np.cumsum(seg_len)])
        length = cum[-1]
        v = max_speed_on(stroke, speed)
        used.append(v)
        T, at = PROFILES[profile](length, v, accel)
        for t in np.arange(0.0, T + 1e-9, DT):
            s, sp = at(t)
            k = min(int(np.searchsorted(cum, s, side="right")) - 1, len(seg_len) - 1)
            a, b = stroke[k], stroke[k + 1]
            u = (b - a) / seg_len[k]
            x, y = a + u * (s - cum[k])
            q1, q2 = fk.inverse_kinematics(x, y)
            q1d, q2d = fk.joint_speeds(q1, q2, *(u * sp))
            samples.append((t0 + t, q1, q2, q1d, q2d, x, y))
        end = stroke[-1]                               # finish exactly on the corner, at rest
        q1, q2 = fk.inverse_kinematics(*end)
        samples.append((t0 + T + DT, q1, q2, 0.0, 0.0, end[0], end[1]))
        t0 += T + 2 * DT
    return np.array(samples), used


def distance_to_path(xy, points):
    """Shortest distance (mm) from point xy to the polyline 'points' (for measuring how well a path was drawn).
    Nearest-point ("shape") error: NOT the lecture's definition, which compares with the TRUE value at the same
    moment; see time_matched_errors() for that. Both are reported."""
    p, best = np.asarray(xy, float), np.inf
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        ab = b - a
        t = 0.0 if not ab.any() else np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


# ---------------------------------------------------------------------------------------------------------------
# Performance evaluation   [L8.2 "Evaluating performance of your robot", L2.1 / L2.2 sensor properties]
# ---------------------------------------------------------------------------------------------------------------
def time_matched_errors(t_meas, xy_meas, samples):
    """[L8.2 absolute error e_abs = x_measured - x_true] For every measured pencil position at time t, the TRUE value
    is where the plan says the pencil should be at that same t (samples from time_path, columns t, ..., x, y; linear
    interpolation between samples). Returns an (N, 2) array of (ex, ey) in mm. Lag behind the plan counts as error
    here, unlike distance_to_path()."""
    t_meas = np.asarray(t_meas, dtype=float)
    xy_meas = np.asarray(xy_meas, dtype=float)
    tt = np.clip(t_meas, samples[0, 0], samples[-1, 0])
    px = np.interp(tt, samples[:, 0], samples[:, 5])
    py = np.interp(tt, samples[:, 0], samples[:, 6])
    return xy_meas - np.column_stack([px, py])


def error_stats(errors):
    """[L8.2, L2.2] Numbers for a set of errors (1-D values, or (N, 2) x/y errors -> their lengths):
       accuracy  = mean of the error (systematic part; can be corrected by calibration)
       precision = standard deviation sigma of the error (random part, noise)
       rmse      = sqrt(mean(e^2))   (combines both:  rmse^2 = mean^2 + sigma^2 for 1-D errors)
       max       = largest |error|"""
    e = np.asarray(errors, dtype=float)
    if e.ndim == 2:
        e = np.hypot(e[:, 0], e[:, 1])
    if e.size == 0:
        return None
    return {"mean": float(np.mean(e)), "std": float(np.std(e)), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "max": float(np.max(np.abs(e))), "n": int(e.size)}


def repeatability(points):
    """[L2.1 / L8.2 precision] Repeated attempts to reach the SAME target: (mean point, sigma in mm = spread of the
    points around their mean, radial). Small sigma = precise, even if the mean is far from the target (inaccurate)."""
    p = np.asarray(points, dtype=float)
    centre = p.mean(axis=0)
    return tuple(centre), float(np.sqrt(np.mean(np.sum((p - centre) ** 2, axis=1))))


def moving_average(x, n=5):
    """[L8.2 moving-average filter] mean of the last n samples (same length as x; the first samples use fewer)."""
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        k = max(0, i + 1 - n)
        out[i] = (c[i + 1] - c[k]) / (i + 1 - k)
    return out


def parse_points(text):
    """Mode 4: 'x, y' pairs, one per line (or separated by ';'). Returns a list of (x, y) or raises ValueError."""
    pts = []
    for chunk in text.replace(";", "\n").splitlines():
        chunk = chunk.strip()
        if not chunk:
            continue
        x, y = (float(v) for v in chunk.replace(" ", ",").split(",") if v != "")
        pts.append((x, y))
    if len(pts) < 1:
        raise ValueError("enter at least one 'x, y' point")
    return pts


if __name__ == "__main__":        # quick self-test: every shape inside the 78 mm square is reachable and timed
    c = (96.9, 0.0)
    for name, pts in (("line", line((60, -30), (130, 30))), ("square 78", square(c, 78)),
                      ("diamond 70", diamond(c, 70)), ("star R35", star(c, 35)), ("circle R35", circle(c, 35))):
        bad = check_path(pts)
        if bad:
            print(f"{name:11s}: NOT reachable at ({bad[0]:.1f}, {bad[1]:.1f}): {bad[2]}")
            continue
        smp, used = time_path(pts, speed=15)
        print(f"{name:11s}: {len(split_at_corners(pts))} strokes, {smp[-1, 0]:5.1f} s, speeds used "
              f"{min(used):.1f}-{max(used):.1f} mm/s, joint 2 speed up to {np.abs(smp[:, 4]).max():.0f} worm deg/s")
        for prof in ("cubic", "quintic"):
            smp2, _ = time_path(pts, speed=15, profile=prof)
            print(f"{'':11s}  [L8.2] {prof:7s} profile: {smp2[-1, 0]:5.1f} s")
    # [L8.2] validation metrics on a made-up "measurement": the plan delayed by 40 ms plus 0.2 mm noise
    smp, _ = time_path(square(c, 78), speed=15)
    rng = np.random.default_rng(0)
    t = smp[:, 0]
    meas = np.column_stack([np.interp(t - 0.04, t, smp[:, 5]), np.interp(t - 0.04, t, smp[:, 6])])
    meas += rng.normal(0, 0.2, meas.shape)
    tm = error_stats(time_matched_errors(t, meas, smp))
    nn = error_stats([distance_to_path(p, square(c, 78)) for p in meas])
    print(f"[L8.2] test: time-matched RMSE {tm['rmse']:.2f} mm (mean {tm['mean']:.2f}, sigma {tm['std']:.2f}) vs "
          f"nearest-point RMSE {nn['rmse']:.2f} mm: the 40 ms lag shows only in the time-matched error")
