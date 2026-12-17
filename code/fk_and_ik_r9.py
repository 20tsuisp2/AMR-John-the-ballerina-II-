"""
Forward kinematics with homogeneous transformations + the workspace plot.
Run this file to see the workspace and the self-checks:  python fk_and_ik_r9.py      (all angles are in DEGREES)
Robot's movement:
  joint 1 = EMG30     turns the WHOLE mechanism about the base axis                  -> angle t1
  joint 2 = N20+worm  turns one of two meshed gears at the base. Each gear carries a link, the two
                      links meet at the pencil (a five-bar linkage). Meshed gears turn opposite ways by
                      equal amounts, so the pencil moves STRAIGHT in and out along the centre line:
                      only its reach r changes (55 mm in; 143 mm out).
So the pencil is at polar coordinates (r, t1), and the transformation is simply
      T = Rot_z(t1) . Trans_x(r)          with   r = reach(gear angle psi),  psi = f(worm angle)

INVERSE kinematics (pencil x, y  ->  the two motor targets) is the same chain run backwards:
      (x, y) --polar--> (r, t1) --cosine rule--> psi --x WORM_REDUCTION--> worm angle      see inverse_kinematics()

Lecture links (the lecture each piece comes from):
  [L3.1]  gear ratio GR = n_out / n_in = w_in / w_out  -> WORM_REDUCTION (worm turns per gear turn)
  [L5.1]  homogeneous transformations  A = [[R, t], [0, 1]],  T_n^0 = A_1^0 A_2^1 ...   -> rot_z, trans_x, forward_kinematics
  [L5.1 + Spong notes]  Denavit-Hartenberg table (r_i, alpha_i, d_i, theta_i) and the D-H matrix  -> DH_TABLE, dh_matrix,
          forward_kinematics_dh  (same pencil position as forward_kinematics)
  [Parallel robots 1-3]  five-bar = closed chain, loop-closure equation, working modes  -> loop_closure_error
  [L6.1 / Lab 6.2]  analytical IK: atan2 + law of cosines, admissible solutions, FK(IK(p)) = p validation
  [L7.1 / Lab 7.2]  Jacobian J = df/dq, velocity kinematics x' = J q', differential (iterative) IK
          q(t+1) = q(t) + J^-1 dx  -> jacobian, joint_speeds, inverse_kinematics_differential
  [L7.1]  singularity analysis det J = 0  -> jacobian_det
  [Lab 7.3]  error clamping, damped least squares, Jacobian transpose, SVD, manipulability mu = sqrt(det(J J^T))
          -> inverse_kinematics_differential(method=...), manipulability, velocity_ellipse
  [Parallel robots 1]  conditioning index  kappa = sigma_min / sigma_max  (1 = isotropic, 0 = singular) -> condition_index

JOINT 2 CALIBRATION. The real pencil does not move exactly as far per worm degree as the geometry predicts, so the
square calibration (calibration_r11.py) measures joint 2 and corrects the model with two numbers:
    psi = HOME_PSI + WORM_SIGN * (CAL_SCALE * worm + CAL_OFFSET) / WORM_REDUCTION
  CAL_SCALE  = real gear movement per encoder worm degree, relative to the model (1 = model)
  CAL_OFFSET = worm degrees between the model's zero (mid-stroke) and the encoder zero (wherever "Z" was pressed)
Both are fitted from the 78 mm square and set with set_calibration(), together with the joint 2 limits
(WORM_MIN / WORM_MAX, and so REACH_MIN / REACH_MAX). Before calibration CAL_SCALE = 1, CAL_OFFSET = 0 and the gear
angle is clipped to PSI_CLIP_DEFAULT; after it, to PSI_CLIP_CAL (straight links .. just short of the fold-over).
paths_v5.py, accuracy_v5.py and the GUI all use this module, so they follow the calibration at once.
"""
import numpy as np

# ---- Robot geometry
LINK = 74.0                          # mm: length of each link
HALF_GAP = 7.5                       # mm: each geared pivot is this far from the centre line (15 mm apart)
ALPHA_OUT, ALPHA_IN = 12.0, 60.09    # jx = 7.5 + 74*sin(alpha)
SWING = 60.0                         # deg either side of centre (keep = joint 1 lo/hi in pid_control_r9.ino)
WORM_REDUCTION = 15.0                # worm turns per gear turn = teeth on the gear the worm drives   <- COUNT
                                     # [L3.1] gear ratio GR = n_out/n_in = w_in/w_out = 15/1: the gear turns 15x slower
                                     # (and with 15x more torque, minus worm friction) than the worm
WORM_SIGN = -1                       # direction of joint 2: -1 = POSITIVE worm angle moves the pencil OUT (measured on the
                                     # robot, 28/11), +1 = positive moves it IN. Flip this, not the wiring, if it is wrong.


# ---- Rotation and Translation matrices -----------   [L5.1] pure rotation Rot_z(theta) and pure translation Trans_x(d)
def rot_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def trans_x(d):
    return np.array([[1, 0, 0, d], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


# ---- Joint 2: worm angle -> gear angle -> pencil reach -------------------------------------------------
def reach(psi):
    """Pencil distance from the base axis when each link is turned psi degrees from the centre line.
    Elbow = (L cos psi, g + L sin psi); the pencil is on the axis, a distance L from the elbow."""
    p = np.radians(psi)
    return LINK * np.cos(p) + np.sqrt(LINK ** 2 - (HALF_GAP + LINK * np.sin(p)) ** 2)


def loop_closure_error(psi, r):
    """[Parallel robots 2] The five-bar is a CLOSED chain, so it must satisfy a vector LOOP-CLOSURE equation:
       going base -> pivot A -> elbow E -> pencil P must land on the same P as the other chain. With the symmetric
       chains, this is   |P - E| = L   with  A = (0, g),  E = A + L (cos psi, sin psi),  P = (r, 0).
    Returns |P - E| - L (mm): 0 when the pencil at reach r is consistent with gear angle psi. reach() is the
    closed-form solution of this equation for r, reach_to_psi() the closed-form solution for psi."""
    p = np.radians(psi)
    ex, ey = LINK * np.cos(p), HALF_GAP + LINK * np.sin(p)
    return float(np.hypot(r - ex, ey) - LINK)


def psi_for_reach(r):
    """Inverse of reach(): the gear angle that puts the pencil at reach r (bisection; reach falls as psi rises).
    NOT a lecture method (numerical root finding): kept only as an independent cross-check of reach_to_psi()."""
    lo, hi = ALPHA_OUT, ALPHA_IN
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if reach(mid) > r else (lo, mid)
    return (lo + hi) / 2



                     
PSI_OUT, PSI_IN = ALPHA_OUT, ALPHA_IN            # angle fully out/in
REACH_OUT, REACH_IN = reach(PSI_OUT), reach(PSI_IN)    # mm: pencil reach max, min
WORM_TRAVEL = (PSI_IN - PSI_OUT) * WORM_REDUCTION      # worm degrees from fully out to fully in (geometry, ~721)

# Worm angle is measured from the HOME pose = where the pencil is when the Arduino resets / you press "Zero position".
# HOME is MID-STROKE, so the worm can turn both ways (which way is "out" is set by WORM_SIGN below).
HOME_PSI = (PSI_OUT + PSI_IN) / 2                      # gear angle at worm = 0 (about 36 deg -> pencil reach about 113 mm)
WORM_MAX = 355.0                                       # worm degrees allowed each side of home.
WORM_MIN = -WORM_MAX                                   #   KEEP = -lo / hi of joint2 in pid_control.ino
assert (PSI_OUT - HOME_PSI) * WORM_REDUCTION <= WORM_MIN and WORM_MAX <= (PSI_IN - HOME_PSI) * WORM_REDUCTION, \
    "worm limits go past the geometry (psi_out..psi_in)"
# (To go back to "0 = pencil fully out, + only":  HOME_PSI = PSI_OUT, WORM_MIN = 0, WORM_MAX = 715, joint2 lo/hi = 0/715.)
 

# ---- Joint 2 calibration (see the top of this file). Defaults = the uncalibrated model. ----
CAL_SCALE = 1.0                                        # real / model gear movement per worm degree
CAL_OFFSET = 0.0                                       # worm deg: model mid-stroke -> encoder zero
PSI_CLIP_DEFAULT = (PSI_OUT, PSI_IN)                   # uncalibrated clip (12 .. 60.09 deg)
PSI_CLIP_CAL = (-5.0, 63.5)                            # after calibration: straight links (~-5.8) .. fold-over (~64)
PSI_CLIP = PSI_CLIP_DEFAULT
WORM_LIMITS_DEFAULT = (WORM_MIN, WORM_MAX)             # (-355, 355) = pid_control lo/hi at power-up


def worm_to_psi(worm_deg):
    """0 worm degrees = HOME (mid-stroke, the power-up / Zero pose). With WORM_SIGN = -1: positive worm = pencil goes OUT.
    Clipped to where the geometry exists; the real mechanism stops earlier.
    worm_deg is first corrected by the calibration (CAL_SCALE, CAL_OFFSET; 1 and 0 = the uncalibrated model)."""
    return float(np.clip(HOME_PSI + WORM_SIGN * (CAL_SCALE * worm_deg + CAL_OFFSET) / WORM_REDUCTION, *PSI_CLIP))


def pencil_reach(worm_deg):
    return float(reach(worm_to_psi(worm_deg)))


REACH_MIN, REACH_MAX = sorted((pencil_reach(WORM_MIN), pencil_reach(WORM_MAX)))   # reach allowed by the worm limits (mm)


def set_calibration(scale, offset, worm_min, worm_max):
    """Use a fitted joint 2 calibration (calibration_r11.fit_joint2) and new joint 2 limits (worm deg, encoder).
    Every function here (FK, IK, Jacobian, workspace) reads these globals when called, so paths_v5 / accuracy_v5 /
    the GUI all follow at once. Keep worm_min / worm_max = joint 2 lo / hi on the Arduino (the GUI sends "L2,lo,hi")."""
    global CAL_SCALE, CAL_OFFSET, PSI_CLIP, WORM_MIN, WORM_MAX, REACH_MIN, REACH_MAX
    CAL_SCALE, CAL_OFFSET, PSI_CLIP = float(scale), float(offset), PSI_CLIP_CAL
    WORM_MIN, WORM_MAX = float(worm_min), float(worm_max)
    REACH_MIN, REACH_MAX = sorted((pencil_reach(WORM_MIN), pencil_reach(WORM_MAX)))


def reset_calibration():
    """Back to the uncalibrated model and limits (after an Arduino restart or a re-zero the calibration is invalid)."""
    global CAL_SCALE, CAL_OFFSET, PSI_CLIP, WORM_MIN, WORM_MAX, REACH_MIN, REACH_MAX
    CAL_SCALE, CAL_OFFSET, PSI_CLIP = 1.0, 0.0, PSI_CLIP_DEFAULT
    WORM_MIN, WORM_MAX = WORM_LIMITS_DEFAULT
    REACH_MIN, REACH_MAX = sorted((pencil_reach(WORM_MIN), pencil_reach(WORM_MAX)))


def is_calibrated():
    return PSI_CLIP is PSI_CLIP_CAL


# ---- INVERSE kinematics: pencil (x, y) -> the two motor targets --------------------------------------------
# Forward chain:  worm angle -> psi -> r -> (x, y).   Inverse chain = the same steps backwards.
#
# STEP 1  (x, y) -> (r, t1).  Forward was  x = r cos(t1), y = r sin(t1),  so
#             r = sqrt(x^2 + y^2)          t1 = atan2(y, x)
#         (atan2, not atan(y/x): it gets the quadrant right and does not divide by zero.)
#
# STEP 2  r -> psi.  Look at the triangle  pivot A = (0, g),  elbow E,  pencil P = (r, 0):
#             |A E| = L (link),  |E P| = L (link)   ->  isosceles triangle
#             |A P| = d = sqrt(r^2 + g^2)           (g = HALF_GAP)
#         [L6.1] LAW OF COSINES for the angle at A (sides a = |AE| = L, b = |AP| = d, opposite side c = |EP| = L):
#             cos(angle A) = (a^2 + b^2 - c^2) / (2 a b) = (L^2 + d^2 - L^2) / (2 L d) = d / (2L)
#         (same as dropping the height from E: two right-angled triangles with hypotenuse L and base d/2),
#         so the angle at A between A P and A E is   acos(d / 2L).
#         Direction of A P (seen from A) is  -atan2(g, r)  (it points down-right).  Direction of A E is psi.  So
#             psi = acos(d / 2L) - atan2(g, r)            <- same idea as the cosine-rule formula in Lab 6.2
#         acos gives +-: the "-" root puts the elbow on the other side (the link folded inwards); the gears cannot
#         do that, so only the "+" root is physical (a general five-bar has 4 working modes, ours has 1).
#         [L6.1, Lab 6.2, Parallel robots 1: "four solutions exist / four working modes"; we keep the "+" (elbows-out)
#         mode because the meshed gears force both elbows to mirror each other.]
#
# STEP 3  psi -> worm angle.  Forward was  psi = HOME_PSI + WORM_SIGN * worm / WORM_REDUCTION, so
#             worm = WORM_SIGN * (psi - HOME_PSI) * WORM_REDUCTION   (WORM_SIGN = -1 on our robot: + worm = pencil out)
#
# Reachable if:  d <= 2L (acos exists),  worm in [WORM_MIN, WORM_MAX],  |t1| <= SWING.
def reach_to_psi(r):
    """Gear angle psi (deg) that puts the pencil at reach r (mm): STEP 2 above."""
    d = np.hypot(r, HALF_GAP)
    if d > 2 * LINK:
        raise ValueError(f"reach {r:.1f} mm is too far: the two links cannot stretch that far")
    return float(np.degrees(np.arccos(d / (2 * LINK)) - np.arctan2(HALF_GAP, r)))


def psi_to_worm(psi):
    """STEP 3: gear angle -> worm-shaft angle (0 = HOME, mid-stroke).
    Inverse of the calibrated worm_to_psi (CAL_SCALE = 1, CAL_OFFSET = 0 -> the plain geometry)."""
    return (WORM_SIGN * (psi - HOME_PSI) * WORM_REDUCTION - CAL_OFFSET) / CAL_SCALE


def inverse_kinematics(x, y):
    """Pencil position (x, y) in mm  ->  (t1, worm): joint-1 angle and worm angle in degrees.
    Raises ValueError (with the reason) if the point cannot be reached."""
    r = float(np.hypot(x, y))                                  # STEP 1
    t1 = float(np.degrees(np.arctan2(y, x)))
    if abs(t1) > SWING + 1e-6:
        raise ValueError(f"angle {t1:.1f} deg is outside the swing of +-{SWING:g} deg")
    r_min, r_max = REACH_MIN, REACH_MAX                         # reach range allowed by the worm limits
    if not r_min - 1e-6 <= r <= r_max + 1e-6:
        raise ValueError(f"radius {r:.1f} mm is outside the reach {r_min:.1f}..{r_max:.1f} mm")
    worm = psi_to_worm(reach_to_psi(r))                        # STEPS 2 and 3
    return t1, float(np.clip(worm, WORM_MIN, WORM_MAX))        # clip only removes rounding error (~1e-12)


# ---- Forward kinematics --------------------------------------------------------------------------------
def forward_kinematics(t1, worm_deg):
    """[L5.1] 4x4 homogeneous transformation from the base frame to the pencil, as a chain of a rotation and a
    translation: turn by t1, then go r along the new x axis.   T = Rot_z(t1) Trans_x(r)."""
    return rot_z(t1) @ trans_x(pencil_reach(worm_deg))


# ---- Denavit-Hartenberg form of the same forward kinematics   [L5.1 "D-H convention", Spong notes] ----------------
# D-H applies to OPEN chains. The five-bar loop is closed, but the gears make it act like ONE in/out joint, so the
# pencil sees an open R-P chain: a revolute joint (joint 1) and an equivalent PRISMATIC joint along the reach (joint 2,
# moved through the five-bar: d2 = r(worm)). All joint axes are z axes, as the D-H rules require:
#     z0 = base axis (joint 1 turns about it);  z1 = along the pencil's reach (the "prismatic" axis of joint 2).
#
#     frame |  r_i  | alpha_i | d_i          | theta_i
#     ------+-------+---------+--------------+----------------
#       1   |   0   |  +90 deg|  0           | q1 + 90 deg      (revolute: theta_1 is the variable)
#       2   |   0   |    0    |  r(q2)       | 0                (prismatic: d_2 is the variable, r = pencil_reach)
#
# A_i = Rot_z(theta_i) Trans_z(d_i) Trans_x(r_i) Rot_x(alpha_i)   (the lecture's D-H matrix)
# T_2^0 = A_1^0 A_2^1  -> its last column is (r cos q1, r sin q1, 0): the same pencil position as forward_kinematics.
# (The end frame's AXES differ from Rot_z(t1) Trans_x(r) because D-H makes z point along the prismatic axis; only the
# pencil position is used anywhere in the code.)
def dh_matrix(r, alpha_deg, d, theta_deg):
    """[L5.1] D-H homogeneous transformation A_i^(i-1) from the four D-H parameters (lecture notation r, alpha, d, theta)."""
    ct, st = np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg))
    ca, sa = np.cos(np.radians(alpha_deg)), np.sin(np.radians(alpha_deg))
    return np.array([[ct, -st * ca, st * sa, r * ct],
                     [st, ct * ca, -ct * sa, r * st],
                     [0.0, sa, ca, d],
                     [0.0, 0.0, 0.0, 1.0]])


def dh_table(t1, worm_deg):
    """The D-H table above for the current joint values: rows of (r_i, alpha_i (deg), d_i, theta_i (deg))."""
    return [(0.0, 90.0, 0.0, t1 + 90.0),
            (0.0, 0.0, pencil_reach(worm_deg), 0.0)]


def forward_kinematics_dh(t1, worm_deg):
    """[L5.1] T_n^0 = A_1^0 A_2^1 ... built from the D-H table."""
    T = np.eye(4)
    for row in dh_table(t1, worm_deg):
        T = T @ dh_matrix(*row)
    return T


def tool_xy(t1, worm_deg):
    """Pencil position: the translation part (last column) of T."""
    T = forward_kinematics(t1, worm_deg)
    return T[0, 3], T[1, 3]


def five_bar_points(t1, worm_deg):
    """For drawing: ([pivot, elbow, pencil, elbow, pivot] as an (5, 2) array, pencil (x, y)), turned by t1."""
    psi = np.radians(worm_to_psi(worm_deg))
    r = pencil_reach(worm_deg)
    ex, ey = LINK * np.cos(psi), HALF_GAP + LINK * np.sin(psi)
    pts = np.array([[0, HALF_GAP], [ex, ey], [r, 0], [ex, -ey], [0, -HALF_GAP]], dtype=float)
    R = rot_z(t1)[:2, :2]
    pts = pts @ R.T
    return pts, pts[2]


def workspace_points(step=2):
    """Pencil positions for every joint-1 angle in the swing and every reach: an array of shape (N, 2)."""
    pts = []
    for t1 in np.arange(-SWING, SWING + 1, step):
        for w in np.linspace(WORM_MIN, WORM_MAX, 30):
            pts.append(tool_xy(t1, w))
    return np.array(pts)


# ---- DIFFERENTIAL kinematics: joint speeds <-> pencil velocity (the Jacobian)   [L7.1, Lab 7.2] ---------------
# Forward kinematics:  x = r(q2) cos q1,   y = r(q2) sin q1        q1 = joint 1 (deg), q2 = worm angle (deg)
# Differentiate in time (chain rule):  [x', y'] = J [q1', q2']  with
#     J = [[ -r sin q1 * k ,  cos q1 * r' ],          k  = pi/180   (deg -> rad, so J is in mm per deg)
#          [  r cos q1 * k ,  sin q1 * r' ]]          r' = dr/dq2 = dr/dpsi * k / WORM_REDUCTION   (mm per worm deg)
# and, from reach(psi) = L cos psi + sqrt(L^2 - h^2),  h = g + L sin psi:
#     dr/dpsi = -L sin psi - h L cos psi / sqrt(L^2 - h^2)          (mm per rad)
# det J = -k r r'   ->  singular only if r = 0 (pencil on the base axis) or r' = 0 (max reach) or r' -> inf (fold-over,
# psi ~ 64 deg). None of these are inside the workspace (r 57..143 mm, psi 12..60 deg), so the plain inverse is safe.
# Inverse, written with the RADIAL and TANGENTIAL parts of the pencil velocity:
#     v_rad = x' cos q1 + y' sin q1      v_tan = -x' sin q1 + y' cos q1
#     q1' = v_tan / (k r)                q2' = v_rad / r'
K_RAD = np.pi / 180.0


def dreach_dpsi(psi):
    """d(reach)/d(psi) in mm per RADIAN, at gear angle psi (deg). Negative: turning the gears further pulls the pencil in."""
    p = np.radians(psi)
    h = HALF_GAP + LINK * np.sin(p)
    return -LINK * np.sin(p) - h * LINK * np.cos(p) / np.sqrt(LINK ** 2 - h ** 2)


def dreach_dworm(worm_deg):
    """r' = d(reach)/d(worm angle) in mm per worm DEGREE."""
    return WORM_SIGN * dreach_dpsi(worm_to_psi(worm_deg)) * K_RAD * CAL_SCALE / WORM_REDUCTION


def jacobian(t1, worm_deg):
    """[L7.1 / Lab 7.2] 2x2 analytical Jacobian J = d(x, y)/d(q1, q2) (mm per deg): pencil velocity x' = J q'."""
    c, s = np.cos(np.radians(t1)), np.sin(np.radians(t1))
    r, dr = pencil_reach(worm_deg), dreach_dworm(worm_deg)
    return np.array([[-r * s * K_RAD, c * dr],
                     [r * c * K_RAD, s * dr]])


def pencil_velocity(t1, worm_deg, t1_dot, worm_dot):
    """Forward differential kinematics: joint speeds (deg/s, worm deg/s) -> pencil velocity (mm/s)."""
    return jacobian(t1, worm_deg) @ np.array([t1_dot, worm_dot])


def joint_speeds(t1, worm_deg, vx, vy):
    """[L7.1] INVERSE differential kinematics q' = J^-1 x' (solved in closed form): pencil velocity (vx, vy) in mm/s -> (t1', worm') in deg/s and worm deg/s.
    Joint 1 makes the sideways (tangential) part, joint 2 the in/out (radial) part."""
    c, s = np.cos(np.radians(t1)), np.sin(np.radians(t1))
    v_rad, v_tan = vx * c + vy * s, -vx * s + vy * c
    return v_tan / (K_RAD * pencil_reach(worm_deg)), v_rad / dreach_dworm(worm_deg)


def jacobian_det(t1, worm_deg):
    """[L7.1 singularity analysis] det J = -k r r'. The robot is singular (loses a direction of motion) where it is 0."""
    return float(np.linalg.det(jacobian(t1, worm_deg)))


def manipulability(t1, worm_deg):
    """[L7.1 slide 'Manipulability', Lab 7.3]  mu = sqrt(det(J J^T)). 0 at a singularity; larger = the pencil can move
    more easily in every direction. Units here: mm^2 per (deg x worm deg), because the two joints have different units
    (compare values at different poses of THIS robot, not with other robots)."""
    J = jacobian(t1, worm_deg)
    return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))


def velocity_ellipse(t1, worm_deg, joint_speed=(1.0, 1.0)):
    """[Lab 7.3 task 5] SVD of the Jacobian: J W = U Sigma V^T, with W = diag(joint_speed) (pass the joint speed
    limits to get the pencil speeds the motors can actually make). The pencil velocities reachable with joint speeds
    inside the unit circle form an ELLIPSE with semi-axes sigma_1, sigma_2 along the columns of U.
    Returns (sigmas (2,), U (2x2))."""
    U, S, _ = np.linalg.svd(jacobian(t1, worm_deg) @ np.diag(joint_speed))
    return S, U


def condition_index(t1, worm_deg, joint_speed=(120.0, 400.0)):
    """[Parallel robots 1: conditioning index]  kappa = sigma_min / sigma_max of the (speed-scaled) Jacobian.
    1 = the pencil is equally fast in every direction (isotropic), 0 = singular. Scaled by the joint speed limits so the
    two joints' different units do not distort it."""
    S, _ = velocity_ellipse(t1, worm_deg, joint_speed)
    return float(S[-1] / S[0])


def inverse_kinematics_differential(x, y, q0=(0.0, 0.0), method="inverse", d_max=5.0, damping=0.1, gain=1e-4,
                                    tol=1e-3, max_iter=500):
    """[L7.1 / Lab 7.2 / Lab 7.3] DIFFERENTIAL (iterative) inverse kinematics, the lecture's alternative to the
    analytical solution. Starting from the initial guess q0, repeat:
        dx = x_d - f(q)                                  task-space error (mm)
        clamp: if |dx| > d_max, dx = d_max dx / |dx|     [Lab 7.3 error clamping: J is only valid near q]
        dq = J^-1 dx                     method="inverse"    [Lab 7.2]
        dq = J^T (J J^T + k^2 I)^-1 dx   method="dls"        [Lab 7.3 method 1, damped least squares, k = damping]
        dq = K J^T dx                    method="transpose"  [Lab 7.3 method 2, K = gain]
        q(t+1) = q(t) + dq
    until |dx| < tol (mm). Returns (t1, worm, iterations, final error mm). Used here only to CROSS-CHECK the analytical
    inverse_kinematics() (they must agree); the robot itself uses the analytical one (exact and faster, [L6.1])."""
    xd = np.array([x, y], dtype=float)
    q = np.array(q0, dtype=float)
    err = np.inf
    for it in range(1, max_iter + 1):
        dx = xd - np.array(tool_xy(*q))
        err = float(np.linalg.norm(dx))
        if err < tol:
            return float(q[0]), float(q[1]), it - 1, err
        if err > d_max:
            dx = d_max * dx / err
        J = jacobian(*q)
        if method == "inverse":
            dq = np.linalg.solve(J, dx)
        elif method == "dls":
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(2), dx)
        elif method == "transpose":
            dq = gain * (J.T @ dx) / (K_RAD ** 2)          # K_RAD^2 only makes the gain unit-friendly (deg vs rad)
        else:
            raise ValueError("method must be 'inverse', 'dls' or 'transpose'")
        q = q + dq
        q[0] = float(np.clip(q[0], -SWING, SWING))
        q[1] = float(np.clip(q[1], WORM_MIN, WORM_MAX))
    return float(q[0]), float(q[1]), max_iter, err


def speed_scale(t1, worm_deg, vx, vy, vmax=(120.0, 400.0)):
    """Largest factor (<= 1) by which the pencil velocity must be scaled so that neither joint exceeds its speed
    limit (vmax = joint speed caps in pid_control.ino). 1.0 = the requested speed is possible here."""
    q_dot = np.abs(joint_speeds(t1, worm_deg, vx, vy))
    return float(min(1.0, *(vm / qd for vm, qd in zip(vmax, q_dot) if qd > 1e-12)))


# ---- The lab's generic 2-link function, kept for reference (NOT our robot) -------------------------------
def forward_kinematics_2R(r1, r2, t1, t2):
    """Lab 5.2: two rotating links. A1 = Rot_z(t1) Trans_x(r1), A2 = Rot_z(t2) Trans_x(r2), T = A1 A2."""
    return rot_z(t1) @ trans_x(r1) @ rot_z(t2) @ trans_x(r2)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    np.set_printoptions(precision=2, suppress=True)
    print("T for t1 = 30 deg, pencil at HOME (worm 0, mid-stroke):\n", forward_kinematics(30, 0))
    print(f"hand check  x = r cos(t1) = {pencil_reach(0) * np.cos(np.radians(30)):.2f}   y = r sin(t1) = {pencil_reach(0) * np.sin(np.radians(30)):.2f}")
    print(f"gear angle: {PSI_OUT:.1f} deg (out) to {PSI_IN:.1f} deg (in), home {HOME_PSI:.1f} deg  ->  worm limits {WORM_MIN:.0f}..{WORM_MAX:.0f} deg")
    print(f"reach: {REACH_MIN:.1f} .. {pencil_reach(0):.1f} (home) .. {REACH_MAX:.1f} mm;  worm {WORM_MAX:.0f} -> {pencil_reach(WORM_MAX):.1f} mm")

    # Inverse kinematics check: forward(inverse(p)) must give p back. Three independent checks.
    worst = 0.0
    for x, y in [(100, 0), (80, 40), (120, -60), (70, 30), (60, 0), (140, 10)]:
        t1, worm = inverse_kinematics(x, y)
        worst = max(worst, float(np.hypot(*np.subtract(tool_xy(t1, worm), (x, y)))))
        print(f"IK({x:4.0f},{y:4.0f}) -> t1 = {t1:7.2f} deg, worm = {worm:7.1f} deg")
    print(f"round trip FK(IK(p)) worst error: {worst:.2e} mm")
    r = 100.0
    print(f"closed form psi = {reach_to_psi(r):.6f}   bisection psi = {psi_for_reach(r):.6f}   (should agree)")

    # Differential kinematics check: the Jacobian must match a numerical derivative of the forward kinematics
    t1, worm, h = 20.0, 100.0, 1e-4
    J_num = np.column_stack([(np.subtract(tool_xy(t1 + h, worm), tool_xy(t1 - h, worm))) / (2 * h),
                             (np.subtract(tool_xy(t1, worm + h), tool_xy(t1, worm - h))) / (2 * h)])
    print("Jacobian at t1 = 20, worm = 100:\n", jacobian(t1, worm), "\n numerical:\n", J_num)

    # ---- lecture methods: each must give the SAME answers as the analytical maths above ----
    worst_dh = max(float(np.hypot(*(forward_kinematics_dh(a, w)[:2, 3] - np.array(tool_xy(a, w)))))
                   for a in np.linspace(-SWING, SWING, 9) for w in np.linspace(WORM_MIN, WORM_MAX, 9))
    print(f"[L5.1] D-H table at t1 = 30, worm = 0: {dh_table(30, 0)}  ->  D-H vs Rot_z Trans_x worst: {worst_dh:.1e} mm")
    print(f"[Parallel robots 2] loop-closure error at worm = 100: "
          f"{loop_closure_error(worm_to_psi(100), pencil_reach(100)):.1e} mm")
    for m in ("inverse", "dls", "transpose"):
        a, w, n, e = inverse_kinematics_differential(120, -30, method=m, max_iter=5000)
        a0, w0 = inverse_kinematics(120, -30)
        print(f"[Lab 7.2/7.3] differential IK ({m:9s}) of (120, -30): t1 = {a:7.3f}, worm = {w:7.2f} in {n:4d} "
              f"iterations  vs analytical t1 = {a0:7.3f}, worm = {w0:7.2f}")
    for w in (WORM_MIN, 0.0, WORM_MAX):
        print(f"[L7.1/Lab 7.3] worm {w:6.0f}: reach {pencil_reach(w):5.1f} mm, det J = {jacobian_det(0, w):8.4f}, "
              f"manipulability mu = {manipulability(0, w):.4f}, condition index kappa = {condition_index(0, w):.3f}")
    q_dot = joint_speeds(t1, worm, 10.0, 0.0)
    print(f"pencil 10 mm/s along x needs t1' = {q_dot[0]:.2f} deg/s, worm' = {q_dot[1]:.1f} worm deg/s "
          f"-> check J q' = {pencil_velocity(t1, worm, *q_dot)}")

    # ---- with a calibration set, FK(IK(p)) and the Jacobian must still be exact ----
    set_calibration(0.82, -135.0, -380.0, 560.0)
    worst = max(float(np.hypot(*np.subtract(tool_xy(*inverse_kinematics(x, y)), (x, y))))
                for x, y in [(60, 0), (90, 30), (120, -20), (70, 35)])
    J_num = np.column_stack([(np.subtract(tool_xy(5 + h, 100), tool_xy(5 - h, 100))) / (2 * h),
                             (np.subtract(tool_xy(5, 100 + h), tool_xy(5, 100 - h))) / (2 * h)])
    print(f"[calibrated] reach {REACH_MIN:.1f}..{REACH_MAX:.1f} mm, FK(IK(p)) worst {worst:.1e} mm, "
          f"Jacobian error {float(np.abs(jacobian(5, 100) - J_num).max()):.1e}")
    reset_calibration()

    pts = workspace_points()
    plt.scatter(pts[:, 0], pts[:, 1], s=3, c="0.8")
    for t1, w, c in ((-30, WORM_MIN, "b"), (25, WORM_MAX, "r")):
        shape, tool = five_bar_points(t1, w)
        plt.plot(shape[:, 0], shape[:, 1], c + "-o", lw=2)
    plt.axis("equal"); plt.grid(True)
    plt.xlabel("x (mm)"); plt.ylabel("y (mm)"); plt.title(f"Workspace: pencil reach {REACH_MIN:.0f}-{REACH_MAX:.0f} mm, swing +/-{SWING:g} deg")
    plt.show()
