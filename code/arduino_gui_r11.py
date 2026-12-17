"""
GUI for the 2-joint drawing robot (John the Ballerina II). Needs pid_control_r9.ino on the Arduino, and
fk_and_ik_r9.py, paths_v5.py, accuracy_v5.py and calibration_r11.py in the same folder as this file.

Run:      python arduino_gui_r11.py --port <your port>
Requires: pip install pyserial matplotlib numpy

TABS
  - Calibrate (calibration_r11.py, opens first): drag the 78 mm square on the workspace plot to where the paper is,
    record Point 0 (the reference start pose: joint 1 straight ahead, worm at its mid-stroke mark; the encoders are
    zeroed there), then the four corners P1..P4 and the centre P5. Joint 2's scale and offset are fitted to the
    square, Point 5 becomes HOME, and both joints' limits are centred on home and sent to the Arduino.
  - Control: joint targets in degrees ("Go to", or relative "Jog -/+"), or a pencil position (x, y) in mm: the RED
    DOT previews where the pencil will go (inverse kinematics), "Confirm & move" sends it. Shows the target /
    measured / error table, the manipulability mu = sqrt(det(J J^T)) and the conditioning index kappa [L7.1, Lab 7.3].
  - Tune: PID gains, open-loop MOTOR TEST at a fixed PWM -> speed constant K, time constant tau, the motor transfer
    function G_m(s) = K / (s (tau s + 1)) and suggested PID gains [L4]; feedforward, stick-slip (dither, boost) and
    backlash compensation settings.
  - Draw (paths_v5.py): 1 point to point, 2 straight line, 3 shapes (square, diamond, star, circle), 4 a sequence of
    points. Preview (red, dotted) -> Run -> Stop. Lines and shapes are drawn at a constant pencil speed with a
    trapezoid, cubic or quintic speed profile [L8.2]: every 20 ms the GUI streams joint angles (IK) and joint speeds
    (differential kinematics). The report gives the path error: nearest-point RMSE and the time-matched accuracy,
    precision and RMSE.
  - Accuracy (accuracy_v5.py): moves along the reach OUT then IN, you type the ruler reading at each point, it reports
    the control, mechanical and total error and the backlash dead band left.

ALWAYS SHOWN
  - toolbar: Go to (0, 0) (smooth move home), STOP, Clear fault, Set as Home position (asks first)
  - live pencil position from home, and a problem box: PROBLEM / WARNING, then what to CHECK, then how to FIX
  - plots: the TIME RESPONSE of both joints (target, smooth reference, measured, against the Arduino's own clock, with
    rise time, overshoot, settling time and steady-state error) and the WORKSPACE (forward kinematics: current arm,
    target arm, preview, measured pencil path, velocity ellipse, the square). "Expand Workspace" and "View Time
    Responses" enlarge one of them.
  - runs: every move, motor test and drawing is a numbered run. "Save runs (CSV)" and "Save run plots" (one PNG per
    run) write them to a runs_YYYYmmdd_HHMMSS folder next to this file.

HOME FRAME: every number you type or read on the Control, Draw and Calibrate tabs and on the workspace plot is
measured FROM HOME (Point 5 after calibration): home is J1 = 0, J2 = 0, (x, y) = (0, 0). x and y keep the ROBOT's
directions (+x = out from the base, +y = sideways). The Arduino's encoder zero is NOT moved: GUI value + home = encoder
angle, so FK / IK are unchanged (to_base / to_home convert).
"""
import argparse
import csv
import os
import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import serial
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.transforms import Affine2D
from matplotlib.ticker import AutoMinorLocator, MaxNLocator   # denser ticks

import fk_and_ik_r9 as fk          # [L5.1, L6.1, L7.1, Lab 7.2/7.3] kinematics + joint 2 calibration
import paths_v5 as paths          # [L8.2] trajectories + performance metrics
from accuracy_v5 import AccuracyTab   # reach accuracy test -> measures the backlash width
from calibration_r11 import CalibrationTab, square_axes, square_rotation_in_frame, plan_corners   # square calibration

RUN_TIME = 3.0          # seconds recorded after each command (longer if the move itself takes longer, see move_time)
VMAX, AMAX = (120.0, 400.0), (600.0, 2000.0)   # = vmax/amax of each joint in pid_control_r9.ino
ELLIPSE_S = 0.1         # s: the velocity ellipse on the workspace plot shows how far the pencil can go in this time
REDRAW_S = 0.1          # redraw the plots at 10 Hz (redrawing for every sample would be too slow)
TRAIL_LEN = 3000        # measured pencil positions kept for the path plot (30 s at 100 Hz)
LIMITS = ((-fk.SWING, fk.SWING), (fk.WORM_MIN, fk.WORM_MAX))   # per joint; must match lo/hi in pid_control_r9.ino
#   These are the power-up values. The calibration changes them with set_joint_limits(), which also sends
#   them to the Arduino ("L1,lo,hi" / "L2,lo,hi"), so the GUI and the Arduino always agree.
UNITS = ("deg", "worm deg")
MIN_TEST_SPEED = (5.0, 20.0)   # unit/s: slower than this in a motor test counts as "did not move"
RESOLUTION = (360 / 360, 360 / 3000)   # one encoder count of each joint (deg) = countsPerRev in pid_control_r9.ino
SQUARE_SIDE = 78.0      # mm: the drawing area the robot must reach (drawn on the workspace plot)
SQUARE_CENTRE = None    # (x, y) in mm, or None = place it automatically where it fits best (on the x axis)
SQUARE_FILE = "square_position.txt"   # where the square was dragged to (robot-base mm), kept for next time
DEFAULT_GAINS = [(4.0, 0.10, 0.20), (26.0, 0.001, 0.002)]     # Kp, Ki, Kd of joint 1 and joint 2 - sent at start-up
DEFAULT_STICK = [(0.0, 100.0), (0.0, 100.0)]  # (dither PWM, boost rate PWM/s) of joint 1 and 2 - sent at start-up.
#   Put your tuned values here to keep them (the Tune tab changes them live, but the Arduino forgets them on reset).
# BACKLASH COMPENSATION of joint 1 and joint 2, sent at start-up ("B1,width,rate")   [not from the lectures]
#   width = dead band (deg, worm deg for joint 2) measured with the Accuracy tab, 0 = OFF
#   rate  = how fast the motor crosses the dead band at a reversal while DRAWING (deg/s; planned moves fold the
#           crossing into their own smooth profile instead). Put the measured width HERE to keep it after a restart.
DEFAULT_BACKLASH = [(13.0, 60.0), (217.0, 300.0)]   # final: joint 1 13 deg at 60 deg/s, joint 2 217 worm deg at 300 worm deg/s
HOME_FILE = "home_position.txt"   # "Set as Home position" saves the home joint angles here (next to this file)
# HOME = the pencil position "Go to (0, 0)" returns to: where the encoders read 0 until the calibration makes Point 5
# (the centre of the square) home. The Arduino's zero is not moved, so FK / IK stay correct.
REDRAW_DRAWING_S = 0.3  # redraw less often while a path is drawn, so the 20 ms stream is not delayed by plotting
NO_DATA_S = 1.0         # no line from the Arduino for this long -> problem
STALL_S = 3.0           # "stuck": the joints have not moved for this long while short of their goal
CLOSE_ENOUGH = (3.0, 8.0)   # stopped this close to the start point -> draw anyway (stiction note)
RUNAWAY = (10.0, 40.0)  # measured this far from the reference -> joint is out of control: STOP
RMSE_WARN_MM = 2.0      # drawing RMSE above this -> warning
FRAME_FOLLOWS_SQUARE = False   # False: GUI x, y parallel to the robot's x, y (origin = home = Point 5).
#   True: after calibration x points to the square's right edge (P1 -> P2) and y to its top edge (P4 -> P1).
RUNS_DIR = os.path.dirname(os.path.abspath(__file__))   # runs_YYYYmmdd_HHMMSS folders are saved next to this file

# ---- pink theme ----
PINK_BG = "#ffe4ef"        # window background
PINK_PANEL = "#fff2f7"     # plot background, text boxes
PINK_BUTTON = "#ffb3d1"
PINK_ACTIVE = "#ff8fbd"
PINK_DARK = "#c2185b"      # separators, accents
INK = "#3b1f2b"            # text


# ----------------------------------------------------------------------------------------------
# Provided by the lecturers ("do not change unless you have a good reason") - serial connection
# ----------------------------------------------------------------------------------------------
class ArduinoCommunication:
    def __init__(self, port="COM4", baudrate=115200, timeout=0.1):
        self.arduino = serial.Serial(port, baudrate, timeout=timeout)
        time.sleep(2)  # Wait for the connection to establish
        self.arduino.reset_input_buffer()

    def send_data(self, data):
        if self.arduino.is_open:
            formatted_data = str(data) + "\n"
            self.arduino.write(formatted_data.encode('utf-8'))
            self.arduino.flush()

    def read_data(self):
        if self.arduino.is_open and self.arduino.in_waiting > 0:
            return self.arduino.readline().decode('utf-8', errors='ignore').strip()
        return None

    def close(self):
        if self.arduino.is_open:
            self.arduino.close()


# ----------------------------------------------------------------------------------------------
# Numbers from recorded data (no GUI code here, so they can be tested on their own)
# ----------------------------------------------------------------------------------------------
def parse_line(data):
    """One line from the Arduino -> dict, or None if it is not a data line.
       Normal line: "ms,angle1,angle2,ref1,ref2,flags"      Minimal line: "angle1,angle2" (no clock, no reference)
       With backlash compensation on: "ms,angle1,angle2,ref1,ref2,flags,off1,off2"
         angle = OUTPUT angle (encoder angle minus the offset), off = offset added to the motor target"""
    try:
        v = [float(x) for x in data.split(",")]
    except ValueError:
        return None
    if len(v) == 8:
        return {"ms": v[0], "angle": v[1:3], "ref": v[3:5], "flags": int(v[5]), "off": v[6:8]}
    if len(v) == 6:
        return {"ms": v[0], "angle": v[1:3], "ref": v[3:5], "flags": int(v[5])}
    if len(v) == 2:
        return {"ms": None, "angle": v, "ref": None, "flags": 0}
    return None


def step_metrics(t, y, y0, target, band=0.02, min_band=0.0):
    """[L4 step response of a second-order system, L8.2 time response]  Numbers describing one step response. t in s, y in deg. None if the step is too small to judge.
       rise      time to go from 10 % to 90 % of the step
       overshoot how far past the target it went, in % of the step
       settling  time after which it stays within +/-2 % of the step around the target
                 (never narrower than min_band = one encoder count: the encoder cannot see finer than that)
       sse       steady-state error: target minus the average of the last 5 samples"""
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    amp = target - y0
    if abs(amp) < 5 or len(t) < 6:
        return None
    s = (y - y0) / amp                                    # 0 at the start position, 1 at the target

    def first_time(level):
        i = np.nonzero(s >= level)[0]
        return t[i[0]] if len(i) else None

    t10, t90 = first_time(0.1), first_time(0.9)
    band = max(band, min_band / abs(amp))
    outside = np.nonzero(np.abs(s - 1) > band)[0]
    if len(outside) == 0:
        settling = 0.0
    elif outside[-1] + 1 < len(t):
        settling = t[outside[-1] + 1]
    else:
        settling = None                                   # never settled inside the recording
    return {"rise": None if t10 is None or t90 is None else t90 - t10,
            "overshoot": max(0.0, (s.max() - 1) * 100),
            "settling": settling,
            "sse": target - float(np.mean(y[-5:]))}


def motor_test_model(t, y, t_end):
    """[DC motor notes: simplified 1st-order motor; L4 open loop]  Open-loop motor test at a fixed PWM -> (speed in
    unit/s, time constant tau in s), or None if it did not move. The line fit is least squares [L2.2 calibration].
    Model: speed rises to w_ss with time constant tau, so after the start the angle approaches the straight line
        y = y0 + w_ss * (t - tau)
    -> fit a line to the second half of the test: its slope is w_ss, and where it crosses y0 gives tau."""
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    during = t <= t_end
    t, y = t[during], y[during]
    if len(t) < 10 or abs(y[-1] - y[0]) < 2:
        return None
    half = t >= t[0] + (t[-1] - t[0]) / 2
    w_ss, c = np.polyfit(t[half], y[half], 1)
    tau = (y[0] - c) / w_ss - t[0]
    return float(w_ss), float(max(tau, 0.0))


def suggest_gains(K, tau, settle=0.4, zeta=1.0):
    """[L4 second-order systems, Lab 4.2 PID]  Starting PID gains from the motor test (pole placement).
    Motor + gearbox:  angle / PWM = K / (s (tau s + 1))      K in (deg/s) per PWM, tau in s
    With u = Kp e + Kd (ref speed - speed) the closed loop is   tau y'' + (1 + K Kd) y' + K Kp y = K Kp r
    Match it to  y'' + 2 zeta wn y' + wn^2 y = wn^2 r  with  wn = 4 / (zeta * settle)   (2 % settling time):
        Kp = tau wn^2 / K          Kd = (2 zeta wn tau - 1) / K   (0 if negative: the motor damps itself enough)
        Ki = Kp wn / 10            (slow integral, a tenth of the loop speed, only removes the last bit of error)"""
    wn = 4.0 / (zeta * settle)
    kp = tau * wn ** 2 / K
    kd = max(0.0, (2 * zeta * wn * tau - 1) / K)
    ki = kp * wn / 10
    return kp, ki, kd


def geometry_reach():
    """The reach the LINKS allow (mm): from just short of the fold-over to straight links (fk.PSI_CLIP_CAL),
    the range the calibration uses. The power-up limits (+-355 worm deg, uncalibrated) only allow 57..142 mm."""
    return tuple(sorted((float(fk.reach(fk.PSI_CLIP_CAL[1])), float(fk.reach(fk.PSI_CLIP_CAL[0])))))


def square_fits(cx, cy, side, n=41):
    """True if EVERY point of the side x side square centred at (cx, cy) is reachable (n x n grid, edges included).
    The workspace is not convex (inner arc), so checking the corners is not enough.
    judged on the LINKAGE GEOMETRY (geometry_reach, joint 1 +-SWING), not on the power-up limits: after the
    calibration the limits are set around the square, so the geometry is what decides where the square can go."""
    r_lo, r_hi = geometry_reach()
    for x in np.linspace(cx - side / 2, cx + side / 2, n):
        for y in np.linspace(cy - side / 2, cy + side / 2, n):
            if abs(np.degrees(np.arctan2(y, x))) > fk.SWING or not r_lo <= np.hypot(x, y) <= r_hi:
                return False
    return True


def best_square_centre(side):
    """Centre on the x axis with the most room: the middle of the range of x where the square fits. None if nowhere."""
    xs = [x for x in np.arange(*geometry_reach(), 0.1) if square_fits(x, 0.0, side, n=21)]
    if not xs:
        return None
    return (float(xs[0] + xs[-1]) / 2, 0.0), (xs[0], xs[-1])


def move_time(start, goal):
    """Duration of the Arduino's smooth move (same formula as planMove in pid_control_r9.ino):
    minimum-jerk peak speed 1.875 d/T <= vmax and peak acceleration 5.774 d/T^2 <= amax, for both joints."""
    T = 0.1
    for j in (0, 1):
        d = abs(goal[j] - start[j])
        T = max(T, 1.875 * d / VMAX[j], float(np.sqrt(5.774 * d / AMAX[j])))
    return T


def fmt(value, unit, digits=2):
    return "n/a" if value is None else f"{value:.{digits}f} {unit}"


# ----------------------------------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------------------------------
class GUI:
    def __init__(self, microcontroller, title="Robot control", skip_calibration=False):
        self.mc = microcontroller
        self.theta = [0.0, 0.0]      # latest MEASURED angles: joint 1 (deg), joint 2 (worm deg)
        self.ref = [0.0, 0.0]        # latest smooth reference the Arduino is following
        self.target = [0.0, 0.0]     # last target sent
        self.flags = 0               # fault / skipped-count bits from the Arduino
        self.gains = [tuple(g) for g in DEFAULT_GAINS]
        self.run = None              # the response being recorded
        self.run_lines = []          # faint curves of earlier runs: (axes index, line)
        self.trail = []              # measured pencil positions (x, y)
        self.pending = None          # (t1, worm) of the previewed (x, y), waiting for "Confirm & move"
        self.tests = ([], [])        # motor-test results of each joint: (pwm, speed, tau)
        self.model = [None, None]    # fitted motor model of each joint: (K, P0, tau) -> feedforward
        self.stick = [tuple(v) for v in DEFAULT_STICK]   # (dither PWM, boost rate PWM/s) of each joint, as on the Arduino
        self.backlash = [tuple(b) for b in DEFAULT_BACKLASH]   # (width, rate) of each joint, as on the Arduino
        self.off = [0.0, 0.0]        # backlash offset the Arduino adds to each motor target (0 when compensation is off)
        self.log_lines = 0
        self.last_draw = 0.0
        self.runs = []               # finished runs (numbered): moves, motor tests and drawings -> Save runs / plots
        self.problems = {}           # key -> (level, problem, check, fix): shown in the problem box
        self.problem_box = None
        now = time.perf_counter()
        self.t_start = now
        self.last_rx = None          # PC time of the last line from the Arduino (None = nothing yet)
        self.last_ms = None          # the Arduino's clock in the last line (to spot a restart)
        self.last_poll = now         # to spot the laptop falling behind while drawing
        self.theta_moved = now       # PC time the measured angles last changed
        self.ref_moved = now         # PC time the Arduino's reference last changed
        self.link_ok = True

        self.root = tk.Tk()
        self.root.title(title)
        w = min(1250, self.root.winfo_screenwidth() - 20)          # fit small / scaled laptop screens
        h = min(820, self.root.winfo_screenheight() - 90)          # (leave room for the taskbar and title bar)
        self.root.geometry(f"{w}x{h}+0+0")
        self.apply_theme()
        self.build_plots()           # first: the Draw tab uses the square's position worked out here
        self.home = self.load_home()  # joint angles of HOME (default: centre of the square)
        self.axes = ((1.0, 0.0), (0.0, 1.0))   # home frame directions (x, y) in robot mm; the square's after calibration
        self.ws_tf = Affine2D()       # workspace plot: robot-base mm -> mm from home (all artists drawn through it)
        self.apply_home_frame()
        self.build_controls()
        self.apply_home_frame()       # again: the tabs added their own plot artists
        if skip_calibration:          # --skip-calibration: reuse the saved points (if any) and open on the Control tab
            self.calib.use_saved() if self.calib.btn_saved.instate(["!disabled"]) else self.calib.skip_all()
            self.notebook.select(1)
        self.send_all_gains()        # make the Arduino use the default gains of both joints
        self.send_all_backlash()     # ... and the default backlash compensation
        self.preview_xy()            # red dot for the starting x, y
        self.poll_arduino()          # start the 10 ms polling loop

    # ---------------- look ----------------
    def apply_theme(self):
        st = ttk.Style(self.root)
        st.theme_use("clam")                                         # a theme whose colours can be changed
        self.root.configure(bg=PINK_BG)
        st.configure(".", background=PINK_BG, foreground=INK)
        st.configure("TButton", background=PINK_BUTTON, bordercolor=PINK_DARK, focuscolor=PINK_BUTTON)
        st.map("TButton", background=[("disabled", "#f6d7e4"), ("active", PINK_ACTIVE)],
               foreground=[("disabled", "#b98ea2")])
        st.configure("Accent.TButton", background=PINK_DARK, foreground="white")
        st.map("Accent.TButton", background=[("disabled", "#f6d7e4"), ("active", "#ad1457")])
        st.configure("TEntry", fieldbackground="white", bordercolor=PINK_DARK)
        st.configure("TRadiobutton", background=PINK_BG, indicatorbackground="white")
        st.map("TRadiobutton", indicatorbackground=[("selected", PINK_DARK)])
        st.configure("TSeparator", background=PINK_DARK)
        st.configure("Warn.TLabel", foreground="#b00020", font=("TkDefaultFont", 9, "bold"))
        st.configure("TNotebook", background=PINK_BG, bordercolor=PINK_DARK)
        st.configure("TNotebook.Tab", background=PINK_BUTTON, padding=(12, 4))
        st.map("TNotebook.Tab", background=[("selected", PINK_BG)])
        st.configure("TCheckbutton", background=PINK_BG)
        st.configure("TCombobox", fieldbackground="white")

    # ---------------- layout ----------------
    def build_controls(self):
        panel = self.scroll_panel()                         # left column (scrolls only if the window is too short)
        self.build_toolbar(panel)                           # row 0: toolbar, row 1: problem box (seen from every tab)
        nb = ttk.Notebook(panel)                            # Control | Tune | Draw | Accuracy (backlash width)
        nb.grid(row=2, column=0, sticky="nw")
        self.notebook = nb
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="Control")
        t = ttk.Frame(nb, padding=8)
        nb.add(t, text="Tune")
        self.build_draw_tab(nb)
        self.accuracy = AccuracyTab(self, nb)               # Accuracy tab: ruler test -> backlash width
        self.v_t1, self.v_t2, self.v_step = tk.StringVar(value="0"), tk.StringVar(value="0"), tk.StringVar(value="10")
        self.v_x, self.v_y = tk.StringVar(value="0"), tk.StringVar(value="0")    # pencil target (mm FROM HOME)
        self.v_tpwm, self.v_tms = tk.StringVar(value="60"), tk.StringVar(value="300")   # motor test
        self.v_dither = tk.StringVar(value=f"{self.stick[0][0]:g}")       # stick-slip settings (joint 1 shown first)
        self.v_brate = tk.StringVar(value=f"{self.stick[0][1]:g}")
        self.v_blw, self.v_blr = (tk.StringVar(value=f"{v:g}") for v in self.backlash[0])   # backlash width, rate
        self.sel = tk.IntVar(value=0)                       # which joint the jog / gains / motor test refer to
        self.v_kp, self.v_ki, self.v_kd = (tk.StringVar(value=f"{g:g}") for g in self.gains[0])

        def row(parent, r, text, var, button=None, command=None, style="TButton"):
            ttk.Label(parent, text=text).grid(row=r, column=0, sticky="w", pady=1)
            ttk.Entry(parent, textvariable=var, width=8).grid(row=r, column=1, padx=4)
            if button:
                b = ttk.Button(parent, text=button, command=command, style=style)
                b.grid(row=r, column=2, padx=2, sticky="ew")
                return b

        def separator(parent, r):
            ttk.Separator(parent).grid(row=r, column=0, columnspan=3, sticky="ew", pady=6)

        def joint_picker(parent, r, text):                  # both tabs share the same joint choice (self.sel)
            pick = ttk.Frame(parent)
            pick.grid(row=r, column=0, columnspan=3, sticky="w", pady=(6, 0))
            ttk.Label(pick, text=text).pack(side="left")
            for i in (0, 1):
                ttk.Radiobutton(pick, text=f"joint {i + 1}", variable=self.sel, value=i,
                                command=self.select_joint).pack(side="left", padx=4)

        # ---- Control tab: move the joints, move the pencil (IK), status ----
        row(f, 0, "Joint 1 from home (deg)", self.v_t1, "Go to", self.go)
        row(f, 1, "Joint 2 from home (worm deg)", self.v_t2)
        row(f, 2, "Jog by (deg)", self.v_step)
        jog_buttons = ttk.Frame(f)
        jog_buttons.grid(row=2, column=2)
        ttk.Button(jog_buttons, text="-", width=3, command=lambda: self.jog(-1)).pack(side="left")
        ttk.Button(jog_buttons, text="+", width=3, command=lambda: self.jog(+1)).pack(side="left")
        joint_picker(f, 3, "Jog:")
        separator(f, 4)
        row(f, 5, "Pencil x from home (mm)", self.v_x)                 # inverse kinematics: red dot first, then confirm
        self.btn_confirm = row(f, 6, "Pencil y from home (mm)", self.v_y, "Confirm & move", self.confirm_xy, "Accent.TButton")
        self.lbl_ik = ttk.Label(f, text="", justify="left", wraplength=320)
        self.lbl_ik.grid(row=7, column=0, columnspan=3, sticky="w", pady=4)
        for v in (self.v_x, self.v_y):                      # every keystroke in x or y refreshes the red dot
            v.trace_add("write", lambda *_: self.preview_xy())
        separator(f, 8)
        self.build_table(f, 9)                              # Target | Measured | Error | To home
        self.lbl_state = ttk.Label(f, text="", justify="left", wraplength=330)
        self.lbl_state.grid(row=10, column=0, columnspan=3, sticky="w", pady=(4, 0))
        runs = ttk.Frame(f)
        runs.grid(row=11, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Button(runs, text="Save runs (CSV)", command=self.save_runs_csv).pack(side="left")
        ttk.Button(runs, text="Save run plots", command=self.save_run_plots).pack(side="left", padx=4)
        ttk.Button(runs, text="Clear runs", command=self.clear_all_runs).pack(side="left")
        self.lbl_runs = ttk.Label(f, text="No runs recorded yet.", justify="left", wraplength=330)
        self.lbl_runs.grid(row=12, column=0, columnspan=3, sticky="w")
        ttk.Label(f, text="Received from Arduino:").grid(row=13, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.log = tk.Text(f, height=3, width=42, bg=PINK_PANEL, fg=INK, relief="flat")
        self.log.grid(row=14, column=0, columnspan=3)

        # ---- Tune tab: PID gains, motor test, feedforward, stick-slip ----
        joint_picker(t, 0, "Tune / test:")
        row(t, 1, "Kp", self.v_kp)
        row(t, 2, "Ki", self.v_ki)
        row(t, 3, "Kd", self.v_kd, "Apply gains", self.apply_gains)
        separator(t, 4)
        row(t, 5, "Motor test PWM (-255..255)", self.v_tpwm)
        row(t, 6, "Motor test time (ms)", self.v_tms, "Run test", self.motor_test)
        ff = ttk.Frame(t)
        ff.grid(row=7, column=0, columnspan=3, sticky="w", pady=(2, 0))
        ttk.Label(ff, text="Feedforward:").pack(side="left")
        self.btn_ff = ttk.Button(ff, text="Use test result", command=self.use_feedforward)
        self.btn_ff.pack(side="left", padx=4)
        self.btn_ff.state(["disabled"])                     # enabled once two motor tests give a model
        ttk.Button(ff, text="Off", width=4, command=self.feedforward_off).pack(side="left")
        st = ttk.Frame(t)                                   # stick-slip settings of the selected joint
        st.grid(row=8, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Label(st, text="Dither (PWM)").pack(side="left")
        ttk.Entry(st, textvariable=self.v_dither, width=5).pack(side="left", padx=(2, 8))
        ttk.Label(st, text="Boost (PWM/s)").pack(side="left")
        ttk.Entry(st, textvariable=self.v_brate, width=6).pack(side="left", padx=2)
        ttk.Button(st, text="Set", width=5, command=self.set_stick_slip).pack(side="left", padx=4)
        bl = ttk.Frame(t)                                   # backlash compensation of the selected joint
        bl.grid(row=9, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Label(bl, text="Backlash width").pack(side="left")
        ttk.Entry(bl, textvariable=self.v_blw, width=5).pack(side="left", padx=(2, 8))
        ttk.Label(bl, text="Rate (/s)").pack(side="left")
        ttk.Entry(bl, textvariable=self.v_blr, width=6).pack(side="left", padx=2)
        ttk.Button(bl, text="Set", width=5, command=self.set_backlash).pack(side="left", padx=4)
        ttk.Button(t, text="Clear plots and tests", command=self.clear_runs).grid(row=10, column=0, columnspan=3,
                                                                                  sticky="w", pady=(8, 0))
        ttk.Label(t, text="Received from Arduino:").grid(row=11, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.log2 = tk.Text(t, height=3, width=42, bg=PINK_PANEL, fg=INK, relief="flat")
        self.log2.grid(row=12, column=0, columnspan=3)

        # ---- under the tabs, seen from every tab: results and warnings ----
        shared = ttk.Frame(panel, padding=(8, 4, 8, 8))
        shared.grid(row=3, column=0, sticky="nw")
        self.lbl_metrics = ttk.Label(shared, text="Send a command to see rise time, overshoot, ...",
                                     justify="left", wraplength=320)
        self.lbl_metrics.grid(row=0, column=0, sticky="w", pady=(0, 4))
        self.lbl_fault = ttk.Label(shared, text="", style="Warn.TLabel", wraplength=320, justify="left")
        self.lbl_fault.grid(row=1, column=0, sticky="w")
        self.lbl_feedback = ttk.Label(shared, text="", foreground="#b00020", wraplength=320)
        self.lbl_feedback.grid(row=2, column=0, sticky="w")
        self.calib = CalibrationTab(self, nb)               # FIRST tab, shown at start-up

    def scroll_panel(self):
        """Left-hand column that scrolls (scroll bar or mouse wheel) when the window is shorter than the controls,
        so nothing is cut off on a small or scaled laptop screen. Returns the frame to put the controls in."""
        outer = ttk.Frame(self.root)
        outer.grid(row=0, column=0, sticky="ns")
        canvas = tk.Canvas(outer, bg=PINK_BG, highlightthickness=0, borderwidth=0, yscrollincrement=6)
        bar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = ttk.Frame(canvas)
        canvas.create_window((0, 0), window=inner, anchor="nw")

        def fit(_event=None):                                # canvas as wide as the controls, scroll area = all of them
            canvas.configure(scrollregion=canvas.bbox("all"), width=inner.winfo_reqwidth())
        inner.bind("<Configure>", fit)

        def wheel(event):                                    # Windows/macOS: delta; Linux: buttons 4/5
            if canvas.yview() == (0.0, 1.0):
                return                                       # everything fits: nothing to scroll
            if getattr(event, "num", None) in (4, 5):
                step = -5 if event.num == 4 else 5
            else:
                notches = event.delta / 120 if abs(event.delta) >= 120 else (1 if event.delta > 0 else -1)
                step = -int(round(notches * 5))              # 5 x 6 px = 30 px per wheel notch
            canvas.yview_scroll(step, "units")
        def hook(_event):
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                canvas.bind_all(seq, wheel)
        def unhook(_event):
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                canvas.unbind_all(seq)
        outer.bind("<Enter>", hook)                          # wheel scrolls the panel only while the mouse is over it
        outer.bind("<Leave>", unhook)
        return inner

    def build_plots(self):
        self.fig = Figure(figsize=(7.6, 7.6), dpi=100, layout="constrained", facecolor=PINK_BG)
        # "Expand Workspace" gives the workspace the whole figure.
        grid = self.fig.add_gridspec(3, 1, height_ratios=[2, 2, 3.4])
        self.grid = grid
        # top two: time response of each joint (same time axis)
        self.ax_resp, self.line_goal, self.line_ref, self.line_meas = [], [], [], []
        for j in (0, 1):
            ax = self.fig.add_subplot(grid[j], sharex=self.ax_resp[0] if j else None, facecolor=PINK_PANEL)
            ax.set_title(f"Joint {j + 1} response", color=INK, loc="left")   # left: the view buttons sit on the right
            ax.set_ylabel(f"angle ({UNITS[j]})")
            ax.set_xlim(0, RUN_TIME)
            ax.grid(True, alpha=0.5)
            self.line_goal.append(ax.plot([], [], "--", color="#2563eb", lw=1.2, label="target")[0])
            self.line_ref.append(ax.plot([], [], "-", color="#f59e0b", lw=2, label="smooth reference")[0])
            self.line_meas.append(ax.plot([], [], "-", color=PINK_DARK, lw=2, drawstyle="steps-post",
                                          label="measured")[0])
            ax.legend(loc="lower right", fontsize=8)
            self.ax_resp.append(ax)
        self.ax_resp[1].set_xlabel("time since command (s)  [Arduino clock]")
        # bottom: workspace from forward kinematics
        self.ax_ws = self.fig.add_subplot(grid[2], facecolor=PINK_PANEL)
        self.big_ws = False           # view = "both" | "workspace" (Expand Workspace) | "time" (View Time Responses)
        self.view = "both"
        self.grid_time = self.fig.add_gridspec(2, 1)   # "time" view: the two joint plots share the whole figure
        self.ax_ws.set_title("Workspace (forward kinematics)", color=INK, loc="left")
        self.ax_ws.set_xlabel("x (mm)")
        self.ax_ws.set_ylabel("y (mm)")
        pts = fk.workspace_points()                       # pencil positions for every swing angle and reach
        r_lo, r_hi = geometry_reach()                     # pale = where the links can reach at all
        geo = np.array([(r * np.cos(np.radians(t)), r * np.sin(np.radians(t))) for t in np.arange(-fk.SWING, fk.SWING + 1, 2)
                        for r in np.linspace(r_lo, r_hi, 36)])
        self.ax_ws.scatter(geo[:, 0], geo[:, 1], s=3, c="#f3dce6", label="links' reach (geometry)")
        self.ws_scatter = self.ax_ws.scatter(pts[:, 0], pts[:, 1], s=4, c="#e3b5c8",
                                             label="reachable (joint limits now)")   # follows LIMITS
        self.square = {"calibrated": None}   # the calibrated square (calibration_r11.fit_square), if any
        self.draw_square()                   # the PLANNED square (self.sq_plan), movable with the mouse
        self.trail_line, = self.ax_ws.plot([], [], "-", color="#7c3aed", lw=1, label="pencil path (measured)")
        self.arm_goal, = self.ax_ws.plot([], [], "b--", lw=1, label="target")
        self.arm_now, = self.ax_ws.plot([], [], "k-", lw=3, label="current")
        self.pen_goal, = self.ax_ws.plot([], [], "bo", ms=6)
        self.pen_now, = self.ax_ws.plot([], [], "ko", ms=8)
        self.arm_preview, = self.ax_ws.plot([], [], "r:", lw=1.5, label="preview (not sent)")
        self.pen_preview, = self.ax_ws.plot([], [], "o", color="red", mec="darkred", ms=11, label="desired point")
        self.ellipse_line, = self.ax_ws.plot([], [], "-", color="#0f766e", lw=1.2,
                                             label="velocity ellipse (0.1 s)")   # [Lab 7.3] SVD of J
        half_width = fk.REACH_OUT * np.sin(np.radians(fk.SWING)) * 1.1
        self.ax_ws.set_xlim(-0.1 * fk.REACH_OUT, fk.REACH_OUT * 1.1)
        self.ax_ws.set_ylim(-half_width, half_width)
        self.ax_ws.set_aspect("equal")
        self.ax_ws.grid(True, alpha=0.5)
        self.pos_text = self.ax_ws.text(0.02, 0.02, "", transform=self.ax_ws.transAxes, ha="left", va="bottom",
                                        fontsize=9, color=INK, zorder=6,
                                        bbox=dict(boxstyle="round", fc="white", ec=PINK_DARK, alpha=0.85))
        self.pos_text.set_visible(False)   # shown in the Expand Workspace view only
        self.pos_text._home_frame = True   # axes coordinates, not robot mm (keep it out of ws_tf)
        self.ws_legend()
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().grid(row=0, column=1, sticky="nsew")
        views = ttk.Frame(self.root)                                          # view buttons, top right
        views.place(in_=self.canvas.get_tk_widget(), relx=1.0, x=-6, y=6, anchor="ne")
        self.btn_time = ttk.Button(views, text="View Time Responses", command=lambda: self.set_view("time"))
        self.btn_time.pack(side="left", padx=(0, 4))
        self.btn_big = ttk.Button(views, text="Expand Workspace", command=lambda: self.set_view("workspace"))
        self.btn_big.pack(side="left")
        self.set_ticks()
        self._drag = None                                                     # drag the square
        self.canvas.mpl_connect("button_press_event", self.on_press)
        self.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.canvas.mpl_connect("button_release_event", self.on_release)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

    def ws_legend(self):
        """Workspace legend beside the plot (outside: never covers the arm), only visible entries."""
        ax = self.ax_ws
        handles, labels = ax.get_legend_handles_labels()
        keep = [(h, l) for h, l in zip(handles, labels) if h.get_visible()]
        ax.legend([h for h, _ in keep], [l for _, l in keep], loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7)

    def toggle_big_workspace(self):
        self.set_view("both" if self.view == "workspace" else "workspace")

    def set_view(self, view):
        """"workspace" = the workspace plot fills the figure, "time" = only the two joint time responses,
        "both" = the normal layout. Pressing the button of the view you are in goes back to "both"."""
        self.view = "both" if view == self.view else view
        self.big_ws = self.view == "workspace"
        self.ax_ws.set_visible(self.view != "time")
        for j, ax in enumerate(self.ax_resp):
            ax.set_visible(self.view != "workspace")
            ax.set_subplotspec(self.grid_time[j] if self.view == "time" else self.grid[j])
        self.ax_ws.set_subplotspec(self.grid[:, :] if self.big_ws else self.grid[2])
        self.btn_big.config(text="Show all plots" if self.view == "workspace" else "Expand Workspace")
        self.btn_time.config(text="Show all plots" if self.view == "time" else "View Time Responses")
        self.pos_text.set_visible(self.big_ws)        # small plot: the readout under the toolbar is enough
        self.set_ticks()
        self.ws_legend()
        self.canvas.draw_idle()

    def set_ticks(self):
        """More labelled ticks (and unlabelled minor ticks with a faint grid) on every plot; more when a
        plot has the whole figure."""
        big_t, big_w = self.view == "time", self.view == "workspace"
        for ax in self.ax_resp:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=20 if big_t else 15))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=14 if big_t else 7))
        ax = self.ax_ws
        ax.xaxis.set_major_locator(MaxNLocator(nbins=11 if big_w else 4, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=24 if big_w else 11, steps=[1, 2, 2.5, 5, 10]))
        for ax in self.ax_resp + [self.ax_ws]:
            ax.tick_params(labelsize=8)
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.grid(True, which="minor", alpha=0.15)

    def draw_square(self, centre=None, n=41):
        """The PLANNED square = where the paper is, SQUARE_SIDE mm, axis-parallel. Drag it with the mouse.
        Green if all of it is reachable (current model and limits), red if not. centre in robot-base mm; None = the
        saved position (square_position.txt), else SQUARE_CENTRE, else the middle of the reachable workspace.
        Corner labels follow the paper: P1 top-left, P2 top-right, P3 bottom-right, P4 bottom-left, P5 centre, with
        "top" = away from the robot (+x) and "left" = +y (the robot looking out along +x)."""
        if centre is None:
            centre = self.load_square_position() or SQUARE_CENTRE
        if centre is None:
            best = best_square_centre(SQUARE_SIDE)
            centre = best[0] if best else (fk.pencil_reach(0), 0.0)
        cx, cy = float(centre[0]), float(centre[1])
        ok = square_fits(cx, cy, SQUARE_SIDE, n=n)
        h = SQUARE_SIDE / 2
        corners = plan_corners((cx, cy))
        xs = [c[0] for c in corners] + [corners[0][0]]
        ys = [c[1] for c in corners] + [corners[0][1]]
        colour = "#15803d" if ok else "#dc2626"
        label = (f"{SQUARE_SIDE:g} x {SQUARE_SIDE:g} mm square (drag it): "
                 + ("all reachable" if ok else "NOT all reachable"))
        if not hasattr(self, "sq_edge"):
            self.sq_fill, = self.ax_ws.fill(xs, ys, color=colour, alpha=0.10, zorder=1)
            self.sq_edge, = self.ax_ws.plot(xs, ys, "-", color=colour, lw=1.8, zorder=2, label=label)
            self.sq_texts = [self.ax_ws.text(0, 0, f"P{i + 1}", color=colour, fontsize=8, ha="center", va="center",
                                             zorder=3) for i in range(5)]
        self.sq_fill.set_xy(np.column_stack([xs, ys]))
        self.sq_fill.set_color(colour)
        self.sq_fill.set_alpha(0.10)
        self.sq_edge.set_data(xs, ys)
        self.sq_edge.set_color(colour)
        self.sq_edge.set_label(label)
        for t, (px, py) in zip(self.sq_texts, list(corners) + [(cx, cy)]):
            t.set_position((cx + 0.78 * (px - cx), cy + 0.78 * (py - cy)))     # just inside each corner
            t.set_color(colour)
        self.sq_plan = {"centre": (cx, cy), "fits": ok, "half": h}

    def best_centre(self):
        """The middle of the reachable workspace for the square (on the x axis), or None."""
        best = best_square_centre(SQUARE_SIDE)
        return best[0] if best else None

    def show_plan(self, visible):
        for artist in [self.sq_fill, self.sq_edge] + self.sq_texts:
            artist.set_visible(visible)
        if not visible:
            self.sq_edge.set_label("_planned square (hidden)")            # not in the legend once calibrated

    def load_square_position(self):
        try:
            with open(os.path.join(RUNS_DIR, SQUARE_FILE)) as fh:
                x, y = (float(v) for v in fh.read().split(",")[:2])
            return (x, y)
        except (OSError, ValueError):
            return None

    def save_square_position(self):
        try:
            with open(os.path.join(RUNS_DIR, SQUARE_FILE), "w") as fh:
                fh.write(f"{self.sq_plan['centre'][0]:.2f},{self.sq_plan['centre'][1]:.2f}\n")
        except OSError:
            pass

    # click inside the square, drag, let go. Only while the square is not calibrated (after calibration the
    # recorded square is the real one: Start again on the Calibrate tab to move it).
    def on_press(self, ev):
        if ev.inaxes is not self.ax_ws or ev.button != 1 or ev.xdata is None:
            return
        if self.square.get("calibrated") is not None:
            return
        bx, by = self.to_base(ev.xdata, ev.ydata)
        cx, cy = self.sq_plan["centre"]
        if abs(bx - cx) <= self.sq_plan["half"] and abs(by - cy) <= self.sq_plan["half"]:
            self._drag = (bx - cx, by - cy)

    def on_motion(self, ev):
        if self._drag is None or ev.inaxes is not self.ax_ws or ev.xdata is None:
            return
        bx, by = self.to_base(ev.xdata, ev.ydata)
        self.draw_square((round((bx - self._drag[0]) * 2) / 2, round((by - self._drag[1]) * 2) / 2), n=11)
        self.canvas.draw_idle()

    def on_release(self, _ev):
        if self._drag is None:
            return
        self._drag = None
        self.move_square(self.sq_plan["centre"])

    def move_square(self, centre):
        """Put the planned square at centre (robot-base mm): drag, the boxes on the Calibrate tab, or Middle."""
        self.draw_square(centre)
        self.save_square_position()
        self.apply_home_frame()
        cx, cy = self.sq_plan["centre"]
        hx, hy = self.to_home(cx, cy)
        self.lbl_feedback.config(text=f"Square centre at ({cx:.1f}, {cy:.1f}) mm from the robot base = ({hx:.1f}, "
                                      f"{hy:.1f}) from home: " + ("all of it is reachable." if self.sq_plan["fits"] else
                                      "NOT all of it is reachable (red): move it nearer the middle."))
        if hasattr(self, "calib"):
            self.calib.square_moved()

    # ---------------- home frame: GUI numbers are measured from HOME (and along the square after calibration) -----
    def to_base(self, x, y):
        """(x, y) from home -> robot-base mm (what fk_and_ik / paths use)."""
        hx, hy = self.home_xy()
        (ux, uy), (vx, vy) = self.axes
        return (hx + x * ux + y * vx, hy + x * uy + y * vy)

    def to_home(self, x, y):
        """Robot-base mm -> (x, y) from home."""
        hx, hy = self.home_xy()
        (ux, uy), (vx, vy) = self.axes
        dx, dy = x - hx, y - hy
        return (dx * ux + dy * uy, dx * vx + dy * vy)

    def apply_home_frame(self):
        """Workspace plot in the home frame: every artist is drawn through ws_tf (robot mm -> mm from home), so the
        axes read 0 at home. """
        hx, hy = self.home_xy()
        (ux, uy), (vx, vy) = self.axes
        self.ws_tf.set_matrix(np.array([[ux, uy, -(ux * hx + uy * hy)], [vx, vy, -(vx * hx + vy * hy)], [0, 0, 1.0]]))
        calibrated = self.square.get("calibrated") is not None
        self.show_plan(not calibrated)        # the recorded square replaces the planned one; the planned one
        #                                       stays where it was dragged
        (a1, b1), (a2, b2) = LIMITS           # pink = what the joint limits allow NOW
        self.ws_scatter.set_offsets([fk.tool_xy(t, w) for t in np.arange(a1, b1 + 1e-9, 2.0)
                                     for w in np.linspace(a2, b2, 30)])
        if not calibrated and hasattr(self, "v_cx"):                  # Draw tab, mode 3: on the planned square
            c_h = self.to_home(*self.sq_plan["centre"])
            self.v_cx.set(f"{c_h[0]:.1f}")
            self.v_cy.set(f"{c_h[1]:.1f}")
        if not hasattr(self, "home_mark"):
            self.home_mark, = self.ax_ws.plot([], [], "P", color="#1d4ed8", ms=10, zorder=5, label="HOME (0, 0)")
        self.home_mark.set_data([hx], [hy])
        ax = self.ax_ws
        for artist in ax.lines + ax.patches + ax.texts:             # artists added since the last call
            if not getattr(artist, "_home_frame", False):
                artist.set_transform(self.ws_tf + ax.transData)
                artist._home_frame = True
        for coll in ax.collections:
            if not getattr(coll, "_home_frame", False):
                coll.set_offset_transform(self.ws_tf + ax.transData)
                coll._home_frame = True
        pts = np.array([self.to_home(x, y) for x, y in fk.workspace_points(step=4)])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        pad = 0.08 * float(max(hi - lo))
        ax.set_autoscale_on(False)
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
        along = " along the square" if calibrated and self.axes != ((1.0, 0.0), (0.0, 1.0)) else ""
        ax.set_xlabel(f"x from home{along} (mm)")
        ax.set_ylabel(f"y from home{along} (mm)")
        self.ws_legend()
        if not calibrated and not self.sq_plan["fits"]:
            self.set_problem("square", "WARNING", f"The {SQUARE_SIDE:g} mm square is NOT all reachable (red square).",
                             "Where the square is on the workspace plot.",
                             "Drag it (click inside, drag, let go) until it turns green, or press 'Middle' on the "
                             "Calibrate tab.")
        else:
            self.clear_problem("square")
        if hasattr(self, "canvas"):
            self.canvas.draw_idle()

    def send_all_gains(self):
        for j, g in enumerate(self.gains):
            self.send(f"K{j + 1}," + ",".join(f"{v:g}" for v in g))
        for j, (dither, rate) in enumerate(self.stick):              # stick-slip settings (dither, boost rate)
            self.send(f"D{j + 1},{dither:g},{rate:g}")


    # ---------------- toolbar, home, problem box, table (seen from every tab) ----------------
    def update_position(self, tool, rel):
        """The live readout under the toolbar and in the corner of the workspace plot: MEASURED pencil
        position from home (Point 5 = (0, 0) after calibration) and the joints from home."""
        where = "from Point 5 (home)" if self.square.get("calibrated") is not None else "from home"
        j1, j2 = self.theta[0] - self.home[0], self.theta[1] - self.home[1]
        moving = time.perf_counter() - self.theta_moved < 0.4
        self.lbl_pos.config(text=f"Pencil now {where}:  x = {rel[0]:+.1f} mm,  y = {rel[1]:+.1f} mm"
                                 f"{'   (moving)' if moving else '   (stopped)'}\n"
                                 f"J1 = {j1:+.1f} deg,  J2 = {j2:+.1f} worm deg from home")
        self.pos_text.set_text(f"pencil ({rel[0]:+.1f}, {rel[1]:+.1f}) mm")

    def build_toolbar(self, panel):
        bar = ttk.Frame(panel, padding=(8, 6, 8, 0))
        bar.grid(row=0, column=0, sticky="w")
        ttk.Button(bar, text="Go to (0, 0)", style="Accent.TButton", command=self.go_home).pack(side="left")
        ttk.Button(bar, text="STOP", command=self.stop_all).pack(side="left", padx=4)
        ttk.Button(bar, text="Clear fault", command=self.clear_fault).pack(side="left")
        ttk.Button(bar, text="Set as Home position", command=self.set_home).pack(side="left", padx=4)
        holder = ttk.Frame(panel)
        holder.grid(row=1, column=0, sticky="ew")
        # LIVE POSITION, seen from every tab (measured pencil from HOME = Point 5 after calibration)
        self.lbl_pos = tk.Label(holder, text="", bg="#fde7f1", fg=INK, justify="left", anchor="w", padx=6, pady=3,
                                font=("TkDefaultFont", 11, "bold"))
        self.lbl_pos.pack(fill="x", padx=8, pady=(6, 0))
        box = tk.Frame(holder, bg="#e8f5e9", padx=6, pady=4)
        box.pack(fill="x", padx=8, pady=(6, 0))
        self.problem_box = tk.Label(box, text="", bg="#e8f5e9", fg=INK, justify="left", anchor="w", wraplength=380,
                                    font=("TkDefaultFont", 9))
        self.problem_box.pack(fill="x")
        self.render_problems()

    def load_home(self):
        """Home at start-up = where the encoders read 0 (the power-up pose, or Point 0 once recorded).
        home_position.txt is WRITTEN (for the record) but not read: it holds encoder angles, and those mean nothing
        after the Arduino restarts (its zero is wherever the arm was then). A calibration (Point 5) or 'Use saved
        calibration' sets the real home."""
        return (0.0, 0.0)

    def forget_calibration(self):
        """The calibration was cancelled (re-zero / restart / Start again): planned square back, home = 0."""
        self.square = {"calibrated": None}
        self.axes = ((1.0, 0.0), (0.0, 1.0))
        self.home = (0.0, 0.0)
        self.draw_square(self.sq_plan["centre"])          # green / red again with the uncalibrated model
        self.apply_home_frame()

    def home_xy(self):
        return tuple(float(v) for v in fk.tool_xy(*self.home))

    def go_home(self):
        """Go to (0, 0): smooth move to HOME from wherever the robot is. Never changes where home is."""
        self.stop_path(quiet=True)
        self.v_t1.set("0")                                            # home = 0, 0 in the GUI's numbers
        self.v_t2.set("0")
        hx, hy = self.home_xy()
        self.send_target(*self.home, note=f"Go to (0, 0): moving home (pencil {hx:.1f}, {hy:.1f} mm from the base)")

    def stop_all(self):
        """STOP: forget any drawing and hold the joints where they are now."""
        self.stop_path(quiet=True)
        self.target = list(self.theta)
        self.send(f"{self.theta[0]:.2f},{self.theta[1]:.2f}")
        self.lbl_feedback.config(text="STOPPED: the robot holds where it is. (A running motor test still finishes.)")

    def clear_fault(self):
        """The firmware only clears a fault with "Z", which also makes the CURRENT pose its zero. So the arm
        must first be put back at the zero pose (joint 1 centred, worm at mid-stroke) by hand - the motor is off."""
        if not self.flags & 3:
            self.clear_problem("fault")
            self.lbl_feedback.config(text="No fault to clear.")
            return
        if not messagebox.askyesno("Clear fault", "The Arduino clears a fault by re-zeroing its encoders here.\n\n"
                                   "First move the arm BY HAND to the zero pose (joint 1 straight ahead, worm at "
                                   "mid-stroke = your marked zero), then press Yes.\n\nThis CANCELS the square calibration "
                                   "(calibrate again afterwards).\n\nIs the arm at the zero pose?"):
            return
        self.reset_zero()
        self.lbl_feedback.config(text="Fault cleared, encoders re-zeroed. Press Go to (0, 0) to return home.")

    def set_home(self):
        """Set as Home position: the CURRENT pose becomes HOME for Go to (0, 0). Asks first. The Arduino's zero is not
        touched, so forward / inverse kinematics stay correct (moving the zero in code is what broke r6)."""
        x, y = self.pencil_now()
        if not messagebox.askyesno("Set as Home position",
                                   f"Make the current pose HOME?\n\njoint 1 = {self.theta[0]:.1f} deg, joint 2 = "
                                   f"{self.theta[1]:.1f} worm deg\npencil = ({x:.1f}, {y:.1f}) mm\n\nGo to (0, 0) will "
                                   "come back here (saved for next time too). The encoders are NOT re-zeroed."):
            return
        saved = self.save_home((self.theta[0], self.theta[1]))
        self.apply_home_frame()                                       # plot now centred on the new home
        for v in (self.v_t1, self.v_t2, self.v_x, self.v_y):
            v.set("0")                                                # the robot is AT home: these boxes read 0
        self.lbl_feedback.config(text=f"Home set (pencil {x:.1f}, {y:.1f} mm from the robot base), {saved}. It is "
                                      "now (0, 0). Calibrate again to put home back on Point 5.")

    def save_home(self, q):
        """Make joint angles q HOME and write them to home_position.txt. Returns "saved" / "NOT saved (...)"."""
        self.home = (float(q[0]), float(q[1]))
        try:
            with open(os.path.join(RUNS_DIR, HOME_FILE), "w") as fh:
                fh.write(f"{self.home[0]:.3f},{self.home[1]:.3f}\n")
            return "saved"
        except OSError as err:
            return f"NOT saved ({err})"

    def apply_calibration(self, sq, home_q):
        """Use the calibrated square (calibration_r11.fit_square). home_q = Point 5's joint angles, or None
        (then home = inverse kinematics of the square's centre). Returns a line for the Calibrate tab."""
        cx, cy = sq["centre"]
        if home_q is None:
            try:
                home_q = tuple(float(v) for v in fk.inverse_kinematics(cx, cy))
                how = "centre of the corners (Point 5 skipped)"
            except ValueError:
                home_q, how = self.home, None
        else:
            how = "Point 5"
        if how is None:
            home_note = "Home NOT changed: the square's centre is not reachable."
        else:
            saved = self.save_home(home_q)
            hx, hy = self.home_xy()
            home_note = (f"HOME = {how}: pencil ({hx:.1f}, {hy:.1f}) mm, J1 {self.home[0]:.2f} deg, "
                         f"J2 {self.home[1]:.1f} worm deg ({HOME_FILE} {saved}).")
        self.square = {"centre": (cx, cy), "calibrated": sq}
        self.axes = square_axes(sq) if FRAME_FOLLOWS_SQUARE else ((1.0, 0.0), (0.0, 1.0))   # robot's x, y
        self.apply_home_frame()                                      # home = (0, 0) everywhere, plot included
        c_h = self.to_home(cx, cy)
        self.v_cx.set(f"{c_h[0]:.1f}")                               # Draw tab, mode 3: the calibrated square
        self.v_cy.set(f"{c_h[1]:.1f}")
        self.v_rot.set(f"{square_rotation_in_frame(sq, self.axes):.1f}")
        if self.v_shape.get() == "square":
            self.v_size.set(f"{sq['side']:.1f}")
        for v in (self.v_t1, self.v_t2, self.v_x, self.v_y):         # Control tab boxes: home = 0
            v.set("0")
        self.lbl_feedback.config(text="Calibration applied. " + home_note)
        self.redraw()
        return home_note

    def reset_zero(self):
        """Send "Z": the Arduino counts its angles from the current pose again (clears faults and skipped flags)."""
        self.send("Z")
        self.target = [0.0, 0.0]
        self.theta = [0.0, 0.0]
        self.ref = [0.0, 0.0]
        self.off = [0.0, 0.0]
        self.trail = []
        self.run = None
        self.last_ms = None
        for key in ("fault", "skipped", "restart"):
            self.clear_problem(key)
        self.calib.invalidate("The encoders were re-zeroed")

    def set_joint_limits(self, lims, check=True):
        """New allowed range of both joints ((lo1, hi1), (lo2, hi2)), in the GUI (LIMITS: jogs, Go to, IK
        checks) AND on the Arduino ("L1,lo,hi", "L2,lo,hi": target clamp and fault band, pid_control_r9.ino).
        check=True refuses if a joint is currently outside the new range (the Arduino would fault at once).
        Returns (ok, text)."""
        global LIMITS
        lims = tuple((float(lo), float(hi)) for lo, hi in lims)
        if check:
            for j, (lo, hi) in enumerate(lims):
                if not lo - 2 * RESOLUTION[j] <= self.theta[j] <= hi + 2 * RESOLUTION[j]:
                    return False, (f"limits NOT changed: joint {j + 1} is at {self.theta[j]:.1f} {UNITS[j]}, outside "
                                   f"the new range {lo:.1f}..{hi:.1f}")
        LIMITS = lims
        for j, (lo, hi) in enumerate(lims):
            self.send(f"L{j + 1},{lo:.2f},{hi:.2f}")
        return True, "sent: " + ", ".join(f"J{j + 1} {lo:+.1f}..{hi:+.1f}" for j, (lo, hi) in enumerate(lims))

    # problem box: PROBLEM (red) / WARNING (orange), what to CHECK, how to FIX
    def set_problem(self, key, level, problem, check, fix):
        if self.problems.get(key) != (level, problem, check, fix):
            self.problems[key] = (level, problem, check, fix)
            self.render_problems()

    def clear_problem(self, key):
        if self.problems.pop(key, None) is not None:
            self.render_problems()

    def render_problems(self):
        if self.problem_box is None:
            return
        if not self.problems:
            self.problem_box.config(text="OK - no problems.", bg="#e8f5e9")
            self.problem_box.master.config(bg="#e8f5e9")
            return
        items = sorted(self.problems.values(), key=lambda p: p[0] != "PROBLEM")    # problems first
        text = "\n\n".join(f"{lvl}: {prob}\nCHECK: {chk}\nFIX: {fix}" for lvl, prob, chk, fix in items)
        colour = "#ffd6d6" if items[0][0] == "PROBLEM" else "#fff1c9"
        self.problem_box.config(text=text, bg=colour)
        self.problem_box.master.config(bg=colour)

    def build_table(self, parent, r):
        """Target | Measured | Error | To home, for joint 1, joint 2 and the pencil x, y."""
        tab = ttk.Frame(parent)
        tab.grid(row=r, column=0, columnspan=3, sticky="w")
        for c, head in enumerate(("", "Target", "Measured", "Error", "To home")):
            ttk.Label(tab, text=head, font=("TkDefaultFont", 9, "bold")).grid(row=0, column=c, padx=4, sticky="e")
        self.cells = {}
        for i, name in enumerate(("J1 (deg)", "J2 (worm deg)", "x (mm)", "y (mm)"), start=1):
            ttk.Label(tab, text=name).grid(row=i, column=0, sticky="w")
            for c, col in enumerate(("target", "meas", "err", "home"), start=1):
                lab = tk.Label(tab, text="-", bg=PINK_BG, fg=INK, width=8, anchor="e")
                lab.grid(row=i, column=c, padx=2)
                self.cells[(i - 1, col)] = lab
        self.lbl_home = ttk.Label(tab, text="", justify="left", wraplength=330)
        self.lbl_home.grid(row=5, column=0, columnspan=5, sticky="w", pady=(4, 0))

    def update_table(self):
        tgt_xy = fk.tool_xy(*self.target)
        meas_xy = fk.tool_xy(*self.theta)
        hx, hy = self.home_xy()
        # every value FROM HOME (home = 0, 0): the same numbers you type in the boxes
        t_h, m_h = self.to_home(*tgt_xy), self.to_home(*meas_xy)
        tgt = [self.target[0] - self.home[0], self.target[1] - self.home[1], t_h[0], t_h[1]]
        meas = [self.theta[0] - self.home[0], self.theta[1] - self.home[1], m_h[0], m_h[1]]
        home = [0.0, 0.0, 0.0, 0.0]
        ok_band = [RESOLUTION[0] + 0.05, 1.5, 1.5, 1.5]           # about one encoder count / 1.5 mm
        for i in range(4):
            err = meas[i] - tgt[i]                                 # error = measured - target
            colour = "#15803d" if abs(err) <= ok_band[i] else ("#b45309" if abs(err) <= 3 * ok_band[i] else "#b00020")
            self.cells[(i, "target")].config(text=f"{tgt[i]:.1f}")
            self.cells[(i, "meas")].config(text=f"{meas[i]:.1f}")
            self.cells[(i, "err")].config(text=f"{err:+.1f}", fg=colour)
            self.cells[(i, "home")].config(text=f"{home[i] - meas[i]:+.1f}")
        dist = float(np.hypot(hx - meas_xy[0], hy - meas_xy[1]))
        if dist <= 1.5 and abs(self.home[0] - self.theta[0]) <= RESOLUTION[0] + 0.05:
            text = "AT HOME (0, 0)."
        else:
            text = (f"{dist:.1f} mm from home. To go home press Go to (0, 0), or enter J1 = 0, J2 = 0 "
                    f"(moves {self.home[0] - self.theta[0]:+.1f} deg, {self.home[1] - self.theta[1]:+.1f} worm deg) "
                    f"or x = 0, y = 0.")
        frame = ("x, y along the calibrated square (x to its right edge, y to its top edge)"
                 if self.square.get("calibrated") is not None and self.axes != ((1.0, 0.0), (0.0, 1.0))
                 else "x, y parallel to the robot's axes")
        self.lbl_home.config(text=f"Home = encoder J1 {self.home[0]:.2f} deg, J2 {self.home[1]:.1f} worm deg = pencil "
                                  f"({hx:.1f}, {hy:.1f}) mm from the robot base; {frame}.\n{text}")
        if hasattr(self, "calib"):
            self.calib.update_where()

    # ---------------- safe sending ----------------
    def send(self, cmd):
        """Send one line; a lost USB link (WriteFile failed, Access denied...) is reported, not a crash."""
        try:
            self.mc.send_data(cmd)
            return True
        except (serial.SerialException, OSError) as err:
            self.link_lost(err)
            return False

    def link_lost(self, err):
        self.link_ok = False
        self.stop_path(quiet=True)
        self.set_problem("usb", "PROBLEM", f"Lost the USB link to the Arduino ({type(err).__name__}).",
                         "Is the cable in? Is the Arduino IDE Serial Monitor open (it holds the port)? Did the Arduino "
                         "lose power?", "Close the Serial Monitor, re-plug USB, then restart this GUI.")
        self.lbl_feedback.config(text="Lost connection to the Arduino - see the box at the top.")

    def send_all_backlash(self):
        for j, (w, r) in enumerate(self.backlash):
            self.mc.send_data(f"B{j + 1},{w:g},{r:g}")

    # ---------------- buttons ----------------
    def read_floats(self, *variables):
        """Numbers from the entry boxes, or None (and a red message) if one is not a number."""
        try:
            return [float(v.get()) for v in variables]
        except ValueError:
            self.lbl_feedback.config(text="Please enter numbers only.")
            return None

    def go(self):
        values = self.read_floats(self.v_t1, self.v_t2)              # J1, J2 boxes are FROM HOME
        if values:
            self.send_target(self.home[0] + values[0], self.home[1] + values[1])

    def preview_xy(self):
        """Live preview: inverse kinematics of the x, y boxes shown as a RED DOT. NOTHING is sent to the robot;
        the answer waits in self.pending until "Confirm & move"."""
        self.pending = None
        try:
            x, y = float(self.v_x.get()), float(self.v_y.get())     # from home
            t1, worm = fk.inverse_kinematics(*self.to_base(x, y))   # the maths lives in fk_and_ik_r9.py (robot base)
        except ValueError as err:                                   # not a number (yet), or unreachable
            text = "Enter x and y in mm." if "could not convert" in str(err) else f"No preview: {err}"
            self.arm_preview.set_data([], [])
            self.pen_preview.set_data([], [])
            self.lbl_ik.config(text=text)
            self.btn_confirm.state(["disabled"])
            self.canvas.draw_idle()
            return
        self.pending = (t1, worm)
        shape, tool = fk.five_bar_points(t1, worm)
        self.arm_preview.set_data(shape[:, 0], shape[:, 1])
        self.pen_preview.set_data([tool[0]], [tool[1]])
        self.lbl_ik.config(text=(f"Red dot at ({x:.1f}, {y:.1f}) mm from home  ->  joint 1 = "
                                 f"{t1 - self.home[0]:.2f} deg, joint 2 = {worm - self.home[1]:.1f} worm deg from home."
                                 f"\nRobot has NOT moved. Press Confirm & move."))
        self.btn_confirm.state(["!disabled"])
        self.canvas.draw_idle()

    def confirm_xy(self):
        """Send the previewed angles (same path as "Go to": limit check, serial send, response plot)."""
        if self.pending is None:
            self.lbl_feedback.config(text="Nothing to confirm: enter a reachable (x, y) first.")
            return
        t1, worm = self.pending                                     # encoder angles
        self.v_t1.set(f"{t1 - self.home[0]:.2f}")                   # shown from home
        self.v_t2.set(f"{worm - self.home[1]:.1f}")
        self.go()
        self.arm_preview.set_data([], [])
        self.pen_preview.set_data([], [])
        self.pending = None
        self.btn_confirm.state(["disabled"])
        x, y = self.to_home(*fk.tool_xy(t1, worm))
        self.lbl_ik.config(text=(f"Moving: joint 1 = {t1 - self.home[0]:.2f} deg, joint 2 = {worm - self.home[1]:.1f} "
                                 f"worm deg from home\nFK check: ({x:.2f}, {y:.2f}) mm from home"))

    def jog(self, sign):
        values = self.read_floats(self.v_step)
        if values:
            j = self.sel.get()
            var = (self.v_t1, self.v_t2)[j]
            var.set(f"{self.theta[j] - self.home[j] + sign * values[0]:.1f}")   # from where the joint IS (home frame)
            k = 1 - j                                   # the OTHER joint keeps its current target (not the old box
            (self.v_t1, self.v_t2)[k].set(f"{self.target[k] - self.home[k]:.2f}")   # value, not its measured angle)
            self.go()

    def select_joint(self):
        """Radio button: show that joint's gains in the boxes."""
        j = self.sel.get()
        for var, g in zip((self.v_kp, self.v_ki, self.v_kd), self.gains[j]):
            var.set(f"{g:g}")
        self.v_dither.set(f"{self.stick[j][0]:g}")
        self.v_brate.set(f"{self.stick[j][1]:g}")
        self.v_blw.set(f"{self.backlash[j][0]:g}")
        self.v_blr.set(f"{self.backlash[j][1]:g}")

    def apply_gains(self):
        values = self.read_floats(self.v_kp, self.v_ki, self.v_kd)
        if values is None:
            return
        if min(values) < 0:
            self.lbl_feedback.config(text="Gains must not be negative.")
            return
        j = self.sel.get()
        self.gains[j] = tuple(values)
        self.send(f"K{j + 1}," + ",".join(f"{g:g}" for g in values))
        self.lbl_feedback.config(text="")

    def motor_test(self):
        """Open-loop test of the selected joint: fixed PWM for a fixed time, recorded like a step response.
        If it does not move, the PWM is below the motor's stiction -> try a higher PWM. That value is minPwm."""
        values = self.read_floats(self.v_tpwm, self.v_tms)
        if values is None:
            return
        pwm, ms = int(values[0]), int(values[1])
        if not (-255 <= pwm <= 255 and 50 <= ms <= 7000):
            self.lbl_feedback.config(text="Motor test: PWM -255..255, time 50..7000 ms.")
            return
        j = self.sel.get()
        lo, hi = LIMITS[j]
        self.lbl_feedback.config(text=f"Motor test running: joint {j + 1} at PWM {pwm} for {ms} ms. Start the joint "
                                      f"near one end ({lo:g} or {hi:g}) and test towards the other, so it has room.")
        self.send(f"M{j + 1},{pwm},{ms}")
        self.start_run(kind="test", joint=j, pwm=pwm, ms=ms)

    def use_feedforward(self):
        """Send the selected joint's fitted motor model to the Arduino: "F1,K,P0,tau". The Arduino then adds
        u_ff = P0 sign(v_ref) + (v_ref + tau a_ref) / K to the PID output (and uses P0 as minPwm)."""
        j = self.sel.get()
        if self.model[j] is None:
            self.lbl_feedback.config(text=f"No motor model for joint {j + 1} yet: run two motor tests at different PWM.")
            return
        K, p0, tau = self.model[j]
        self.send(f"F{j + 1},{K:.4g},{p0:.4g},{tau:.4g}")
        self.lbl_feedback.config(text=f"Feedforward ON for joint {j + 1}: K = {K:.3g}, P0 = {p0:.0f} PWM, tau = "
                                      f"{tau * 1000:.0f} ms. Put these into pid_control_r9.ino to keep them after a reset.")

    def set_stick_slip(self):
        """Stick-slip settings of the selected joint, sent live ("D1,dither,rate"):
        dither = +-PWM added while the joint is moving, flipping sign every 10 ms, so the motor never settles into
                 static friction (0 = off; try 20-60 if a slow joint moves in steps)
        rate   = how fast the stiction boost rises while the joint is stuck (PWM per second; default 100, try 300-800)"""
        values = self.read_floats(self.v_dither, self.v_brate)
        if values is None:
            return
        dither, rate = values
        if not (0 <= dither <= 120 and 10 <= rate <= 5000):
            self.lbl_feedback.config(text="Dither 0..120 PWM, boost rate 10..5000 PWM/s.")
            return
        j = self.sel.get()
        self.stick[j] = (dither, rate)
        self.send(f"D{j + 1},{dither:g},{rate:g}")
        self.lbl_feedback.config(text=f"Joint {j + 1}: dither {dither:g} PWM, boost rate {rate:g} PWM/s.")

    def set_backlash(self):
        """Backlash compensation of the selected joint, sent live ("B1,width,rate"). width = dead band in joint units
        (worm deg for joint 2), measured with the Accuracy tab; 0 = OFF. The Arduino moves the motor across the
        dead band smoothly, so changing it while the robot holds still moves the motor but not the pencil."""
        values = self.read_floats(self.v_blw, self.v_blr)
        if values is None:
            return
        width, rate = values
        if not (0 <= width <= 400 and 1 <= rate <= 5000):
            self.lbl_feedback.config(text="Backlash width 0..400, rate 1..5000 per second.")
            return
        j = self.sel.get()
        self.backlash[j] = (width, rate)
        self.mc.send_data(f"B{j + 1},{width:g},{rate:g}")
        state = "OFF" if width == 0 else f"width {width:g} {UNITS[j]}, rate {rate:g} {UNITS[j]}/s"
        self.lbl_feedback.config(text=f"Joint {j + 1} backlash compensation {state}. Put it in DEFAULT_BACKLASH "
                                      f"(arduino_gui_r11.py) to keep it after a restart.")

    def feedforward_off(self):
        j = self.sel.get()
        self.send(f"F{j + 1},0,0,0")
        self.lbl_feedback.config(text=f"Feedforward OFF for joint {j + 1} (PID only).")

    def clear_all_runs(self):
        if self.runs and not messagebox.askyesno("Clear runs", f"Forget all {len(self.runs)} recorded runs? "
                                                 "(Save them first if you need them.)"):
            return
        self.runs = []
        self.lbl_runs.config(text="No runs recorded yet.")
        self.clear_runs()

    def clear_runs(self):
        for _, line in self.run_lines:
            line.remove()
        self.run_lines = []
        self.trail = []
        self.tests = ([], [])                                         # forget old motor tests too
        for ax in self.ax_resp:
            ax.legend(loc="lower right", fontsize=8)

    # ---------------- sending ----------------
    def send_target(self, t1, t2, note=""):
        for j, t in enumerate((t1, t2)):
            lo, hi = LIMITS[j]
            if not lo <= t <= hi:
                self.lbl_feedback.config(text=f"Joint {j + 1} must stay between {lo:g} and {hi:g} {UNITS[j]}.")
                self.set_problem("range", "WARNING", f"Target joint {j + 1} = {t:g} {UNITS[j]} is out of range "
                                 f"({lo:g} .. {hi:g}). Nothing was sent.", "The numbers you typed, or an (x, y) "
                                 "outside the workspace.", "Use a target inside the range (the red dot preview shows "
                                 "reachable (x, y)).")
                return False
        self.clear_problem("range")
        for key in ("short", "clamped", "notmoving", "wrongdir"):
            self.clear_problem(key)
        self.lbl_feedback.config(text=note)
        if not self.send(f"{t1:.2f},{t2:.2f}"):                       # "target1,target2"
            return False
        self.target = [float(t1), float(t2)]
        self.start_run(kind="move")
        return True

    def start_run(self, kind, joint=None, pwm=None, ms=None, duration=None, ylims=None):
        """Start recording RUN_TIME seconds of both joints. Time 0 = the first sample after the command."""
        labels = ["Kp={:g} Ki={:g} Kd={:g}".format(*g) for g in self.gains]
        if duration is not None:                                       # drawing: the GUI knows how long it takes
            self.run = None
        duration = RUN_TIME if duration is None else duration
        if kind == "move":                                             # long moves: record until 1 s after the end
            duration = max(RUN_TIME, move_time(self.ref, self.target) + 1.0)
        elif kind == "test":                                           # motor test: record the whole test + 1 s
            duration = max(RUN_TIME, ms / 1000.0 + 1.0)
        for ax in self.ax_resp:
            ax.set_xlim(0, duration)
        self.run = {"kind": kind, "joint": joint, "pwm": pwm, "ms": ms, "labels": labels, "duration": duration,
                    "gains": [tuple(g) for g in self.gains], "stick": [tuple(v) for v in self.stick],
                    "t": [], "y": [[], []], "r": [[], []], "f": [], "y0": list(self.theta), "target": list(self.target),
                    "ms0": None, "wall0": time.perf_counter()}
        for j in (0, 1):                                               # y-range: from where it is to where it goes
            lo, hi = sorted((self.theta[j], self.target[j]))
            pad = max(5.0, 0.15 * (hi - lo))
            if kind == "test":
                pad = max(pad, 60.0)
            if ylims is not None:
                lo, hi = ylims[j]
                pad = max(3.0, 0.1 * (hi - lo))
            self.ax_resp[j].set_ylim(lo - pad, hi + pad)

    # ---------------- receiving ----------------
    def poll_arduino(self):
        """Every 10 ms: read everything the Arduino sent, then update the plots. A lost USB link is caught and
        reported (otherwise the error would stop this loop and the GUI would freeze at its last values)."""
        now = time.perf_counter()
        gap, self.last_poll = now - self.last_poll, now
        if self.runner is not None and self.runner["phase"] == "draw" and gap > 0.12:
            self.runner["late"] = self.runner.get("late", 0) + 1     # the Arduino stops a stream after 150 ms of silence
            self.set_problem("behind", "WARNING", f"The laptop fell behind while drawing (a {gap * 1000:.0f} ms pause; "
                             f"{self.runner['late']} so far). The Arduino holds the pencil if nothing comes for 150 ms.",
                             "Other programs busy? Laptop on battery saver? Window being dragged / resized?",
                             "Close other programs, plug in the charger, don't touch the window while drawing.")
        try:
            if self.link_ok:
                for _ in range(100):                                  # at most 100 lines per poll
                    data = self.mc.read_data()
                    if not data:
                        break
                    self.handle_line(data)
            self.health_check()
            drawing = self.runner is not None and self.runner["phase"] == "draw"
            if now - self.last_draw > (REDRAW_DRAWING_S if drawing else REDRAW_S):
                self.redraw()
        except (serial.SerialException, OSError) as err:
            self.link_lost(err)
            self.root.after(1000, self.poll_arduino)
            return
        self.root.after(10, self.poll_arduino)

    def health_check(self):
        """Checks that do not need a new line: no data at all, joint not moving, stuck short, runaway."""
        now = time.perf_counter()
        if self.link_ok and (now - (self.last_rx or self.t_start)) > NO_DATA_S + (2.0 if self.last_rx is None else 0):
            self.set_problem("nodata", "PROBLEM", "No data from the Arduino.",
                             "Is pid_control_r9.ino uploaded? Right COM port (--port)? Baud 115200? Serial Monitor closed?",
                             "Upload pid_control_r9.ino, close the Serial Monitor, restart the GUI with the right --port.")
        run = self.run
        if self.check_move(run):                                     # wrong way: already stopped
            return
        if (run is None or run["kind"] in ("move", "path")) and not any(self.test_running()):
            for j in (0, 1):
                not_moved = run is not None and abs(self.theta[j] - run["y0"][j]) <= RESOLUTION[j] + 0.01
                moving_now = now - self.theta_moved < 0.5               # a stuck joint is "stuck", not a runaway
                if (abs(self.theta[j] - self.ref[j]) > RUNAWAY[j] and not not_moved and moving_now
                        and "runaway" not in self.problems):
                    self.emergency_stop(j, f"Joint {j + 1} is {self.theta[j] - self.ref[j]:+.0f} {UNITS[j]} away "
                                        "from where it should be - out of control.", "Direction (motor or encoder "
                                        "wires swapped), skipped encoder counts, a jam, pushed by hand.", "Check the "
                                        "joint directions in the Tune tab with a small motor test, then re-zero.",
                                        "runaway")
                    return

    def check_move(self, run):
        """During a point-to-point move: a joint that does not move at all, or moves the WRONG way (-> STOP)."""
        if run is None or run["kind"] != "move" or not run["t"]:
            return False
        t = run["t"][-1]
        for j in (0, 1):
            thr = 3 * RESOLUTION[j] + (2.0 if j == 0 else 8.0)
            asked = run["target"][j] - run["y0"][j]
            ref_done = self.ref[j] - run["y0"][j]
            moved = self.theta[j] - run["y0"][j]
            if abs(ref_done) > thr and abs(moved) <= RESOLUTION[j] + 0.01 and t > 0.6:
                self.set_problem("notmoving", "PROBLEM", f"Joint {j + 1} is NOT moving: the reference moved "
                                 f"{ref_done:+.0f} {UNITS[j]} but the encoder still reads {self.theta[j]:.1f}.",
                                 f"Motor power (12 V on the L298N), the motor wires and EN/IN pins of joint {j + 1}, "
                                 f"its encoder (5 V, GND shared, A/B wires), a jam.", "Fix the wiring (run "
                                 "wiring_test.ino), or if it hums but doesn't turn: free the jam / raise minPwm.")
            if abs(asked) > thr and moved * asked < 0 and abs(moved) > thr and "wrongdir" not in self.problems:
                self.emergency_stop(j, f"Joint {j + 1} moved the WRONG way ({moved:+.1f} {UNITS[j]} while "
                                       f"{asked:+.1f} was asked).", "Motor wires (+/-) or encoder A/B swapped on "
                                       f"joint {j + 1} (positive feedback), or the direction sign in fk_and_ik_r9.py.",
                                    "Swap the two motor wires OR the encoder A/B wires of that joint (not both), "
                                    "then press Clear fault / re-zero.", "wrongdir")
                return True
        return False

    def test_running(self):
        r = self.run
        return [bool(r and r["kind"] == "test" and r["t"] and r["t"][-1] <= r["ms"] / 1000.0 + 0.2 and r["joint"] == j)
                for j in (0, 1)]

    def emergency_stop(self, j, problem, check, fix, key):
        if self.runner is not None:
            self.finish_path(f"STOPPED: {problem} See the box at the top.")
        self.stop_all()
        self.run = None
        self.set_problem(key, "PROBLEM", problem + " The robot was STOPPED.", check, fix)

    def handle_line(self, data):
        d = parse_line(data)
        self.log_line(data)
        if d is None:
            return                                                    # ignore anything that is not a data line
        now = time.perf_counter()
        self.last_rx = now
        self.clear_problem("nodata")
        if d["ms"] is None:
            self.set_problem("oldfw", "WARNING", "Wrong firmware: the Arduino sends no clock or reference.",
                             "Which .ino is uploaded?", "Upload pid_control_r9.ino (time responses and the "
                             "drawing checks need its 6-number lines).")
        else:
            if self.last_ms is not None and d["ms"] < self.last_ms - 500:
                self.stop_path(quiet=True)
                self.run = None
                self.target = list(d["angle"])
                self.calib.invalidate("The Arduino restarted")
                self.set_problem("restart", "WARNING", "The Arduino RESTARTED (its clock went back). It now counts "
                                 "its angles from wherever the arm was at the restart.", "USB cable / power dips, the "
                                 "motors' supply browning out the Arduino, the IDE uploading.", "Move the arm to the "
                                 "zero pose (joint 1 straight, worm mid-stroke) and re-zero (Clear fault), or restart "
                                 "the Arduino there.")
            self.last_ms = d["ms"]
        if d["angle"] != self.theta:
            self.theta_moved = now
        ref = d["ref"] if d["ref"] is not None else list(self.target)
        if ref != self.ref:
            self.ref_moved = now
        self.theta = d["angle"]                                       # OUTPUT angle (= encoder angle if comp. off)
        self.off = d.get("off", [0.0, 0.0])
        self.ref = ref
        self.update_flags(d["flags"])
        self.trail.append(fk.tool_xy(*self.theta))                    # measured pencil position (forward kinematics)
        if len(self.trail) > TRAIL_LEN:
            del self.trail[0]
        if self.run:
            run = self.run
            if d["ms"] is None:                                       # no clock in the line -> use the PC's clock
                t = time.perf_counter() - run["wall0"]
            else:                                                     # the Arduino's clock (even spacing)
                if run["ms0"] is None:
                    run["ms0"] = d["ms"]
                t = (d["ms"] - run["ms0"]) / 1000.0
            run["t"].append(t)
            run["f"].append(d["flags"])
            for j in (0, 1):                                          # motor test: the MOTOR's own angle (the
                y = self.theta[j] + (self.off[j] if run["kind"] == "test" else 0.0)   # dead band would look like a lag)
                run["y"][j].append(y)
                run["r"][j].append(self.ref[j])
            if t >= run["duration"]:
                self.finish_run()

    def log_line(self, data):
        """Received from Arduino: shown on the Control and the Tune tab (last 200 lines)."""
        for box in (self.log, self.log2):
            box.insert(tk.END, data + "\n")
            box.see(tk.END)
        self.log_lines += 1
        if self.log_lines > 200:
            for box in (self.log, self.log2):
                box.delete("1.0", "2.0")
            self.log_lines -= 1

    def update_flags(self, flags):
        if flags == self.flags:
            return
        self.flags = flags
        faults = [j + 1 for j in (0, 1) if flags & (1 << j)]
        skipped = [j + 1 for j in (0, 1) if flags & (4 << j)]
        if faults:
            self.stop_path(quiet=True)
            self.set_problem("fault", "PROBLEM", f"FAULT: joint {' and '.join(map(str, faults))} switched off - it "
                             "went more than 15 deg past its limit.", "Direction of that joint (motor or encoder wires "
                             "swapped -> it runs away), skipped counts, or it was pushed by hand.", "Move the arm by "
                             "hand to the zero pose, press Clear fault, then Go to (0, 0).")
        else:
            self.clear_problem("fault")
        if skipped:
            self.set_problem("skipped", "WARNING", f"Joint {' and '.join(map(str, skipped))} encoder SKIPPED counts: "
                             "its angle (and the pencil position) may be wrong.", "Encoder wires / solder joints, both "
                             "encoders on interrupt pins (ENCODER_WIRING 2), speed too high.", "Fix the wiring, slow "
                             "the joint (vmax), then re-zero at the zero pose.")
        else:
            self.clear_problem("skipped")
        self.lbl_fault.config(text="")

    def record_run(self, run):
        """Keep a finished run (numbered) for Save runs (CSV) / Save run plots."""
        run["no"] = len(self.runs) + 1
        run["when"] = time.strftime("%H:%M:%S")
        self.runs.append(run)
        kinds = {}
        for r in self.runs:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        self.lbl_runs.config(text=f"{len(self.runs)} runs recorded (" +
                             ", ".join(f"{n} {k}" for k, n in kinds.items()) + "). Last: run "
                             f"{run['no']} ({run['kind']}): {run.get('result', '')}")

    def finish_run(self):
        run, self.run = self.run, None
        if not run["t"]:
            return
        self.record_run(run)
        self.draw_run(run)                                            # final bold curves stay on the plot
        for j in (0, 1):
            line, = self.ax_resp[j].plot(run["t"], run["y"][j], lw=1, alpha=0.5, label=run["labels"][j])
            self.run_lines.append((j, line))
        while len(self.run_lines) > 10:                               # keep the last 5 runs (2 lines each)
            self.run_lines.pop(0)[1].remove()
        for ax in self.ax_resp:
            ax.legend(loc="lower right", fontsize=8)
        if run["kind"] == "path":                                     # drawing: the path report is written by the runner
            run.setdefault("result", "drawing (stopped before the end)")
            return
        if run["kind"] == "test":
            self.target[run["joint"]] = self.theta[run["joint"]]         # the Arduino now holds where the test ended
            report = self.test_report(run)
            run["result"] = report.split("\n")[0]
            self.lbl_metrics.config(text=report)
            self.lbl_feedback.config(text="")
            return
        lines, run["metrics"] = [], [None, None]
        final = [float(np.mean(run["y"][j][-5:])) for j in (0, 1)]
        short = []
        for j in (0, 1):
            err = run["target"][j] - final[j]
            if abs(run["r"][j][-1] - run["target"][j]) > 0.05:          # the Arduino's reference stopped elsewhere
                self.set_problem("clamped", "PROBLEM", f"The Arduino cut joint {j + 1}'s target short: asked "
                                 f"{run['target'][j]:.1f}, it went to {run['r'][j][-1]:.1f} {UNITS[j]}.",
                                 "lo / hi of that joint in pid_control_r9.ino vs WORM_MIN / WORM_MAX / SWING in "
                                 "fk_and_ik_r9.py.", "Make the limits the same in both files and upload again.")
            elif abs(err) > max(2 * RESOLUTION[j], 1.0 if j == 0 else 2.0) + 0.01:
                short.append(f"joint {j + 1} stopped {err:+.1f} {UNITS[j]} short")
        if short:
            self.set_problem("short", "WARNING", "Target not reached: " + ", ".join(short) + ".",
                             "Stiction: the PID output is below the PWM the motor needs to move (minPwm too low, Ki "
                             "small), or a mechanical tight spot.", "Tune tab: run motor tests and Use test result "
                             "(feedforward), raise the boost rate (300-800), or raise minPwm in pid_control_r9.ino.")
        for j in (0, 1):
            m = step_metrics(run["t"], run["y"][j], run["y0"][j], run["target"][j], min_band=RESOLUTION[j])
            run["metrics"][j] = m
            if m is None:
                lines.append(f"Joint {j + 1}: step < 5 {UNITS[j]}, final error "
                             f"{run['target'][j] - np.mean(run['y'][j][-5:]):.2f} {UNITS[j]}")
            else:
                lines.append(f"Joint {j + 1}: rise {fmt(m['rise'], 's')}, overshoot {m['overshoot']:.1f} %,\n"
                             f"   settling {fmt(m['settling'], 's')}, steady-state error {m['sse']:.2f} {UNITS[j]}")
        goal = np.array(fk.tool_xy(*run["target"]))
        reached = np.array(fk.tool_xy(np.mean(run["y"][0][-5:]), np.mean(run["y"][1][-5:])))
        run["pen_err"] = float(np.hypot(*(reached - goal)))
        run["result"] = ("reached" if not short else "; ".join(short)) + f", pencil error {run['pen_err']:.1f} mm"
        lines.append(f"Run {run['no']}: pencil position error {run['pen_err']:.1f} mm  (encoder estimate)")
        self.lbl_metrics.config(text="\n".join(lines))

    def test_report(self, run):
        """Turn the motor tests of this joint into K, friction and suggested gains.
        With friction the steady speed is   w = K (PWM - P0)   (P0 = PWM eaten by friction), so ONE test cannot
        separate K from P0. With two or more tests at different PWM, a straight-line fit of w against PWM gives
        K (slope) and P0 (where the line crosses w = 0). P0 is a good value for minPwm in pid_control_r9.ino."""
        j, pwm = run["joint"], run["pwm"]
        t_end = run["ms"] / 1000.0
        hit = [t for t, f in zip(run["t"], run["f"]) if f & (1 << j)]
        if hit:                                     # the joint ran past its limit and was switched off:
            t_end = min(t_end, hit[0] - 0.02)       # only use the data from before that
        res = motor_test_model(run["t"], run["y"][j], t_end)
        if res is not None and (abs(res[0]) < MIN_TEST_SPEED[j] or not 0.0 <= res[1] <= 1.0):
            res = None                              # barely crept, or never reached a steady speed: not usable
        if hit:
            self.lbl_fault.config(text=f"Joint {j + 1} reached its safety limit during the test (data before it is "
                                       f"used). Press Zero position, start nearer the other end or use a shorter time.")
        if res is None:
            return (f"Motor test joint {j + 1}: did NOT move (properly) at PWM {pwm}. This test is not used.\n"
                    f"-> its stiction is above {abs(pwm)} PWM: try a higher PWM with a SHORT time (300-500 ms).\n"
                    f"   If the motor hums but nothing turns, it is stalled: stop and check for a jam or the encoder.")
        w, tau = res
        self.tests[j].append((abs(pwm), abs(w), tau))
        text = f"Motor test joint {j + 1} at PWM {pwm}: speed {w:.0f} {UNITS[j]}/s, tau = {tau * 1000:.0f} ms"
        pwms = {p for p, _, _ in self.tests[j]}
        if len(pwms) < 2:
            return text + "\nRun another test at a different PWM (e.g. +40) to get K and friction."
        P, W, TAU = (np.array(v, dtype=float) for v in zip(*self.tests[j]))
        K, c = np.polyfit(P, W, 1)
        p0, tau_avg = (-c / K if K > 0 else -1.0), float(np.mean(TAU))
        if K <= 0 or not 0 <= p0 < 255:
            self.tests[j].clear()
            return text + "\nTests disagree (speed does not rise with PWM as expected). Results cleared: repeat them."
        self.model[j] = (float(K), float(max(p0, 0.0)), tau_avg)
        self.btn_ff.state(["!disabled"])
        lines = [text, f"From {len(P)} tests: K = {K:.2f} ({UNITS[j]}/s)/PWM, friction P0 = {p0:.0f} PWM "
                       f"(-> minPwm), tau = {tau_avg * 1000:.0f} ms",
                 f"Motor model [L4]: G_m(s) = Theta(s)/U(s) = K / (s (tau s + 1)) = {K / max(tau_avg, 1e-3):.0f} / "
                 f"(s (s + {1 / max(tau_avg, 1e-3):.1f}))",
                 "Closed loop with PD [L4]: s^2 + 2 zeta wn s + wn^2, zeta = 1 (no overshoot), wn = 4 / settling time",
                 "Suggested start gains (no overshoot):"]
        for name, settle in (("gentle", 0.4), ("fast", 0.2)):
            kp, ki, kd = suggest_gains(K, tau_avg, settle=settle)
            lines.append(f"   {name} (settles in {settle} s): Kp = {kp:.3g}, Ki = {ki:.3g}, Kd = {kd:.3g}")
        return "\n".join(lines)

    # ---------------- saving runs ----------------
    def runs_folder(self):
        folder = os.path.join(RUNS_DIR, time.strftime("runs_%Y%m%d_%H%M%S"))
        os.makedirs(folder, exist_ok=True)
        return folder

    def save_runs_csv(self, folder=None):
        """runs_YYYYmmdd_HHMMSS/:
             joint1_measured_deg.csv, joint2_measured_wormdeg.csv, joint1_reference_deg.csv, joint2_reference_wormdeg.csv
                 time (s) on a 10 ms grid, then ONE COLUMN PER RUN (blank after that run ended)
             runs_summary.csv      one row per run: start, target, gains, rise, overshoot, settling, sse, RMSE, result
             run_NN_pencil_xy.csv  each drawing: time, measured pencil x, y, planned x, y"""
        if not self.runs:
            self.lbl_feedback.config(text="No runs to save yet: move, test or draw first.")
            return None
        try:
            folder = folder or self.runs_folder()
            t_end = max(r["t"][-1] for r in self.runs)
            grid = np.round(np.arange(0.0, t_end + 0.005, 0.01), 2)
            names = [f"run{r['no']:02d}_{r['kind']}" for r in self.runs]
            for key, j, fname in (("y", 0, "joint1_measured_deg.csv"), ("y", 1, "joint2_measured_wormdeg.csv"),
                                  ("r", 0, "joint1_reference_deg.csv"), ("r", 1, "joint2_reference_wormdeg.csv")):
                cols = []
                for r in self.runs:
                    t, y = np.asarray(r["t"]), np.asarray(r[key][j], dtype=float)
                    v = np.interp(grid, t, y)                         # same 10 ms grid for every run
                    cols.append(["" if g > t[-1] + 1e-9 else f"{x:.3f}" for g, x in zip(grid, v)])
                with open(os.path.join(folder, fname), "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["time_s"] + names)
                    for i, g in enumerate(grid):
                        w.writerow([f"{g:.2f}"] + [c[i] for c in cols])
            with open(os.path.join(folder, "runs_summary.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["run", "time", "kind", "j1_start", "j2_start", "j1_target", "j2_target",
                            "j1_final", "j2_final", "j1_Kp", "j1_Ki", "j1_Kd", "j2_Kp", "j2_Ki", "j2_Kd",
                            "j1_dither", "j1_boost_rate", "j2_dither", "j2_boost_rate",
                            "j1_rise_s", "j1_overshoot_pct", "j1_settling_s", "j1_sse",
                            "j2_rise_s", "j2_overshoot_pct", "j2_settling_s", "j2_sse",
                            "pencil_error_mm", "path_rmse_mm", "path_max_mm", "test_joint", "test_pwm", "result",
                            "path_time_matched_rmse_mm", "path_time_matched_mean_mm", "path_time_matched_std_mm",
                            "path_time_matched_max_mm", "speed_profile"])
                for r in self.runs:
                    m = r.get("metrics") or [None, None]
                    met = []
                    for j in (0, 1):
                        mj = m[j] or {}
                        met += [mj.get("rise"), mj.get("overshoot"), mj.get("settling"), mj.get("sse")]
                    final = [float(np.mean(r["y"][j][-5:])) for j in (0, 1)]
                    row = [r["no"], r["when"], r["kind"], *r["y0"], *r["target"], *final, *r["gains"][0],
                           *r["gains"][1], *r["stick"][0], *r["stick"][1], *met, r.get("pen_err"), r.get("rmse"),
                           r.get("dev_max"), None if r["joint"] is None else r["joint"] + 1, r["pwm"], r.get("result", ""),
                           r.get("tm_rmse"), r.get("tm_mean"), r.get("tm_std"), r.get("tm_max"), r.get("profile")]
                    w.writerow(["" if v is None else (f"{v:.4g}" if isinstance(v, float) else v) for v in row])
            for r in self.runs:
                if r["kind"] != "path":
                    continue
                xy = np.array([fk.tool_xy(a, b) for a, b in zip(*r["y"])])
                smp = r.get("plan_samples")
                with open(os.path.join(folder, f"run_{r['no']:02d}_pencil_xy.csv"), "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["time_s", "x_measured_mm", "y_measured_mm", "x_planned_mm", "y_planned_mm"])
                    for t, (x, y) in zip(r["t"], xy):
                        if smp is not None:
                            k = min(int(np.searchsorted(smp[:, 0], t, side="right")) - 1, len(smp) - 1)
                            px, py = fk.tool_xy(*smp[max(k, 0), 1:3])
                            w.writerow([f"{t:.2f}", f"{x:.2f}", f"{y:.2f}", f"{px:.2f}", f"{py:.2f}"])
                        else:
                            w.writerow([f"{t:.2f}", f"{x:.2f}", f"{y:.2f}", "", ""])
        except OSError as err:
            self.lbl_feedback.config(text=f"Could not save the runs: {err}")
            return None
        self.lbl_feedback.config(text=f"Saved {len(self.runs)} runs (CSV) to {folder}")
        return folder

    def save_run_plots(self, folder=None):
        """One PNG per run, each on its OWN figure (never overlaid). Drawings get a planned-vs-measured path panel."""
        if not self.runs:
            self.lbl_feedback.config(text="No runs to plot yet: move, test or draw first.")
            return None
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        try:
            folder = folder or self.runs_folder()
            for r in self.runs:
                path = r["kind"] == "path"
                fig = Figure(figsize=(11 if path else 8, 6), dpi=110, layout="constrained")
                FigureCanvasAgg(fig)
                grid = fig.add_gridspec(2, 2 if path else 1)
                for j in (0, 1):
                    ax = fig.add_subplot(grid[j, 0])
                    ax.plot(r["t"], r["r"][j], "-", color="#f59e0b", lw=2, label="smooth reference")
                    ax.plot(r["t"], r["y"][j], "-", color=PINK_DARK, lw=1.5, drawstyle="steps-post", label="measured")
                    if r["kind"] == "move":
                        ax.axhline(r["target"][j], ls="--", color="#2563eb", lw=1.2, label="target")
                    m = (r.get("metrics") or [None, None])[j]
                    if m:
                        ax.set_title(f"Joint {j + 1}: rise {fmt(m['rise'], 's')}, overshoot {m['overshoot']:.1f} %, "
                                     f"settling {fmt(m['settling'], 's')}, sse {m['sse']:.2f} {UNITS[j]}", fontsize=9)
                    else:
                        ax.set_title(f"Joint {j + 1}", fontsize=9)
                    ax.set_ylabel(f"angle ({UNITS[j]})")
                    ax.grid(True, alpha=0.4)
                    ax.legend(fontsize=8, loc="best")
                ax.set_xlabel("time since command (s)  [Arduino clock]")
                g1, g2 = r["gains"]
                fig.suptitle(f"Run {r['no']} ({r['kind']}, {r['when']}): {r.get('result', '')}\n"
                             f"J1 Kp={g1[0]:g} Ki={g1[1]:g} Kd={g1[2]:g}   J2 Kp={g2[0]:g} Ki={g2[1]:g} Kd={g2[2]:g}",
                             fontsize=10)
                if path:
                    ax = fig.add_subplot(grid[:, 1])
                    pts = r.get("plan_pts")
                    if pts is not None:
                        ax.plot(pts[:, 0], pts[:, 1], "--", color="#2563eb", lw=1.5, label="planned")
                    xy = np.array([fk.tool_xy(a, b) for a, b in zip(*r["y"])])
                    ax.plot(xy[:, 0], xy[:, 1], "-", color=PINK_DARK, lw=1.2, label="measured (encoders + FK)")
                    ax.set_aspect("equal")
                    ax.set_xlabel("x (mm)")
                    ax.set_ylabel("y (mm)")
                    ax.set_title(r.get("desc", "path"), fontsize=9)
                    ax.grid(True, alpha=0.4)
                    ax.legend(fontsize=8)
                fig.savefig(os.path.join(folder, f"run_{r['no']:02d}_{r['kind']}.png"))
        except OSError as err:
            self.lbl_feedback.config(text=f"Could not save the plots: {err}")
            return None
        self.lbl_feedback.config(text=f"Saved {len(self.runs)} run plots (PNG) to {folder}")
        return folder

    # ---------------- drawing ----------------
    def draw_run(self, run):
        """Bold curves of the current run: target (dashed), smooth reference, measured."""
        for j in (0, 1):
            self.line_meas[j].set_data(run["t"], run["y"][j])
            self.line_ref[j].set_data(run["t"], run["r"][j])
            if run["kind"] == "move":
                self.line_goal[j].set_data([0, run["duration"]], [run["target"][j]] * 2)
            else:
                self.line_goal[j].set_data([], [])

    def redraw(self):
        self.last_draw = time.perf_counter()
        if self.run and self.run["t"]:
            self.draw_run(self.run)
        for angles, line, pen in ((self.theta, self.arm_now, self.pen_now), (self.target, self.arm_goal, self.pen_goal)):
            shape, tool = fk.five_bar_points(*angles)
            line.set_data(shape[:, 0], shape[:, 1])
            pen.set_data([tool[0]], [tool[1]])
        if self.trail:
            xy = np.array(self.trail)
            self.trail_line.set_data(xy[:, 0], xy[:, 1])
        else:
            self.trail_line.set_data([], [])
        self.update_table()
        tool = fk.tool_xy(*self.theta)
        # [Lab 7.3] velocity ellipse: pencil displacement in 0.1 s for joint speeds on the unit circle x speed limits
        sig, U = fk.velocity_ellipse(*self.theta, joint_speed=VMAX)
        a = np.linspace(0, 2 * np.pi, 49)
        ell = (U @ np.diag(sig) @ np.vstack([np.cos(a), np.sin(a)])) * ELLIPSE_S
        self.ellipse_line.set_data(tool[0] + ell[0], tool[1] + ell[1])
        mu, kappa = fk.manipulability(*self.theta), fk.condition_index(*self.theta, joint_speed=VMAX)
        rel = self.to_home(*tool)
        self.update_position(tool, rel)
        self.lbl_state.config(text=(f"Joint 1 from home: {self.theta[0] - self.home[0]:.1f} deg   (encoder {self.theta[0]:.1f}, "
                                    f"reference {self.ref[0]:.1f})\n"
                                    f"Joint 2 from home: {self.theta[1] - self.home[1]:.1f} worm deg   (encoder "
                                    f"{self.theta[1]:.1f}, reference {self.ref[1]:.1f})\n"
                                    f"Pencil from home: ({rel[0]:.1f}, {rel[1]:.1f}) mm, reach {fk.pencil_reach(self.theta[1]):.0f} mm "
                                    f"from the base\n"
                                    f"Manipulability mu = {mu:.3f}, condition index kappa = {kappa:.2f} "
                                    f"(1 = same speed every way, 0 = singular)"
                                    + ("" if not any(self.off) else
                                       f"\nBacklash offset: {self.off[0]:+.1f} deg, {self.off[1]:+.1f} worm deg "
                                       f"(motor = measured + offset)")))
        self.canvas.draw_idle()

    # ================================================================================================================
    # DRAW tab: the four modes. Planning is in paths_v5.py; this part only collects the inputs, previews, and runs.
    # ================================================================================================================
    def build_draw_tab(self, nb):
        d = ttk.Frame(nb, padding=8)
        nb.add(d, text="Draw")
        self.v_mode = tk.IntVar(value=2)
        self.v_ax, self.v_ay = tk.StringVar(value=""), tk.StringVar(value="")       # blank = where the pencil is
        self.v_bx, self.v_by = tk.StringVar(value="30"), tk.StringVar(value="30")    # all Draw numbers: mm FROM HOME
        self.v_shape = tk.StringVar(value="square")
        self.v_cx, self.v_cy = tk.StringVar(value="0"), tk.StringVar(value="0")       # 0, 0 = home = square centre
        self.v_size, self.v_rot = tk.StringVar(value="78"), tk.StringVar(value="0")
        self.v_straight = tk.BooleanVar(value=False)
        self.v_speed = tk.StringVar(value="15")
        self.v_profile = tk.StringVar(value="trapezoid")        # [L8.2] speed profile on each stroke
        self.plan, self.runner = None, None

        ttk.Label(d, text="Mode:").grid(row=0, column=0, sticky="w")
        for i, text in enumerate(("1  Point to point (A -> B, joints together)", "2  Straight line (A -> B)",
                                  "3  Shape", "4  Sequence of points"), start=1):
            ttk.Radiobutton(d, text=text, variable=self.v_mode, value=i,
                            command=self.preview_path).grid(row=i, column=0, columnspan=3, sticky="w")

        def pair(r, text, v1, v2):
            ttk.Label(d, text=text).grid(row=r, column=0, sticky="w", pady=1)
            box = ttk.Frame(d)
            box.grid(row=r, column=1, columnspan=2, sticky="w")
            ttk.Entry(box, textvariable=v1, width=7).pack(side="left")
            ttk.Entry(box, textvariable=v2, width=7).pack(side="left", padx=4)

        def single(r, text, var):
            ttk.Label(d, text=text).grid(row=r, column=0, sticky="w", pady=1)
            ttk.Entry(d, textvariable=var, width=7).grid(row=r, column=1, sticky="w")

        ttk.Separator(d).grid(row=5, column=0, columnspan=3, sticky="ew", pady=6)
        ttk.Label(d, text="Modes 1, 2:", style="Warn.TLabel", foreground=INK).grid(row=6, column=0, sticky="w")
        pair(7, "Start x, y from home (mm), blank = pencil", self.v_ax, self.v_ay)
        pair(8, "End x, y from home (mm)", self.v_bx, self.v_by)
        ttk.Label(d, text="Mode 3:", style="Warn.TLabel", foreground=INK).grid(row=9, column=0, sticky="w", pady=(6, 0))
        ttk.Label(d, text="Shape").grid(row=10, column=0, sticky="w")
        ttk.Combobox(d, textvariable=self.v_shape, values=("square", "diamond", "star", "circle"), width=9,
                     state="readonly").grid(row=10, column=1, sticky="w")
        pair(11, "Centre x, y from home (mm)", self.v_cx, self.v_cy)
        single(12, "Size (mm): side / width / radius", self.v_size)
        single(13, "Rotation (deg)", self.v_rot)
        ttk.Button(d, text="Use calibrated square", command=self.use_calibrated_square).grid(row=13, column=2,
                                                                                               sticky="w")
        ttk.Label(d, text="Mode 4: one 'x, y' per line", style="Warn.TLabel",
                  foreground=INK).grid(row=14, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.seq_text = tk.Text(d, height=5, width=24, bg=PINK_PANEL, fg=INK, relief="flat")
        self.seq_text.insert("1.0", "0, 0\n-10, 30\n20, -20\n-20, -30")         # mm from home
        self.seq_text.grid(row=15, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(d, text="straight lines\nbetween points", variable=self.v_straight,
                        command=self.preview_path).grid(row=15, column=2, sticky="nw", padx=4)
        ttk.Separator(d).grid(row=16, column=0, columnspan=3, sticky="ew", pady=6)
        single(17, "Pencil speed (mm/s)", self.v_speed)
        ttk.Label(d, text="Speed profile [L8.2]").grid(row=18, column=0, sticky="w", pady=1)
        ttk.Combobox(d, textvariable=self.v_profile, values=tuple(paths.PROFILES), width=9,
                     state="readonly").grid(row=18, column=1, sticky="w")
        buttons = ttk.Frame(d)
        buttons.grid(row=20, column=0, columnspan=3, sticky="w", pady=6)
        ttk.Button(buttons, text="Preview", command=self.preview_path).pack(side="left")
        self.btn_run = ttk.Button(buttons, text="Run", style="Accent.TButton", command=self.run_path)
        self.btn_run.pack(side="left", padx=6)
        ttk.Button(buttons, text="STOP", command=self.stop_path).pack(side="left")
        self.lbl_draw = ttk.Label(d, text="Choose a mode and press Preview.", justify="left", wraplength=330)
        self.lbl_draw.grid(row=21, column=0, columnspan=3, sticky="w")

    def use_calibrated_square(self):
        """Mode 3 = a square on the calibrated square (centre, side, rotation from the Calibrate tab)."""
        sq = self.square.get("calibrated")
        if sq is None:
            self.lbl_draw.config(text="No calibration yet: record the points on the Calibrate tab.")
            return
        self.v_mode.set(3)
        self.v_shape.set("square")
        c_h = self.to_home(*sq["centre"])
        self.v_cx.set(f"{c_h[0]:.1f}")
        self.v_cy.set(f"{c_h[1]:.1f}")
        self.v_size.set(f"{sq['side']:.1f}")
        self.v_rot.set(f"{square_rotation_in_frame(sq, self.axes):.1f}")
        self.preview_path()

    def pencil_now(self):
        return tuple(float(v) for v in fk.tool_xy(*self.theta))

    def build_plan(self):
        """Read the Draw tab -> a plan. Raises ValueError with a message the user can act on.
           kind "stream": a path drawn at constant speed (modes 2, 3, 4 straight) - samples from paths.time_path
           kind "joint":  one or more point-to-point moves (modes 1, 4 not straight) - joint targets"""
        mode = self.v_mode.get()
        speed = float(self.v_speed.get())
        if not 1 <= speed <= 100:
            raise ValueError("pencil speed must be 1..100 mm/s")
        if mode in (1, 2):
            a_h = (self.to_home(*self.pencil_now()) if not self.v_ax.get().strip()
                   else (float(self.v_ax.get()), float(self.v_ay.get())))          # typed numbers are FROM HOME
            b_h = (float(self.v_bx.get()), float(self.v_by.get()))
            a, b = self.to_base(*a_h), self.to_base(*b_h)                   # planning works in robot-base mm
            if mode == 1:
                q_goal = fk.inverse_kinematics(*b)
                return {"kind": "joint", "targets": [q_goal], "preview": paths.joint_move_curve(self.theta, q_goal),
                        "desc": f"Mode 1: joints move together to ({b_h[0]:g}, {b_h[1]:g}) - the pencil follows a CURVE"}
            pts = paths.line(a, b)
            desc = f"Mode 2: straight line ({a_h[0]:.1f}, {a_h[1]:.1f}) -> ({b_h[0]:g}, {b_h[1]:g})"
        elif mode == 3:
            c = (float(self.v_cx.get()), float(self.v_cy.get()))    # from home: the shape is made in the home frame
            size, rot, shape = float(self.v_size.get()), float(self.v_rot.get()), self.v_shape.get()
            if size <= 0:
                raise ValueError("size must be positive")
            pts = {"square": lambda: paths.square(c, size, rot), "diamond": lambda: paths.diamond(c, size, None, rot),
                   "star": lambda: paths.star(c, size, 5, rot), "circle": lambda: paths.circle(c, size)}[shape]()
            pts = [self.to_base(*p) for p in pts]                    # ... then turned into robot-base mm
            desc = f"Mode 3: {shape}, size {size:g} mm, centre ({c[0]:g}, {c[1]:g}) from home"
        else:
            pts = [self.to_base(*p) for p in paths.parse_points(self.seq_text.get("1.0", "end"))]   # from home
            if not self.v_straight.get():
                targets, curve, q = [], [], tuple(self.theta)
                for p in pts:
                    q_next = fk.inverse_kinematics(*p)
                    targets.append(q_next)
                    curve += paths.joint_move_curve(q, q_next)
                    q = q_next
                return {"kind": "joint", "targets": targets, "preview": curve,
                        "desc": f"Mode 4: {len(pts)} point-to-point moves"}
            if len(pts) < 2:
                raise ValueError("straight lines need at least 2 points")
            desc = f"Mode 4: {len(pts)} points joined by straight lines"
        bad = paths.check_path(pts)
        if bad:
            bh = self.to_home(bad[0], bad[1])
            raise ValueError(f"not reachable at ({bh[0]:.1f}, {bh[1]:.1f}) mm from home: {bad[2]}")
        profile = self.v_profile.get()
        samples, used = paths.time_path(pts, speed, profile=profile)
        slow = "" if min(used) >= speed - 1e-6 else f" (slowed to {min(used):.1f} mm/s where a joint would be too fast)"
        return {"kind": "stream", "points": pts, "samples": samples, "preview": pts, "profile": profile,
                "desc": f"{desc}: {samples[-1, 0]:.1f} s at {'up to ' if profile != 'trapezoid' else ''}{speed:g} mm/s, "
                        f"{profile} profile{slow}"}

    def preview_path(self):
        """Show the plan as a red dotted line (start = big red dot). Nothing is sent to the robot."""
        try:
            self.plan = self.build_plan()
        except ValueError as err:
            self.plan = None
            self.arm_preview.set_data([], [])
            self.pen_preview.set_data([], [])
            self.lbl_draw.config(text=f"Cannot draw this: {err}")
            self.btn_run.state(["disabled"])
            self.canvas.draw_idle()
            return
        xy = np.array(self.plan["preview"])
        self.arm_preview.set_data(xy[:, 0], xy[:, 1])
        start = xy[0] if self.plan["kind"] == "stream" else xy[-1]
        self.pen_preview.set_data([start[0]], [start[1]])
        self.lbl_draw.config(text=self.plan["desc"] + "\nPress Run. (The pencil first moves to the start point.)")
        self.btn_run.state(["!disabled"])
        self.canvas.draw_idle()

    def now(self):
        return time.perf_counter()

    def run_path(self):
        """Start the plan. A path is run as: move to its start (smooth joint move), wait until there, then stream the
        samples in real time. Point-to-point plans send one target, wait for arrival, send the next."""
        if self.runner is not None:
            self.lbl_draw.config(text="Already running - press STOP first.")
            return
        self.preview_path()
        if self.plan is None:
            return
        if self.plan["kind"] == "stream":
            q0 = self.plan["samples"][0, 1:3]
            self.runner = {"phase": "to_start", "plan": self.plan, "goal": tuple(q0), "t_sent": self.now(), "xy": []}
            self.send_target(float(q0[0]), float(q0[1]))
        else:
            self.runner = {"phase": "points", "plan": self.plan, "index": -1, "goal": None, "t_sent": 0.0, "xy": []}
        self.lbl_draw.config(text=self.plan["desc"] + "\nRunning...")
        self.root.after(20, self.path_tick)

    def arrival(self, goal, t_sent):
        """Has the arm arrived at goal? Returns (state, text):
           "there"   both joints within about one encoder count
           "close"   the Arduino's move is over and the joints have STOPPED within CLOSE_ENOUGH (stiction): go on
           "clamped" the Arduino's reference stopped somewhere else: its limits cut the target
           "stuck"   stopped further away for STALL_S seconds
           None      still on its way (text = how far to go)."""
        now = time.perf_counter()
        err = [goal[j] - self.theta[j] for j in (0, 1)]
        ref_at_goal = all(abs(self.ref[j] - goal[j]) < 0.05 for j in (0, 1))
        togo = f"{err[0]:+.1f} deg (joint 1), {err[1]:+.1f} worm deg (joint 2) to go"
        if ref_at_goal and abs(err[0]) <= RESOLUTION[0] + 0.55 and abs(err[1]) <= 3.0:
            return "there", "arrived"
        settled = now - max(t_sent, self.ref_moved) > 0.3              # the Arduino's reference has stopped
        still = now - self.theta_moved                                 # how long the joints have not moved
        if settled and not ref_at_goal and now - t_sent > 0.5:
            j = 0 if abs(self.ref[0] - goal[0]) >= 0.05 else 1
            return "clamped", (f"the Arduino stopped joint {j + 1} at {self.ref[j]:.1f} instead of {goal[j]:.1f} "
                               f"{UNITS[j]} (its limits in pid_control_r9.ino differ from fk_and_ik_r9.py)")
        if settled and still > 0.5 and all(abs(err[j]) <= CLOSE_ENOUGH[j] for j in (0, 1)):
            return "close", f"stopped close ({togo}) - stiction; drawing anyway"
        if settled and still > STALL_S:
            j = 0 if abs(err[0]) / CLOSE_ENOUGH[0] >= abs(err[1]) / CLOSE_ENOUGH[1] else 1
            return "stuck", (f"joint {j + 1} stopped {err[j]:+.1f} {UNITS[j]} short for {still:.0f} s ({togo})")
        return None, togo

    def arrival_failed(self, state, text, what):
        if state == "clamped":
            self.set_problem("clamped", "PROBLEM", f"Could not reach the {what}: {text}.", "lo / hi in "
                             "pid_control_r9.ino vs WORM_MIN / WORM_MAX / SWING in fk_and_ik_r9.py.",
                             "Make them the same and upload, or choose a smaller / more central shape.")
        else:
            self.set_problem("start", "PROBLEM", f"Could not reach the {what}: {text}.", "Stiction (the PID output "
                             "is below what the motor needs), a jam at that angle, the motor supply.", "Tune tab: "
                             "motor tests + Use test result, boost rate 300-800; or raise minPwm in pid_control_r9.ino.")
        self.finish_path(f"STOPPED: could not reach the {what}: {text}. See the box at the top.")

    def path_tick(self):
        """Runs every 20 ms while a plan is running (same root.after mechanism as poll_arduino)."""
        r = self.runner
        if r is None:
            return
        if r["phase"] == "points":                                  # point-to-point: next target after arrival
            state, text = (None, "") if r["goal"] is None else self.arrival(r["goal"], r["t_sent"])
            if state in ("clamped", "stuck"):
                self.arrival_failed(state, text, f"point {r['index'] + 1}")
                return
            if r["goal"] is not None and state is None:
                self.lbl_draw.config(text=f"{r['plan']['desc']}\nMove {r['index'] + 1} of "
                                          f"{len(r['plan']['targets'])}: {text}")
            if r["goal"] is None or state in ("there", "close"):
                r["index"] += 1
                if r["index"] >= len(r["plan"]["targets"]):
                    self.finish_path("Done.")
                    return
                r["goal"] = r["plan"]["targets"][r["index"]]
                r["t_sent"] = self.now()
                if not self.send_target(*r["goal"]):
                    self.finish_path("STOPPED: that point is out of range.")
                    return
                self.lbl_draw.config(text=f"{r['plan']['desc']}\nMove {r['index'] + 1} of {len(r['plan']['targets'])}")
            elif self.now() - r["t_sent"] > move_time(self.theta, r["goal"]) + 10.0:
                self.arrival_failed("stuck", "timed out", f"point {r['index'] + 1}")
                return
        elif r["phase"] == "to_start":                              # wait at the start point, then start streaming
            state, text = self.arrival(r["goal"], r["t_sent"])
            if state in ("there", "close"):
                smp = r["plan"]["samples"]
                r.update(phase="draw", t0=self.now(), sent=-1, start_note="" if state == "there" else text)
                self.clear_problem("start")
                ranges = [(min(smp[:, 1 + j].min(), self.theta[j]), max(smp[:, 1 + j].max(), self.theta[j])) for j in (0, 1)]
                self.start_run(kind="path", duration=smp[-1, 0] + 1.0, ylims=ranges)
                self.run["plan_pts"] = np.asarray(r["plan"]["points"], dtype=float)
                self.run["plan_samples"] = smp
                self.run["desc"] = r["plan"]["desc"]
                self.lbl_draw.config(text=f"{r['plan']['desc']}\nAt the start point ({text}). Drawing...")
            elif state in ("clamped", "stuck"):
                self.arrival_failed(state, text, "start point")
                return
            elif self.now() - r["t_sent"] > move_time(self.theta, r["goal"]) + 10.0:
                self.arrival_failed("stuck", f"timed out, {text}", "start point")
                return
            else:
                self.lbl_draw.config(text=f"{r['plan']['desc']}\nGoing to the start point: {text}")
        elif r["phase"] == "draw":                                  # stream the sample that is due now
            smp = r["plan"]["samples"]
            elapsed = self.now() - r["t0"]
            k = int(np.searchsorted(smp[:, 0], elapsed, side="right")) - 1
            if k > r["sent"]:
                _, q1, q2, v1, v2, _, _ = smp[k]
                self.send(f"P,{q1:.2f},{q2:.2f},{v1:.2f},{v2:.2f}")
                r["sent"] = k
            r["xy"].append(self.pencil_now())
            r.setdefault("t_xy", []).append(elapsed)                  # [L8.2] time of each measured point
            if k >= len(smp) - 1:
                q_end = smp[-1, 1:3]
                self.target = [float(q_end[0]), float(q_end[1])]
                self.send(f"{q_end[0]:.2f},{q_end[1]:.2f}")   # finish: settle exactly on the last point
                dev = np.array([paths.distance_to_path(p, r["plan"]["points"]) for p in r["xy"]])
                rmse = float(np.sqrt(np.mean(dev ** 2)))
                # [L8.2] time-matched absolute error: measured pencil vs the planned position at the same moment
                tm = paths.error_stats(paths.time_matched_errors(r["t_xy"], r["xy"], smp))
                late = r.get("late", 0)
                result = (f"max {dev.max():.1f} mm, mean {dev.mean():.1f} mm, RMSE {rmse:.2f} mm"
                          f" (nearest point); time-matched: accuracy {tm['mean']:.2f} mm, precision (sigma) "
                          f"{tm['std']:.2f} mm, RMSE {tm['rmse']:.2f} mm"
                          + (f", {late} laptop pauses" if late else ""))
                run = self.run if self.run is not None and self.run["kind"] == "path" else \
                    (self.runs[-1] if self.runs and self.runs[-1]["kind"] == "path" else None)
                if run is not None:
                    run.update(result=result, rmse=rmse, dev_max=float(dev.max()), dev_mean=float(dev.mean()),
                               tm_rmse=tm["rmse"], tm_mean=tm["mean"], tm_std=tm["std"], tm_max=tm["max"],
                               profile=r["plan"].get("profile", "trapezoid"))
                if rmse > RMSE_WARN_MM:
                    self.set_problem("rmse", "WARNING", f"Drawing error is high: RMSE {rmse:.1f} mm.",
                                     "Joint 1 stick-slip (steps in the joint 1 plot), laptop pauses (see above), "
                                     "speed too high, loose pen holder / backlash (not seen by the encoders).",
                                     "Lower the pencil speed (8-10 mm/s), Tune tab: feedforward + dither 20-40 on "
                                     "joint 1, close other programs.")
                else:
                    self.clear_problem("rmse")
                self.finish_path(f"Done. Distance from the planned path (encoder estimate): {result}."
                                 + (f"\nStart: {r['start_note']}" if r.get("start_note") else ""))
                return
        if self.flags & 3:                                          # a joint was switched off: give up
            self.finish_path("STOPPED: FAULT on a joint (see the box at the top).")
            return
        self.root.after(20, self.path_tick)

    def finish_path(self, message):
        desc = self.runner["plan"]["desc"] if self.runner else ""
        self.runner = None
        self.lbl_draw.config(text=f"{desc}\n{message}")
        self.lbl_metrics.config(text=message)

    def stop_path(self, quiet=False):
        """STOP: forget the plan and hold the joints where they are now. quiet: only forget the plan (the caller
        sends its own command)."""
        was_running = self.runner is not None
        self.runner = None
        if quiet:
            if was_running:
                self.lbl_draw.config(text="Drawing stopped.")
            return
        self.target = list(self.theta)
        self.send(f"{self.theta[0]:.2f},{self.theta[1]:.2f}")
        self.lbl_draw.config(text="Stopped. The robot holds where it is.")

    def run_forever(self):
        self.root.mainloop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, help="serial port of the Arduino (your port)")
    parser.add_argument("--backlash", default=None, help="backlash compensation widths 'joint1,joint2' (deg, worm "
                                                         "deg) sent at start-up instead of DEFAULT_BACKLASH, e.g. 13,217")
    parser.add_argument("--skip-calibration", action="store_true",
                        help="do not ask for the square calibration at start-up: reuse calibration_points.csv if saved")
    args = parser.parse_args()
    micro = ArduinoCommunication(port=args.port, baudrate=115200)
    if args.backlash:
        widths = [float(v) for v in args.backlash.split(",")]
        DEFAULT_BACKLASH[:] = [(w, rate) for w, (_, rate) in zip(widths, DEFAULT_BACKLASH)]
    gui = GUI(micro, title=f"Robot control ({args.port})", skip_calibration=args.skip_calibration)
    try:
        gui.run_forever()
    finally:
        micro.close()


if __name__ == "__main__":
    main()
