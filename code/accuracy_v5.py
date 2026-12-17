"""
Reach accuracy test ("Accuracy" tab of arduino_gui_r11.py). Also used to MEASURE the backlash width for the
compensation.

For each test point the robot moves, you measure the REAL reach with a ruler (base axis -> pencil tip) and type it in.
Three numbers are compared:
    target   the reach that was asked for
    encoder  the reach the GUI believes (forward kinematics of the measured worm angle)
    real     what the ruler says
    encoder - target = control error     (PID, stiction)
    real - encoder   = mechanical error  (backlash, worm float, wrong zero pose, wrong geometry): the encoder cannot see it
    real - target    = total error
Every point is visited moving OUT and moving IN, so backlash shows up as the difference between the two.
"""
import csv
import time
import tkinter as tk
from tkinter import ttk

import numpy as np

import fk_and_ik_r9 as fk

PRELOAD = 4.0       # mm: default take-up move beyond the first point of each pass, so it is approached from the right
                    # side. Without compensation it must exceed the dead band to be fair (set it in the tab).
SETTLE_S = 1.0      # s: wait after the Arduino's reference has stopped, before reading the encoder
GIVE_UP_DEG = 40.0  # worm deg: further than this from the target after settling = something is stuck, stop
FIELDS = ("repeat", "direction", "t1_deg", "target_mm", "encoder_mm", "real_mm",
          "control_error_mm", "mechanical_error_mm", "total_error_mm", "backlash_comp_j2")


# ---------------- pure functions (no GUI) ----------------
def make_steps(lo, hi, n, repeats, t1=0.0, preload=None):
    """The moves of a test: dicts {reach, record, direction, repeat, t1}. Raises ValueError if not possible.
    preload = take-up move (mm) before each pass; None = PRELOAD."""
    PRELOAD = globals()["PRELOAD"] if preload is None else preload
    if PRELOAD < 0:
        raise ValueError("take-up move must not be negative")
    if n < 2 or repeats < 1:
        raise ValueError("need at least 2 points and 1 repeat")
    if not lo < hi:
        raise ValueError("'from' reach must be smaller than 'to' reach")
    if lo - PRELOAD < fk.REACH_MIN - 1e-6 or hi + PRELOAD > fk.REACH_MAX + 1e-6:
        raise ValueError(f"reach must be {np.ceil((fk.REACH_MIN + PRELOAD) * 10) / 10:.1f} .. "
                         f"{np.floor((fk.REACH_MAX - PRELOAD) * 10) / 10:.1f} mm")
    if abs(t1) > fk.SWING:
        raise ValueError(f"joint 1 angle must be within +-{fk.SWING:g} deg")
    points = [float(r) for r in np.linspace(lo, hi, n)]
    steps = []
    for rep in range(1, repeats + 1):
        for direction, start, seq in (("out", lo - PRELOAD, points), ("in", hi + PRELOAD, points[::-1])):
            steps.append({"reach": start, "record": False, "direction": direction, "repeat": rep, "t1": t1})
            steps += [{"reach": r, "record": True, "direction": direction, "repeat": rep, "t1": t1} for r in seq]
    return steps


def worm_for_reach(r):
    return fk.inverse_kinematics(r, 0.0)[1]


def make_row(step, encoder, real, comp=0.0):
    """comp = joint 2 backlash compensation width (worm deg) in use, saved so before/after runs can be told apart."""
    target = step["reach"]
    values = (step["repeat"], step["direction"], step["t1"], target, encoder, real,
              encoder - target, real - encoder, real - target, float(comp))
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in zip(FIELDS, values)}


def summarise(rows):
    """Text summary of the recorded rows."""
    if not rows:
        return "No readings yet."
    lines = [f"{len(rows)} readings (mm):"]
    for key, name in (("control_error_mm", "control"),
                      ("mechanical_error_mm", "mechanical"),
                      ("total_error_mm", "total")):
        e = np.array([r[key] for r in rows])
        lines.append(f"{name}: mean {e.mean():+.2f}, RMS {np.sqrt(np.mean(e ** 2)):.2f}, worst {np.abs(e).max():.2f}")
    gaps = []                                      # in minus out at the same target = backlash / hysteresis
    for t in sorted({r["target_mm"] for r in rows}):
        side = {d: [r["mechanical_error_mm"] for r in rows if r["target_mm"] == t and r["direction"] == d]
                for d in ("out", "in")}
        if side["out"] and side["in"]:
            gaps.append(np.mean(side["in"]) - np.mean(side["out"]))
    if gaps:
        lines.append(f"Backlash (in - out): mean {np.mean(gaps):+.2f}, worst {np.abs(gaps).max():.2f}")
    width = backlash_width(rows)
    if width:
        per, med = width
        lines.append("Dead band from the ruler (worm deg, by target): " + ", ".join(f"{w:.0f}" for w in per)
                     + f"  -> median {med:.0f}")
    groups = {}
    for r in rows:
        groups.setdefault((r["target_mm"], r["direction"]), []).append(r["real_mm"])
    spread = [np.var(v, ddof=1) for v in groups.values() if len(v) > 1]
    if spread:
        lines.append(f"Repeatability (pooled SD of real reach): {np.sqrt(np.mean(spread)):.2f}")
    enc = np.array([r["encoder_mm"] for r in rows])
    if len(rows) >= 4 and np.ptp(enc) > 5:
        real = np.array([r["real_mm"] for r in rows])
        a, b = np.polyfit(enc, real, 1)
        left = real - (a * enc + b)
        lines.append(f"Fit: real = {a:.3f} x encoder {b:+.2f} (RMS left "
                     f"{np.sqrt(np.mean(left ** 2)):.2f})")
    return "\n".join(lines)


def backlash_width(rows):
    """Dead band in WORM DEGREES left by the compensation (or the whole dead band if it was off): at each target, the
    worm angle of the REAL reach coming in minus going out (same commanded angle, so the difference is the lost
    motion). Returns ([per target, in order], median) or None. Add it to the width in use to get the new width.
    The median ignores the first point of a pass that a too-short take-up move did not approach properly."""
    per = []
    for t in sorted({r["target_mm"] for r in rows}):
        side = {d: [r["real_mm"] for r in rows if r["target_mm"] == t and r["direction"] == d] for d in ("out", "in")}
        if side["out"] and side["in"]:
            w = [fk.psi_to_worm(fk.reach_to_psi(float(np.mean(side[d])))) for d in ("in", "out")]
            per.append(w[0] - w[1])               # in - out: > 0 = dead band left (too little compensation)
    return (per, float(np.median(per))) if per else None


def save_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


# ---------------- the tab ----------------
class AccuracyTab:
    def __init__(self, gui, notebook):
        self.gui = gui
        self.state = None            # None = idle, "moving", "waiting" (for the ruler reading)
        self.steps, self.index, self.rows = [], 0, []
        self.path = None
        f = ttk.Frame(notebook, padding=8)
        notebook.add(f, text="Accuracy")
        lo = np.ceil(fk.REACH_MIN + PRELOAD + 4)
        hi = np.floor(fk.REACH_MAX - PRELOAD - 4)
        self.v = {k: tk.StringVar(value=s) for k, s in (("lo", f"{lo:g}"), ("hi", f"{hi:g}"), ("n", "5"),
                  ("rep", "2"), ("t1", "0"), ("off", "0"), ("pre", f"{PRELOAD:g}"), ("real", ""))}
        for r, (key, text) in enumerate((("lo", "From reach (mm)"), ("hi", "To reach (mm)"), ("n", "Number of points"),
                                         ("rep", "Repeats"), ("t1", "Joint 1 angle (deg)"),
                                         ("off", "Add to ruler reading (mm)"), ("pre", "Take-up move (mm)"))):
            ttk.Label(f, text=text).grid(row=r, column=0, sticky="w", pady=1)
            ttk.Entry(f, textvariable=self.v[key], width=8).grid(row=r, column=1, padx=4)
        b = ttk.Frame(f)
        b.grid(row=7, column=0, columnspan=3, sticky="w", pady=6)
        ttk.Button(b, text="Start test", style="Accent.TButton", command=self.start).pack(side="left")
        ttk.Button(b, text="STOP", command=self.stop).pack(side="left", padx=6)
        ttk.Button(b, text="Show plot", command=self.plot).pack(side="left")
        self.lbl = ttk.Label(f, text="Zero the robot at its home pose first.", wraplength=320, justify="left")
        self.lbl.grid(row=8, column=0, columnspan=3, sticky="w")
        ttk.Label(f, text="Ruler reading (mm)").grid(row=9, column=0, sticky="w", pady=4)
        self.entry = ttk.Entry(f, textvariable=self.v["real"], width=8)
        self.entry.grid(row=9, column=1, padx=4)
        self.entry.bind("<Return>", lambda _e: self.record())
        self.btn_rec = ttk.Button(f, text="Record", command=self.record)
        self.btn_rec.grid(row=9, column=2, sticky="ew")
        self.btn_rec.state(["disabled"])
        c = ttk.Frame(f)
        c.grid(row=10, column=0, columnspan=3, sticky="w")
        ttk.Button(c, text="Skip point", command=self.skip).pack(side="left")
        ttk.Button(c, text="Undo last reading", command=self.undo).pack(side="left", padx=6)
        cols = (("direction", "dir", 34), ("target_mm", "target", 64), ("encoder_mm", "encoder", 72),
                ("real_mm", "real", 64), ("total_error_mm", "error", 60))
        self.table = ttk.Treeview(f, columns=[k for k, _, _ in cols], show="headings", height=5)
        for key, name, width in cols:
            self.table.heading(key, text=name)
            self.table.column(key, width=width, anchor="e")
        self.table.grid(row=11, column=0, columnspan=3, sticky="w", pady=6)
        self.lbl_sum = ttk.Label(f, text="", wraplength=320, justify="left")
        self.lbl_sum.grid(row=12, column=0, columnspan=3, sticky="w")
        self.mark_enc, = gui.ax_ws.plot([], [], "+", color="black", ms=9, label="accuracy: encoder")
        self.mark_real, = gui.ax_ws.plot([], [], "x", color="#15803d", ms=8, label="accuracy: real (ruler)")
        gui.ax_ws.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7)

    # -------- running --------
    def start(self):
        if self.state or self.gui.runner is not None:
            self.lbl.config(text="Something is already running: press STOP first.")
            return
        try:
            self.steps = make_steps(float(self.v["lo"].get()), float(self.v["hi"].get()), int(self.v["n"].get()),
                                    int(self.v["rep"].get()), float(self.v["t1"].get()), float(self.v["pre"].get()))
            float(self.v["off"].get())
        except ValueError as err:
            self.lbl.config(text=f"Cannot start: {err}")
            return
        if self.gui.flags & 3:
            self.lbl.config(text="A joint is in FAULT. Fix it and press Zero position.")
            return
        self.rows, self.index = [], 0
        self.path = time.strftime("accuracy_%Y-%m-%d_%H%M%S.csv")
        self.refresh()
        self.move()
        self.tick(self.run_id())

    def run_id(self):
        self.run_number = getattr(self, "run_number", 0) + 1
        return self.run_number

    def move(self):
        step = self.steps[self.index]
        self.goal = (step["t1"], float(round(worm_for_reach(step["reach"]), 2)))
        self.state, self.stopped_at, self.samples = "moving", None, []
        self.sent_at = time.perf_counter()
        self.btn_rec.state(["disabled"])
        self.gui.send_target(*self.goal, note="Accuracy test running (Accuracy tab).")
        self.sent_target = list(self.gui.target)
        what = f"target {step['reach']:.1f} mm" if step["record"] else "take-up move (no reading)"
        self.lbl.config(text=f"Moving ({self.progress()}), {step['direction']}: {what}")

    def progress(self):
        total = sum(s["record"] for s in self.steps)
        done = sum(s["record"] for s in self.steps[:self.index])
        return f"{min(done + 1, total)}/{total}"

    def tick(self, number):
        if self.state is None or number != self.run_number:
            return
        g = self.gui
        if g.flags & 3:
            self.stop("Stopped: FAULT on a joint.")
            return
        if any(abs(a - b) > 0.02 for a, b in zip(g.target, self.sent_target)):
            self.stop("Stopped: another command (or Zero) was sent during the test.", hold=False)
            return
        if self.state == "moving":
            now = time.perf_counter()
            if all(abs(g.ref[j] - self.goal[j]) < 0.05 for j in (0, 1)):
                self.stopped_at = self.stopped_at or now
                if now - self.stopped_at > SETTLE_S - 0.3:
                    self.samples.append(g.theta[1])
                if now - self.stopped_at > SETTLE_S:
                    self.arrive()
            elif now - self.sent_at > 15.0:
                self.stop("Stopped: the move did not finish. Check the connection and the robot.")
                return
        if self.state:
            g.root.after(50, lambda: self.tick(number))

    def arrive(self):
        worm = float(np.mean(self.samples))
        if abs(worm - self.goal[1]) > GIVE_UP_DEG:
            self.stop(f"Stopped: joint 2 is {worm - self.goal[1]:+.0f} worm deg off target (jammed or on a stopper?).")
            return
        step = self.steps[self.index]
        if not step["record"]:
            self.advance()
            return
        self.encoder = fk.pencil_reach(worm)
        self.state = "waiting"
        self.btn_rec.state(["!disabled"])
        self.v["real"].set("")
        self.entry.focus_set()
        self.lbl.config(text=f"Point {self.progress()} ({step['direction']}): target {step['reach']:.1f}, encoder "
                             f"{self.encoder:.1f} mm.\nMeasure without pushing the arm, type it, press Enter.")

    def record(self):
        if self.state != "waiting":
            return
        try:
            real = float(self.v["real"].get()) + float(self.v["off"].get())
        except ValueError:
            self.lbl.config(text="Type the ruler reading as a number.")
            return
        if abs(real - self.encoder) > 60:
            self.lbl.config(text=f"{real:.1f} mm is over 20 mm from the encoder ({self.encoder:.1f}). Check the "
                                 "reading and the 'add to ruler' value.")
            return
        comp = getattr(self.gui, "backlash", [(0.0, 0.0)] * 2)[1][0]
        self.rows.append(make_row(self.steps[self.index], float(self.encoder), real, comp))
        self.refresh()
        self.advance()

    def skip(self):
        if self.state == "waiting":
            self.advance()

    def undo(self):
        """Delete the last reading. During a run, that pass has to be re-done to keep the approach direction, so the
        row is simply removed (not re-measured)."""
        if self.rows:
            self.rows.pop()
            self.refresh()

    def advance(self):
        self.index += 1
        if self.index >= len(self.steps):
            self.state = None
            self.btn_rec.state(["disabled"])
            self.lbl.config(text=f"Test finished. Saved to {self.path}")
        else:
            self.move()

    def stop(self, message="Stopped.", hold=True):
        if self.state is None:
            return
        self.state = None
        self.btn_rec.state(["disabled"])
        if hold:
            self.gui.target = list(self.gui.theta)
            self.gui.send(f"{self.gui.theta[0]:.2f},{self.gui.theta[1]:.2f}")
        saved = f" Readings saved in {self.path}" if self.rows else ""
        self.lbl.config(text=message + saved)

    # -------- results --------
    def refresh(self):
        self.table.delete(*self.table.get_children())
        for r in self.rows:
            item = self.table.insert("", "end", values=[r["direction"]] + [f"{r[k]:.1f}" for k in
                                     ("target_mm", "encoder_mm", "real_mm")] + [f"{r['total_error_mm']:+.1f}"])
            self.table.see(item)
        self.lbl_sum.config(text=summarise(self.rows) if self.rows else "")
        for line, key in ((self.mark_enc, "encoder_mm"), (self.mark_real, "real_mm")):
            a = np.radians([r["t1_deg"] for r in self.rows])
            d = np.array([r[key] for r in self.rows])
            line.set_data(d * np.cos(a), d * np.sin(a))
        self.gui.canvas.draw_idle()
        if self.path and (self.rows or self.index):
            try:
                save_csv(self.path, self.rows)
            except OSError as err:
                self.gui.lbl_feedback.config(text=f"Could not save the CSV: {err}")

    def plot(self):
        if not self.rows:
            self.lbl.config(text="No readings to plot yet.")
            return
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        win = tk.Toplevel(self.gui.root)
        win.title("Reach accuracy")
        fig = make_figure(self.rows)
        canvas = FigureCanvasTkAgg(fig, master=win)
        NavigationToolbar2Tk(canvas, win)                 # includes a save button for the report
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()


def make_figure(rows):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7, 7), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True)
    t = [r["target_mm"] for r in rows]
    span = [min(t), max(t)]
    top.plot(span, span, "k--", lw=1, label="ideal")
    for d, marker in (("out", "o"), ("in", "s")):
        sel = [r for r in rows if r["direction"] == d]
        if not sel:
            continue
        x = [r["target_mm"] for r in sel]
        top.plot(x, [r["encoder_mm"] for r in sel], marker, mfc="none", color="C0" if d == "out" else "C1",
                 label=f"encoder ({d})")
        top.plot(x, [r["real_mm"] for r in sel], "x" if d == "out" else "+", color="C0" if d == "out" else "C1",
                 ms=9, label=f"real ({d})")
        xs = sorted(set(x))
        for key, style, name in (("total_error_mm", "-", "total"), ("mechanical_error_mm", ":", "mechanical")):
            bottom.plot(xs, [np.mean([r[key] for r in sel if r["target_mm"] == v]) for v in xs], style,
                        marker=marker, color="C0" if d == "out" else "C1", label=f"{name} ({d})")
    top.set_ylabel("reach (mm)")
    top.set_title("Reach: target vs encoder vs real")
    bottom.axhline(0, color="k", lw=0.8)
    bottom.set_xlabel("target reach (mm)")
    bottom.set_ylabel("mean error (mm)")
    for ax in (top, bottom):
        ax.grid(alpha=0.4)
        ax.legend(fontsize=8)
    return fig
