# AMR John the Ballerina II

A 2-DOF polar parallel drawing robot built for the Applied Medical Robotics module at King's College London. It has to reach anywhere on a 78 x 78 mm page.

- **Joint 1:** an EMG30 gearmotor rotates the whole carrier plate about the base axis.
- **Joint 2:** a Pololu 250:1 micro gearmotor drives a printed worm. The worm turns a pair of meshed 15-tooth gears on a five-bar scissor linkage, so the pencil moves straight in and out along the centre line.

This makes the pencil position polar, (reach r, angle t1). The usable reach is about 53 to 147 mm from the base axis.

This repo holds the final CAD files (`cad/`) and the final software (`code/`).

---

## Final CAD files (`cad/`)

All parts were printed in PLA on a Bambu Lab A1 with a 0.4 mm nozzle unless a part says otherwise.

| Folder | File | Part | Notes |
|---|---|---|---|
| `base` | `emg30_holder_tutu.stl` | EMG30 holder with tutu skirt | The EMG30 is held by a top plate screwed into its M3 face holes. Protractor and side notches for reading the arm angle. |
| `carrier_plate` | `carrier_plate.stl` | Carrier plate | Sits on the EMG30 shaft (D-bore). Plain 3.1 mm pivot holes for M3 screws, worm cradle and motor saddle. |
| `carrier_plate` | `worm.stl` | Worm | 10.9 mm core, +0.10 thread, 60 degree runout. The one on the robot was printed with a 0.2 mm nozzle. |
| `carrier_plate` | `carrier_cover.stl` | Carrier cover | Clips over the micro motor and worm. |
| `carrier_plate` | `head_screw.stl` | Head screw | Holds the clay head on. |
| `arms` | `lower_arms.stl` | Lower arms (x2, left and right) | 15-tooth module 1 gears, bow stoppers, bearing posts and 3.1 mm cap screw holes. |
| `arms` | `upper_arms.stl` | Upper arms (x2) | Bearing pocket at the elbow, pen hole at the tip. |
| `arms` | `arm_caps_x2.stl` | Bearing caps (x2) | Screw onto the lower arm posts to hold the bearings. |
| `pen_holder` | `pen_holder_two_piece_clamp_7mm.stl` | Pen holder | Two-piece clamp for a 7 mm pencil. Each clamp is printed as two halves, with two seat inserts. |
| `electronics_box` | `box_base_ring.stl` | Box base | The ring fits around the holder base. It holds the Arduino UNO R4 on its acrylic plate, the L298N and the PCB. |
| `electronics_box` | `box_left_panel.stl` | Left panel | USB and 12 V jack openings. |
| `electronics_box` | `box_right_panel.stl` | Right panel | Curved panel. |
| `electronics_box` | `box_back_panel.stl` | Back panel | |
| `electronics_box` | `box_lid.stl` | Lid | Slides on. |

### Bought parts

- EMG30 12 V gearmotor with encoder (joint 1, 360 counts per output turn)
- Pololu 250:1 micro metal gearmotor with 12 CPR encoder (joint 2, 3000 counts per worm turn)
- 2 x 10 x 19 mm ball bearings (elbow joints)
- M3 screws (arm pivots and caps)
- Arduino UNO R4, L298N motor driver, 12 V supply

---

## Final software (`code/`)

Keep all the Python files in one folder.

| File | What it does |
|---|---|
| `arduino_gui_r11.py` | **Run this.** The control GUI: moving the joints and the pencil, tuning, drawing, accuracy test, calibration and the live plots. |
| `fk_and_ik_r9.py` | Kinematics: forward and inverse kinematics, the Jacobian, the workspace, and the joint 2 calibration (scale and offset). |
| `paths_v5.py` | Trajectory planning for the four drawing modes, the speed profiles and the path error metrics. |
| `calibration_r11.py` | The Calibrate tab: records the corners of the 78 mm square and fits joint 2's scale and offset to it. |
| `accuracy_v5.py` | The Accuracy tab: the reach accuracy test (target vs encoder vs ruler) and the backlash dead band measurement. |
| `pid_control_r9/pid_control_r9.ino` | Arduino firmware: encoders, PID with feedforward and stiction boost, smooth moves, path streaming, backlash compensation and joint limits. |

### Setup

1. Upload `pid_control_r9/pid_control_r9.ino` to the Arduino UNO R4 with the Arduino IDE. The sketch has to stay in a folder with the same name.
2. Close the Arduino IDE's Serial Monitor, because it holds the port.
3. Install the Python packages: `pip install pyserial numpy matplotlib`
4. Run the GUI with your Arduino's port:
   `python arduino_gui_r11.py --port <your port>`

### Wiring

| | Joint 1 (EMG30) | Joint 2 (Pololu + worm) |
|---|---|---|
| L298N IN1, IN2, EN | D8, D9, D10 | D12, D13, D11 |
| Encoder A, B | D2, D3 (polled) | A2, A1 (interrupts) |

### Using the GUI

The GUI opens on the **Calibrate** tab.

1. Drag the 78 mm square on the workspace plot to where the paper is. It turns green when all of it is reachable.
2. Jog the arm to the reference start pose (joint 1 straight ahead, worm at its mid-stroke mark) and press **Record Point 0**. This zeroes the encoders.
3. Jog to each corner of the square (P1 top-left, P2 top-right, P3 bottom-right, P4 bottom-left) and then the centre (P5), pressing **Record** at each. Finish every point with a **J2 + (out)** jog so the worm's backlash is always taken up on the same side.
4. The GUI fits joint 2's scale and offset to the square and reports the fit (aim for an RMS of 2 mm or less). Point 5 becomes home, so **Go to (0, 0)** returns the pencil to the centre of the page.

Do not press the Arduino's reset button or **Clear fault** after calibrating: both move the encoder zero and cancel the calibration.

The other tabs:
- **Control:** move each joint, or type a pencil (x, y) in mm from home. A red dot previews the point (inverse kinematics), and **Confirm & move** sends it.
- **Tune:** PID gains, open-loop motor tests (these give the motor model, feedforward and suggested gains), stick-slip settings and backlash compensation.
- **Draw:** 1 point to point, 2 straight line, 3 shapes (square, diamond, star, circle), 4 a sequence of points. Press Preview, then Run. Lines and shapes are drawn at a constant pencil speed with a trapezoid, cubic or quintic speed profile.
- **Accuracy:** moves the pencil to a set of reaches going out and then in. You type the ruler reading at each point, and it reports the control, mechanical and total error plus the backlash left over.

**Save runs (CSV)** and **Save run plots** on the Control tab save every move, test and drawing (time responses, step metrics, path errors) to a `runs_<date>_<time>` folder next to the GUI.

### Final settings

| Setting | Joint 1 | Joint 2 |
|---|---|---|
| PID gains (Kp, Ki, Kd) | 4.0, 0.10, 0.20 | 26.0, 0.001, 0.002 |
| Backlash compensation (width, rate) | 13 deg, 60 deg/s | 217 worm deg, 300 worm deg/s |
| Joint range at power-up | -60 to +60 deg | -355 to +355 worm deg |
| Joint range after calibration | home ±60 deg | home ±510 worm deg, clamped to the linkage |

The same gains and backlash settings are the firmware's defaults (`pid_control_r9.ino`), and the GUI also sends them when it starts (`DEFAULT_GAINS` and `DEFAULT_BACKLASH` in `arduino_gui_r11.py`). The backlash settings can be changed live on the Tune tab.
