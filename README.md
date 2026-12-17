# AMR John the Ballerina II

A 2-DOF polar parallel drawing robot built for the Applied Medical Robotics module at King's College London. It's themed as a ballerina. An EMG30 gearmotor rotates the carrier plate (joint 1). A Pololu 250:1 micro gearmotor drives a printed worm into a geared scissor linkage (joint 2), which moves the pencil in and out. The robot has to reach anywhere on a 78 x 78 mm page.

This repo holds the code and the final CAD files.

## Final CAD files (`cad/`)

These are the STL files for the parts on the finished robot. Everything was printed in PLA on a Bambu Lab A1. Use a 0.4 mm nozzle unless a part says otherwise.

| Folder | File | Part | Notes |
|---|---|---|---|
| `base` | `emg30_holder_tutu.stl` | EMG30 holder with tutu skirt | The EMG30 is held by a top plate screwed into its M3 face holes. It has protractor and side notches for reading the arm angle. |
| `carrier_plate` | `carrier_plate.stl` | Carrier plate | Sits on the EMG30 shaft (D-bore). It has plain 3.1 mm pivot holes for M3 screws, a worm cradle and a motor saddle. |
| `carrier_plate` | `worm.stl` | Worm | 10.9 mm core, +0.10 thread, 60 degree runout. The one on the robot was printed with a 0.2 mm nozzle. |
| `carrier_plate` | `carrier_cover.stl` | Carrier cover | Clips over the micro motor and worm. |
| `carrier_plate` | `head_screw.stl` | Head screw | Holds the clay head on. |
| `arms` | `lower_arms.stl` | Lower arms (x2, left and right) | 15-tooth module 1 gears, bow stoppers, bearing posts and 3.1 mm cap screw holes. |
| `arms` | `upper_arms.stl` | Upper arms (x2) | Bearing pocket at the elbow, pen hole at the tip. |
| `arms` | `arm_caps_x2.stl` | Bearing caps (x2) | Screw onto the lower arm posts to hold the bearings. |
| `pen_holder` | `pen_holder_two_piece_clamp_7mm.stl` | Pen holder | Two-piece clamp for a 7 mm pencil. Each clamp is printed as two halves, with two seat inserts. |
| `electronics_box` | `box_base_ring.stl` | Box base | The ring fits around the holder base. It holds the Arduino UNO R4 on its acrylic plate, the L298N and the PCB. |
| `electronics_box` | `box_left_panel.stl` | Left panel | USB and 12 V jack openings. The jack's snap tabs broke, so the jack is taped in. |
| `electronics_box` | `box_right_panel.stl` | Right panel | Curved panel. |
| `electronics_box` | `box_back_panel.stl` | Back panel | |
| `electronics_box` | `box_lid.stl` | Lid | Slides on. |

## Bought parts

- EMG30 12 V gearmotor with encoder (joint 1)
- Pololu 250:1 micro metal gearmotor with 12 CPR encoder (joint 2)
- 2 x 10 x 19 mm ball bearings (elbow joints)
- M3 screws (arm pivots and caps)
- Arduino UNO R4, L298N motor driver, 12 V supply
