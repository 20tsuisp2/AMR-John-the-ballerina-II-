/*
  Firmware for the drawing robot (John the Ballerina II). Use with arduino_gui_r11.py.

  JOINT LIMITS: "L1,lo,hi" / "L2,lo,hi" set the allowed range of joint 1 / joint 2 (deg, worm deg for joint 2) while
  running. The square calibration zeroes the encoders at the reference pose ("Z"), widens the range so every corner
  can be reached, then sends the final range centred on home. After a reset the range goes back to the lo/hi below
  (the calibration is invalid then anyway: the encoder zero is wherever the arm was).
  Safety: a range is only accepted if lo < hi and it is sensible (joint 1 within +-90 deg, joint 2 within +-1000 worm
  deg), and the motor is switched off if the output leaves lo-15 .. hi+15 (fault). The Arduino answers
  "LIM,joint,lo,hi" (accepted) or "LIM,joint,REJECTED" so the GUI log shows it.

  BACKLASH COMPENSATION: "B1,width,rate" / "B2,...", see "Backlash compensation" below. Defaults: joint 1 13 deg,
  joint 2 217 worm deg. Not from the lectures (an engineering addition for the worm's dead band).

  Where each part comes from (lectures):
    [L2.1]  incremental optical encoder, quadrature channels A/B 90 deg apart -> direction + counts; resolution =
            360 / counts per rev (joint 1: 1 deg, joint 2: 0.12 worm deg)                   -> quad(), STEP[], countsPerRev
    [L3.1, DC motor notes]  PWM duty cycle and H-bridge (direction pins + enable PWM)        -> drive(), stopMotor()
    [L4]    closed loop: error = demanded - measured, controller -> plant -> sensor feedback   -> controlStep()
    [L4, Lab 4.2]  PID  u = Kp e + Ki integral(e) dt + Kd de/dt                                 -> controlStep() step 5
    [L8.2]  quintic polynomial time scaling s = 10 tau^3 - 15 tau^4 + 6 tau^5 (zero end speed AND acceleration)
                                                                                                 -> minJerk(), planMove()
    [L8.2]  feedforward velocity control  u = PID + k_ff x'_d   (k_ff = 1/K; with P0 = tau = 0 the firmware's
            feedforward is exactly the lecture's)                                              -> controlStep() step 5b
    [L8.2]  software low-pass filter of a noisy signal (here an exponential moving average)  -> VEL_ALPHA
    [L9]    risk control measures: limits clamp the target, motor switched off outside the range, stream watchdog
                                                                                                 -> lo/hi, fault, STREAM_TIMEOUT_MS
  NOT from the lectures (engineering additions, needed on the hardware):
    integral zone + integral reset on crossing (anti-wind-up), D on (reference speed - measured speed) instead of de/dt,
    tolerance band (motor off when arrived), stiction boost ramp, dither, friction + acceleration terms of the
    feedforward, encoder skipped-count flag, interrupt pins on A1/A2, streamed "P" packets, backlash compensation.
*/

/*
  7MRI0060 - Applied Medical Robotics
  PID position control of two joints, driven from Python over USB serial (Arduino UNO R4 WiFi).
    JOINT 1: EMG30 DC motor + encoder             H-bridge channel A (D8, D9, D10)
    JOINT 2: N20 gearmotor + encoder + worm       H-bridge channel B (D12, D13, D11)

  Python -> Arduino (one line each, ending in '\n'):
      "t1,t2"            targets in degrees of each motor's OUTPUT shaft. The Arduino plans a SMOOTH move there
                         (minimum-jerk), with both joints starting and finishing together.
      "K1,kp,ki,kd"      set the PID gains of joint 1 (K2 for joint 2)
      "F1,K,P0,tau"      FEEDFORWARD motor model of joint 1 (F2 for joint 2), from the motor test: K = (deg/s) per PWM,
                         P0 = friction PWM (also becomes minPwm), tau = time constant (s). K = 0 switches it off.
      "D1,dither,rate"   STICK-SLIP settings of joint 1 (D2 for joint 2): dither amplitude (PWM, 0 = off) added while
                         moving, and how fast the stiction boost rises (PWM per second, default 100).
      "M1,pwm,ms"        MOTOR TEST: drive joint 1 open-loop at pwm (-255..255) for ms milliseconds, then hold
                         (M2 for joint 2). Used to measure stiction and the motor's speed constant.
      "P,q1,q2,v1,v2"    STREAMED reference for drawing (sent every 20 ms by the GUI): joint angles q (deg) AND joint
                         speeds v (deg/s, from differential kinematics). Between packets the reference keeps moving at
                         speed v. If no packet arrives for STREAM_TIMEOUT_MS, the robot stops and holds where it is.
      "B1,width,rate"    BACKLASH COMPENSATION of joint 1 (B2 for joint 2): width = dead band in joint units (deg, worm
                         deg for joint 2), 0 = OFF. rate = how fast the motor is moved across
                         the dead band when the direction reverses (deg/s). See "Backlash compensation" below.
      "L1,lo,hi"         allowed range of joint 1 (L2 for joint 2), see the top of this file.
      "Z"                current positions become 0 deg (HOME), clear faults. With backlash compensation the OUTPUT
                         becomes 0 and the dead band keeps the side the last move left it on (so reach home by
                         jogging, not by pushing the arm by hand).
  Arduino -> Python every 10 ms (100 Hz):
      "ms,angle1,angle2,ref1,ref2,flags"                (compensation off on both joints)
      "ms,angle1,angle2,ref1,ref2,flags,off1,off2"      (compensation on: off = offset added to the motor target)
         ms        Arduino clock (ms) -> the GUI plots against THIS time, so samples are evenly spaced
         angle     OUTPUT angle (deg): the encoder angle minus the backlash offset (= the encoder angle when it is off)
         ref       smooth reference the output should follow (deg)
         flags     bit 0/1 = joint 1/2 switched off (fault), bit 2/3 = joint 1/2 encoder skipped counts
  0 deg = the position at reset or at the last "Z".
*/

// ---------- How are the encoders wired? -----------------------------------------------------------------------
// An encoder on an INTERRUPT pin is counted at every single edge. A POLLED encoder is only checked when loop() gets
// round to it and loses counts if they come faster - the N20 makes ~10x more counts per second than the EMG30.
// Arduino's documentation lists only D2/D3 as interrupt pins on the UNO R4 WiFi, but its core (variants/UNOWIFIR4/
// pinmux.inc) also gives A1, A2 and A3 their own interrupt channels (IRQ6, IRQ7, IRQ2), so BOTH encoders can use them.
//   0 = EMG30 on D2/D3 (interrupts), N20 C1 on A0 + C2 on A1 (POLLED)
//   1 = N20 on D2/D3 (interrupts), EMG30 blue on A0 + purple on A1 (POLLED)
//   2 = EMG30 on D2/D3 AND N20 C1 on A2 + C2 on A1: BOTH on interrupts
//   3 = SAME WIRES AS 2, but the N20 on A2/A1 uses the interrupts and the EMG30 on D2/D3 is POLLED.   <- USED (default)
//       The EMG30 makes at most ~120 counts/s, which polling in loop() easily keeps up with; the fast N20 keeps
//       its interrupts.
#ifndef ENCODER_WIRING
#define ENCODER_WIRING 3
#endif

// ---------- One struct with all variables for one motor (the PID code is written only once) -----------------
struct Joint {
  int in1, in2, en;          // H-bridge pins: two direction pins + one PWM speed pin
  float countsPerRev;        // encoder counts per OUTPUT-shaft turn
  float lo, hi;              // allowed range of the target (deg)
  float izone;               // integrate only when |error| is below this (deg)
  int maxPwm;                // PWM ceiling: 255 = full supply voltage
  int minPwm;                // starting PWM boost to beat stiction (static friction). MEASURE with the motor test.
  float tol;                 // "arrived" band (deg): about 1 encoder count. Inside it the motor is switched off.
  float vmax, amax;          // speed (deg/s) and acceleration (deg/s^2) limits used to choose the move time
  float Kp, Ki, Kd;          // PID gains
  float ffK, ffP0, ffTau;    // FEEDFORWARD motor model (from the motor test). ffK = 0 -> feedforward OFF
  // ---- state (starts at 0) ----
  float start, goal, ref;    // move start, move end, and the smooth reference in between (deg)
  float refVel, refAcc;      // speed (deg/s) and acceleration (deg/s^2) of the reference
  float angle, velocity;     // measured angle (deg) and FILTERED measured speed (deg/s)
  float iTerm, prevError;    // integral term (PWM units) and previous error (deg)
  float boost;               // current stiction boost (PWM): starts at minPwm, ramps up while the motor is stuck
  float boostRate;           // how fast the boost rises while stuck (PWM per second); set in setup() and by "D1,..."
  float dither;              // dither amplitude (PWM) added while moving: 0 = off
  float ditherSign;          // +1 / -1, flips every control step
  volatile long count;       // encoder counts
  uint8_t prevAB;            // previous encoder state: A*2 + B
  bool fault;                // true = motor switched off until "Z"
  bool skipped;              // true = the encoder jumped two states at once (a count was missed) since the last "Z"
  int testPwm;               // motor test: open-loop PWM
  unsigned long testUntil;   // motor test: end time (ms); 0 = no test running
  // ---- backlash compensation (set in setup() and by "B1,..."; NOT in the initialiser lines below) ----
  float blWidth;             // dead band (deg): 0 = compensation OFF
  float blRate;              // speed at which the offset moves when the direction reverses (deg/s)
  float blHyst;              // the reference must come back this far (deg) before it counts as a reversal
  int   blDir;               // direction of the last motion: +1, -1, or 0 = unknown (after reset / "Z")
  float blTurn;              // furthest reference reached in the current direction (turning point detector)
  float blOff;               // offset now added to the MOTOR target: moves smoothly towards blDir * blWidth / 2
  float blOffVel;            // speed of blOff (deg/s), added to the reference speed for the D term and feedforward
  bool  blInMove;            // a planned move carries the offset change inside its own smooth profile
  float blOff0, blOffT;      //   offset at the start of that move, and at its end
};

//             in1 in2 en  counts/rev   lo      hi   izone maxPwm minPwm tol   vmax  amax    Kp     Ki     Kd    ffK ffP0 ffTau
// Joint 1 range -60..60 must match SWING in fk_and_ik_r9.py; joint 2 -355..355 must match WORM_MIN / WORM_MAX.
Joint joint1 = { 8,  9, 10,    360.0,  -60.0,  60.0, 30.0,  120,   60,  1.0,  120,  600,   4.0,  0.10,  0.20,   0,  0,   0};  // EMG30
Joint joint2 = {12, 13, 11,   3000.0, -355.0, 355.0, 90.0,  255,   30,  1.0,  400, 2000,  26.0, 0.001, 0.002,  0,  0,   0};  // N20 + worm
//   ffK ffP0 ffTau = 0: feedforward OFF until you measure the motors (GUI: Run test twice, then "Use for feedforward").
//   minPwm 30: your joint 1 stalled 6 deg short with Kp = 4, i.e. it stops below about 4 x 6 = 24 PWM. Measure and adjust.
//   tol 1.0 deg: joint 1's encoder resolves 1 deg (360 counts/rev), so it cannot be held more precisely than that.

const unsigned long LOOP_MS = 10;        // PID and report every 10 ms (100 Hz)
const float VEL_ALPHA = 0.2;             // low-pass filter on the measured speed (D term): time constant ~ LOOP_MS / VEL_ALPHA = 50 ms
const float BOOST_RATE = 100.0;          // default PWM per second added to the boost while the motor is stuck (change live with "D1,...")
const float STUCK_SPEED = 2.0;           // deg/s: below this (filtered) speed the motor counts as stuck
unsigned long lastLoop = 0;
String line = "";                        // characters received so far on the serial port

// ---------- Smooth move: minimum-jerk time scaling ----------------------------------------------------------
// The reference goes from start to goal as  ref = start + s(tau) * (goal - start),  tau = t / T  (0 -> 1), with
//     s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5          s' and s'' are 0 at both ends: no jump in speed or acceleration.
// Peak speed = 1.875 d / T and peak acceleration = 5.774 d / T^2 (d = distance), so the shortest allowed T is
//     T >= 1.875 d / vmax    and    T >= sqrt(5.774 d / amax)
// Both joints use the SAME T (the larger one), so they start and finish together.
float moveT = 0, moveClock = 0;
bool moving = false;                     // a smooth point-to-point move ("t1,t2") is running
bool streaming = false;                  // a streamed path ("P,...") is running
unsigned long lastStream = 0;            // millis() of the last "P" packet
const unsigned long STREAM_TIMEOUT_MS = 150;

float minJerk(float tau)      { return tau * tau * tau * (10 + tau * (-15 + 6 * tau)); }
float minJerkSpeed(float tau) { return 30 * tau * tau * (1 + tau * (-2 + tau)); }   // ds/dtau
float minJerkAcc(float tau)   { return 60 * tau * (1 + tau * (-3 + 2 * tau)); }     // d2s/dtau2

float moveTime(const Joint& j) {
  // distance the MOTOR travels: the output's distance plus any change of the backlash offset (0 when it is off)
  float d = fabs(j.goal - j.start + (j.blInMove ? j.blOffT - j.blOff0 : 0));
  return max(1.875f * d / j.vmax, sqrtf(5.774f * d / j.amax));
}

void streamPoint(float q1, float q2, float v1, float v2) {   // "P,...": jump the reference to the streamed point
  moving = false;
  streaming = true;
  lastStream = millis();
  joint1.blInMove = joint2.blInMove = false;                 // streaming: offset changes use the blRate ramp
  joint1.ref = joint1.goal = joint1.start = constrain(q1, joint1.lo, joint1.hi);  joint1.refVel = v1;  joint1.refAcc = 0;
  joint2.ref = joint2.goal = joint2.start = constrain(q2, joint2.lo, joint2.hi);  joint2.refVel = v2;  joint2.refAcc = 0;
}

void blPlan(Joint& j) {
  // Backlash: if this move reverses the direction (by more than the hysteresis), the offset changes ALONG the move's
  // minimum-jerk profile, so the motor crosses the dead band as part of one smooth motion (no extra step, no
  // overshoot from the motor trying to catch up). Also finishes an offset change that a stream left half done.
  float d = j.goal - j.start;
  int dir = (fabs(d) > j.blHyst) ? ((d > 0) ? 1 : -1) : j.blDir;
  if (dir != j.blDir) { j.blDir = dir; j.blTurn = j.start; }
  j.blOff0 = j.blOff;
  j.blOffT = j.blDir * j.blWidth / 2;
  j.blInMove = fabs(j.blOffT - j.blOff0) > 1e-3;      // never true when compensation is off
}

void planMove(float g1, float g2) {
  streaming = false;
  joint1.start = joint1.ref;  joint1.goal = constrain(g1, joint1.lo, joint1.hi);
  joint2.start = joint2.ref;  joint2.goal = constrain(g2, joint2.lo, joint2.hi);
  blPlan(joint1);  blPlan(joint2);
  moveT = max(0.1f, max(moveTime(joint1), moveTime(joint2)));   // never shorter than 0.1 s
  moveClock = 0;
  moving = true;
}

void stepReference(float dt) {
  if (streaming) {                                          // drawing: keep the reference moving at the streamed speed
    if (millis() - lastStream > STREAM_TIMEOUT_MS) {         // stream stopped (GUI closed, cable...): stop and hold here
      streaming = false;
      joint1.refVel = joint2.refVel = joint1.refAcc = joint2.refAcc = 0;
      joint1.start = joint1.goal = joint1.ref;  joint2.start = joint2.goal = joint2.ref;
      return;
    }
    joint1.ref = constrain(joint1.ref + joint1.refVel * dt, joint1.lo, joint1.hi);
    joint2.ref = constrain(joint2.ref + joint2.refVel * dt, joint2.lo, joint2.hi);
    joint1.goal = joint1.ref;  joint2.goal = joint2.ref;
    return;
  }
  if (!moving) { joint1.refVel = joint2.refVel = joint1.refAcc = joint2.refAcc = 0; return; }
  moveClock += dt;
  float tau = min(moveClock / moveT, 1.0f);
  // chain rule: d/dt = (1/T) d/dtau, so speed = s'(tau)/T * d and acceleration = s''(tau)/T^2 * d
  float s = minJerk(tau), sd = minJerkSpeed(tau) / moveT, sdd = minJerkAcc(tau) / (moveT * moveT);
  float d1 = joint1.goal - joint1.start, d2 = joint2.goal - joint2.start;
  joint1.ref = joint1.start + s * d1;  joint1.refVel = sd * d1;  joint1.refAcc = sdd * d1;
  joint2.ref = joint2.start + s * d2;  joint2.refVel = sd * d2;  joint2.refAcc = sdd * d2;
  Joint* js[2] = {&joint1, &joint2};
  for (Joint* j : js) {                                     // backlash offset riding on the same profile
    if (!j->blInMove || j->testUntil) continue;
    float dOff = j->blOffT - j->blOff0;
    j->blOff = j->blOff0 + s * dOff;  j->blOffVel = sd * dOff;
    j->refAcc += sdd * dOff;                                // motor target acceleration, for the feedforward
  }
  if (tau >= 1) { moving = false; joint1.blInMove = joint2.blInMove = false; }
}

// ---------- Backlash compensation (backlash inverse with hysteresis) -------------------------------------------
// Both encoders are on the MOTOR side, so they cannot see the play (dead band) between the motor and the output:
// after a reversal the motor turns 'width' degrees before the output moves at all. Model ("play operator"):
//     output = motor - width/2   while moving +        output = motor + width/2   while moving -
// So the PID is given the MOTOR target   ref + blOff   with blOff = +width/2 when the reference moves +, -width/2
// when it moves -. When the reference reverses, blOff moves to the other side at blRate (no step for the PID):
// the motor crosses the dead band while the output waits (a short pause at every reversal - that is the play).
// The direction comes from the REFERENCE (planned moves and streamed points alike), with hysteresis: it only flips
// after the reference has come back blHyst from its turning point, so rounding and tiny corrections don't flip it.
// Everything reported, limit-checked and "arrived"-checked uses the OUTPUT angle = encoder angle - blOff.
// width = 0 -> blOff stays 0 -> compensation off.
const float BL_WIDTH[2] = {13.0, 217.0};  // dead band of joint 1 (deg) and joint 2 (worm deg), measured. 0 = OFF.
const float BL_RATE[2]  = {60.0, 300.0}; // deg/s: how fast the dead band is crossed on a reversal
const float BL_HYST[2]  = {0.5, 1.0};    // deg: reversal detector hysteresis (about half to one encoder count)
//   The GUI sends its own values ("B1,...", "B2,...") when it starts, so with the GUI running ITS defaults count
//   (DEFAULT_BACKLASH in arduino_gui_r11.py). These only matter without the GUI.

void updateBacklash(Joint& j, float dt) {
  if (j.testUntil) { j.blOffVel = 0; return; }              // motor test: open loop, compensation paused
  if (j.blDir > 0) {                                        // moving +: follow the maximum, flip on a real drop
    if (j.ref > j.blTurn) j.blTurn = j.ref;
    else if (j.ref < j.blTurn - j.blHyst) { j.blDir = -1; j.blTurn = j.ref; }
  } else if (j.blDir < 0) {                                 // moving -: follow the minimum, flip on a real rise
    if (j.ref < j.blTurn) j.blTurn = j.ref;
    else if (j.ref > j.blTurn + j.blHyst) { j.blDir = 1; j.blTurn = j.ref; }
  } else {                                                  // unknown (after "Z"): the first real motion decides
    if      (j.ref > j.blTurn + j.blHyst) { j.blDir = 1;  j.blTurn = j.ref; }
    else if (j.ref < j.blTurn - j.blHyst) { j.blDir = -1; j.blTurn = j.ref; }
  }
  if (j.blInMove) return;                                   // a planned move is changing the offset (stepReference)
  float target = j.blDir * j.blWidth / 2;
  float stepMax = j.blRate * dt;
  float step = constrain(target - j.blOff, -stepMax, stepMax);
  j.blOff += step;
  j.blOffVel = step / dt;
}

bool blRamping(const Joint& j) { return fabs(j.blOff - j.blDir * j.blWidth / 2) > 1e-3; }
bool blActive()                { return joint1.blWidth > 0 || joint2.blWidth > 0 || joint1.blOff != 0 || joint2.blOff != 0; }

// ---------- Encoders: quadrature decoding ----------------------------------------------------------------------
// Channels A and B go through 10 -> 00 -> 01 -> 11 -> 10 (A*2+B: 2,0,1,3) one way and the reverse the other way.
// STEP gives +1 / -1 / 0 for each (old, new) pair. A change of BOTH bits at once means a state was missed.
const int8_t STEP[16] = {0, 1, -1, 0,  -1, 0, 0, 1,  1, 0, 0, -1,  0, -1, 1, 0};
void quad(Joint& j, uint8_t ab) {
  if ((j.prevAB ^ ab) == 3) j.skipped = true;        // both channels changed: we were too slow, a count is lost
  j.count += STEP[j.prevAB * 4 + ab];
  j.prevAB = ab;
}

#if ENCODER_WIRING == 1
Joint& irqJoint = joint2;   Joint& otherJoint = joint1;          // irqJoint: the encoder on the interrupt pins
#elif ENCODER_WIRING == 3
Joint& irqJoint = joint2;   Joint& otherJoint = joint1;          // N20 on interrupts (A2/A1), EMG30 polled (D2/D3)
#else
Joint& irqJoint = joint1;   Joint& otherJoint = joint2;          // otherJoint: the encoder on the other pins
#endif
#if ENCODER_WIRING == 3
const int IRQ_A = A2, IRQ_B = A1;                                // N20: channel A (C1) on A2, B (C2) on A1
const int OTHER_A = 2, OTHER_B = 3;                              // EMG30: blue on D2, purple on D3 (polled)
#elif ENCODER_WIRING == 2
const int IRQ_A = 2, IRQ_B = 3;
const int OTHER_A = A2, OTHER_B = A1;                            // N20: channel A on A2 (moved from A0), B on A1
#else
const int IRQ_A = 2, IRQ_B = 3;
const int OTHER_A = A0, OTHER_B = A1;
#endif
uint8_t abIrq()    { return digitalRead(IRQ_A) * 2 + digitalRead(IRQ_B); }
uint8_t abOther()  { return digitalRead(OTHER_A) * 2 + digitalRead(OTHER_B); }
void isrEncoder()  { quad(irqJoint, abIrq()); }                  // runs whenever IRQ_A or IRQ_B changes
void isrOther()    { quad(otherJoint, abOther()); }              // wiring 2: runs whenever A2 or A1 changes
void pollEncoder() {                                             // wiring 0/1/3: called from loop() as often as possible
#if ENCODER_WIRING != 2
  uint8_t ab = abOther();
  if (ab != otherJoint.prevAB) quad(otherJoint, ab);
#endif
}

// ---------- Serial parsing -------------------------------------------------------------------------------------
float field(const String& s, int n) {             // n-th comma-separated number of s (n = 0 is the first)
  int start = 0;
  for (int i = 0; i < n; i++) start = s.indexOf(',', start) + 1;
  int end = s.indexOf(',', start);
  return s.substring(start, end < 0 ? s.length() : end).toFloat();
}

int commas(const String& s) {                     // number of commas (used to reject bad lines)
  int n = 0;
  for (unsigned i = 0; i < s.length(); i++) if (s[i] == ',') n++;
  return n;
}

void resetJoint(Joint& j) {                       // "Z": this position is the new 0
  // With backlash compensation the OUTPUT becomes 0, and the dead band stays on the side the last move left it
  // (the motor angle becomes the current offset). Reach home by jogging/moving, not by pushing the arm by hand,
  // so that side is known. Compensation off: blOff = 0, so the encoder simply reads 0.
  long c = lroundf(j.blOff * j.countsPerRev / 360.0);
  noInterrupts(); j.count = c; interrupts();
  j.angle = c * 360.0 / j.countsPerRev;  j.velocity = 0;
  j.blOff = j.angle;  j.blTurn = 0;  j.blOffVel = 0;  j.blInMove = false;   // output = angle - blOff = 0 exactly
  j.start = j.goal = j.ref = j.refVel = j.refAcc = 0;
  j.iTerm = j.prevError = 0;
  j.fault = j.skipped = false;
  j.testUntil = 0;
}

// "L1,lo,hi" / "L2,lo,hi": new allowed range of one joint (target clamp + fault band, see controlStep).
// If the joint is holding still, its target is pulled inside the new range (a tiny move if it was just outside).
void setLimits(Joint& j, int n, float lo, float hi) {
  float sane = (n == 2) ? 1000.0 : 90.0;
  if (!(lo < hi) || lo < -sane || hi > sane) {
    Serial.print("LIM,"); Serial.print(n); Serial.println(",REJECTED");
    return;
  }
  j.lo = lo;  j.hi = hi;
  if (!moving && !streaming) { j.start = j.goal = j.ref = constrain(j.ref, lo, hi); }
  Serial.print("LIM,"); Serial.print(n); Serial.print(','); Serial.print(lo); Serial.print(','); Serial.println(hi);
}

void handleCommand(String s) {
  s.trim();
  if (s == "Z") {
    resetJoint(joint1); resetJoint(joint2);
    moving = false; streaming = false;
  } else if ((s.startsWith("K1,") || s.startsWith("K2,")) && commas(s) == 3) {    // gains: "K1,4,0.1,0.2"
    Joint& j = (s[1] == '2') ? joint2 : joint1;
    j.Kp = field(s, 1); j.Ki = field(s, 2); j.Kd = field(s, 3);
    j.iTerm = 0;
  } else if (s.startsWith("P,") && commas(s) == 4) {                             // streamed path point
    streamPoint(field(s, 1), field(s, 2), field(s, 3), field(s, 4));
  } else if ((s.startsWith("D1,") || s.startsWith("D2,")) && commas(s) == 2) {    // stick-slip: "D1,40,400"
    Joint& j = (s[1] == '2') ? joint2 : joint1;
    j.dither = constrain(field(s, 1), 0, 120); j.ditherSign = 1;
    j.boostRate = constrain(field(s, 2), 10, 5000);
  } else if ((s.startsWith("F1,") || s.startsWith("F2,")) && commas(s) == 3) {    // feedforward: "F1,4.1,24,0.04"
    Joint& j = (s[1] == '2') ? joint2 : joint1;
    j.ffK = field(s, 1); j.ffP0 = field(s, 2); j.ffTau = field(s, 3);
    if (j.ffK > 0) j.minPwm = (int)ceil(j.ffP0);                                  // friction = where the boost starts
  } else if ((s.startsWith("B1,") || s.startsWith("B2,")) && commas(s) == 2) {    // backlash: "B2,90,300"
    Joint& j = (s[1] == '2') ? joint2 : joint1;
    j.blWidth = constrain(field(s, 1), 0, 400);       // the offset then moves smoothly to the new width
    j.blRate = constrain(field(s, 2), 1, 5000);
  } else if ((s.startsWith("M1,") || s.startsWith("M2,")) && commas(s) == 2) {    // motor test: "M1,60,500"
    Joint& j = (s[1] == '2') ? joint2 : joint1;
    j.testPwm = constrain((int)field(s, 1), -255, 255);
    j.testUntil = millis() + (unsigned long)constrain(field(s, 2), 0, 7000);
  } else if ((s.startsWith("L1,") || s.startsWith("L2,")) && commas(s) == 2) {    // limits, e.g. "L2,-300,560"
    setLimits((s[1] == '2') ? joint2 : joint1, s[1] - '0', field(s, 1), field(s, 2));
  } else if (!s.startsWith("K") && !s.startsWith("M") && !s.startsWith("F") && !s.startsWith("D") && !s.startsWith("B")
             && !s.startsWith("L") && commas(s) == 1) {                                                   // targets: "30,120"
    planMove(field(s, 0), field(s, 1));
  }                                                                                 // anything else is ignored
}

void readSerial() {                               // collect characters until '\n', never blocks the PIDs
  while (Serial.available()) {
    char c = Serial.read();
    if (c != '\n') { line += c; continue; }
    handleCommand(line);
    line = "";
  }
}

// ---------- Motor output ----------------------------------------------------------------------------------------
void drive(Joint& j, float output) {              // sign = direction, size = PWM
  digitalWrite(j.in1, output > 0);
  digitalWrite(j.in2, output < 0);
  analogWrite(j.en, (int)constrain(fabs(output), 0, j.maxPwm));
}
void stopMotor(Joint& j) { digitalWrite(j.in1, LOW); digitalWrite(j.in2, LOW); analogWrite(j.en, 0); }

void holdHere(Joint& j) {                         // make the current position the target (no jump afterwards)
  float out = j.angle - j.blOff;                  // output angle (= angle when compensation is off)
  j.start = j.goal = j.ref = j.blTurn = out; j.refVel = j.refAcc = 0; j.iTerm = 0; j.prevError = 0;
  j.blInMove = false;
}

// ---------- PID (same for both joints) --------------------------------------------------------------------------
void controlStep(Joint& j, float dt) {
  // 1. Measure: counts -> degrees, and a FILTERED speed (raw speed of a 1-deg encoder at 100 Hz is 0 or 100 deg/s)
  noInterrupts(); long c = j.count; interrupts();
  float newAngle = c * 360.0 / j.countsPerRev;
  float dAngle = newAngle - j.angle;                 // motor movement this step (used by the motor test below)
  float rawVel = dAngle / dt;
  j.velocity += VEL_ALPHA * (rawVel - j.velocity);   // first-order low-pass filter (exponential moving average)
  j.angle = newAngle;

  // OUTPUT angle = encoder angle minus the backlash offset. With compensation off, blOff = 0 and out = angle.
  float out = j.angle - j.blOff;
  bool ramping = blRamping(j);                       // offset still crossing the dead band (never true when off)
  float refVel = j.refVel + j.blOffVel;              // speed of the MOTOR target (= refVel when off)

  // 2. Safety: the limits clamp the TARGET; if the OUTPUT angle leaves the range, switch off until "Z"
  //    (output, not motor: near a limit the motor target is ref + width/2, which would otherwise trip a false fault)
  if (out < j.lo - 15 || out > j.hi + 15) j.fault = true;
  if (j.fault) { stopMotor(j); j.iTerm = 0; return; }

  // 3. Motor test (open loop): drive at a fixed PWM, then hold wherever the motor ended up.
  //    The output is tracked with the same play model: it stays put until the motor has crossed the dead band
  //    (the offset follows the motor, limited to +-width/2). Afterwards, if the band was fully crossed, the
  //    direction is known; if not, it is unknown and the offset relaxes to the middle of the band.
  if (j.testUntil) {
    float h = j.blWidth / 2;
    j.blOff = constrain(j.blOff + dAngle, -h, h);
    if (millis() < j.testUntil) { drive(j, j.testPwm); return; }
    j.blDir = (h > 0 && fabs(j.blOff) >= h - 1e-3) ? ((j.blOff > 0) ? 1 : -1) : 0;
    j.testUntil = 0; holdHere(j); stopMotor(j); return;
  }

  // 4. Arrived? Inside the tolerance band and the move is finished: switch off (stops hunting around the target)
  float error = (j.ref + j.blOff) - j.angle;         // = ref - out: motor target minus motor angle
  if (!moving && !streaming && !ramping && fabs(j.goal - out) <= j.tol) {
    stopMotor(j); j.iTerm = 0; j.prevError = error; return;
  }

  // 5. PID with anti-wind-up
  if (error * j.prevError < 0) j.iTerm = 0;                                 // crossed the target: drop the integral
  if (fabs(error) < j.izone) j.iTerm = constrain(j.iTerm + j.Ki * error * dt, -j.maxPwm, j.maxPwm);
  else                       j.iTerm = 0;                                   // big error: P does the work
  j.prevError = error;
  float output = j.Kp * error + j.iTerm + j.Kd * (refVel - j.velocity);   // D on (reference speed - filtered speed)

  // 5b. Feedforward: the PWM the motor model says this motion needs (inverse of  tau w' + w = K (u - P0 sign u)):
  //       u_ff = P0 sign(v_ref) + (v_ref + tau a_ref) / K
  //     Friction term only while the reference moves (at rest it would push the motor back and forth).
  if (j.ffK > 0 && fabs(refVel) > 0.5) {
    float friction = (refVel > 0) ? j.ffP0 : -j.ffP0;
    output += friction + (refVel + j.ffTau * j.refAcc) / j.ffK;
  }

  // 6. Stiction compensation. Outside the band, never ask for less than 'boost'. If the motor is still stuck, raise
  //    the boost a little every step (up to maxPwm) until it breaks free; once it moves, the boost goes back to minPwm.
  //    So the exact breakaway PWM does not need to be known.
  bool outside = fabs(error) > j.tol;
  if (outside && fabs(j.velocity) < STUCK_SPEED) j.boost = min(j.boost + j.boostRate * dt, (float)j.maxPwm);
  else                                            j.boost = j.minPwm;
  if (outside && fabs(output) < j.boost) output = (error > 0) ? j.boost : -j.boost;

  // 7. Dither (optional): while the reference is moving, add +-dither, flipping sign every step (50 Hz). The motor is
  //    too slow to follow 50 Hz, so it does not shake much, but the alternating push keeps it out of static friction,
  //    so it can follow SLOW references smoothly instead of stick-slipping in steps.
  if ((moving || streaming || ramping) && j.dither > 0) { j.ditherSign = -j.ditherSign; output += j.ditherSign * j.dither; }
  drive(j, output);
}

// ---------- Arduino ---------------------------------------------------------------------------------------------
void setup() {
  for (int p = 8; p <= 13; p++) pinMode(p, OUTPUT);    // all six H-bridge pins; LOW = off
  joint1.boostRate = joint2.boostRate = BOOST_RATE;
  joint1.blWidth = BL_WIDTH[0]; joint1.blRate = BL_RATE[0]; joint1.blHyst = BL_HYST[0];
  joint2.blWidth = BL_WIDTH[1]; joint2.blRate = BL_RATE[1]; joint2.blHyst = BL_HYST[1];
  pinMode(IRQ_A, INPUT_PULLUP); pinMode(IRQ_B, INPUT_PULLUP);  // encoder outputs are open-collector
  pinMode(OTHER_A, INPUT_PULLUP); pinMode(OTHER_B, INPUT_PULLUP);
  irqJoint.prevAB = abIrq();
  otherJoint.prevAB = abOther();
  attachInterrupt(digitalPinToInterrupt(IRQ_A), isrEncoder, CHANGE);
  attachInterrupt(digitalPinToInterrupt(IRQ_B), isrEncoder, CHANGE);
#if ENCODER_WIRING == 2
  attachInterrupt(digitalPinToInterrupt(OTHER_A), isrOther, CHANGE);
  attachInterrupt(digitalPinToInterrupt(OTHER_B), isrOther, CHANGE);
#endif
  Serial.begin(115200);
}

void loop() {
  pollEncoder();                                       // keep loop() fast: this must run thousands of times per second
  readSerial();
  unsigned long now = millis();
  if (now - lastLoop >= LOOP_MS) {
    float dt = (now - lastLoop) / 1000.0;
    lastLoop = now;
    stepReference(dt);
    updateBacklash(joint1, dt);
    updateBacklash(joint2, dt);
    controlStep(joint1, dt);
    controlStep(joint2, dt);
    int flags = joint1.fault + 2 * joint2.fault + 4 * joint1.skipped + 8 * joint2.skipped;
    Serial.print(now);                          Serial.print(',');
    Serial.print(joint1.angle - joint1.blOff);  Serial.print(',');   // OUTPUT angles (= encoder angle when off)
    Serial.print(joint2.angle - joint2.blOff);  Serial.print(',');
    Serial.print(joint1.ref);                   Serial.print(',');
    Serial.print(joint2.ref);                   Serial.print(',');
    if (blActive()) {                            // two extra fields only while compensation is in use, so the
      Serial.print(flags);       Serial.print(',');                   // line is unchanged when it is off
      Serial.print(joint1.blOff); Serial.print(',');
      Serial.println(joint2.blOff);
    } else {
      Serial.println(flags);
    }
  }
}
