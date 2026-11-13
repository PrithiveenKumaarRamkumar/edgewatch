#include <Arduino.h>
// main.cpp - BODY ESP32: wheels + head, using two TB6612 drivers
//   TB6612 #1 (wheels): channel A = left Roomba wheel, channel B = right Roomba wheel
//   TB6612 #2 (head):   channel A = linear actuator (head up/down)
//                       channel B = head-rotation motor
//
// Serial commands from the Pi (115200, one per line). Speeds are -100..100.
// Every move has a time limit, so a lost connection can never leave a motor running.
//   DRIVE:40,40        both wheels (left,right) for DRIVE_DEFAULT_MS
//   DRIVE:40,-40,500   ... for 500 ms, then stop
//   DRIVE:STOP
//   HEAD:30 / HEAD:-30,400 / HEAD:STOP    head rotation (+ = one way, - = the other)
//                                         smooth: ramps up, holds, ramps down, short brake
//   HEAD:SHAKE:80,180,3                   quick shake: speed, ms per swing, swings each way.
//                                         Starts and ends centered.
//   LIFT:UP / LIFT:DOWN                   full move up or down (to the end)
//   LIFT:60,800 / LIFT:-60,800 / LIFT:STOP
//   LIFT:POS:60                           move to a height in % (homes first if unknown)
//   LIFT:HOME                             all the way down = 0% (re-calibrates the height)
//   STOP               everything stops now
//   STATUS             encoder counts + lift height
//   PING               replies "PONG BODY"

// ---------- Pins (your wiring, from the tested one-shot sketch) ----------
// TB6612 #1 (wheels)
constexpr int WL_PWM = 25, WL_IN1 = 26, WL_IN2 = 27;
constexpr int WR_PWM = 14, WR_IN1 = 13, WR_IN2 = 4;
// TB6612 #2 (head)
constexpr int LIFT_PWM = 18, LIFT_IN1 = 19, LIFT_IN2 = 21;
constexpr int HEAD_PWM = 22, HEAD_IN1 = 23, HEAD_IN2 = 32;
constexpr int PIN_STBY = 33;            // both drivers
// Wheel encoders (input-only pins, no internal pull-ups). Off by default: floating
// encoder pins can fire endless fake interrupts and crash the ESP32.
constexpr bool USE_ENCODERS = false;
constexpr int ENC_L = 34, ENC_R = 35;

// ---------- Settings ----------
// Flip any of these if that motor turns the wrong way.
constexpr bool INVERT_LEFT  = false;
constexpr bool INVERT_RIGHT = false;    // flip if "forward" makes this wheel go backward
constexpr bool INVERT_HEAD  = false;
constexpr bool INVERT_LIFT  = false;

constexpr uint32_t DRIVE_DEFAULT_MS = 1500;  // wheels stop after this if no time given
constexpr uint32_t HEAD_DEFAULT_MS  = 1000;
constexpr uint32_t LIFT_DEFAULT_MS  = 1000;
constexpr uint32_t LIFT_DOWN_FULL_MS = 3000; // full stroke going down (measured ~3 s)
constexpr uint32_t LIFT_UP_FULL_MS  = 3300;  // going up is ~10% slower: it lifts the head
constexpr uint32_t LIFT_END_EXTRA_MS = 300;  // run a little past the end on UP/DOWN/HOME
constexpr int      MAX_SPEED        = 100;   // lower to limit all motors
constexpr float    WHEEL_RAMP_PER_S = 400;   // speed units per second (0->100 in 0.25 s)

// Head: below ~150 duty it only twitches with the head on, so speeds 1..100 map to
// HEAD_MIN_DUTY..255. Every head move ramps up and down (no jumps) and ends with a brake.
constexpr int      HEAD_MIN_DUTY    = 130;
constexpr int      HEAD_START_DUTY  = 100;   // ramps start / end here
constexpr uint32_t HEAD_RAMP_MS     = 120;   // longest ramp (shorter for short moves)
constexpr uint32_t HEAD_BRAKE_MS    = 80;
constexpr uint32_t HEAD_SWING_GAP_MS = 40;   // brake between shake swings

// ---------- Motors ----------
struct Motor {
  int pwm, in1, in2;
  bool invert;
  float ramp;          // 0 = jump straight to the target speed
  float cur = 0;       // current speed
  int target = 0;      // wanted speed
  uint32_t stopAt = 0; // millis() when it must stop (0 = already stopped)
};

Motor wheelL{WL_PWM, WL_IN1, WL_IN2, INVERT_LEFT,  WHEEL_RAMP_PER_S};
Motor wheelR{WR_PWM, WR_IN1, WR_IN2, INVERT_RIGHT, WHEEL_RAMP_PER_S};
Motor head  {HEAD_PWM, HEAD_IN1, HEAD_IN2, INVERT_HEAD, 0};
Motor lift  {LIFT_PWM, LIFT_IN1, LIFT_IN2, INVERT_LIFT, 0};
Motor *motors[] = {&wheelL, &wheelR, &lift};   // head has its own smooth engine below

void writeMotor(Motor &m, float speed) {
  int v = (int)lroundf(speed);
  if (m.invert) v = -v;
  if (v > 0)      { digitalWrite(m.in1, HIGH); digitalWrite(m.in2, LOW);  }
  else if (v < 0) { digitalWrite(m.in1, LOW);  digitalWrite(m.in2, HIGH); }
  else            { digitalWrite(m.in1, LOW);  digitalWrite(m.in2, LOW);  }
  analogWrite(m.pwm, map(abs(v), 0, 100, 0, 255));
}

void runMotor(Motor &m, int speed, uint32_t ms, uint32_t now) {
  m.target = constrain(speed, -MAX_SPEED, MAX_SPEED);
  m.stopAt = (m.target != 0) ? now + max<uint32_t>(ms, 1) : 0;
}

void stopMotor(Motor &m, bool instant) {
  m.target = 0;
  m.stopAt = 0;
  if (instant) { m.cur = 0; writeMotor(m, 0); }
}

void writeDuty(Motor &m, int dir, int duty) {   // raw duty 0..255 (head)
  if (m.invert) dir = -dir;
  if (dir > 0)      { digitalWrite(m.in1, HIGH); digitalWrite(m.in2, LOW);  }
  else if (dir < 0) { digitalWrite(m.in1, LOW);  digitalWrite(m.in2, HIGH); }
  else              { digitalWrite(m.in1, LOW);  digitalWrite(m.in2, LOW);  }
  analogWrite(m.pwm, dir ? constrain(duty, 0, 255) : 0);
}

void brakeMotor(Motor &m) {                     // short brake: both inputs high
  digitalWrite(m.in1, HIGH); digitalWrite(m.in2, HIGH);
  analogWrite(m.pwm, 255);
}

// ---------- Head: queue of ramped segments (one for a turn, several for a shake) ----------
struct Seg { int dir; int duty; uint32_t ms; };
constexpr int MAX_SEGS = 16;
Seg segs[MAX_SEGS];
int segCount = 0, segIndex = 0;
uint32_t segStart = 0;
bool headBusy = false;

int headDuty(long speed) {
  return HEAD_MIN_DUTY + (255 - HEAD_MIN_DUTY) * constrain(abs(speed), 1L, (long)MAX_SPEED) / 100;
}

void headStop() { segCount = segIndex = 0; headBusy = false; writeDuty(head, 0, 0); }

void headQueue(int dir, int duty, uint32_t ms) {
  if (segCount < MAX_SEGS && ms > 0) segs[segCount++] = {dir, duty, ms};
}

void headStart(uint32_t now) { segIndex = 0; segStart = now; headBusy = segCount > 0; }

void updateHead(uint32_t now) {
  if (!headBusy) return;
  Seg &sg = segs[segIndex];
  const bool last = segIndex == segCount - 1;
  const uint32_t brake = last ? HEAD_BRAKE_MS : HEAD_SWING_GAP_MS;
  const long t = (long)(now - segStart);
  if (t < (long)sg.ms) {
    const long ramp = min((long)HEAD_RAMP_MS, (long)sg.ms / 3);
    const long k = ramp > 0 ? min(min(t, (long)sg.ms - t), ramp) : 1;
    const int duty = ramp > 0 ? HEAD_START_DUTY + (sg.duty - HEAD_START_DUTY) * k / ramp : sg.duty;
    writeDuty(head, sg.dir, max(duty, HEAD_START_DUTY));
  } else if (t < (long)(sg.ms + brake)) {
    brakeMotor(head);
  } else if (!last) {
    segIndex++;
    segStart = now;
  } else {
    headStop();
  }
}

// ---------- Lift height (no sensor: estimated from run time) ----------
float liftPos = 0;            // 0..100 %
bool liftKnown = false;       // true after a full UP / DOWN / HOME
int liftSetOnStop = -1;       // 0 or 100 when a full move finishes
float liftQueued = -1;        // LIFT:POS waiting for HOME to finish

uint32_t liftFullMs(int dir) { return dir > 0 ? LIFT_UP_FULL_MS : LIFT_DOWN_FULL_MS; }

void liftRun(int speed, uint32_t ms, uint32_t now, int setOnStop) {
  runMotor(lift, speed, ms, now);
  liftSetOnStop = setOnStop;
}

void liftHome(uint32_t now) {
  liftQueued = -1;
  liftRun(-MAX_SPEED, LIFT_DOWN_FULL_MS + LIFT_END_EXTRA_MS, now, 0);
}

void liftTo(float pct, uint32_t now) {
  pct = constrain(pct, 0.0f, 100.0f);
  if (!liftKnown) { liftHome(now); liftQueued = pct; return; }
  const float delta = pct - liftPos;
  if (fabsf(delta) < 1.0f) return;
  const int dir = delta > 0 ? 1 : -1;
  uint32_t ms = (uint32_t)(fabsf(delta) / 100.0f * liftFullMs(dir));
  int setOnStop = pct >= 100.0f ? 100 : (pct <= 0.0f ? 0 : -1);
  if (setOnStop >= 0) ms += LIFT_END_EXTRA_MS;
  liftRun(dir * MAX_SPEED, ms, now, setOnStop);
}

void updateLiftPos(uint32_t now, float dt) {
  if (lift.cur != 0) {
    const int dir = lift.cur > 0 ? 1 : -1;
    liftPos = constrain(liftPos + dir * fabsf(lift.cur) / 100.0f * dt * 1000.0f / liftFullMs(dir) * 100.0f,
                        0.0f, 100.0f);
  } else if (liftSetOnStop >= 0) {            // a full move just ended: now we know exactly
    liftPos = liftSetOnStop; liftKnown = true; liftSetOnStop = -1;
  }
  if (lift.cur == 0 && lift.stopAt == 0 && liftQueued >= 0 && liftKnown) {
    const float t = liftQueued; liftQueued = -1;
    liftTo(t, now);
  }
}

void stopAll() {
  for (Motor *m : motors) stopMotor(*m, true);
  headStop();
  liftSetOnStop = -1; liftQueued = -1;
}

void updateMotors(uint32_t now, float dt) {
  for (Motor *mp : motors) {
    Motor &m = *mp;
    if (m.stopAt && (int32_t)(now - m.stopAt) >= 0) { m.target = 0; m.stopAt = 0; }
    float next = m.target;
    if (m.ramp > 0) {
      const float step = m.ramp * dt;
      next = m.cur + constrain((float)m.target - m.cur, -step, step);
    }
    if (next != m.cur) { m.cur = next; writeMotor(m, m.cur); }
  }
}

// ---------- Encoders ----------
volatile long encL = 0, encR = 0;
void IRAM_ATTR isrL() { encL++; }
void IRAM_ATTR isrR() { encR++; }

// ---------- Serial commands ----------
String lineBuf;

// Parses "a,b,c" into up to 3 numbers. Returns how many were found.
int parseNums(const String &s, long out[3]) {
  int n = 0, start = 0;
  while (n < 3 && start <= (int)s.length()) {
    int comma = s.indexOf(',', start);
    String part = (comma < 0) ? s.substring(start) : s.substring(start, comma);
    part.trim();
    if (part.length() == 0) break;
    out[n++] = part.toInt();
    if (comma < 0) break;
    start = comma + 1;
  }
  return n;
}

void handleCommand(String cmd, uint32_t now) {
  cmd.trim();
  cmd.toUpperCase();
  long v[3];

  if (cmd == "PING") { Serial.println("PONG BODY"); return; }
  if (cmd == "STOP") { stopAll(); Serial.println("OK STOP"); return; }
  if (cmd == "STATUS") {
    if (liftKnown) Serial.printf("STATUS enc_l=%ld enc_r=%ld lift=%d head=%s\n", encL, encR,
                                 (int)lroundf(liftPos), headBusy ? "busy" : "idle");
    else Serial.printf("STATUS enc_l=%ld enc_r=%ld lift=? head=%s\n", encL, encR, headBusy ? "busy" : "idle");
    return;
  }

  if (cmd.startsWith("DRIVE:")) {
    String a = cmd.substring(6);
    if (a == "STOP") { stopMotor(wheelL, false); stopMotor(wheelR, false); }
    else {
      int n = parseNums(a, v);
      if (n < 2) { Serial.println("ERR use DRIVE:left,right[,ms]"); return; }
      uint32_t ms = (n >= 3) ? (uint32_t)v[2] : DRIVE_DEFAULT_MS;
      runMotor(wheelL, v[0], ms, now);
      runMotor(wheelR, v[1], ms, now);
    }
    Serial.println("OK " + cmd);
    return;
  }

  if (cmd.startsWith("HEAD:")) {
    String a = cmd.substring(5);
    if (a == "STOP") headStop();
    else if (a.startsWith("SHAKE:")) {         // HEAD:SHAKE:speed,ms,count
      int n = parseNums(a.substring(6), v);
      if (n < 3 || v[1] <= 0 || v[2] <= 0) { Serial.println("ERR use HEAD:SHAKE:speed,ms,count"); return; }
      const int dir = v[0] >= 0 ? 1 : -1, duty = headDuty(v[0]);
      const uint32_t full = constrain(v[1], 60L, 1500L), half = full / 2;
      const int count = constrain((int)v[2], 1, 6);
      segCount = 0;
      headQueue(dir, duty, half);                         // out to one side
      for (int i = 0; i < 2 * count - 1; i++)             // full swings across
        headQueue((i % 2 == 0) ? -dir : dir, duty, full);
      headQueue(dir, duty, half);                         // back to center
      headStart(now);
    } else {
      int n = parseNums(a, v);
      if (n < 1) { Serial.println("ERR use HEAD:speed[,ms]"); return; }
      segCount = 0;
      if (v[0] != 0)
        headQueue(v[0] > 0 ? 1 : -1, headDuty(v[0]), (n >= 2) ? (uint32_t)v[1] : HEAD_DEFAULT_MS);
      headStart(now);
    }
    Serial.println("OK " + cmd);
    return;
  }

  if (cmd.startsWith("LIFT:")) {
    String a = cmd.substring(5);
    if (a == "STOP")      { stopMotor(lift, true); liftSetOnStop = -1; liftQueued = -1; }
    else if (a == "UP")   { liftQueued = -1; liftRun(MAX_SPEED, LIFT_UP_FULL_MS + LIFT_END_EXTRA_MS, now, 100); }
    else if (a == "DOWN" || a == "HOME") liftHome(now);
    else if (a.startsWith("POS:")) liftTo(a.substring(4).toInt(), now);
    else {
      int n = parseNums(a, v);
      if (n < 1) { Serial.println("ERR use LIFT:UP / LIFT:DOWN / LIFT:speed[,ms]"); return; }
      liftQueued = -1;
      liftRun(v[0], (n >= 2) ? (uint32_t)v[1] : LIFT_DEFAULT_MS, now, -1);
    }
    Serial.println("OK " + cmd);
    return;
  }

  Serial.println("ERR unknown command");
}

void readSerial(uint32_t now) {
  while (Serial.available()) {
    const char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (lineBuf.length()) handleCommand(lineBuf, now);
      lineBuf = "";
    } else if (lineBuf.length() < 64) {
      lineBuf += c;
    }
  }
}

// ---------- Main ----------
void setup() {
  Serial.begin(115200);
  pinMode(PIN_STBY, OUTPUT);
  digitalWrite(PIN_STBY, LOW);            // drivers off while setting up
  for (Motor *m : motors) {
    pinMode(m->pwm, OUTPUT); pinMode(m->in1, OUTPUT); pinMode(m->in2, OUTPUT);
    writeMotor(*m, 0);
  }
  pinMode(head.pwm, OUTPUT); pinMode(head.in1, OUTPUT); pinMode(head.in2, OUTPUT);
  writeDuty(head, 0, 0);
  if (USE_ENCODERS) {
    pinMode(ENC_L, INPUT); pinMode(ENC_R, INPUT);
    attachInterrupt(digitalPinToInterrupt(ENC_L), isrL, RISING);
    attachInterrupt(digitalPinToInterrupt(ENC_R), isrR, RISING);
  }
  digitalWrite(PIN_STBY, HIGH);           // drivers on
  Serial.println("BODY ready");
}

uint32_t lastLoop = 0;

void loop() {
  const uint32_t now = millis();
  const float dt = (now - lastLoop) / 1000.0f;
  lastLoop = now;
  readSerial(now);
  updateMotors(now, dt);
  updateLiftPos(now, dt);
  updateHead(now);
  delay(2);
}
