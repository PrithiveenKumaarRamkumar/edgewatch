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
//   LIFT:UP / LIFT:DOWN                   full move up or down (LIFT_FULL_MS)
//   LIFT:60,800 / LIFT:-60,800 / LIFT:STOP
//   STOP               everything stops now
//   STATUS             encoder counts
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
constexpr uint32_t LIFT_FULL_MS     = 6000;  // time for a full UP or DOWN (measure yours)
constexpr int      MAX_SPEED        = 100;   // lower to limit all motors
constexpr float    WHEEL_RAMP_PER_S = 400;   // speed units per second (0->100 in 0.25 s)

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
Motor *motors[] = {&wheelL, &wheelR, &head, &lift};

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

void stopAll() {
  for (Motor *m : motors) stopMotor(*m, true);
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
    Serial.printf("STATUS enc_l=%ld enc_r=%ld\n", encL, encR);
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
    if (a == "STOP") stopMotor(head, true);
    else {
      int n = parseNums(a, v);
      if (n < 1) { Serial.println("ERR use HEAD:speed[,ms]"); return; }
      runMotor(head, v[0], (n >= 2) ? (uint32_t)v[1] : HEAD_DEFAULT_MS, now);
    }
    Serial.println("OK " + cmd);
    return;
  }

  if (cmd.startsWith("LIFT:")) {
    String a = cmd.substring(5);
    if (a == "STOP")      stopMotor(lift, true);
    else if (a == "UP")   runMotor(lift,  MAX_SPEED, LIFT_FULL_MS, now);
    else if (a == "DOWN") runMotor(lift, -MAX_SPEED, LIFT_FULL_MS, now);
    else {
      int n = parseNums(a, v);
      if (n < 1) { Serial.println("ERR use LIFT:UP / LIFT:DOWN / LIFT:speed[,ms]"); return; }
      runMotor(lift, v[0], (n >= 2) ? (uint32_t)v[1] : LIFT_DEFAULT_MS, now);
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
  delay(2);
}
