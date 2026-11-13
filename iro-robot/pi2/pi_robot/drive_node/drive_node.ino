// drive_node.ino - ESP32 drive node, controlled by the Raspberry Pi 5 over USB serial
// Board: classic ESP32 DevKit (WROOM-32), 2x TB6612FNG, 12V 3S battery.
//
// TB6612 #1: left wheel (A) PWM25/IN26/IN27, right wheel (B) PWM14/IN13/IN4
// TB6612 #2: lift (A) PWM18/IN19/IN21, head (B) PWM22/IN23/IN32
// STBY (both drivers) = GPIO33, encoders L=34 R=35, wheel-drop switches L=16 (RX2) R=17 (TX2)
//
// Serial 115200, newline-terminated.
// Pi -> ESP32:
//   D <left> <right>   wheel duty -255..255 (capped to MAX_DRIVE). Send at least every 500 ms.
//   L <1|-1|0>         lift up / down / stop (auto-stops after LIFT_MAX_MS)
//   H <1|-1>           head: one short ramped step (ignored while a step is running)
//   S                  stop everything
//   P <n>              ping -> PONG <n>
//   I                  info -> INFO ...
// ESP32 -> Pi:
//   READY drive_node v1                 at boot
//   T ms= eL= eR= wdL= wdR= l= r= lift= head= fs=   telemetry every TELEM_MS
//   PONG <n> | INFO ... | OK ... | EVT ... | ERR ...
//
// Failsafe: if no command arrives for CMD_TIMEOUT_MS, all motors stop and STBY goes LOW (fs=1).
// The next D/L/H command re-enables the drivers.

#include <Arduino.h>

const char* FW = "drive_node v1";

// ---------------- Settings ----------------
const int STBY = 33;
const int MAX_DRIVE = 200;                 // wheel duty cap
const float DRIVE_SLEW = 800.0;            // duty per second (0 -> 200 in 0.25 s)
const unsigned long CMD_TIMEOUT_MS = 500;
const unsigned long TELEM_MS = 100;

const int LIFT_DUTY = 255;                 // full stroke ~3 s at full duty
const unsigned long LIFT_MAX_MS = 3000;

const int HEAD_DUTY = 200;                 // tuned with head load: ramp 100 -> 200, 400 ms, brake 150 ms
const int HEAD_START_DUTY = 100;
const unsigned long HEAD_MOVE_MS = 400;
const unsigned long HEAD_RAMP_MS = 100;
const unsigned long HEAD_BRAKE_MS = 150;

struct Motor {
  const char* name;
  int pwm, in1, in2;
  bool invert;                             // flip if "forward" runs backward
};

Motor leftM  = {"left",  25, 26, 27, false};
Motor rightM = {"right", 14, 13, 4,  false};
Motor liftM  = {"lift",  18, 19, 21, false};
Motor headM  = {"head",  22, 23, 32, false};

// ---------------- Encoders + wheel-drop ----------------
// Single-channel pulse counts (no direction). Known to pick up motor noise - display only.
const int ENC_L = 34, ENC_R = 35;
const int WD_L = 16, WD_R = 17;            // switch to GND, 1 = closed
volatile long encL = 0, encR = 0;
void IRAM_ATTR isrL() { encL++; }
void IRAM_ATTR isrR() { encR++; }

// ---------------- State ----------------
int targetL = 0, targetR = 0;
float curL = 0, curR = 0;
int liftDir = 0;  unsigned long liftStart = 0;
int headDir = 0;  unsigned long headStart = 0;
bool failsafe = true;
unsigned long lastCmd = 0, lastTelem = 0, lastUpdate = 0;

// ---------------- Motor helpers ----------------
void setMotor(Motor& m, int speed) {
  if (m.invert) speed = -speed;
  if (speed > 0)      { digitalWrite(m.in1, HIGH); digitalWrite(m.in2, LOW);  }
  else if (speed < 0) { digitalWrite(m.in1, LOW);  digitalWrite(m.in2, HIGH); }
  else                { digitalWrite(m.in1, LOW);  digitalWrite(m.in2, LOW);  }  // coast
  analogWrite(m.pwm, min(abs(speed), 255));
}

void brakeMotor(Motor& m) {                // short brake: both inputs high
  digitalWrite(m.in1, HIGH); digitalWrite(m.in2, HIGH);
  analogWrite(m.pwm, 255);
}

void stopAll() {
  targetL = targetR = 0; curL = curR = 0;
  liftDir = 0; headDir = 0;
  setMotor(leftM, 0); setMotor(rightM, 0); setMotor(liftM, 0); setMotor(headM, 0);
}

void enableDrivers() {
  if (failsafe) { failsafe = false; digitalWrite(STBY, HIGH); }
}

// ---------------- Commands ----------------
void handleLine(char* line) {
  int a, b;
  char cmd = line[0];
  lastCmd = millis();

  if (cmd == 'D' && sscanf(line + 1, "%d %d", &a, &b) == 2) {
    targetL = constrain(a, -MAX_DRIVE, MAX_DRIVE);
    targetR = constrain(b, -MAX_DRIVE, MAX_DRIVE);
    if (targetL || targetR) enableDrivers();
  }
  else if (cmd == 'L' && sscanf(line + 1, "%d", &a) == 1) {
    liftDir = constrain(a, -1, 1);
    liftStart = millis();
    if (liftDir) enableDrivers();
    Serial.printf("OK lift %d\n", liftDir);
  }
  else if (cmd == 'H' && sscanf(line + 1, "%d", &a) == 1) {
    if (headDir != 0) { Serial.println("ERR head busy"); return; }
    if (a == 0) return;
    headDir = a > 0 ? 1 : -1;
    headStart = millis();
    enableDrivers();
    Serial.printf("OK head %d\n", headDir);
  }
  else if (cmd == 'S' && line[1] == '\0') {
    stopAll();
    Serial.println("OK stop");
  }
  else if (cmd == 'P') {
    Serial.printf("PONG%s\n", line + 1);
  }
  else if (cmd == 'I' && line[1] == '\0') {
    Serial.printf("INFO fw=\"%s\" chip=%s maxDrive=%d timeoutMs=%lu telemMs=%lu liftMaxMs=%lu headMs=%lu\n",
                  FW, ESP.getChipModel(), MAX_DRIVE, CMD_TIMEOUT_MS, TELEM_MS, LIFT_MAX_MS, HEAD_MOVE_MS);
  }
  else {
    Serial.printf("ERR unknown '%s'\n", line);
  }
}

char lineBuf[64];
int lineLen = 0;

void readSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      lineBuf[lineLen] = '\0';
      if (lineLen > 0) handleLine(lineBuf);
      lineLen = 0;
    } else if (lineLen < (int)sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = c;
    }
  }
}

// ---------------- Motion update ----------------
float slew(float cur, int target, float maxStep) {
  if (cur < target) return min(cur + maxStep, (float)target);
  if (cur > target) return max(cur - maxStep, (float)target);
  return cur;
}

void updateMotion(unsigned long now) {
  float dt = (now - lastUpdate) / 1000.0;
  lastUpdate = now;
  if (failsafe) return;

  // Wheels: slew toward target so starts/stops are gentle
  curL = slew(curL, targetL, DRIVE_SLEW * dt);
  curR = slew(curR, targetR, DRIVE_SLEW * dt);
  setMotor(leftM, (int)curL);
  setMotor(rightM, (int)curR);

  // Lift: run until stopped or the full-stroke time cap
  if (liftDir != 0 && now - liftStart >= LIFT_MAX_MS) {
    liftDir = 0;
    Serial.println("EVT lift time cap reached");
  }
  setMotor(liftM, liftDir * LIFT_DUTY);

  // Head: ramp up, hold, ramp down, short brake, done
  if (headDir != 0) {
    long t = now - headStart;
    if (t < (long)HEAD_MOVE_MS) {
      long k = min(min(t, (long)HEAD_MOVE_MS - t), (long)HEAD_RAMP_MS);
      setMotor(headM, headDir * (HEAD_START_DUTY + (HEAD_DUTY - HEAD_START_DUTY) * k / (long)HEAD_RAMP_MS));
    } else if (t < (long)(HEAD_MOVE_MS + HEAD_BRAKE_MS)) {
      brakeMotor(headM);
    } else {
      headDir = 0;
      setMotor(headM, 0);
      Serial.println("EVT head step done");
    }
  }
}

void checkFailsafe(unsigned long now) {
  if (!failsafe && now - lastCmd > CMD_TIMEOUT_MS) {
    stopAll();
    digitalWrite(STBY, LOW);
    failsafe = true;
    Serial.printf("EVT FAILSAFE no command for %lu ms - motors off\n", CMD_TIMEOUT_MS);
  }
}

void sendTelemetry(unsigned long now) {
  if (now - lastTelem < TELEM_MS) return;
  lastTelem = now;
  Serial.printf("T ms=%lu eL=%ld eR=%ld wdL=%d wdR=%d l=%d r=%d lift=%d head=%d fs=%d\n",
                now, encL, encR, !digitalRead(WD_L), !digitalRead(WD_R),
                (int)curL, (int)curR, liftDir, headDir, failsafe);
}

// ---------------- Setup / loop ----------------
void setup() {
  pinMode(STBY, OUTPUT);
  digitalWrite(STBY, LOW);                 // drivers off until the Pi commands motion

  Motor* all[] = {&leftM, &rightM, &liftM, &headM};
  for (Motor* m : all) {
    pinMode(m->pwm, OUTPUT); pinMode(m->in1, OUTPUT); pinMode(m->in2, OUTPUT);
    setMotor(*m, 0);
  }

  pinMode(ENC_L, INPUT); pinMode(ENC_R, INPUT);
  attachInterrupt(ENC_L, isrL, RISING);
  attachInterrupt(ENC_R, isrR, RISING);
  pinMode(WD_L, INPUT_PULLUP); pinMode(WD_R, INPUT_PULLUP);

  Serial.begin(115200);
  delay(200);
  Serial.println();
  Serial.printf("READY %s\n", FW);
  lastUpdate = millis();
}

void loop() {
  unsigned long now = millis();
  readSerial();
  checkFailsafe(now);
  updateMotion(now);
  sendTelemetry(now);
  delay(5);
}
