// body.ino - IRO BODY ESP32: wheels, head rotation, lift (linear actuator)
// Board: classic ESP32 DevKit (WROOM-32), 2x TB6612FNG, 12V 3S battery.
//
// TB6612 #1: left wheel (A) PWM25/IN26/IN27, right wheel (B) PWM14/IN13/IN4
// TB6612 #2: lift (A) PWM18/IN19/IN21, head (B) PWM22/IN23/IN32
// STBY (both drivers) = GPIO33, encoders L=34 R=35, wheel-drop switches L=16 (RX2) R=17 (TX2)
//
// Serial 115200, one command per line. Two command sets, both always on:
//
// IRO commands (used by esp_link.py / wheels.py / head.py). Speeds -100..100. Every move is
// time-limited, so nothing keeps running if the Pi goes quiet.
//   PING                      -> PONG BODY
//   DRIVE:<l>,<r>,<ms>        wheels for ms              DRIVE:STOP
//   HEAD:<speed>,<ms>         head turn, smooth ramp up/down, then a short brake    HEAD:STOP
//   HEAD:SHAKE:<speed>,<ms>,<n>   quick shake: n swings each way, starts and ends centered
//   LIFT:<speed>,<ms>         lift for ms (+ up, - down)
//   LIFT:UP / LIFT:DOWN       full stroke to the end
//   LIFT:POS:<0-100>          move to a height in % (homes first if the height is unknown)
//   LIFT:HOME                 go fully down and call that 0%
//   LIFT:STOP
//   STATUS                    -> STATUS lift=<%|?> head=<busy> ...
//
// Teleop commands (pi_robot/teleop.py). Must be repeated within 500 ms or motors stop.
//   D <l> <r>   wheel duty -255..255      L <1|-1|0> lift      H <1|-1> head step
//   S stop all  P <n> -> PONG <n>         I -> INFO
//
// Telemetry every 100 ms:
//   T ms= eL= eR= wdL= wdR= l= r= lift= head= fs= lp=<lift % or -1>

#include <Arduino.h>

const char* FW = "body v3";

// ---------------- Settings ----------------
const int STBY = 33;
const int MAX_DRIVE = 200;                 // wheel duty cap
const int DRIVE_MIN_DUTY = 60;             // IRO speed 1 -> this duty (below it wheels don't turn)
const float DRIVE_SLEW = 800.0;            // duty per second
const unsigned long CMD_TIMEOUT_MS = 500;  // teleop heartbeat
const unsigned long TELEM_MS = 100;

const bool LIFT_INVERT = false;            // flip if LIFT:UP goes down
const int LIFT_DUTY = 255;
const unsigned long LIFT_FULL_MS = 3000;   // full stroke DOWN at LIFT_DUTY
const unsigned long LIFT_UP_FULL_MS = 3300;   // full stroke UP: ~10% slower, it lifts the head's weight
const unsigned long LIFT_END_EXTRA_MS = 300;   // run a bit past the end on UP/DOWN/HOME

const bool HEAD_INVERT = false;            // flip if HEAD:+speed turns the wrong way
const int HEAD_MIN_DUTY = 130;             // IRO speed 1 -> this duty (head needs ~150+ with load)
const int HEAD_START_DUTY = 100;           // ramps start/end here
const unsigned long HEAD_RAMP_MS = 120;    // max ramp time (shorter for short moves)
const unsigned long HEAD_BRAKE_MS = 80;
const unsigned long HEAD_SWING_GAP_MS = 40;   // brake between shake swings
// teleop head step (H): tuned with the head on
const int HEAD_STEP_DUTY = 200;
const unsigned long HEAD_STEP_MS = 400;

struct Motor {
  const char* name;
  int pwm, in1, in2;
  bool invert;
};

Motor leftM  = {"left",  25, 26, 27, false};
Motor rightM = {"right", 14, 13, 4,  false};
Motor liftM  = {"lift",  18, 19, 21, LIFT_INVERT};
Motor headM  = {"head",  22, 23, 32, HEAD_INVERT};

// ---------------- Encoders + wheel-drop ----------------
const int ENC_L = 34, ENC_R = 35;
const int WD_L = 16, WD_R = 17;
volatile long encL = 0, encR = 0;
void IRAM_ATTR isrL() { encL++; }
void IRAM_ATTR isrR() { encR++; }

// ---------------- State ----------------
unsigned long lastCmd = 0, lastTelem = 0, lastUpdate = 0;

// wheels: run toward target until wheelsUntil
int targetL = 0, targetR = 0;
float curL = 0, curR = 0;
unsigned long wheelsUntil = 0;

// lift: dir + end time; position estimated from run time
int liftDir = 0;
unsigned long liftUntil = 0;
bool liftTeleop = false;                   // started by "L" (needs heartbeat)
float liftPos = 0;                         // 0..100 %
bool liftKnown = false;
int liftSetOnStop = -1;                    // 0 or 100 after a full move ends
float liftQueuedTarget = -1;               // LIFT:POS waiting for HOME to finish

// head: a queue of ramped segments (one for a turn, several for a shake)
struct Seg { int dir; int duty; unsigned long ms; };
const int MAX_SEGS = 16;
Seg segs[MAX_SEGS];
int segCount = 0, segIndex = 0;
unsigned long segStart = 0;
bool headBusy = false;

// ---------------- Motor helpers ----------------
void setMotor(Motor& m, int speed) {
  if (m.invert) speed = -speed;
  if (speed > 0)      { digitalWrite(m.in1, HIGH); digitalWrite(m.in2, LOW);  }
  else if (speed < 0) { digitalWrite(m.in1, LOW);  digitalWrite(m.in2, HIGH); }
  else                { digitalWrite(m.in1, LOW);  digitalWrite(m.in2, LOW);  }  // coast
  analogWrite(m.pwm, min(abs(speed), 255));
}

void brakeMotor(Motor& m) {
  digitalWrite(m.in1, HIGH); digitalWrite(m.in2, HIGH);
  analogWrite(m.pwm, 255);
}

int driveDuty(int pct) {                   // IRO -100..100 -> wheel duty
  if (pct == 0) return 0;
  int d = DRIVE_MIN_DUTY + (MAX_DRIVE - DRIVE_MIN_DUTY) * min(abs(pct), 100) / 100;
  return pct > 0 ? d : -d;
}

int headDuty(int pct) {                    // IRO 1..100 -> head duty
  return HEAD_MIN_DUTY + (255 - HEAD_MIN_DUTY) * constrain(abs(pct), 1, 100) / 100;
}

// ---------------- Actions ----------------
void stopWheels() { targetL = targetR = 0; curL = curR = 0; wheelsUntil = 0; setMotor(leftM, 0); setMotor(rightM, 0); }

void stopLift() {
  liftDir = 0; liftTeleop = false; liftSetOnStop = -1; liftQueuedTarget = -1;
  setMotor(liftM, 0);
}

void stopHead() { segCount = segIndex = 0; headBusy = false; setMotor(headM, 0); }

void stopAll() { stopWheels(); stopLift(); stopHead(); }

void startLift(int dir, unsigned long ms, bool teleop, int setOnStop) {
  liftDir = dir;
  liftUntil = millis() + ms;
  liftTeleop = teleop;
  liftSetOnStop = setOnStop;
}

void liftHome() {                          // fully down, then call it 0%
  liftQueuedTarget = -1;
  startLift(-1, LIFT_FULL_MS + LIFT_END_EXTRA_MS, false, 0);
}

unsigned long liftFullMs(int dir) { return dir > 0 ? LIFT_UP_FULL_MS : LIFT_FULL_MS; }

void liftTo(float pct) {
  pct = constrain(pct, 0.0f, 100.0f);
  if (!liftKnown) {                        // unknown height: home first, then go there
    liftHome();
    liftQueuedTarget = pct;
    return;
  }
  float delta = pct - liftPos;
  if (fabsf(delta) < 1.0f) return;
  unsigned long ms = (unsigned long)(fabsf(delta) / 100.0f * liftFullMs(delta > 0 ? 1 : -1));
  int setOnStop = pct >= 100.0f ? 100 : (pct <= 0.0f ? 0 : -1);
  if (setOnStop >= 0) ms += LIFT_END_EXTRA_MS;
  startLift(delta > 0 ? 1 : -1, ms, false, setOnStop);
}

void headQueue(int dir, int duty, unsigned long ms) {
  if (segCount < MAX_SEGS && ms > 0) segs[segCount++] = {dir, duty, ms};
}

void headStart() {
  segIndex = 0;
  segStart = millis();
  headBusy = segCount > 0;
}

// ---------------- IRO command parsing ----------------
bool parseInts(const char* s, int* out, int n) {
  for (int i = 0; i < n; i++) {
    char* end;
    out[i] = strtol(s, &end, 10);
    if (end == s) return false;
    s = end;
    if (i < n - 1) { if (*s != ',') return false; s++; }
  }
  return true;
}

void handleIro(char* cmd) {
  for (char* p = cmd; *p; p++) *p = toupper(*p);
  unsigned long now = millis();
  int v[3];

  if (strcmp(cmd, "PING") == 0) { Serial.println("PONG BODY"); return; }
  if (strcmp(cmd, "STATUS") == 0) {
    if (liftKnown) Serial.printf("STATUS lift=%d head=%s liftMoving=%d wheels=%d\n", (int)lroundf(liftPos),
                                 headBusy ? "busy" : "idle", liftDir != 0, wheelsUntil > now);
    else Serial.printf("STATUS lift=? head=%s liftMoving=%d wheels=%d\n",
                       headBusy ? "busy" : "idle", liftDir != 0, wheelsUntil > now);
    return;
  }

  if (strncmp(cmd, "DRIVE:", 6) == 0) {
    const char* a = cmd + 6;
    if (strcmp(a, "STOP") == 0) { stopWheels(); Serial.println("OK DRIVE:STOP"); return; }
    if (!parseInts(a, v, 3)) { Serial.println("ERR DRIVE needs l,r,ms"); return; }
    targetL = driveDuty(v[0]); targetR = driveDuty(v[1]);
    wheelsUntil = now + constrain(v[2], 0, 10000);
    return;
  }

  if (strncmp(cmd, "HEAD:", 5) == 0) {
    const char* a = cmd + 5;
    if (strcmp(a, "STOP") == 0) { stopHead(); Serial.println("OK HEAD:STOP"); return; }
    if (strncmp(a, "SHAKE:", 6) == 0) {
      if (!parseInts(a + 6, v, 3) || v[1] <= 0 || v[2] <= 0) { Serial.println("ERR HEAD:SHAKE needs speed,ms,count"); return; }
      int dir = v[0] >= 0 ? 1 : -1, duty = headDuty(v[0]);
      unsigned long full = constrain(v[1], 60, 1500), half = full / 2;
      int n = constrain(v[2], 1, 6);
      segCount = 0;
      headQueue(dir, duty, half);                      // out to one side
      for (int i = 0; i < 2 * n - 1; i++)              // full swings across
        headQueue((i % 2 == 0) ? -dir : dir, duty, full);
      headQueue((2 * n - 1) % 2 == 0 ? -dir : dir, duty, half);   // back to center
      headStart();
      Serial.printf("OK HEAD:SHAKE %d swings\n", segCount);
      return;
    }
    if (!parseInts(a, v, 2)) { Serial.println("ERR HEAD needs speed,ms"); return; }
    segCount = 0;
    if (v[0] != 0) headQueue(v[0] > 0 ? 1 : -1, headDuty(v[0]), constrain(v[1], 0, 3000));
    headStart();
    return;
  }

  if (strncmp(cmd, "LIFT:", 5) == 0) {
    const char* a = cmd + 5;
    if (strcmp(a, "STOP") == 0) { stopLift(); Serial.println("OK LIFT:STOP"); return; }
    if (strcmp(a, "UP") == 0)   { liftQueuedTarget = -1; startLift(1, LIFT_UP_FULL_MS + LIFT_END_EXTRA_MS, false, 100); Serial.println("OK LIFT:UP"); return; }
    if (strcmp(a, "DOWN") == 0 || strcmp(a, "HOME") == 0) { liftHome(); Serial.printf("OK LIFT:%s\n", a); return; }
    if (strncmp(a, "POS:", 4) == 0) {
      int p = atoi(a + 4);
      liftTo(p);
      Serial.printf("OK LIFT:POS:%d%s\n", p, liftQueuedTarget >= 0 ? " (homing first)" : "");
      return;
    }
    if (!parseInts(a, v, 2)) { Serial.println("ERR LIFT needs speed,ms"); return; }
    liftQueuedTarget = -1;
    if (v[0] == 0) { stopLift(); return; }
    startLift(v[0] > 0 ? 1 : -1, constrain(v[1], 0, 5000), false, -1);
    return;
  }

  Serial.printf("ERR unknown command '%s'\n", cmd);
}

// ---------------- Teleop command parsing ----------------
void handleTeleop(char* line) {
  int a, b;
  char cmd = line[0];
  unsigned long now = millis();

  if (cmd == 'D' && sscanf(line + 1, "%d %d", &a, &b) == 2) {
    targetL = constrain(a, -MAX_DRIVE, MAX_DRIVE);
    targetR = constrain(b, -MAX_DRIVE, MAX_DRIVE);
    wheelsUntil = now + CMD_TIMEOUT_MS;    // keeps going only while D keeps coming
  }
  else if (cmd == 'L' && sscanf(line + 1, "%d", &a) == 1) {
    liftQueuedTarget = -1;
    if (a == 0) stopLift();
    else startLift(a > 0 ? 1 : -1, LIFT_FULL_MS, true, -1);
    Serial.printf("OK lift %d\n", constrain(a, -1, 1));
  }
  else if (cmd == 'H' && sscanf(line + 1, "%d", &a) == 1) {
    if (headBusy) { Serial.println("ERR head busy"); return; }
    if (a == 0) return;
    segCount = 0;
    headQueue(a > 0 ? 1 : -1, HEAD_STEP_DUTY, HEAD_STEP_MS);
    headStart();
    Serial.printf("OK head %d\n", a > 0 ? 1 : -1);
  }
  else if (cmd == 'S' && line[1] == '\0') { stopAll(); Serial.println("OK stop"); }
  else if (cmd == 'P') { Serial.printf("PONG%s\n", line + 1); }
  else if (cmd == 'I' && line[1] == '\0') {
    Serial.printf("INFO fw=\"%s\" chip=%s maxDrive=%d timeoutMs=%lu telemMs=%lu liftFullMs=%lu headStepMs=%lu\n",
                  FW, ESP.getChipModel(), MAX_DRIVE, CMD_TIMEOUT_MS, TELEM_MS, LIFT_FULL_MS, HEAD_STEP_MS);
  }
  else Serial.printf("ERR unknown '%s'\n", line);
}

void handleLine(char* line) {
  lastCmd = millis();
  // IRO commands are words ("PING", "STATUS") or have a ':'; teleop ones are one letter + numbers
  if (strchr(line, ':') || strcasecmp(line, "PING") == 0 || strcasecmp(line, "STATUS") == 0) handleIro(line);
  else handleTeleop(line);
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

void updateWheels(unsigned long now, float dt) {
  if ((long)(now - wheelsUntil) >= 0) { targetL = targetR = 0; }
  curL = slew(curL, targetL, DRIVE_SLEW * dt);
  curR = slew(curR, targetR, DRIVE_SLEW * dt);
  setMotor(leftM, (int)curL);
  setMotor(rightM, (int)curR);
}

void updateLift(unsigned long now, float dt) {
  if (liftDir != 0) {
    bool timeUp = (long)(now - liftUntil) >= 0;
    bool lostPi = liftTeleop && now - lastCmd > CMD_TIMEOUT_MS;
    if (timeUp || lostPi) {
      int setOnStop = liftSetOnStop;
      stopLift();
      if (setOnStop >= 0) { liftPos = setOnStop; liftKnown = true; }
      if (lostPi) Serial.println("EVT lift stopped: no teleop command");
      if (liftQueuedTarget < 0 && setOnStop == 0) Serial.println("EVT lift at 0%");
    } else {
      liftPos = constrain(liftPos + liftDir * dt * 1000.0f / liftFullMs(liftDir) * 100.0f, 0.0f, 100.0f);
    }
  }
  if (liftDir == 0 && liftQueuedTarget >= 0 && liftKnown) {   // homing done: go to the target
    float t = liftQueuedTarget;
    liftQueuedTarget = -1;
    liftTo(t);
  }
  setMotor(liftM, liftDir * LIFT_DUTY);
}

// Each segment: ramp up, hold, ramp down (trapezoid), then a short brake.
void updateHead(unsigned long now) {
  if (!headBusy) return;
  Seg& s = segs[segIndex];
  bool last = segIndex == segCount - 1;
  unsigned long brake = last ? HEAD_BRAKE_MS : HEAD_SWING_GAP_MS;
  long t = now - segStart;
  if (t < (long)s.ms) {
    long ramp = min((long)HEAD_RAMP_MS, (long)s.ms / 3);
    long k = ramp > 0 ? min(min(t, (long)s.ms - t), ramp) : 1;
    int duty = ramp > 0 ? HEAD_START_DUTY + (s.duty - HEAD_START_DUTY) * k / ramp : s.duty;
    setMotor(headM, s.dir * max(duty, HEAD_START_DUTY));
  } else if (t < (long)(s.ms + brake)) {
    brakeMotor(headM);
  } else if (!last) {
    segIndex++;
    segStart = now;
  } else {
    stopHead();
  }
}

void updateStby(unsigned long now) {
  bool active = (long)(wheelsUntil - now) > 0 || curL != 0 || curR != 0 || liftDir != 0 || headBusy;
  digitalWrite(STBY, active ? HIGH : LOW);
}

void sendTelemetry(unsigned long now) {
  if (now - lastTelem < TELEM_MS) return;
  lastTelem = now;
  bool fs = !((long)(wheelsUntil - now) > 0 || liftDir != 0 || headBusy);
  Serial.printf("T ms=%lu eL=%ld eR=%ld wdL=%d wdR=%d l=%d r=%d lift=%d head=%d fs=%d lp=%d\n",
                now, encL, encR, !digitalRead(WD_L), !digitalRead(WD_R),
                (int)curL, (int)curR, liftDir, headBusy ? (segs[segIndex].dir) : 0, fs,
                liftKnown ? (int)lroundf(liftPos) : -1);
}

// ---------------- Setup / loop ----------------
void setup() {
  pinMode(STBY, OUTPUT);
  digitalWrite(STBY, LOW);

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
  float dt = (now - lastUpdate) / 1000.0f;
  lastUpdate = now;
  readSerial();
  updateWheels(now, dt);
  updateLift(now, dt);
  updateHead(now);
  updateStby(now);
  sendTelemetry(now);
  delay(5);
}
