#include <Arduino.h>
// main.cpp - EYES ESP32: IRO's white glowing eyes, with emotions and conversation expressions
// Board:     ESP32 DevKit (esp32dev)
// Libraries: Adafruit GFX Library, Adafruit GC9A01A
//
// Serial commands from the Pi (115200, one per line):
//   EMO:<name>                 show an expression (level 2, normal length)
//   EMO:<name>:<level>         level 1 = mild, 2 = normal, 3 = strong
//   EMO:<name>:<level>:<ms>    custom length in ms; 0 = hold until the next EMO
//   names:
//     IDLE HAPPY SAD TIRED EXCITED COMFORT
//     ANGRY HUFF SHY SURPRISED CONFUSED THINKING TALKING LISTENING LAUGH
//     SLEEP  eyes almost shut, dim, slow breathing (use EMO:SLEEP:2:0 to hold it)
//     WAKE   lids slowly open, glow brightens, a double blink, then back to IDLE
//   LOOK:LEFT  LOOK:RIGHT  LOOK:CENTER   look that way for a few seconds
//   BLINK                                one quick blink now
//   PING                                 replies "PONG EYES"
// Expressions return to IDLE by themselves unless held.

#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_GC9A01A.h>

// ---------- Pins: both eyes share one SPI bus ----------
constexpr int PIN_SCK  = 18;   // screen SCL (both)
constexpr int PIN_MOSI = 23;   // screen SDA (both)
constexpr int PIN_CS_L = 5;    // left eye CS
constexpr int PIN_CS_R = 15;   // right eye CS
constexpr int PIN_DC   = 16;   // both
constexpr int PIN_RST  = 17;   // both

constexpr uint32_t SPI_HZ = 20000000;  // drop to 10000000 if you see glitches (long wires)

// ---------- Look ----------
constexpr float EYE_RX = 42.0f;         // half-width (px)  - closer to EYE_RY = rounder
constexpr float EYE_RY = 46.0f;         // half-height (px)
constexpr float GLOW   = 14.0f;         // soft glow past the edge (px)
constexpr float GLOW_STRENGTH = 0.35f;
constexpr float BOUNCE_PX = 5.0f;       // happy bounce height
constexpr float Y_MARGIN  = 12.0f;      // room for bounce (up) and looking up/down
constexpr float MAX_SCALE = 1.15f;      // biggest eyes (excited / surprised)
constexpr float EXCITED_BOUNCE_PX = 4.0f;
constexpr float EXCITED_WIGGLE_PX = 4.0f;

// White eyes. For a hint of color, nudge one channel down (e.g. EDGE_R 200 = icy blue).
constexpr float CORE_R = 255, CORE_G = 255, CORE_B = 255;  // center of the eye
constexpr float EDGE_R = 225, EDGE_G = 230, EDGE_B = 238;  // rim (very slightly cool)
constexpr float HALO_R = 170, HALO_G = 175, HALO_B = 185;  // glow
constexpr float BLUSH_R = 255, BLUSH_G = 105, BLUSH_B = 150;  // shy pink cheeks

// ---------- Glances (idle only) ----------
constexpr float    GLANCE_PX = 40.0f;
constexpr uint32_t GLANCE_EVERY_MIN_MS = 4000, GLANCE_EVERY_MAX_MS = 10000;
constexpr uint32_t GLANCE_HOLD_MIN_MS  = 700,  GLANCE_HOLD_MAX_MS  = 1800;
constexpr int      GLANCE_OTHER_SIDE_CHANCE = 25;
constexpr uint32_t LOOK_CMD_HOLD_MS = 3000;
constexpr float    GLANCE_SPEED_MS  = 70.0f;

// Lid tilts. Sad = inner corners raised; angry = inner corners pushed down.
// If one looks like the other on your screens, flip both signs.
constexpr float SAD_SLANT   = -0.30f;
constexpr float ANGRY_SLANT =  0.40f;

// Sleep / wake
constexpr float    SLEEP_LID = 0.90f;        // how shut the eyes are while asleep
constexpr uint32_t WAKE_OPEN_MS = 1400;      // lids open over this long
constexpr uint32_t WAKE_BLINK_AT_MS = 1700;  // then a double blink ("good morning!")

// ---------- Expressions ----------
// To add one: add it to the enum, then one line each in EMO_NAMES, SHAPES and STYLE.
enum Emotion {
  EMO_IDLE, EMO_HAPPY, EMO_SAD, EMO_TIRED, EMO_EXCITED, EMO_COMFORT,
  EMO_ANGRY, EMO_HUFF, EMO_SHY, EMO_SURPRISED, EMO_CONFUSED, EMO_THINKING,
  EMO_TALKING, EMO_LISTENING, EMO_LAUGH, EMO_SLEEP, EMO_WAKE, EMO_COUNT
};
const char *EMO_NAMES[EMO_COUNT] = {
  "IDLE", "HAPPY", "SAD", "TIRED", "EXCITED", "COMFORT",
  "ANGRY", "HUFF", "SHY", "SURPRISED", "CONFUSED", "THINKING",
  "TALKING", "LISTENING", "LAUGH", "SLEEP", "WAKE"
};

struct Shape {
  float happy;   // 0..1  bottom cut away into a smiling arc
  float lid;     // 0..1  how far the top lid comes down
  float slant;   // lid tilt, mirrored per eye
  float bright;  // overall brightness (1 = normal)
  float gaze;    // px    eyes shift down (negative = look up)
  float scale;   // 1 = normal size
  float lookX;   // px    eyes shift sideways (negative = to the left)
  float tilt;    // extra lid on the LEFT eye only (quizzical look)
  float blush;   // 0..1  pink cheeks
};
const Shape SHAPES[EMO_COUNT] = {
  //               happy  lid    slant              bright gaze  scale      lookX  tilt   blush
  /* IDLE      */ {0.0f, 0.00f, 0.0f,              1.00f,  0.0f, 1.0f,       0.0f, 0.0f,  0.0f},
  /* HAPPY     */ {1.0f, 0.00f, 0.0f,              1.00f,  0.0f, 1.0f,       0.0f, 0.0f,  0.0f},
  /* SAD       */ {0.0f, 0.25f, SAD_SLANT,         0.75f,  8.0f, 1.0f,       0.0f, 0.0f,  0.0f},
  /* TIRED     */ {0.0f, 0.50f, 0.0f,              0.70f,  3.0f, 1.0f,       0.0f, 0.0f,  0.0f},
  /* EXCITED   */ {0.0f, 0.00f, 0.0f,              1.12f, -3.0f, MAX_SCALE,  0.0f, 0.0f,  0.0f},
  /* COMFORT   */ {0.6f, 0.00f, 0.0f,              0.95f,  2.0f, 1.0f,       0.0f, 0.0f,  0.0f},
  /* ANGRY     */ {0.0f, 0.30f, ANGRY_SLANT,       1.00f,  2.0f, 1.0f,       0.0f, 0.0f,  0.0f},
  /* HUFF      */ {0.0f, 0.22f, ANGRY_SLANT * .8f, 1.00f,  0.0f, 1.0f,     -35.0f, 0.0f,  0.0f},
  /* SHY       */ {0.75f,0.00f, 0.0f,              0.95f,  6.0f, 1.0f,     -18.0f, 0.0f,  1.0f},
  /* SURPRISED */ {0.0f, 0.00f, 0.0f,              1.10f, -2.0f, MAX_SCALE,  0.0f, 0.0f,  0.0f},
  /* CONFUSED  */ {0.0f, 0.05f, 0.0f,              1.00f,  0.0f, 1.0f,       0.0f, 0.40f, 0.0f},
  /* THINKING  */ {0.0f, 0.12f, 0.0f,              0.95f, -9.0f, 1.0f,      22.0f, 0.0f,  0.0f},
  /* TALKING   */ {0.0f, 0.00f, 0.0f,              1.00f,  0.0f, 1.0f,       0.0f, 0.0f,  0.0f},
  /* LISTENING */ {0.0f, 0.00f, 0.0f,              1.00f,  1.0f, 1.04f,      0.0f, 0.0f,  0.0f},
  /* LAUGH     */ {1.0f, 0.00f, 0.0f,              1.05f,  0.0f, 1.0f,       0.0f, 0.0f,  0.0f},
  /* SLEEP     */ {0.0f, SLEEP_LID, 0.0f,          0.45f,  6.0f, 1.0f,       0.0f, 0.0f,  0.0f},
  /* WAKE      */ {0.0f, 0.00f, 0.0f,              1.00f,  0.0f, 1.0f,       0.0f, 0.0f,  0.0f},
};

struct EmotionStyle {
  uint32_t duration_ms;   // 0 = forever
  float blink_speed;      // 1 = normal, bigger = slower blinks
  uint32_t blink_min_ms, blink_max_ms;
  int double_chance;      // percent
  bool blinks;
};
const EmotionStyle STYLE[EMO_COUNT] = {
  /* IDLE      */ {0,    1.0f, 2000, 6000, 25, true},
  /* HAPPY     */ {3000, 1.0f, 0,    0,    0,  false},
  /* SAD       */ {6000, 1.7f, 2500, 5000, 0,  true},
  /* TIRED     */ {7000, 2.4f, 1800, 4000, 10, true},
  /* EXCITED   */ {4000, 0.7f, 1200, 2500, 60, true},
  /* COMFORT   */ {7000, 1.8f, 2500, 4500, 0,  true},
  /* ANGRY     */ {4000, 1.0f, 3000, 6000, 0,  true},
  /* HUFF      */ {3000, 1.0f, 2500, 5000, 0,  true},
  /* SHY       */ {4000, 1.3f, 1500, 3000, 30, true},
  /* SURPRISED */ {2000, 0.8f, 0,    0,    0,  false},
  /* CONFUSED  */ {3000, 1.0f, 1500, 3000, 0,  true},
  /* THINKING  */ {3500, 1.2f, 2000, 4000, 0,  true},
  /* TALKING   */ {3000, 0.8f, 700,  1500, 20, true},
  /* LISTENING */ {0,    1.6f, 2500, 5000, 0,  true},
  /* LAUGH     */ {2500, 1.0f, 0,    0,    0,  false},
  /* SLEEP     */ {0,    1.0f, 0,    0,    0,  false},   // asleep until told otherwise
  /* WAKE      */ {3000, 1.0f, WAKE_BLINK_AT_MS, WAKE_BLINK_AT_MS, 100, true},  // one double blink
};

// ---------- Levels (index 1..3) ----------
const float LEVEL_SHAPE[4]    = {0, 0.60f, 1.00f, 1.00f};  // how strong the shape is
const float LEVEL_MOTION[4]   = {0, 0.50f, 1.00f, 1.50f};  // bounce / nod / wiggle size
const float LEVEL_DURATION[4] = {0, 0.70f, 1.00f, 1.50f};  // how long it lasts

// ---------- Blink timing at normal speed (ms) ----------
constexpr uint32_t CLOSE_MS = 90, HOLD_MS = 70, OPEN_MS = 140, DOUBLE_GAP_MS = 90;

// ---------- Drawing area ----------
constexpr int SCREEN   = 240;
constexpr int CANVAS_W = int(2 * (EYE_RX * MAX_SCALE + GLOW)) + 4;
constexpr int CANVAS_H = int(2 * (EYE_RY * MAX_SCALE + GLOW + Y_MARGIN)) + 4;
constexpr int EYE_X = (SCREEN - CANVAS_W) / 2;
constexpr int EYE_Y = (SCREEN - CANVAS_H) / 2;

Adafruit_GC9A01A eyeL(&SPI, PIN_DC, PIN_CS_L, PIN_RST);
Adafruit_GC9A01A eyeR(&SPI, PIN_DC, PIN_CS_R, -1);   // reset is shared; eyeL.begin() resets both
GFXcanvas16 canvas(CANVAS_W, CANVAS_H);

// ---------- State ----------
Emotion emotion = EMO_IDLE;
uint32_t emotionStart = 0;
int emoLevel = 2;
uint32_t emoDurationMs = 0;
float motionAmp = 1.0f;       // smoothed LEVEL_MOTION
float excitedAmt = 0.0f;      // smoothed 0..1, drives the excited bounce + wiggle
Shape cur = SHAPES[EMO_IDLE];

enum BlinkType { BLINK_NONE, BLINK_SINGLE, BLINK_DOUBLE };
BlinkType blinkType = BLINK_NONE;
uint32_t blinkStart = 0, nextBlinkAt = 0;
float blinkSpeed = 1.0f;
int closedFramesShown = 0;

float lastOpen = -1, lastY = 0, lastX = 0;
Shape lastShape = {-1, -1, -1, -1, -1, -1, -999, -1, -1};

float curX = 0, tgtX = 0;     // glance offset
bool glancing = false;
uint32_t nextGlanceAt = 0, glanceEndAt = 0, lookCmdUntil = 0;
int lastDrawX = EYE_X;

String lineBuf;
uint32_t lastLoop = 0;

// ---------- Helpers ----------
static inline uint16_t rgb565(float r, float g, float b) {
  const uint8_t R = (uint8_t)constrain(r, 0.0f, 255.0f);
  const uint8_t G = (uint8_t)constrain(g, 0.0f, 255.0f);
  const uint8_t B = (uint8_t)constrain(b, 0.0f, 255.0f);
  return ((R & 0xF8) << 8) | ((G & 0xFC) << 3) | (B >> 3);
}

static inline float smooth(float t) {
  t = constrain(t, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

// Approximate signed distance to an ellipse in px (negative = inside). d = normalized radius.
static inline float sdEllipse(float dx, float dy, float rx, float ry, float &d) {
  const float nx = dx / rx, ny = dy / ry;
  d = sqrtf(nx * nx + ny * ny);
  if (d < 1e-6f) return -min(rx, ry);
  return (d - 1.0f) * sqrtf(dx * dx + dy * dy) / d;
}

void scheduleNextBlink(uint32_t now) {
  const EmotionStyle &st = STYLE[emotion];
  nextBlinkAt = now + random(st.blink_min_ms, st.blink_max_ms + 1);
}

// holdMs: -1 = normal length for this level, 0 = hold forever, >0 = custom length
void setEmotion(Emotion e, uint32_t now, int level = 2, long holdMs = -1) {
  emotion = e;
  emotionStart = now;
  emoLevel = constrain(level, 1, 3);
  if (holdMs >= 0) emoDurationMs = (uint32_t)holdMs;
  else emoDurationMs = (uint32_t)(STYLE[e].duration_ms * LEVEL_DURATION[emoLevel]);
  if (!STYLE[e].blinks) blinkType = BLINK_NONE;
  scheduleNextBlink(now);
}

// ---------- Glances ----------
void scheduleNextGlance(uint32_t now) {
  nextGlanceAt = now + random(GLANCE_EVERY_MIN_MS, GLANCE_EVERY_MAX_MS + 1);
}

void updateGlance(uint32_t now) {
  if ((int32_t)(now - lookCmdUntil) < 0) return;      // a LOOK command is in charge
  if (emotion != EMO_IDLE) {                           // expressions keep their own look
    tgtX = 0; glancing = false;
    if ((int32_t)(now - nextGlanceAt) >= 0) scheduleNextGlance(now);
    return;
  }
  if (!glancing && (int32_t)(now - nextGlanceAt) >= 0) {
    tgtX = random(2) ? GLANCE_PX : -GLANCE_PX;
    glancing = true;
    glanceEndAt = now + random(GLANCE_HOLD_MIN_MS, GLANCE_HOLD_MAX_MS + 1);
  } else if (glancing && (int32_t)(now - glanceEndAt) >= 0) {
    if (tgtX != 0 && random(100) < GLANCE_OTHER_SIDE_CHANCE) {
      tgtX = -tgtX;
      glanceEndAt = now + random(GLANCE_HOLD_MIN_MS, GLANCE_HOLD_MAX_MS + 1);
    } else {
      tgtX = 0;
      glancing = false;
      scheduleNextGlance(now);
    }
  }
}

// ---------- Blinks ----------
uint32_t singleLen(float sp) { return (uint32_t)((CLOSE_MS + HOLD_MS + OPEN_MS) * sp); }

float singleBlink(uint32_t t, float sp) {
  const float c = CLOSE_MS * sp, h = HOLD_MS * sp, o = OPEN_MS * sp;
  if (t < c) return 1.0f - smooth(t / c);
  if (t < c + h) return 0.0f;
  if (t < c + h + o) return smooth((t - c - h) / o);
  return 1.0f;
}

float updateBlink(uint32_t now) {
  const EmotionStyle &st = STYLE[emotion];
  if (blinkType == BLINK_NONE && st.blinks && (int32_t)(now - nextBlinkAt) >= 0) {
    blinkType = (random(100) < st.double_chance) ? BLINK_DOUBLE : BLINK_SINGLE;
    blinkStart = now;
    blinkSpeed = st.blink_speed;
    closedFramesShown = 0;
  }
  if (blinkType == BLINK_NONE) return 1.0f;

  const uint32_t t = now - blinkStart;
  const uint32_t one = singleLen(blinkSpeed);
  const uint32_t gap = (uint32_t)(DOUBLE_GAP_MS * blinkSpeed);
  const uint32_t total = (blinkType == BLINK_DOUBLE) ? 2 * one + gap : one;

  if (t >= total) {
    blinkType = BLINK_NONE;
    scheduleNextBlink(now);
    return 1.0f;
  }
  float open;
  if (blinkType == BLINK_SINGLE || t < one) open = singleBlink(t, blinkSpeed);
  else if (t < one + gap) open = 1.0f;
  else open = singleBlink(t - one - gap, blinkSpeed);

  const uint32_t closeAt = (uint32_t)(CLOSE_MS * blinkSpeed);
  int closedDue = (t >= closeAt) ? 1 : 0;
  if (blinkType == BLINK_DOUBLE && t >= one + gap + closeAt) closedDue = 2;
  if (closedFramesShown < closedDue) {
    open = 0.0f;
    closedFramesShown = closedDue;
  }
  return open;
}

// ---------- Drawing ----------
// Draws one eye into the canvas. slant and lid are already set for this eye.
void drawEye(float open, const Shape &s, float slant, float lid, float yOff) {
  const float rx = EYE_RX * s.scale;
  const float ryFull = EYE_RY * s.scale;
  const float ry = max(ryFull * open, 1.5f);
  const float cx = (CANVAS_W - 1) * 0.5f;
  const float cy = (CANVAS_H - 1) * 0.5f + yOff;

  const bool useCut = s.happy > 0.01f;
  const float cutShift = ry * (0.6f + (1.0f - s.happy) * 2.5f);
  const float cutRx = rx * 2.0f, cutRy = ry * 1.0f;

  const bool useLid = lid > 0.005f;
  const float yLid = -ry + lid * 2.0f * ry;
  const float lidNorm = 1.0f / sqrtf(1.0f + slant * slant);

  // blush: a soft pink oval under the eye (doesn't move when blinking)
  const bool useBlush = s.blush > 0.01f;
  const float bcy = cy + ryFull * 0.95f, brx = rx * 0.75f, bry = ryFull * 0.28f;

  uint16_t *buf = canvas.getBuffer();
  for (int y = 0; y < CANVAS_H; y++) {
    const float dy = y - cy;
    for (int x = 0; x < CANVAS_W; x++) {
      const float dx = x - cx;
      float d, dc;
      float e = sdEllipse(dx, dy, rx, ry, d);
      if (useCut) e = max(e, -sdEllipse(dx, dy - cutShift, cutRx, cutRy, dc));
      if (useLid) e = max(e, (yLid + slant * dx - dy) * lidNorm);

      float r = 0, g = 0, b = 0;
      if (e <= 0.0f) {
        const float t = min(d * d, 1.0f);
        r = CORE_R + (EDGE_R - CORE_R) * t;
        g = CORE_G + (EDGE_G - CORE_G) * t;
        b = CORE_B + (EDGE_B - CORE_B) * t;
        float rim = 1.0f + e / 3.0f;
        if (rim > 0.0f) {
          rim *= rim;
          r += (EDGE_R - r) * rim;
          g += (EDGE_G - g) * rim;
          b += (EDGE_B - b) * rim;
        }
      } else {
        if (e < GLOW) {
          float k = 1.0f - e / GLOW;
          k = GLOW_STRENGTH * k * k;
          r = HALO_R * k; g = HALO_G * k; b = HALO_B * k;
          if (e < 1.0f) {
            r = EDGE_R + (r - EDGE_R) * e;
            g = EDGE_G + (g - EDGE_G) * e;
            b = EDGE_B + (b - EDGE_B) * e;
          }
        }
        if (useBlush) {
          float bd;
          sdEllipse(dx, y - bcy, brx, bry, bd);
          if (bd < 1.0f) {
            const float k = s.blush * 0.85f * (1.0f - smooth(bd));
            r = max(r, BLUSH_R * k); g = max(g, BLUSH_G * k); b = max(b, BLUSH_B * k);
          }
        }
      }
      buf[y * CANVAS_W + x] = rgb565(r * s.bright, g * s.bright, b * s.bright);
    }
  }
}

void clearTrail(Adafruit_GC9A01A &eye, int newX) {
  if (newX > lastDrawX)
    eye.fillRect(lastDrawX, EYE_Y, newX - lastDrawX, CANVAS_H, 0x0000);
  else if (newX < lastDrawX)
    eye.fillRect(newX + CANVAS_W, EYE_Y, lastDrawX - newX, CANVAS_H, 0x0000);
}

void renderEyes(float open, const Shape &s, float yOff, float xOff) {
  const int x = EYE_X + (int)lroundf(xOff);
  const float lidL = s.lid + s.tilt, lidR = s.lid;
  if (fabsf(s.slant) < 0.002f && fabsf(s.tilt) < 0.002f) {
    drawEye(open, s, 0.0f, s.lid, yOff);        // both eyes identical: draw once
    eyeL.drawRGBBitmap(x, EYE_Y, canvas.getBuffer(), CANVAS_W, CANVAS_H);
    eyeR.drawRGBBitmap(x, EYE_Y, canvas.getBuffer(), CANVAS_W, CANVAS_H);
  } else {
    drawEye(open, s, -s.slant, lidL, yOff);     // mirrored tilt for each eye
    eyeL.drawRGBBitmap(x, EYE_Y, canvas.getBuffer(), CANVAS_W, CANVAS_H);
    drawEye(open, s, s.slant, lidR, yOff);
    eyeR.drawRGBBitmap(x, EYE_Y, canvas.getBuffer(), CANVAS_W, CANVAS_H);
  }
  clearTrail(eyeL, x);
  clearTrail(eyeR, x);
  lastDrawX = x;
}

// ---------- Serial commands ----------
void handleCommand(String cmd, uint32_t now) {
  cmd.trim();
  cmd.toUpperCase();
  if (cmd == "PING") { Serial.println("PONG EYES"); return; }
  if (cmd == "BLINK") {
    if (blinkType == BLINK_NONE) nextBlinkAt = now;
    Serial.println("OK BLINK");
    return;
  }
  if (cmd.startsWith("EMO:")) {             // EMO:NAME[:LEVEL[:MS]]
    String rest = cmd.substring(4);
    String name = rest;
    int level = 2;
    long holdMs = -1;
    int c1 = rest.indexOf(':');
    if (c1 >= 0) {
      name = rest.substring(0, c1);
      String rest2 = rest.substring(c1 + 1);
      int c2 = rest2.indexOf(':');
      if (c2 >= 0) {
        level = rest2.substring(0, c2).toInt();
        holdMs = rest2.substring(c2 + 1).toInt();
      } else {
        level = rest2.toInt();
      }
    }
    if (level < 1 || level > 3) level = 2;
    for (int i = 0; i < EMO_COUNT; i++) {
      if (name == EMO_NAMES[i]) {
        setEmotion((Emotion)i, now, level, holdMs);
        Serial.println(String("OK ") + cmd);
        return;
      }
    }
    Serial.println("ERR unknown emotion");
    return;
  }
  if (cmd.startsWith("LOOK:")) {
    const String dir = cmd.substring(5);
    if      (dir == "LEFT")   tgtX = -GLANCE_PX;
    else if (dir == "RIGHT")  tgtX =  GLANCE_PX;
    else if (dir == "CENTER") tgtX = 0;
    else { Serial.println("ERR unknown direction"); return; }
    glancing = false;
    lookCmdUntil = now + LOOK_CMD_HOLD_MS;
    scheduleNextGlance(now + LOOK_CMD_HOLD_MS);
    Serial.println(String("OK ") + cmd);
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

  pinMode(PIN_CS_L, OUTPUT); digitalWrite(PIN_CS_L, HIGH);
  pinMode(PIN_CS_R, OUTPUT); digitalWrite(PIN_CS_R, HIGH);

  SPI.begin(PIN_SCK, -1, PIN_MOSI, -1);   // no MISO, no default SS

  eyeL.begin(SPI_HZ);   // also pulses the shared reset for both screens
  eyeR.begin(SPI_HZ);
  eyeL.fillScreen(0x0000);
  eyeR.fillScreen(0x0000);

  renderEyes(1.0f, cur, 0.0f, 0.0f);
  lastOpen = 1.0f;
  lastShape = cur;

  randomSeed(esp_random());
  lastLoop = millis();
  setEmotion(EMO_IDLE, lastLoop);
  scheduleNextGlance(lastLoop);
  Serial.println("EYES ready");
}

// (named mixf, not lerp: the ESP32 core's C++ already has a std::lerp that clashes)
static inline float mixf(float a, float b, float t) { return a + (b - a) * t; }

void loop() {
  const uint32_t now = millis();
  const float dt = (float)(now - lastLoop);
  lastLoop = now;

  readSerial(now);

  if (emotion != EMO_IDLE && emoDurationMs && now - emotionStart >= emoDurationMs) {
    setEmotion(EMO_IDLE, now);
  }

  // target shape: mild levels blend part-way toward idle
  const Shape &full = SHAPES[emotion], &base = SHAPES[EMO_IDLE];
  const float a = LEVEL_SHAPE[emoLevel];
  Shape tgt = {
    mixf(base.happy, full.happy, a),   mixf(base.lid, full.lid, a),
    mixf(base.slant, full.slant, a),   mixf(base.bright, full.bright, a),
    mixf(base.gaze, full.gaze, a),     mixf(base.scale, full.scale, a),
    mixf(base.lookX, full.lookX, a),   mixf(base.tilt, full.tilt, a),
    mixf(base.blush, full.blush, a),
  };
  const float m = LEVEL_MOTION[emoLevel];
  const float te = (float)(now - emotionStart);
  if (emotion == EMO_TIRED)   tgt.lid    += 0.15f * m * sinf(2.0f * PI * te / 3000.0f);
  if (emotion == EMO_EXCITED) tgt.bright += 0.05f * m * sinf(2.0f * PI * te / 200.0f);
  if (emotion == EMO_SAD)     tgt.bright += 0.06f * m * sinf(2.0f * PI * te / 2500.0f);
  if (emotion == EMO_COMFORT) tgt.bright += 0.05f * m * sinf(2.0f * PI * te / 3000.0f);
  if (emotion == EMO_TALKING) tgt.bright += 0.10f * m * fabsf(sinf(2.0f * PI * te / 260.0f));
  if (emotion == EMO_SLEEP) {   // slow sleepy breathing: glow and lids rise and fall together
    const float br = sinf(2.0f * PI * te / 4500.0f);
    tgt.bright += 0.10f * br;
    tgt.lid    -= 0.03f * br;
  }
  if (emotion == EMO_WAKE) {    // lids lift from sleepy to fully open, glow comes up
    const float w = smooth(te / WAKE_OPEN_MS);
    tgt.lid    = SLEEP_LID * (1.0f - w);
    tgt.bright = 0.45f + (1.0f - 0.45f) * w;
    tgt.gaze   = 6.0f * (1.0f - w);
  }

  // glide toward the target
  const float k = 1.0f - expf(-dt / 120.0f);
  cur.happy  += (tgt.happy  - cur.happy)  * k;
  cur.lid    += (tgt.lid    - cur.lid)    * k;
  cur.slant  += (tgt.slant  - cur.slant)  * k;
  cur.bright += (tgt.bright - cur.bright) * k;
  cur.gaze   += (tgt.gaze   - cur.gaze)   * k;
  cur.scale  += (tgt.scale  - cur.scale)  * k;
  cur.lookX  += (tgt.lookX  - cur.lookX)  * k;
  cur.tilt   += (tgt.tilt   - cur.tilt)   * k;
  cur.blush  += (tgt.blush  - cur.blush)  * k;
  motionAmp  += (m - motionAmp) * k;
  excitedAmt += ((emotion == EMO_EXCITED ? 1.0f : 0.0f) - excitedAmt) * k;

  updateGlance(now);
  if ((int32_t)(now - lookCmdUntil) >= 0 && lookCmdUntil && !glancing && emotion == EMO_IDLE) {
    tgtX = 0; lookCmdUntil = 0;
  }
  curX += (tgtX - curX) * (1.0f - expf(-dt / GLANCE_SPEED_MS));

  // movement: bounces, nods, wiggles
  const float bouncePeriod = (emotion == EMO_LAUGH) ? 130.0f : 300.0f;
  float yOff = (-BOUNCE_PX * fabsf(sinf(PI * now / bouncePeriod)) * cur.happy
                - EXCITED_BOUNCE_PX * fabsf(sinf(PI * now / 160.0f)) * excitedAmt) * motionAmp
               + cur.gaze;
  float xOff = curX + cur.lookX
               + EXCITED_WIGGLE_PX * sinf(2.0f * PI * now / 240.0f) * excitedAmt * motionAmp;
  if (emotion == EMO_COMFORT)   yOff += 3.0f * motionAmp * sinf(2.0f * PI * te / 2600.0f);
  if (emotion == EMO_LISTENING) yOff += 2.5f * motionAmp * sinf(2.0f * PI * te / 2800.0f);
  if (emotion == EMO_TALKING)   yOff += 2.0f * motionAmp * sinf(2.0f * PI * te / 200.0f);
  if (emotion == EMO_ANGRY && emoLevel == 3) xOff += 1.5f * sinf(2.0f * PI * now / 60.0f);
  // comfort/shy/etc. keep their bottom-smile, but only happy & laugh bounce
  if (emotion == EMO_COMFORT || emotion == EMO_SHY) {
    yOff += BOUNCE_PX * fabsf(sinf(PI * now / bouncePeriod)) * cur.happy * motionAmp;
  }

  const float open = updateBlink(now);

  const bool changed =
      fabsf(open - lastOpen) > 0.01f || fabsf(yOff - lastY) > 0.5f || fabsf(xOff - lastX) > 0.5f ||
      fabsf(cur.happy - lastShape.happy) > 0.005f || fabsf(cur.lid - lastShape.lid) > 0.005f ||
      fabsf(cur.slant - lastShape.slant) > 0.005f || fabsf(cur.bright - lastShape.bright) > 0.005f ||
      fabsf(cur.gaze - lastShape.gaze) > 0.2f || fabsf(cur.scale - lastShape.scale) > 0.003f ||
      fabsf(cur.tilt - lastShape.tilt) > 0.005f || fabsf(cur.blush - lastShape.blush) > 0.01f;

  if (changed) {
    renderEyes(open, cur, yOff, xOff);
    lastOpen = open;
    lastY = yOff;
    lastX = xOff;
    lastShape = cur;
  }
}
