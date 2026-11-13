#!/usr/bin/env python3
"""Pi 5 <-> ESP32 drive node: two-way link check and keyboard teleop over SSH.

    python3 teleop.py --check            # link test, motors stay off
    python3 teleop.py --check --wiggle   # + spin both wheels briefly (wheels propped up!)
    python3 teleop.py                    # keyboard teleop

Keys (teleop):
    w / Up      faster forward        x / Down   faster backward
    a / Left    turn left             d / Right  turn right
    s / Space   STOP everything
    u           lift up               j          lift down        k   lift stop
    z           head step left        c          head step right
    Q / Esc     quit (stops motors)

Over SSH a terminal can't see key releases, so speed is set by tapping (like
teleop_twist_keyboard) and stays until you change it or stop. The Pi sends the
current command 20x per second; if the Pi or this script dies, the ESP32 stops
the motors itself after 0.5 s.
"""
import argparse
import curses
import glob
import statistics
import sys
import threading
import time
from collections import deque
from pathlib import Path

import serial

BAUD = 115200
SEND_HZ = 20
DRIVE_STEP = 25
TURN_STEP = 20
MAX_DRIVE = 200
MAX_TURN = 150


def find_port():
    """The BODY board's port: asks each ESP32 its name (the eyes board is skipped)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "firmware"))
    from find_board import ask
    ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    if not ports:
        sys.exit("ESP32 not found. Is the USB cable plugged into the Pi?")
    print("Looking for the body board...")
    for port in ports:
        if ask(port) == "BODY":
            return port
    sys.exit(f"Body board not found on {', '.join(ports)} (is main_loop.py using it?)")


class Link:
    """Serial link to the ESP32. A background thread parses everything it sends."""

    def __init__(self, port):
        s = serial.Serial()
        s.port, s.baudrate, s.timeout = port, BAUD, 0.05
        s.dtr = s.rts = False             # don't reset the ESP32 when opening
        s.open()
        self.s = s
        self.port = port
        self.lock = threading.Lock()
        self.telem = {}
        self.telem_time = 0.0
        self.telem_count = 0
        self.events = deque(maxlen=6)
        self.info = None
        self.ping_sent = {}
        self.rtts = deque(maxlen=50)
        self.rx = self.tx = 0
        self.running = True
        threading.Thread(target=self._reader, daemon=True).start()
        # opening the port restarts the ESP32: wait until it talks again
        end = time.time() + 3
        while self.rx == 0 and time.time() < end:
            time.sleep(0.05)

    def send(self, line):
        with self.lock:
            self.s.write((line + "\n").encode())
            self.tx += 1

    def ping(self, n):
        self.ping_sent[n] = time.time()
        self.send(f"P {n}")

    def close(self):
        try:
            self.send("S")
            time.sleep(0.05)
        finally:
            self.running = False
            self.s.close()

    def _reader(self):
        buf = b""
        while self.running:
            try:
                buf += self.s.read(self.s.in_waiting or 1)
            except (serial.SerialException, OSError, TypeError):
                break
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode(errors="replace").strip()
                if line:
                    self.rx += 1
                    self._handle(line)

    def _handle(self, line):
        now = time.time()
        if line.startswith("T "):
            fields = {}
            for item in line[2:].split():
                k, _, v = item.partition("=")
                try:
                    fields[k] = int(v)
                except ValueError:
                    pass
            self.telem, self.telem_time = fields, now
            self.telem_count += 1
        elif line.startswith("PONG"):
            try:
                n = int(line.split()[1])
            except (IndexError, ValueError):
                return
            sent = self.ping_sent.pop(n, None)
            if sent:
                self.rtts.append((now - sent) * 1000)
        elif line.startswith("INFO"):
            self.info = line
        else:
            self.events.append(f"{time.strftime('%H:%M:%S')} {line}")

    def telem_age(self):
        return time.time() - self.telem_time if self.telem_time else None


# ---------------------------------------------------------------- link check
def check(link, wiggle):
    ok = True
    print(f"Port: {link.port}")

    link.send("I")
    t0 = time.time()
    while link.info is None and time.time() - t0 < 2:
        time.sleep(0.02)
    print(f"[{'PASS' if link.info else 'FAIL'}] info: {link.info or 'no INFO reply'}")
    ok &= link.info is not None

    n_pings = 20
    for n in range(n_pings):
        link.ping(n)
        time.sleep(0.05)
    time.sleep(0.3)
    got = list(link.rtts)
    lost = n_pings - len(got)
    if got:
        print(f"[{'PASS' if lost == 0 else 'WARN'}] ping: {len(got)}/{n_pings} replies, "
              f"round trip min {min(got):.1f} / avg {statistics.mean(got):.1f} / max {max(got):.1f} ms")
    else:
        print(f"[FAIL] ping: no replies")
    ok &= len(got) > 0

    c0 = link.telem_count
    time.sleep(2)
    rate = (link.telem_count - c0) / 2
    t = link.telem
    print(f"[{'PASS' if rate >= 5 else 'FAIL'}] telemetry: {rate:.0f} lines/s (expect ~10)")
    if t:
        print(f"       last: enc L={t.get('eL')} R={t.get('eR')}  wheel-drop L={t.get('wdL')} R={t.get('wdR')}  "
              f"failsafe={t.get('fs')}")
    ok &= rate >= 5

    if wiggle:
        print("Wiggle: both wheels forward at duty 120 for 1 s ...")
        e0 = (t.get("eL", 0), t.get("eR", 0))
        end = time.time() + 1.0
        while time.time() < end:
            link.send("D 120 120")       # keep refreshing like teleop does
            time.sleep(1 / SEND_HZ)
        link.send("D 0 0")
        time.sleep(0.4)
        t = link.telem
        dl, dr = t.get("eL", 0) - e0[0], t.get("eR", 0) - e0[1]
        moved = dl > 0 and dr > 0
        print(f"[{'PASS' if moved else 'WARN'}] encoder feedback while driving: dL={dl} dR={dr}")
        print("       Waiting for failsafe (Pi goes quiet) ...")
        time.sleep(0.8)
        fs = link.telem.get("fs")
        print(f"[{'PASS' if fs == 1 else 'FAIL'}] failsafe after 0.5 s of silence: fs={fs}")
        ok &= fs == 1

    for e in link.events:
        print(f"       esp32: {e}")
    print("\nTWO-WAY LINK OK" if ok else "\nLINK PROBLEM - see FAIL lines above")
    return ok


# ---------------------------------------------------------------- teleop UI
def teleop(stdscr, link):
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.timeout(int(1000 / SEND_HZ))
    lin = turn = 0
    ping_n = 0
    last_ping = 0.0

    while True:
        key = stdscr.getch()
        if key in (ord("Q"), 27):
            break
        elif key in (ord("w"), curses.KEY_UP):
            lin = min(lin + DRIVE_STEP, MAX_DRIVE)
        elif key in (ord("x"), curses.KEY_DOWN):
            lin = max(lin - DRIVE_STEP, -MAX_DRIVE)
        elif key in (ord("a"), curses.KEY_LEFT):
            turn = min(turn + TURN_STEP, MAX_TURN)
        elif key in (ord("d"), curses.KEY_RIGHT):
            turn = max(turn - TURN_STEP, -MAX_TURN)
        elif key in (ord("s"), ord(" ")):
            lin = turn = 0
            link.send("S")
        elif key == ord("u"):
            link.send("L 1")
        elif key == ord("j"):
            link.send("L -1")
        elif key == ord("k"):
            link.send("L 0")
        elif key == ord("z"):
            link.send("H -1")
        elif key == ord("c"):
            link.send("H 1")

        # turn > 0 = turn left: left wheel slower, right wheel faster
        left = max(-MAX_DRIVE, min(MAX_DRIVE, lin - turn))
        right = max(-MAX_DRIVE, min(MAX_DRIVE, lin + turn))
        link.send(f"D {left} {right}")      # also the heartbeat

        now = time.time()
        if now - last_ping >= 1.0:
            link.ping(ping_n)
            ping_n += 1
            last_ping = now

        draw(stdscr, link, lin, turn, left, right)

    link.send("S")


def draw(stdscr, link, lin, turn, left, right):
    stdscr.erase()
    t = link.telem
    age = link.telem_age()
    alive = age is not None and age < 0.5
    rtt = f"{link.rtts[-1]:.1f} ms" if link.rtts else "--"
    rows = [
        f"ESP32 TELEOP   port {link.port}",
        "",
        f"Link: {'OK' if alive else 'NO TELEMETRY'}   ping {rtt}   rx {link.rx}  tx {link.tx}",
        "",
        f"Command  speed {lin:+4d}  turn {turn:+4d}   ->  L {left:+4d}  R {right:+4d}",
        f"ESP32    wheels L {t.get('l', 0):+4d}  R {t.get('r', 0):+4d}   lift {t.get('lift', 0):+d}"
        f"   head {t.get('head', 0):+d}   failsafe {t.get('fs', '-')}",
        f"Sensors  enc L {t.get('eL', '-')}  R {t.get('eR', '-')}   wheel-drop L {t.get('wdL', '-')}"
        f"  R {t.get('wdR', '-')}",
        "",
        "w/x faster fwd/back   a/d turn   s or SPACE stop",
        "u/j lift up/down  k lift stop   z/c head step L/R   Q quit",
        "",
        "Events:",
    ] + [f"  {e}" for e in link.events]
    h, w = stdscr.getmaxyx()
    for i, row in enumerate(rows[:h - 1]):
        stdscr.addnstr(i, 0, row, w - 1)
    stdscr.refresh()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial port (default: auto-detect)")
    ap.add_argument("--check", action="store_true", help="run the two-way link test and exit")
    ap.add_argument("--wiggle", action="store_true", help="with --check: briefly spin both wheels")
    args = ap.parse_args()

    link = Link(args.port or find_port())
    time.sleep(0.3)                       # let the reader catch up on anything buffered
    try:
        if args.check:
            sys.exit(0 if check(link, args.wiggle) else 1)
        curses.wrapper(teleop, link)
    finally:
        link.close()


if __name__ == "__main__":
    main()
