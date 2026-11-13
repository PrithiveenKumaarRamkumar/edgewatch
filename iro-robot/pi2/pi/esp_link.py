#!/usr/bin/env python3
"""Shared USB connection to IRO's two ESP32 boards (used by eyes.py, wheels.py, head.py).

  EYES board answers PING with "PONG EYES"
  BODY board answers PING with "PONG BODY"   (wheels + head share this one board)

get_link("BODY") always returns the SAME connection, so wheels.py and head.py can run
in one program without fighting over the port. If a board is unplugged, sending just
returns False and it reconnects on its own in the background.
"""
import threading
import time

import serial
from serial.tools import list_ports

BAUD = 115200
BOOT_WAIT_S = 2.0          # ESP32s restart when the port opens; wait for them to boot
RECONNECT_EVERY_S = 5.0

_links = {}
_links_lock = threading.Lock()
_scan_lock = threading.Lock()


def _open(device):
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = device, BAUD, 0.3
    s.dtr = False          # don't hold the ESP32 in reset
    s.rts = False
    s.open()
    return s


def _ping(s):
    """Returns the board's name ("EYES", "BODY") or None."""
    try:
        s.reset_input_buffer()
        for _ in range(3):
            s.write(b"PING\n")
            deadline = time.time() + 1.0
            while time.time() < deadline:
                line = s.readline().decode(errors="ignore").strip()
                if line.startswith("PONG "):
                    return line[5:]
    except (serial.SerialException, OSError):
        pass
    return None


def _in_use():
    return {l.ser.port for l in _links.values() if l.ser}


def _scan(wanted):
    """Open each free USB serial port, ask PING, hand matching ports to their links."""
    with _scan_lock:
        for p in list_ports.comports():
            if p.vid is None or p.device in _in_use():
                continue
            if all(_links[n].ser for n in wanted if n in _links):
                return
            try:
                s = _open(p.device)
            except (serial.SerialException, OSError):
                continue
            time.sleep(BOOT_WAIT_S)
            name = _ping(s)
            link = _links.get(name)
            if link and link.ser is None:
                link._attach(s)
                print(f"{name.capitalize()} board: connected on {p.device}")
            else:
                s.close()


class Link:
    def __init__(self, name, verbose=False):
        self.name = name
        self.verbose = verbose
        self.ser = None
        self._lock = threading.Lock()

    def send(self, line):
        """Send one command line. Returns True if it was sent."""
        with self._lock:
            if self.ser is None:
                return False
            try:
                self.ser.write((line.strip() + "\n").encode())
                self.ser.flush()
                if self.verbose:
                    print(f"[-> {self.name.lower()}] {line}")
                return True
            except (serial.SerialException, OSError):
                print(f"{self.name.capitalize()} board: connection lost, reconnecting...")
                self._detach()
                return False

    @property
    def connected(self):
        return self.ser is not None

    def _attach(self, s):
        self.ser = s
        threading.Thread(target=self._read_loop, args=(s,), daemon=True).start()

    def _detach(self):
        s, self.ser = self.ser, None
        if s:
            try:
                s.close()
            except Exception:
                pass

    def _read_loop(self, s):
        """Keep reading replies so the board's send buffer never fills up."""
        while self.ser is s:
            try:
                line = s.readline().decode(errors="ignore").strip()
            except (serial.SerialException, OSError, TypeError):
                with self._lock:
                    if self.ser is s:
                        print(f"{self.name.capitalize()} board: connection lost, reconnecting...")
                        self._detach()
                return
            if line and (self.verbose or line.startswith("ERR")):
                print(f"[{self.name.lower()}] {line}")


def get_link(name, verbose=False):
    """The shared connection to "EYES" or "BODY" (connects the first time it's asked)."""
    name = name.upper()
    with _links_lock:
        link = _links.get(name)
        new = link is None
        if new:
            link = _links[name] = Link(name, verbose)
            if len(_links) == 1:
                threading.Thread(target=_reconnect_loop, daemon=True).start()
    link.verbose = link.verbose or verbose
    if new:
        _scan([name])
        if not link.connected:
            print(f"{name.capitalize()} board: not found yet (is it plugged into the Pi?)")
    return link


def _reconnect_loop():
    while True:
        time.sleep(RECONNECT_EVERY_S)
        missing = [n for n, l in _links.items() if not l.connected]
        if missing:
            _scan(missing)
