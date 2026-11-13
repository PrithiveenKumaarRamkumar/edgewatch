#!/usr/bin/env python3
"""Find which USB port an IRO board is on, by asking each one its name.

  python3 find_board.py body     -> prints the BODY board's port
  python3 find_board.py eyes     -> prints the EYES board's port
  python3 find_board.py          -> lists every board it finds

BODY answers PING with "PONG BODY" (older drive firmware answers "PONGING").
EYES answers "PONG EYES". Opening a port restarts that ESP32 (harmless).
"""
import glob
import sys
import time

import serial


def ask(port):
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = port, 115200, 0.1
    s.dtr = s.rts = False
    try:
        s.open()
    except (serial.SerialException, OSError) as e:
        return f"busy ({e.__class__.__name__})"
    try:
        time.sleep(2.0)                      # it restarts when opened: let it boot
        s.reset_input_buffer()
        for _ in range(3):
            s.write(b"PING\n")
            end = time.time() + 0.8
            buf = b""
            while time.time() < end:
                buf += s.read(256)
                for line in buf.decode(errors="ignore").splitlines():
                    line = line.strip()
                    if line == "PONG BODY" or line == "PONGING":
                        return "BODY"
                    if line == "PONG EYES":
                        return "EYES"
        return "unknown"
    finally:
        s.close()


def main():
    want = sys.argv[1].upper() if len(sys.argv) > 1 else None
    ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    for port in ports:
        name = ask(port)
        if want is None:
            print(f"{port}: {name}")
        elif name == want:
            print(port)
            return
    if want:
        sys.exit(f"{want} board not found (ports: {', '.join(ports) or 'none'})")


if __name__ == "__main__":
    main()
