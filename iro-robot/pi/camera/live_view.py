#!/usr/bin/env python3
"""Live camera feed in a web browser (Arducam OV9782 USB camera).

  python3 live_view.py                 # then open http://<pi-ip>:8080 on any device
  python3 live_view.py --size 640x480 --fps 15 --port 8080

On the Pi's own screen you can open http://localhost:8080 in the browser, or skip this
script and run:  ffplay -f v4l2 -input_format mjpeg -video_size 1280x720 /dev/video0

The camera sends JPEG frames itself (MJPEG), so this just passes them on - no OpenCV,
very little CPU. Ctrl-C to stop. Only one program can use the camera at a time.
"""
import argparse
import glob
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = b"""<!doctype html><html><head><meta name="viewport" content="width=device-width">
<title>IRO camera</title><style>body{margin:0;background:#111;color:#ccc;font:14px sans-serif;
text-align:center}img{max-width:100%;max-height:92vh}</style></head>
<body><img src="/stream"><div>IRO camera - live</div></body></html>"""


def find_camera():
    """The first /dev/video* that belongs to a USB camera (skips the Pi's internal ones)."""
    for dev in sorted(glob.glob("/dev/video*"), key=lambda d: int(d[10:])):
        out = subprocess.run(["v4l2-ctl", "-d", dev, "--info"], capture_output=True, text=True).stdout
        if "uvcvideo" in out and "Video Capture" in out:
            return dev
    return "/dev/video0"


class Camera:
    """Runs ffmpeg and keeps the newest JPEG frame. Restarts ffmpeg if the stream stops."""

    def __init__(self, device, size, fps):
        self.frame = None
        self.cond = threading.Condition()
        self.cmd = ["ffmpeg", "-loglevel", "error", "-f", "v4l2", "-input_format", "mjpeg",
                    "-video_size", size, "-framerate", str(fps), "-i", device,
                    "-c:v", "copy", "-f", "mjpeg", "-"]
        self.proc = None
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.running:
            self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE)
            self._read()
            if self.running:
                print("Camera stream stopped - restarting in 2 s (busy or unplugged?)")
                time.sleep(2)

    def _read(self):
        buf = b""
        while True:
            chunk = self.proc.stdout.read(65536)
            if not chunk:
                self.proc.wait()
                return
            buf += chunk
            while True:
                start = buf.find(b"\xff\xd8")
                end = buf.find(b"\xff\xd9", start + 2)
                if start < 0 or end < 0:
                    break
                frame, buf = buf[start:end + 2], buf[end + 2:]
                with self.cond:
                    self.frame = frame
                    self.cond.notify_all()

    def next_frame(self):
        """The next new frame, or None if none arrived within 2 s."""
        with self.cond:
            if not self.cond.wait(timeout=2):
                return None
            return self.frame

    def close(self):
        self.running = False
        if self.proc:
            self.proc.terminate()


def make_handler(camera):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(PAGE)
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                missed = 0
                try:
                    while True:
                        frame = camera.next_frame()
                        if frame is None:
                            missed += 1
                            if missed >= 5:          # no video for 10 s: let the browser retry
                                return
                            continue
                        missed = 0
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                         b"Content-Length: " + str(len(frame)).encode() +
                                         b"\r\n\r\n" + frame + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            elif self.path == "/snapshot.jpg":
                frame = camera.next_frame() or camera.frame or b""
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.end_headers()
                self.wfile.write(frame)
            else:
                self.send_error(404)

        def log_message(self, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", help="camera device (default: auto-find the USB camera)")
    ap.add_argument("--size", default="1280x720", help="1280x800, 1280x720, 800x600, 640x480, 320x240")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    device = args.device or find_camera()
    camera = Camera(device, args.size, args.fps)
    ThreadingHTTPServer.daemon_threads = True      # a stuck browser can't keep it from quitting
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(camera))
    try:
        ip = socket.gethostbyname(socket.gethostname())
    except OSError:
        ip = "<pi-ip>"
    print(f"Camera {device} at {args.size} {args.fps} fps")
    print(f"Open  http://localhost:{args.port}  on the Pi, or  http://<pi-ip>:{args.port}  "
          f"from another device (hostname -I shows the Pi's IP). Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        camera.close()


if __name__ == "__main__":
    main()
