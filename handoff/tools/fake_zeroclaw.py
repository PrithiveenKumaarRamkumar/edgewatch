"""Stand-in for ZeroClaw's webhook channel on :8771/iro: checks the HMAC, prints each observation,
and answers like an agent would (POST to the body service's /agent/reply after a second)."""
import hashlib, hmac, json, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
SECRET = sys.argv[1].encode()
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        good = hmac.compare_digest(self.headers.get("X-Webhook-Signature", ""), "sha256=" + hmac.new(SECRET, raw, hashlib.sha256).hexdigest())
        self.send_response(200 if good else 401); self.send_header("Content-Length", "0"); self.end_headers()
        print(f"--- webhook ({'signature ok' if good else 'BAD SIGNATURE'})\n{json.loads(raw)['content']}", flush=True)
        def reply():
            time.sleep(1)
            req = urllib.request.Request("http://127.0.0.1:8770/agent/reply", data=json.dumps({"content": "fake agent: did nothing"}).encode(), headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=5).read()
        threading.Thread(target=reply, daemon=True).start()
ThreadingHTTPServer(("127.0.0.1", 8771), H).serve_forever()
