"""An in-process OpenAI-compatible server with scripted replies, to test the HTTP client and the
agent's handling of actor/coach replies without a real model."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

COACH_REPLY = """SCREEN: a green field with a blue square and a yellow coin
SCORE: 0
LEARNED: arrow keys move the blue square
PLAN: steer the square onto the coin
MODE: live
ACT: hold ArrowRight 300
CODE:
```python
def control(s):
    me = s.nearest(s.find((80, 160, 255), tol=50), 500, 500)
    coin = s.nearest(s.find((250, 210, 40), tol=50), 500, 500)
    if not me or not coin:
        return 'hold ArrowRight'
    keys = []
    if coin.x > me.x + 15:
        keys.append('ArrowRight')
    elif coin.x < me.x - 15:
        keys.append('ArrowLeft')
    if coin.y > me.y + 15:
        keys.append('ArrowDown')
    elif coin.y < me.y - 15:
        keys.append('ArrowUp')
    return 'hold ' + '+'.join(keys) if keys else 'hold ArrowUp 100'
```
QUERY: [e['cmd'] for e in log][-3:]"""


class Handler(BaseHTTPRequestHandler):
    calls: list = []
    delay = 0.05

    def log_message(self, *a):  # silence
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n))
        Handler.calls.append(body)
        system = body["messages"][0]["content"]
        time.sleep(self.delay)
        if "You are the coach" in system:
            text = COACH_REPLY
        else:
            text = "tap Enter" if len(Handler.calls) < 3 else "hold ArrowRight 400; hold ArrowDown"
        out = {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 1000, "completion_tokens": 50}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def start_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"
