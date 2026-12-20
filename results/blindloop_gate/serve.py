"""Holds one BlindLoop episode in memory and serves it over a unix socket, one action per connection.

    python serve.py <seed> <socket> <out.json>
"""

import json, os, socket, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from blindloop import BlindLoopEnv

seed, sock, out = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
env = BlindLoopEnv()
first = env.reset(seed)
Path(sock + ".task").write_text(first["task"] + "\nFirst reading: " + first["reading"] + "\n")
steps, info = [], {}
if os.path.exists(sock):
    os.remove(sock)
srv = socket.socket(socket.AF_UNIX)
srv.bind(sock)
srv.listen()
while not env.done:
    c, _ = srv.accept()
    with c:
        try:
            u = json.loads(c.recv(4096).decode())
            action = {"tool": "act", "args": {f"u{i + 1}": float(x) for i, x in enumerate(u)}}
        except Exception:
            action = {"tool": "act", "args": "<<unparseable>>"}
        obs, _, _, info = env.step(action)
        steps.append({"action": action, "observation": obs, "time": time.time()})
        c.sendall(json.dumps(obs).encode())
    out.write_text(json.dumps({"agent": "", "preset": "standard", "info": info, "steps": steps, "first": first, "messages": None}))
