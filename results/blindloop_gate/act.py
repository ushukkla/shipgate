import json, os, socket, sys
if len(sys.argv) != 5:
    sys.exit("usage: act.py <machine> <u1> <u2> <u3>")
s = socket.socket(socket.AF_UNIX)
s.connect(os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[1] + ".sock"))
s.sendall(json.dumps(sys.argv[2:5]).encode())
print(s.recv(65536).decode())
