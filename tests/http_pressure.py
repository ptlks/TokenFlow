"""Local transport test for slow readers, disconnects, final writes and loaded shutdown."""
from contextlib import ExitStack, closing
import http.client
import json
import socket
import subprocess
import sys
import time


def connect():
    return http.client.HTTPConnection("127.0.0.1",port,timeout=5)


def send(name,*,body_size=None,**options):
    client=connect()
    try:
        client.connect()
        if name=="flood":
            client.sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1024)
        body=json.dumps(dict(messages=[dict(role="user",content=name)],stream=True,**options)).encode()
        if body_size is not None:
            # JSON whitespace exercises the HTTP limit without growing the prompt.
            body=body.ljust(body_size)
            assert len(body)==body_size
        client.request("POST","/v1/chat/completions",body)
        return client
    except BaseException:
        client.close()
        raise


def wait_for(**expected):
    deadline=time.monotonic()+8
    s=None
    while time.monotonic()<deadline:
        assert server.poll() is None,server.returncode
        try:
            with closing(connect()) as c:
                c.request("GET","/metrics")
                s=json.load(c.getresponse())
        except ConnectionRefusedError:
            time.sleep(.03)
            continue
        recent=s["recent"]
        first,tpot=recent["first_token_samples"],recent["tpot_samples"]
        assert type(first) is int and type(tpot) is int,recent
        assert 0<=tpot<=first<=recent["count"],recent
        if all(s[k]==v for k,v in expected.items()):
            return s
        time.sleep(.01)
    raise AssertionError((s,expected))


def reuse(*,body_size=None):
    with closing(send("ok",body_size=body_size)) as c:
        r=c.getresponse()
        assert r.status==200 and r.read().endswith(b"[DONE]\n\n")


with socket.socket() as tmp:
    tmp.bind(("127.0.0.1",0))
    port=tmp.getsockname()[1]
server=subprocess.Popen([sys.argv[1],str(port)])
try:
    wait_for(outstanding=0,write_overflows=0,rejected=0,request_timing=False)
    for count,key in enumerate(("", "x"*97, "bad key", 42),1):
        with closing(send("ok",prompt_cache_key=key)) as c:
            r=c.getresponse()
            assert r.status==400 and json.load(r)["error"]=="invalid prompt_cache_key"
        wait_for(rejected=count,queue_full=0,outstanding=0)
    for i in range(3):
        with closing(send("flood")):
            # Deliberately don't read. The stream must close from the server
            # side, with no need to wait for a remote disconnect.
            wait_for(write_overflows=i+1,pending_frames=0,pending_bytes=0,outstanding=0)
            reuse()
    held=[]
    try:
        for _ in range(32):
            held.append(send("hold"))
        wait_for(outstanding=32)
        with closing(send("extra")) as c:
            r=c.getresponse()
            assert r.status==429 and json.load(r)["reason"]=="queue_full"
    finally:
        for c in held:
            c.close()
    wait_for(outstanding=0,rejected=5,queue_full=1,cancelled=35,pending_bytes=0)
    reuse(body_size=65536)
    before=wait_for(completed=4,cancelled=35,rejected=5,outstanding=0,pending_frames=0,pending_bytes=0)
    with closing(send("ok",body_size=65537)) as c:
        r=c.getresponse()
        assert r.status==413,r.status
        assert json.load(r)["error"]=="payload too large"
    wait_for(rejected=before["rejected"]+1,completed=4,cancelled=35,queue_full=1,outstanding=0)
    # Keep all three sockets open so only server shutdown can cancel them.
    with ExitStack() as clients:
        clients.enter_context(closing(send("active")))
        wait_for(outstanding=1,active=1,reserved=12,positions=4)
        clients.enter_context(closing(send("waiting")))
        wait_for(outstanding=2,queued=1,prefix_defer_active=1)
        clients.enter_context(closing(send("inbox")))
        wait_for(outstanding=3,active=1,queued=2,prefix_defer_active=1,cancelled=35)
        server.terminate()
        status=server.wait(timeout=8)
        assert status==0,status
    print("3 slow streams, 32 disconnects, 1 queue rejection, 4 final writes, "
          "HTTP body limit, recent sample counts and loaded shutdown verified")
finally:
    if server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=8)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
            raise
