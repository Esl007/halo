"""Offline tests of the dead-man switch logic with a fake clock (no Modal, no network).  python3 -I test_deadman.py"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
import deadman as dmod  # noqa: E402


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


class Stop(Exception):
    pass


def make(clock, beats, grace=900, max_wall=None):
    """beats: callable(now) -> beat dict / None / raises."""
    events = []

    def on_stale(msg):
        events.append((clock.t, msg))
        raise Stop(msg)
    dm = dmod.Deadman(grace, lambda: beats(clock.t), now=clock.now, sleep=clock.sleep, on_stale=on_stale,
                      interval_s=60, max_wall_s=max_wall, label="test", log=lambda m: None)
    return dm, events


class Limit(Exception):
    pass


def run_until_stop(dm, limit_s=10 * 3600):
    """True if the switch fired; False if the fake clock reached limit_s without it firing."""
    orig = dm.sleep
    end = dm.now() + limit_s

    def bounded(s):
        orig(s)
        if dm.now() > end:
            raise Limit()
    dm.sleep = bounded
    try:
        dm.run_forever()
    except Stop:
        return True
    except Limit:
        return False
    return False


bad = 0


def check(name, cond):
    global bad
    bad += not cond
    print(("ok  " if cond else "BAD ") + name)


# 1. fresh beat at startup -> continues
c = Clock(); dm, ev = make(c, lambda now: {"t": now - 30})
check("fresh beat at startup passes", dm.startup() is True and not ev)
# 2. missing beat at startup (after the one retry) -> exits before loading
c = Clock(); dm, ev = make(c, lambda now: None)
try:
    dm.startup(); check("missing beat exits at startup", False)
except Stop:
    check("missing beat exits at startup", "at startup" in ev[0][1])
# 3. stale beat at startup (laptop dead 20 min, e.g. a preemption restart) -> exits
c = Clock(); last = c.t - 1200; dm, ev = make(c, lambda now: {"t": last})
try:
    dm.startup(); check("stale beat (20 min) exits at startup", False)
except Stop:
    check("stale beat (20 min) exits at startup", "stale 1200s" in ev[0][1])
# 4. laptop beats for 30 min then dies -> shutdown between grace and grace+interval after the last beat
c = Clock(); death = c.t + 1800
dm, ev = make(c, lambda now: {"t": min(now, death) - (min(now, death) % 60)})
dm.startup(); run_until_stop(dm)
lag = ev[0][0] - (death - death % 60) if ev else None
check(f"dies {lag:.0f}s after the last beat (grace 900, check every 60)", ev and 900 < lag <= 960 and "stale" in ev[0][1])
# 5. Dict read errors after a good beat: keeps the last good time, still ages out
c = Clock(); good_until = c.t + 300
def flaky(now):
    if now <= good_until:
        return {"t": now}
    raise ConnectionError("dict unreachable")
dm, ev = make(c, flaky); dm.startup(); run_until_stop(dm)
check("read errors age out past grace", ev and 900 < ev[0][0] - good_until <= 960 and dm.read_errors > 0)
# 6. beats keep coming -> never fires within 10 h
c = Clock(); dm, ev = make(c, lambda now: {"t": now - 20}); dm.startup()
check("healthy heartbeat never fires in 10 h", run_until_stop(dm, 10 * 3600) is False and not ev)
# 7. max wall clock (preflight trainer step) fires even with a healthy heartbeat
c = Clock(); dm, ev = make(c, lambda now: {"t": now}, max_wall=900); dm.startup(); run_until_stop(dm)
check("max wall fires", ev and "max wall" in ev[0][1] and 900 < ev[0][0] - dm.started <= 960)
# 8. live-test settings: GRACE 180, beats stop -> fires by GRACE+60 s
c = Clock(); stop_at = c.t + 600
dm, ev = make(c, lambda now: {"t": min(now, stop_at)}, grace=180); dm.startup(); run_until_stop(dm)
check(f"GRACE=180 live-test timing: fires {ev[0][0] - stop_at:.0f}s after beats stop", ev and 180 < ev[0][0] - stop_at <= 240)
# 9. a beat with the clock slightly behind (laptop/container skew 20 s) still counts as fresh
c = Clock(); dm, ev = make(c, lambda now: {"t": now + 20}); check("small clock skew tolerated", dm.startup() is True)
# 10. hard_exit kills registered process groups then os._exit (patched)
import os, signal
killed, exited = [], []
orig_killpg, orig_exit = os.killpg, os._exit
os.killpg = lambda pg, sig: killed.append((pg, sig))
os._exit = lambda code: exited.append(code)
dmod._KILL_PGIDS[:] = [4242]
dmod.hard_exit("[deadman] test")
os.killpg, os._exit = orig_killpg, orig_exit
check("hard_exit SIGKILLs the vLLM process group then os._exit(1)", killed == [(4242, signal.SIGKILL)] and exited == [1])
print("DEADMAN TESTS", "PASS" if not bad else f"FAIL ({bad})")
sys.exit(1 if bad else 0)
