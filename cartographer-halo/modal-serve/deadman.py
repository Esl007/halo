"""Dead-man switch for every GPU container of the GRPO stack (rollout server, trainer, preflight).

The laptop runs modal-serve/heartbeat.py, which writes {"t": time.time(), "run": tag} to the Modal Dict
"halo-heartbeat", key "beat", every 60 s. heartbeat.py is a plain child of the Claude session and also exits when its
parent disappears, so if the laptop OOMs or sleeps, or the Claude app closes, the beats stop.

Inside a GPU container, deadman.start() runs at container start, BEFORE any weights load:
  - startup check: heartbeat missing or older than GRACE -> exit immediately (os._exit), nothing loaded. This also
    catches a container that Modal restarted after preemption while the laptop is gone.
  - a daemon thread re-checks every 60 s; heartbeat stale past GRACE (or the optional max_wall_s exceeded) ->
    "[deadman] heartbeat stale Ns -> shutting down", flush, kill the registered subprocess trees (the vLLM server),
    os._exit(1). Every function using this has retries=0, so nothing comes back.
Why inside the container: a client disconnect does NOT cancel queued/running inputs on Modal (2026-12-06 lesson).
Fail-closed: a Dict read that fails at startup (after one retry) counts as a missing heartbeat; read errors while
running keep the last good beat time, so a long outage still ages out past GRACE.
GRACE: param, else env DEADMAN_GRACE_S, else 900 s (15 min).

Stdlib only (plus `modal` inside containers); the clock, sleep, reader and exit are injectable for offline tests.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time

DICT_NAME = "halo-heartbeat"
KEY = "beat"
DEFAULT_GRACE_S = 900


class Deadman:
    def __init__(self, grace_s, read_beat, now=time.time, sleep=time.sleep, on_stale=None, interval_s=60,
                 max_wall_s=None, label="", log=None):
        self.grace_s = float(grace_s)
        self.read_beat = read_beat
        self.now = now
        self.sleep = sleep
        self.on_stale = on_stale or hard_exit
        self.interval_s = interval_s
        self.max_wall_s = max_wall_s
        self.label = label
        self.log = log or (lambda m: print(m, flush=True))
        self.started = now()
        self.last_t = None
        self.read_errors = 0

    def evaluate(self):
        """-> (stale: bool, age_s: float|None, reason: str)"""
        try:
            beat = self.read_beat()
            if beat and "t" in beat:
                t = float(beat["t"])
                self.last_t = t if self.last_t is None else max(self.last_t, t)
        except Exception as e:  # noqa: BLE001 - a read error keeps the last good beat; it still ages out
            self.read_errors += 1
            self.log(f"[deadman] {self.label} heartbeat read error #{self.read_errors}: {e!r}")
        now = self.now()
        if self.max_wall_s is not None and now - self.started > self.max_wall_s:
            return True, None, f"max wall {int(now - self.started)}s > {int(self.max_wall_s)}s"
        if self.last_t is None:
            return True, None, "heartbeat missing"
        age = now - self.last_t
        if age > self.grace_s:
            return True, age, f"heartbeat stale {int(age)}s"
        return False, age, "ok"

    def startup(self):
        stale, age, why = self.evaluate()
        if stale and self.last_t is None and why == "heartbeat missing":
            self.sleep(5)  # one retry: a transient Dict read failure must not be mistaken for a dead laptop
            stale, age, why = self.evaluate()
        self.log(f"[deadman] {self.label} startup check: {why} (grace {int(self.grace_s)}s)")
        if stale:
            self.on_stale(f"[deadman] {why} at startup -> exiting before loading anything")
            return False
        return True

    def run_forever(self):
        while True:
            self.sleep(self.interval_s)
            stale, age, why = self.evaluate()
            if stale:
                self.on_stale(f"[deadman] {why} -> shutting down")
                return


_KILL_PGIDS: list[int] = []


def register_process_group(pid):
    """Subprocess trees (vLLM) to SIGKILL before exiting: start them with start_new_session=True and register pid."""
    _KILL_PGIDS.append(pid)


def hard_exit(msg):
    print(msg, flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    for pg in _KILL_PGIDS:
        try:
            os.killpg(pg, signal.SIGKILL)
        except Exception:  # noqa: BLE001
            pass
    os._exit(1)


def modal_reader():
    import modal
    d = modal.Dict.from_name(DICT_NAME, create_if_missing=True)
    return lambda: d.get(KEY)


def start(label, grace_s=None, max_wall_s=None, interval_s=60):
    """Call FIRST in every GPU function/container. Exits the process if the heartbeat is missing or stale; otherwise
    starts the watcher thread and returns the Deadman."""
    g = float(grace_s if grace_s is not None else os.environ.get("DEADMAN_GRACE_S") or DEFAULT_GRACE_S)
    dm = Deadman(g, modal_reader(), interval_s=interval_s, max_wall_s=max_wall_s, label=label)
    dm.startup()
    threading.Thread(target=dm.run_forever, daemon=True, name="deadman").start()
    return dm
