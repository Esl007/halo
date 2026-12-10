"""Laptop-side heartbeat for the GPU dead-man switch (modal-serve/deadman.py).

Writes {"t": time.time(), "run": <tag>} to Modal Dict "halo-heartbeat", key "beat", every 60 s. Launch it as a PLAIN
background child of the Claude session (no setsid, no nohup) with the model-cartographer venv python, so it dies when
the app dies; it also exits by itself when its parent pid disappears (reparenting counts). When the beats stop, every
GPU container of the GRPO stack shuts itself down after its GRACE.

  ~/Downloads/model-cartographer/.venv/bin/python heartbeat.py --run grpo &        # start (background child)
  ~/Downloads/model-cartographer/.venv/bin/python heartbeat.py --check             # exit 0 iff a beat < 180 s old
"""

import argparse
import os
import sys
import time

DICT_NAME, KEY = "halo-heartbeat", "beat"


def parent_alive(ppid0):
    if os.getppid() != ppid0:
        return False  # reparented (to init / a subreaper): our parent is gone
    try:
        os.kill(ppid0, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="grpo")
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--max-age", type=float, default=180.0)
    a = ap.parse_args()
    import modal
    d = modal.Dict.from_name(DICT_NAME, create_if_missing=True)
    if a.check:
        b = d.get(KEY)
        age = None if not b else time.time() - float(b["t"])
        print(f"[heartbeat] last beat: {b} age {None if age is None else int(age)}s")
        sys.exit(0 if age is not None and age < a.max_age else 1)
    ppid0 = os.getppid()
    print(f"[heartbeat] pid {os.getpid()} parent {ppid0} run {a.run} every {a.interval:.0f}s", flush=True)
    while True:
        if not parent_alive(ppid0):
            print("[heartbeat] parent gone -> exiting (GPUs will shut down after their grace)", flush=True)
            return
        try:
            d.put(KEY, {"t": time.time(), "run": a.run})
        except Exception as e:  # noqa: BLE001 - keep trying; a long outage ages the beat out, which is the point
            print(f"[heartbeat] put failed: {e!r}", flush=True)
        slept = 0.0
        while slept < a.interval:  # check the parent every 5 s, not just once a minute
            time.sleep(5)
            slept += 5
            if not parent_alive(ppid0):
                break


if __name__ == "__main__":
    main()
