"""Settings sheets: every knob that changes a result, each with a written source. Defaults are not decisions.

A sheet (settings/*.json) holds:
  request  - sent to the model API with every reply (sampling, thinking switch)
  harness  - how our program runs an attempt (limits, what gets sent back, timeouts)
  expect   - what the pre-flight must observe (e.g. reasoning present or absent)
  sources  - one non-empty entry per request/harness key and per provider/model/precision:
             the maker's recommendation, or our own choice with its reason. A key without one blocks the run.

`apply(path)` validates a sheet and switches the program to it. `require_active()` is called by every paid
run and stops it unless a passing pre-flight stamp exists for this exact sheet + code, made in the last 24 h.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAMP_DIR = os.path.join(ROOT, "results", "preflight")
# code whose change must invalidate a pre-flight pass
CODE_FILES = ["cartographer/exec/client.py", "cartographer/interactive/episode.py", "cartographer/repo/evaluator.py",
              "cartographer/repo/env.py", "scripts/halo_map.py", "scripts/halo_settings.py", "scripts/preflight.py",
              "scripts/halo_compare.py", "scripts/halo_datagen.py"]
LEGACY_ENV = ["HALO_THINKING", "HALO_TEMPERATURE", "HALO_TOP_P", "HALO_KEEP_REASONING", "HALO_TRUNC_CONTINUE",
              "HALO_EPISODE_CAP_USD"]
IDENTITY = ["provider", "model", "precision"]
MAX_AGE_S = 24 * 3600


class SheetError(SystemExit):
    pass


def read(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def problems(sheet: dict) -> list[str]:
    """Every reason this sheet may not be used. Empty list = usable."""
    out = []
    for block in ("request", "harness", "expect", "sources"):
        if not isinstance(sheet.get(block), dict):
            out.append(f"missing block `{block}`")
    if out:
        return out
    src = sheet["sources"]
    for key in IDENTITY + list(sheet["request"]) + list(sheet["harness"]):
        if key in IDENTITY and not sheet.get(key):
            out.append(f"`{key}` is not set")
        if not str(src.get(key, "")).strip():
            out.append(f"`{key}` has no written source (maker's recommendation or our reasoned choice)")
    return out


def sheet_hash(path: str) -> str:
    h = hashlib.sha256(open(path, "rb").read())
    for f in CODE_FILES:
        p = os.path.join(ROOT, f)
        h.update(f.encode())
        h.update(open(p, "rb").read() if os.path.exists(p) else b"<missing>")
    return h.hexdigest()[:16]


def apply(path: str, trace_dir: str | None = None) -> dict:
    """Validate `path` and make it the active sheet for this process."""
    path = os.path.abspath(path)
    sheet = read(path)
    bad = problems(sheet)
    leftover = [k for k in LEGACY_ENV if os.environ.get(k)]
    if leftover:
        bad.append(f"old switches still set in the environment: {leftover} (the sheet must be the only source)")
    if bad:
        raise SheetError("SETTINGS SHEET REJECTED " + os.path.basename(path) + ":\n  - " + "\n  - ".join(bad))
    hz = sheet["harness"]
    os.environ["HALO_SETTINGS"] = path
    os.environ["HALO_SETTINGS_HASH"] = sheet_hash(path)
    # the harness switches read by episode.py / evaluator.py
    if hz.get("keep_reasoning"):
        os.environ["HALO_KEEP_REASONING"] = "1"
    if hz.get("trunc_continue"):
        os.environ["HALO_TRUNC_CONTINUE"] = "1"
    if hz.get("episode_cap_usd"):
        os.environ["HALO_EPISODE_CAP_USD"] = str(float(hz["episode_cap_usd"]))
    if hz.get("probe_tool"):
        os.environ["HALO_PROBE_TOOL"] = "1"
    else:
        os.environ.pop("HALO_PROBE_TOOL", None)  # never leaks from a previous sheet
    if hz.get("trace_tool"):
        os.environ["HALO_TRACE_TOOL"] = "1"
    else:
        os.environ.pop("HALO_TRACE_TOOL", None)  # never leaks from a previous sheet
    os.environ["HALO_TRACE_DIR"] = trace_dir or os.path.join(ROOT, "results", "traces")
    return sheet


def stamp_path(h: str) -> str:
    return os.path.join(STAMP_DIR, f"{h}.json")


def require_active() -> dict:
    """Called at the start of every paid run. Exits unless a sheet is active and has a fresh passing pre-flight."""
    path = os.environ.get("HALO_SETTINGS")
    if not path:
        raise SheetError("NO SETTINGS SHEET: paid runs need halo_settings.apply(<sheet>) first")
    h = sheet_hash(path)
    if h != os.environ.get("HALO_SETTINGS_HASH"):
        raise SheetError("settings sheet or code changed after apply(); re-apply and re-run the pre-flight")
    sp = stamp_path(h)
    if not os.path.exists(sp):
        raise SheetError(f"NO PRE-FLIGHT PASS for {os.path.basename(path)} with the current code (hash {h}).\n"
                         f"  run: python scripts/preflight.py --settings {path}")
    st = json.load(open(sp))
    if not st.get("ok"):
        raise SheetError(f"pre-flight FAILED for this sheet + code: {st.get('failures')}")
    if time.time() - st["time"] > MAX_AGE_S:
        raise SheetError("pre-flight pass is older than 24 h; run it again")
    print(f"[settings] {os.path.basename(path)} hash={h} pre-flight passed "
          f"{(time.time() - st['time']) / 3600:.1f} h ago", file=sys.stderr, flush=True)
    return read(path)


def table(sheet: dict) -> str:
    """The sheet as a readable table: setting, value, source."""
    rows = [(k, sheet.get(k)) for k in IDENTITY] + list(sheet["request"].items()) + list(sheet["harness"].items())
    w = max(len(k) for k, _ in rows)
    return "\n".join(f"  {k:<{w}}  {json.dumps(v):<40}  {sheet['sources'].get(k, '!! NO SOURCE')}" for k, v in rows)
