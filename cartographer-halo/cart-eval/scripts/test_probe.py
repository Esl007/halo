"""Free local test of the probe tool: a real generated task, no API, no money.

  HALO run: python -I scripts/test_probe.py     (from cart-eval; uses the frozen venv's python)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from cartographer.repo.compose import RepoParams, compose, repo_execute  # noqa: E402
from cartographer.repo.env import RepoEnv  # noqa: E402
from cartographer.repo.flatten import flatten  # noqa: E402

FAILURES = []


def check(name, cond, got=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + ("" if cond else f"  -> {got!r}"))
    if not cond:
        FAILURES.append(name)


def main():
    task = compose(RepoParams(), 12345)
    print(f"task: entry={task.entry_module} bug={task.bug_module} files={sorted(task.files)}")

    # gate OFF: no probe anywhere
    os.environ.pop("HALO_PROBE_TOOL", None)
    env = RepoEnv(task)
    names = [t["function"]["name"] for t in env.tools_schema()]
    check("gate off: probe absent from schema", "probe" not in names, names)
    r = env.step("probe", {"expr": "1 + 1"})
    check("gate off: probe is an unknown tool", r["status"] == "error" and "unknown tool" in r["error"], r)

    # gate ON
    os.environ["HALO_PROBE_TOOL"] = "1"
    env = RepoEnv(task)
    names = [t["function"]["name"] for t in env.tools_schema()]
    check("gate on: probe in schema", "probe" in names, names)
    check("gate on: system prompt mentions probe", "probe" in env.opening_messages()[0]["content"])

    r = env.step("probe", {"expr": "49 + 432 + 46"})
    check("arithmetic", r.get("output") == "527", r)

    # a real repo call: entry solve on the first test's inputs must equal what the interpreter says directly
    args0, _expected = task.tests()[0]
    call = f"{task.entry_module}.solve(" + ", ".join(repr(x) for x in args0) + ")"
    flat = flatten(dict(env.files), task.entry_module, task.buggy.param_kinds)
    want, err = repo_execute(flat.program, args0)
    assert err is None
    r = env.step("probe", {"expr": call})
    check(f"live repo call {call[:60]}", r.get("output") == repr(want), r)
    check("probe leaves no file behind", "_probe.py" not in env.files and env.files == dict(env.files))

    # subset violation is rejected, not crashed
    r = env.step("probe", {"expr": "1 / 2"})
    check("subset violation rejected", r["status"] == "error" and "subset" in r["error"].lower(), r)
    r = env.step("probe", {"expr": "1 +"})
    check("syntax error rejected", r["status"] == "error", r)
    r = env.step("probe", {"expr": "nosuch.fn(1)"})
    check("unknown module/function is an error", r["status"] == "error", r)

    # the probe sees edits: change a constant in the entry module, value should (almost surely) change
    src = env.files[f"{task.entry_module}.py"]
    import re
    m = re.search(r"= (\d+)\n", src)
    if m:
        old_line = m.group(0)
        new_line = f"= {int(m.group(1)) + 1000}\n"
        e = env.step("edit_file", {"path": f"{task.entry_module}.py", "old": old_line.rstrip("\n"),
                                   "new": new_line.rstrip("\n")})
        if e["status"] == "ok":
            r2 = env.step("probe", {"expr": call})
            check("probe reflects live edits", r2.get("output") not in (None, repr(want)), (r2, repr(want)))
        else:
            print("  skip  edit-visibility check (edit not unique); probe-on-current-files is covered above")

    # budget accounting: probe calls count as steps
    check("probe counts against the call budget", env.calls_left == env.call_budget - len(env.steps))

    print(("ALL PASS" if not FAILURES else f"FAILURES: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
