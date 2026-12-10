"""Free local test of the trace tool: a real generated task, no API, no money.

  HALO run: python -I scripts/test_trace.py     (from cart-eval; uses the frozen venv's python)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from cartographer.codefix.tasks import norm  # noqa: E402
from cartographer.repo.compose import RepoParams, compose, repo_execute  # noqa: E402
from cartographer.repo.env import RepoEnv  # noqa: E402
from cartographer.repo.flatten import flatten  # noqa: E402

FAILURES = []


def check(name, cond, got=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + ("" if cond else f"  -> {got!r}"))
    if not cond:
        FAILURES.append(name)


def indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def main():
    task = compose(RepoParams(), 12345)
    print(f"task: entry={task.entry_module} bug={task.bug_module} files={sorted(task.files)}")

    # gate OFF: no trace anywhere
    os.environ.pop("HALO_TRACE_TOOL", None)
    env = RepoEnv(task)
    names = [t["function"]["name"] for t in env.tools_schema()]
    check("gate off: trace absent from schema", "trace" not in names, names)
    check("gate off: system prompt does not mention trace", "`trace`" not in env.opening_messages()[0]["content"])
    r = env.step("trace", {})
    check("gate off: trace is an unknown tool", r["status"] == "error" and "unknown tool" in r["error"], r)

    # gate ON
    os.environ["HALO_TRACE_TOOL"] = "1"
    env = RepoEnv(task)
    names = [t["function"]["name"] for t in env.tools_schema()]
    check("gate on: trace in schema", "trace" in names, names)
    check("gate on: system prompt mentions trace", "`trace`" in env.opening_messages()[0]["content"])

    before = dict(env.files)
    r = env.step("trace", {})
    check("default trace is ok", r["status"] == "ok", r)
    out = r.get("output", "")
    print("    --- default trace output ---")
    print("\n".join("    | " + ln for ln in out.split("\n")))
    lines = out.split("\n")
    check("first line starts 'trace of solve'", lines[0].startswith("trace of solve"), lines[0])
    call_lines = [ln for ln in lines[1:] if not ln.startswith("result:") and not ln.lstrip().startswith("...")]
    check("at least one call line", bool(call_lines), lines)
    check("at least one nested call line", bool(call_lines) and any(indent(ln) > indent(call_lines[0])
                                                                    for ln in call_lines[1:]), call_lines)
    check("ends with a '-> FAIL' result line", lines[-1].startswith("result:") and lines[-1].endswith("-> FAIL"),
          lines[-1])
    check("trace leaves files unchanged", env.files == before)

    # the traced result equals repo_execute on the same flat program / args (test 1 is the visible failing one
    # unless another fails first; find which test the default picked from the header)
    flat = flatten(dict(env.files), task.entry_module, task.buggy.param_kinds)
    n = int(lines[0].rsplit("test_solve_", 1)[1].rstrip(")"))
    a, _expected = task.tests()[n - 1]
    want, err = repo_execute(flat.program, a)
    check("default trace picked a failing test", err is not None or norm(want) != norm(_expected), (n, want))
    if err is None:
        check("traced result equals repo_execute", f" returned {repr(want)[:100]}" in lines[-1], (lines[-1], want))
    else:
        check("traced error equals repo_execute", lines[-1] == f"result: {err}", (lines[-1], err))

    # explicit test numbers
    ntests = len(task.tests())
    r = env.step("trace", {"test": ntests})
    check(f"test={ntests} (last) is ok", r["status"] == "ok" and f"test_solve_{ntests})" in r["output"].split("\n")[0], r)
    r = env.step("trace", {"test": "1"})
    check("digit-string test accepted", r["status"] == "ok" and "test_solve_1)" in r["output"].split("\n")[0], r)
    r = env.step("trace", {"test": ntests + 1})
    check("test out of range is an error", r["status"] == "error" and str(ntests) in r["error"], r)
    r = env.step("trace", {"test": 0})
    check("test 0 is an error", r["status"] == "error", r)
    r = env.step("trace", {"test": "first"})
    check("non-int test is an error", r["status"] == "error", r)
    r = env.step("trace", {"test": 1.5})
    check("float test is an error", r["status"] == "error", r)
    check("files still unchanged after all traces", env.files == before)

    # a broken repository is refused, not crashed
    env2 = RepoEnv(task)
    env2.files[f"{task.entry_module}.py"] = "def solve(:\n"
    r = env2.step("trace", {})
    check("unparseable repo -> trace_rejected", r["status"] == "error" and "collection" in r["error"], r)

    # with the reference (fixed) files, every test passes
    env.files = dict(task.reference_files)
    for i in range(1, ntests + 1):
        r = env.step("trace", {"test": i})
        last = r.get("output", "").split("\n")[-1]
        check(f"reference files: test {i} -> PASS", r["status"] == "ok" and last.endswith("-> PASS"), r)
    r = env.step("trace", {})
    check("reference files: default trace -> PASS", r["status"] == "ok" and r["output"].endswith("-> PASS"), r)

    check("trace counts against the call budget", env.calls_left == env.call_budget - len(env.steps))

    print(("ALL PASS" if not FAILURES else f"FAILURES: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
