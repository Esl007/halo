"""FREE validation of the hardened grader (verify.py ground_truth_gap) against every stored episode.

For each paid episode in the gate and datagen traces: rebuild the task offline from its recorded
config+seed, reconstruct the final repo files by applying the stored unified diff, re-run the full
verify_repo, and compare with the stored verdict. Expected: every stored FAIL stays FAIL; stored
PASSes split into kept PASSes and fudged_pass demotions; demotions must agree with the exporter's
ground-truth flags (datagen) and the Opus-reviewed audit (gate: exactly 3). Any genuine pass demoted
= the AST rule is too strict -> print it loudly for manual review.

  python -I scripts/halo_grader_audit.py
"""

from __future__ import annotations

import glob
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import halo_export as hx  # noqa: E402  (the exporter's older ground-truth check, for agreement stats)
from cartographer.codeworld.generate import GenerationFailed  # noqa: E402
from cartographer.repo.compose import RepoParams, compose  # noqa: E402
from cartographer.repo.evaluator import KNOWN_KEYS, params_from_config, task_seed  # noqa: E402
from cartographer.repo.verify import verify_repo  # noqa: E402

ROOT = os.path.dirname(HERE)


HUNK_RE = __import__("re").compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def apply_unified_diff(files: dict, diff: str) -> dict:
    """Final files = task files + the episode's stored unified diff (difflib, a/ b/ prefixes, n=2).

    Hunk bodies are consumed by the counts in the @@ header, so a removed source line that itself
    starts with '--- ' can never be misread as a file header (Sonnet review finding 1, 2026-12-06).
    Known limit, loud not silent: a file whose last line has no trailing newline fuses two diff
    lines (difflib emits no '\\ No newline' marker over splitlines(True)) and raises here."""
    out = dict(files)
    path, old_lines, new_lines, pos = None, None, None, 0

    def flush():
        if path is not None:
            new_lines.extend(old_lines[pos:])  # unchanged tail after the file's last hunk
            out[path] = "".join(new_lines)

    lines = diff.splitlines(True)
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("--- "):
            flush()
            if i + 1 >= len(lines) or not lines[i + 1].startswith("+++ b/"):
                raise ValueError(f"malformed diff: '--- ' header without '+++ b/' at line {i}")
            path = lines[i + 1][6:].rstrip("\n")
            old_lines = files.get(path, "").splitlines(True)
            new_lines, pos = [], 0
            i += 2
            continue
        m = HUNK_RE.match(ln) if path is not None else None
        if m is None:
            raise ValueError(f"malformed diff: expected hunk header at line {i}: {ln!r}")
        a0, na = int(m.group(1)), int(m.group(2) or "1")
        nb = int(m.group(4) or "1")
        start = a0 if na == 0 else a0 - 1  # -N,0 means 'insert after old line N'
        new_lines.extend(old_lines[pos:start])
        pos = start
        i += 1
        need_a, need_b = na, nb
        while need_a > 0 or need_b > 0:
            if i >= len(lines):
                raise ValueError(f"{path}: hunk body ran out of diff lines")
            body = lines[i]
            if body.startswith(" "):
                if old_lines[pos] != body[1:]:
                    raise ValueError(f"{path}: context mismatch at old line {pos + 1}")
                new_lines.append(old_lines[pos])
                pos += 1
                need_a -= 1
                need_b -= 1
            elif body.startswith("-"):
                if old_lines[pos] != body[1:]:
                    raise ValueError(f"{path}: removal mismatch at old line {pos + 1}")
                pos += 1
                need_a -= 1
            elif body.startswith("+"):
                new_lines.append(body[1:])
                need_b -= 1
            else:
                raise ValueError(f"{path}: unexpected hunk body line {body!r}")
            i += 1
    flush()
    return out


def paid_records(trace_dir):
    for f in sorted(glob.glob(os.path.join(trace_dir, "*.jsonl"))):
        for ln in open(f):
            r = json.loads(ln)
            if (r.get("cost_usd") or 0) > 0:
                yield r


def regrade(rec):
    cfg = rec.get("config") or {}
    p = params_from_config(RepoParams(), {k: v for k, v in cfg.items() if k in KNOWN_KEYS})
    s = task_seed(p, rec["trial_seed"])
    assert s == rec.get("task_seed"), f"task rebuild mismatch {s} != {rec.get('task_seed')}"
    t = compose(p, s)
    files = apply_unified_diff(t.files, rec.get("diff") or "")
    return verify_repo(t, files, outcome=rec.get("outcome"))


def main():
    for name, d in (("gate", "results/traces/gate"), ("datagen", "results/traces/datagen")):
        print(f"\n===== {name} ({d}) =====")
        moves = Counter()
        demoted, flipped = [], []
        n = 0
        for rec in paid_records(os.path.join(ROOT, d)):
            n += 1
            try:
                v = regrade(rec)
            except (AssertionError, ValueError, IndexError, KeyError, StopIteration,
                    GenerationFailed) as e:
                print(f"  REPLAY ERROR {rec['run_id']} {rec['trial_seed']}: {e}")
                continue
            now = v.verdict.name
            was_pass = rec.get("signature") == "pass"
            moves[("PASS" if was_pass else "notPASS", now, v.signature if now != "PASS" and was_pass else "")] += 1
            if was_pass and now != "PASS":
                old = hx.ground_truth_check(rec)  # None = the exporter's check would NOT have caught it
                demoted.append((rec["run_id"], rec["trial_seed"], v.signature, v.extra.get("fudge_file"),
                                "old-check-agrees" if old else "NEW-ONLY"))
            if not was_pass and now == "PASS":
                flipped.append((rec["run_id"], rec["trial_seed"], rec.get("signature")))
        print(f"paid episodes replayed: {n}")
        for k, c in sorted(moves.items()):
            print(f"  {k[0]:8s} -> {k[1]:6s} {k[2]:35s} x{c}")
        print(f"  demotions ({len(demoted)}):")
        for rid, s, sig, ff, agree in demoted:
            print(f"    {rid} seed {s}: {sig} ({ff}) [{agree}]")
        if flipped:
            print(f"  !! FAIL->PASS flips ({len(flipped)}) - must not happen:")
            for rid, s, sig in flipped:
                print(f"    {rid} seed {s}: was {sig}")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
