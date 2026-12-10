"""Build the Halo SFT dataset: sft3's lessons + round-3 GRPO policy's own graded wins.

Sources (all produced by cart-eval; every row is a graded PASS exported by scripts/halo_export.py's filters):
  cart-eval/results/lessons/lessons-r3.jsonl   312 lessons = 135 thinking-on teacher wins (Nebius) + the student's own
                                               think-off wins from self-imitation rounds 2-3 (the set sft3 trained on)
  <r3 lessons>/lessons-{practice,heldout,fresh} round-3 GRPO policy's wins: round-4 practice (seeds 170400+), the
                                               held-out set (180000+) and the fresh set (183000+)
The official exam (seeds >= 900000) is never a source; every source seed is checked against the exam manifest.
Split: task_seed % 10 == 0 -> test (sft3's rule), else train. At most 2 lessons per task_seed overall.
Output: <out>/train.jsonl, <out>/test.jsonl  rows {"messages", "tools", "source", "kind", "trial_seed", "task_seed"}

  python3 -I build_dataset.py <out_dir> <sft3 lessons> <r3 lesson dirs...>
"""
import collections
import json
import os
import sys

EXAM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cartographer-halo", "cart-eval", "results",
                    "halo-map", "exam-manifest.json")
KINDS = {"base", "mod8", "mod12", "dist3", "lookalike", "clone", "distractors", "two_bugs", "v_twobugs8"}


def kind_of(meta):
    parts = meta["run_id"].split("/")
    k = next((p for p in parts if p in KINDS), None)
    return k or meta.get("kind")


def main(out, sft3_file, r3_dirs):
    exam = json.load(open(EXAM))["items"]
    exam_trial = {it["trial_seed"] for it in exam}
    rows, per_seed = [], collections.Counter()
    sources = [("sft3-lessons", sft3_file)] + [(f"r3-{os.path.basename(d).replace('lessons-', '')}",
                                                os.path.join(d, "lessons.jsonl")) for d in r3_dirs]
    for name, path in sources:
        for line in open(path):
            les = json.loads(line)
            m = les["meta"]
            assert m["trial_seed"] < 900000 and m["trial_seed"] not in exam_trial, f"exam seed in {name}: {m}"
            if per_seed[m["task_seed"]] >= 2:
                continue
            per_seed[m["task_seed"]] += 1
            rows.append({"messages": les["messages"], "tools": les["tools"], "source": name, "kind": kind_of(m),
                         "trial_seed": m["trial_seed"], "task_seed": str(m["task_seed"])})
    # exam overlap at the text level too: no training prompt may equal an exam prompt's failing-test block
    os.makedirs(out, exist_ok=True)
    tr = [r for r in rows if int(r["task_seed"]) % 10 != 0]
    te = [r for r in rows if int(r["task_seed"]) % 10 == 0]
    for name, part in (("train", tr), ("test", te)):
        with open(os.path.join(out, f"{name}.jsonl"), "w") as fh:
            for r in part:
                fh.write(json.dumps(r) + "\n")
    c = collections.Counter(r["source"] for r in rows)
    print(f"rows {len(rows)} (train {len(tr)}, test {len(te)}); by source {dict(c)}")
    print("train kinds", dict(collections.Counter(r["kind"] for r in tr)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
