"""Exact and near-duplicate check: every training/test prompt (the first user message: failing tests + file list)
against every exam prompt (from exam traces). Near = Jaccard similarity of word 5-gram shingles."""
import glob
import json
import sys


def shingles(text, n=5):
    w = text.split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def first_user(msgs):
    return next(m["content"] for m in msgs if m["role"] == "user")


exam = []
for f in glob.glob(sys.argv[1] + "/*.jsonl"):
    for line in open(f):
        exam.append(first_user(json.loads(line)["messages"]))
exam_sh = [shingles(t) for t in exam]
exam_set = set(exam)
worst, exact, n = (0.0, None), 0, 0
for f in sys.argv[2:]:
    for line in open(f):
        r = json.loads(line)
        t = first_user(r["messages"])
        n += 1
        exact += t in exam_set
        s = shingles(t)
        for e in exam_sh:
            j = len(s & e) / len(s | e)
            if j > worst[0]:
                worst = (j, r["trial_seed"])
print(f"exam prompts {len(exam)}, training prompts {n}, exact matches {exact}, max near-dup Jaccard {worst[0]:.3f} (trial_seed {worst[1]})")
