"""Build the Cartographer Repo-Repair Benchmark bundle (the public Kaggle dataset
eslwriter/cartographer-repo-repair-benchmark): 18 dial cells x 20 seeds = 360
Province VI repositories, each exported buggy + reference via `export_repo`.

    python3 scripts/export_benchmark_dataset.py <out_dir>

Deterministic: same seeds -> byte-identical files. Seeds start at 500001 and
advance across the grid; seeds the generator's load-bearing filters reject are
skipped (none were, on 2026-11-09).
"""
import json, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from cartographer.repo.compose import RepoParams, compose  # noqa: E402
from cartographer.repo.export import export_repo  # noqa: E402

GRID_SHAPES = [(1, 1), (4, 1), (4, 2), (8, 2), (8, 3), (12, 3)]
TRAPS = [(False, False), (True, False), (False, True)]
PER_CELL = 20


def main(out: pathlib.Path) -> None:
    index, seed = [], 500000
    for n_modules, bug_distance in GRID_SHAPES:
        for lookalike, clone in TRAPS:
            cfg = dict(n_modules=n_modules,
                       bug_distance=min(bug_distance, n_modules - 1) if n_modules > 1 else 0,
                       lookalike_names=lookalike, clone_trap=clone, hidden_inputs=4, n_statements=18)
            made = 0
            while made < PER_CELL:
                seed += 1
                try:
                    task = compose(RepoParams(**cfg), seed)
                except Exception:
                    continue
                tag = (f"m{cfg['n_modules']}_d{cfg['bug_distance']}_"
                       f"{'L' if lookalike else 'l'}{'C' if clone else 'c'}_s{seed}")
                d = out / "repos" / tag
                export_repo(task, d / "buggy", "buggy")
                export_repo(task, d / "reference", "reference")
                index.append({"id": tag, "seed": seed, **cfg, "entry": f"{task.entry_module}.solve",
                              "files": sorted(task.files), "bug_module": task.bug_module})
                made += 1
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"exported {len(index)} repositories to {out}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
