"""Evaluate all fine-tuning runs with the shared evaluation.evaluate() function of participant 1.

Run from the repository root (evaluation.py must be in the root):
    python frozen_bert/evaluate_runs.py --runs-dir reports/finetune --out reports/final_evaluation

For every run folder <runs-dir>/<tag>/seed_<s>/ (test_proba.npy + metrics.json) it writes
    <out>/<mode>/<tag>/seed_<s>/{metrics.json, classification_report.csv}
and one table <out>/summary.csv with mean and std over seeds.

Two threshold modes are evaluated:
    tuned : per-emotion thresholds tuned on dev, stored in metrics.json of each run
    fixed : one threshold 0.5 for every emotion
The test file is chosen from the tag: tags containing "extended" use data/extended/test.csv,
all others use data/processed/test.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from daniil_part.evaluation import EMOTIONS, evaluate  # noqa: E402

KEYS = ["macro_f1", "micro_f1", "exact_match", *EMOTIONS]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, default=Path("reports/finetune"))
    ap.add_argument("--out", type=Path, default=Path("reports/final_evaluation"))
    ap.add_argument("--processed-test", default="data/processed/test.csv")
    ap.add_argument("--extended-test", default="data/extended/test.csv")
    ap.add_argument("--tags", nargs="*", help="only these run folders (default: all with seed_*/test_proba.npy)")
    args = ap.parse_args()

    tags = args.tags or sorted(p.name for p in args.runs_dir.iterdir()
                               if p.is_dir() and list(p.glob("seed_*/test_proba.npy")))
    rows = []
    for tag in tags:
        test_csv = args.extended_test if "extended" in tag else args.processed_test
        y = pd.read_csv(test_csv, keep_default_na=False)[EMOTIONS].to_numpy()
        for mode in ("tuned", "fixed"):
            per_seed = []
            for seed_dir in sorted((args.runs_dir / tag).glob("seed_*")):
                proba_path, metrics_path = seed_dir / "test_proba.npy", seed_dir / "metrics.json"
                if not proba_path.exists():
                    continue
                proba = np.load(proba_path, allow_pickle=False)
                if mode == "tuned":
                    if not metrics_path.exists():
                        break   # e.g. the baseline export has no stored thresholds
                    import json
                    thr = json.loads(metrics_path.read_text())["thresholds"]
                else:
                    thr = 0.5
                out = args.out / mode / tag / seed_dir.name
                per_seed.append(evaluate(y, proba, thr, out, verbose=False))
            if not per_seed:
                print(f"skip {tag} [{mode}]: no stored thresholds" if mode == "tuned" else f"skip {tag}")
                continue
            row = {"run": tag, "thresholds": mode, "test_file": test_csv, "n_seeds": len(per_seed)}
            for k in KEYS:
                vals = [m[k] for m in per_seed]
                row[f"{k}_mean"], row[f"{k}_std"] = float(np.mean(vals)), float(np.std(vals))
            rows.append(row)

    summary = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "summary.csv", index=False)
    show = summary[["run", "thresholds", "n_seeds", "macro_f1_mean", "macro_f1_std", "micro_f1_mean", "exact_match_mean"]]
    print(show.round(4).to_string(index=False))
    print(f"\nSaved: {args.out}/summary.csv and per-seed metrics.json / classification_report.csv")


if __name__ == "__main__":
    main()
