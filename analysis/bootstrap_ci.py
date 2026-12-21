"""Bootstrap 95% CIs of the run-mean metrics of every model, and paired differences
against a reference model (same resamples for all models).

Writes to --out_dir: bootstrap_ci.csv, bootstrap_paired_vs_<reference>.csv
"""
import argparse
import csv
import os

import numpy as np

from analysis.common import (TestSet, all_runs, bootstrap_indices, bootstrap_metrics, classifier_of, model_of,
                             prediction_files, two_sided_p)
from eicd_common.data import load_jsonl

METRICS = ["acc", "macro_f1_9", "weighted_f1"]


def find_models(runs_dir):
    """model -> prediction files; TF-IDF files become 'final_tfidf | <classifier>'."""
    models = {}
    for run in all_runs(runs_dir):
        for path in prediction_files(runs_dir, run):
            clf = classifier_of(path)
            models.setdefault(f"{model_of(run)} | {clf}" if clf else model_of(run), []).append(path)
    return models


def evaluate(test, files, idx):
    """Point estimate and bootstrap distribution of the run-mean, or None if a file is out of order."""
    boot, point = {k: [] for k in METRICS}, {k: [] for k in METRICS}
    full = np.arange(test.N)[None, :]
    for path in files:
        preds = load_jsonl(path)
        yhat = test.encode(preds)
        if yhat is None or any(p["category"] != t["category"] for p, t in zip(preds, test.records)):
            print(f"[SKIP] {path}: order/length does not match test.jsonl")
            return None
        b, p = bootstrap_metrics(test, yhat, idx), bootstrap_metrics(test, yhat, full)
        for k in METRICS:
            boot[k].append(b[k])
            point[k].append(p[k][0])
    return {"n": len(files), "boot": {k: np.mean(v, axis=0) for k, v in boot.items()},
            "point": {k: float(np.mean(v)) for k, v in point.items()}}


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    test = TestSet(args.data_dir)
    idx = bootstrap_indices(test.N, args.B, args.seed)
    results = {}
    for model, files in find_models(args.runs_dir).items():
        r = evaluate(test, files, idx)
        if r:
            results[model] = r

    with open(os.path.join(args.out_dir, "bootstrap_ci.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "n_seeds", "metric", "point", "ci_low", "ci_high"])
        for model, r in sorted(results.items()):
            for k in METRICS:
                lo, hi = np.percentile(r["boot"][k], [2.5, 97.5])
                w.writerow([model, r["n"], k, round(r["point"][k], 4), round(lo, 4), round(hi, 4)])
                print(f"{model[:45]:45s} {r['n']:>2d} {k:12s} {r['point'][k]:7.4f}  [{lo:.4f}, {hi:.4f}]")

    ref = args.reference
    if ref not in results:
        raise SystemExit(f"reference '{ref}' not found; available: {sorted(results)}")
    with open(os.path.join(args.out_dir, f"bootstrap_paired_vs_{ref}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["reference", "other", "metric", "diff_point", "ci_low", "ci_high", "p_two_sided"])
        for model, r in sorted(results.items()):
            if model == ref:
                continue
            for k in ("acc", "macro_f1_9"):
                d = results[ref]["boot"][k] - r["boot"][k]
                lo, hi = np.percentile(d, [2.5, 97.5])
                dp = results[ref]["point"][k] - r["point"][k]
                w.writerow([ref, model, k, round(dp, 4), round(lo, 4), round(hi, 4), round(two_sided_p(d), 4)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/eicd/data")
    ap.add_argument("--runs_dir", default="outputs/experiments")
    ap.add_argument("--out_dir", default="outputs/analysis")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reference", default="final_qwen1.5B")
    main(ap.parse_args())