"""Collect the summary files of all runs into tables (nothing is re-run).

Writes to --out_dir:
  results_per_run.csv     one row per model x run
  results_by_model.csv    mean / SD / median / min / max over runs, per model
  per_class_by_model.csv  per-category F1 mean / SD over runs, per model
"""
import argparse
import csv
import os
import statistics as st
from collections import defaultdict

from analysis.common import all_runs, model_of, seed_of, summaries

METRICS = ["acc", "weighted_f1", "macro_f1_12", "macro_f1_9", "seen_acc", "seen_macro_f1",
           "unseen_acc", "unseen_macro_f1", "train_seconds", "ms_per_item",
           "total_params", "trainable_params", "lr", "invalid", "best_dev_macro_f1"]
STATS = ["mean", "sd", "median", "min", "max"]


def model_key(row):
    """Run folder without seed; a file with several sections (TF-IDF) adds the section title."""
    key = model_of(row["run_dir"])
    return f"{key} | {row['title']}" if row["n_sections"] > 1 else key


def describe(values):
    values = [v for v in values if v not in ("", None)]
    if not values:
        return dict.fromkeys(STATS, "")
    sd = st.stdev(values) if len(values) > 1 else 0.0
    return {k: round(v, 4) for k, v in zip(STATS, (st.mean(values), sd, st.median(values), min(values), max(values)))}


def collect(runs_dir):
    rows = []
    for run in all_runs(runs_dir):
        found = summaries(runs_dir, run)
        if not found:
            print(f"[no summary] {run}")
        for s in found:
            s.update(model=model_key(s), seed=seed_of(run) or "")
        rows += found
    return rows


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    rows = collect(args.runs_dir)
    categories = list(dict.fromkeys(c for r in rows for c in r["per_class"]))
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"]].append(r)

    write_csv(os.path.join(args.out_dir, "results_per_run.csv"),
              ["model", "run_dir", "seed", "file"] + METRICS + [f"F1:{c}" for c in categories],
              [[r["model"], r["run_dir"], r["seed"], r["file"]] + [r.get(k, "") for k in METRICS]
               + [r["per_class"].get(c, "") for c in categories] for r in rows])
    write_csv(os.path.join(args.out_dir, "results_by_model.csv"),
              ["model", "n_runs"] + [f"{k}_{s}" for k in METRICS for s in STATS],
              [[m, len(rs)] + [v for k in METRICS for v in describe([r.get(k) for r in rs]).values()]
               for m, rs in groups.items()])
    write_csv(os.path.join(args.out_dir, "per_class_by_model.csv"),
              ["model", "n_runs"] + [f"{c}_{s}" for c in categories for s in ("mean", "sd")],
              [[m, len(rs)] + [v for c in categories
                               for v in list(describe([r["per_class"].get(c) for r in rs]).values())[:2]]
               for m, rs in groups.items()])

    print(f"{'model':55s} {'n':>2s} {'acc':>15s} {'MF1(9)':>15s} {'unseen MF1':>10s} {'ms/item':>8s}")
    for m, rs in sorted(groups.items()):
        d = {k: describe([r.get(k) for r in rs]) for k in ("acc", "macro_f1_9", "unseen_macro_f1", "ms_per_item")}
        show = lambda k: f"{d[k]['mean']:.4f}±{d[k]['sd']:.4f}" if d[k]["mean"] != "" else "MISSING"
        print(f"{m[:55]:55s} {len(rs):>2d} {show('acc'):>15s} {show('macro_f1_9'):>15s} "
              f"{d['unseen_macro_f1']['mean'] or 'MISSING':>10} {d['ms_per_item']['median'] or 'MISSING':>8}")
    missing = [(r["run_dir"], k) for r in rows for k in ("acc", "macro_f1_9", "unseen_macro_f1", "ms_per_item")
               if r.get(k, "") == ""]
    for run, k in missing:
        print(f"[missing] {run}: {k}")
    print(f"Wrote results_per_run.csv, results_by_model.csv, per_class_by_model.csv to {args.out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="outputs/experiments")
    ap.add_argument("--out_dir", default="outputs/analysis")
    main(ap.parse_args())