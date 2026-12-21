"""Character n-gram TF-IDF with logistic regression and a linear SVM. C and class weighting
are chosen on the development split; the selected configuration is refit and scored on test."""
import argparse
import itertools
import json
import os
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

from eicd_common.data import load_categories, load_jsonl, name_set, write_jsonl
from eicd_common.reporting import summary_lines, write_summary

CLASSIFIERS = ["logreg", "linsvc"]
C_GRID = [0.1, 0.3, 1, 3, 10, 30]
CLASS_WEIGHTS = [None, "balanced"]


def build(clf, C, class_weight):
    if clf == "logreg":
        return LogisticRegression(C=C, class_weight=class_weight, max_iter=5000)
    return LinearSVC(C=C, class_weight=class_weight, max_iter=20000)


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    train, dev = load_jsonl(args.train_file), load_jsonl(args.dev_file)
    test = load_jsonl(os.path.join(args.data_dir, "test.jsonl"))
    categories = load_categories(os.path.join(args.data_dir, "categories.json"))
    names = lambda records: [r["item_name"] for r in records]
    labels = lambda records: [r["category"] for r in records]

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, sublinear_tf=True, min_df=1)
    t0 = time.perf_counter()
    X_tr = vec.fit_transform(names(train))
    vec_seconds = time.perf_counter() - t0
    X_dev, X_te = vec.transform(names(dev)), vec.transform(names(test))
    y_tr, y_dev, y_te = labels(train), labels(dev), labels(test)

    sweep = []
    for clf, C, cw in itertools.product(CLASSIFIERS, C_GRID, CLASS_WEIGHTS):
        pred = build(clf, C, cw).fit(X_tr, y_tr).predict(X_dev)
        sweep.append({"model": clf, "C": C, "class_weight": cw,
                      "dev_macro_f1": round(f1_score(y_dev, pred, average="macro", zero_division=0), 4),
                      "dev_acc": round(accuracy_score(y_dev, pred), 4)})
    with open(os.path.join(args.output_dir, "dev_sweep.json"), "w", encoding="utf-8") as f:
        json.dump(sweep, f, indent=2)

    sections = []
    for clf in CLASSIFIERS:
        best = max((s for s in sweep if s["model"] == clf), key=lambda s: (s["dev_macro_f1"], s["dev_acc"]))
        t0 = time.perf_counter()
        model = build(clf, best["C"], best["class_weight"]).fit(X_tr, y_tr)
        train_seconds = vec_seconds + time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = list(model.predict(X_te))
        ms_per_item = 1000 * (time.perf_counter() - t0) / len(test)

        write_jsonl(os.path.join(args.output_dir, f"test_predictions_{clf}.jsonl"),
                    [{"item_name": r["item_name"], "category": r["category"], "predicted_category": p}
                     for r, p in zip(test, pred)])
        config = {"C": best["C"], "class_weight": best["class_weight"], "dev_macro_f1": best["dev_macro_f1"],
                  "dev_acc": best["dev_acc"], "train_file": args.train_file, "dev_file": args.dev_file,
                  "n_features": len(vec.vocabulary_), "total_params": model.coef_.size + model.intercept_.size,
                  "train_seconds": f"{train_seconds:.2f} (TF-IDF fit + final fit, CPU, excludes dev sweep)",
                  "test_infer_ms_per_item": f"{ms_per_item:.4f} (CPU)"}
        sections.append(summary_lines(f"TF-IDF char(2-5) + {clf}", config, categories, y_te, pred,
                                      names(test), name_set(train)))
    write_summary(os.path.join(args.output_dir, "summary_tfidf.txt"), sections)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/eicd/data")
    ap.add_argument("--train_file", default="data/dev_split_s42/train_sub.jsonl")
    ap.add_argument("--dev_file", default="data/dev_split_s42/dev.jsonl")
    ap.add_argument("--output_dir", required=True)
    main(ap.parse_args())