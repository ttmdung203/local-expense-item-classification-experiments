"""Shared by the analysis scripts: run folders, summary parsing, test labels, bootstrap, Holm."""
import glob
import os
import re

import numpy as np

from eicd_common.data import load_categories, load_jsonl

RUN_PATTERNS = ("final_*", "zs_*")
SEED_SUFFIX = re.compile(r"_seed(\d+)$")

# ----------------------------------------------------------------------------- run folders


def model_of(run_dir):
    """Run folder name without its _seedNN suffix."""
    return SEED_SUFFIX.sub("", os.path.basename(run_dir))


def seed_of(run_dir):
    m = SEED_SUFFIX.search(run_dir)
    return int(m.group(1)) if m else None


def all_runs(runs_dir):
    """Names of every final_* and zs_* run folder, sorted."""
    paths = [p for pat in RUN_PATTERNS for p in glob.glob(os.path.join(runs_dir, pat)) if os.path.isdir(p)]
    return sorted(os.path.basename(p) for p in paths)


def runs_of(runs_dir, prefix):
    """Folders of one model: `prefix` and `prefix_seedNN`, ordered by seed (no suffix = seed 42 slot first)."""
    names = [n for n in all_runs(runs_dir) if re.fullmatch(re.escape(prefix) + r"(_seed\d+)?", n)]
    return sorted(names, key=lambda n: seed_of(n) or 0)


def prediction_files(runs_dir, run):
    return sorted(glob.glob(os.path.join(runs_dir, run, "test_predictions*.jsonl")))


def classifier_of(prediction_file):
    """'logreg' for test_predictions_logreg.jsonl (TF-IDF writes one file per classifier), else None."""
    m = re.match(r"test_predictions_(.+)\.jsonl$", os.path.basename(prediction_file))
    return m.group(1) if m else None

# ----------------------------------------------------------------------------- summary files


SECTION_HEADER = re.compile(r"\n?=+\n(.+?)\n=+\n")
CLASS_LINE = re.compile(r"^\s*(.+?)\s+(\d\.\d\d)\s+(\d\.\d\d)\s+(\d\.\d\d)\s+(\d+)\s*$")
FIELDS = {
    "acc": r"accuracy\s*:\s*([\d.]+)",
    "weighted_f1": r"weighted F1\s*:\s*([\d.]+)",
    "macro_f1_12": r"macro F1\s*:\s*([\d.]+)",
    "macro_f1_9": r"macro F1 \(\d+ categories, test support > 0\)\s*:\s*([\d.]+)",
    "train_seconds": r"train_seconds(?:_total)?\s*:\s*([\d.]+)",
    "ms_per_item": r"(?:test_infer_ms_per_item\s*:\s*|ms_per_item[=:]\s*)([\d.]+)",
    "total_params": r"total_params\s*:\s*(\d+)",
    "trainable_params": r"trainable_params\s*:\s*(\d+)",
    "lr": r"\blr\s*:\s*([\d.eE-]+)",
    "invalid": r"INVALID answers.*?:\s*(\d+)",
    "best_dev_macro_f1": r"best_(?:val|dev)_macro_f1\s*:\s*([\d.]+)",
}


def _parse_section(title, text):
    row = {"title": title.strip(), "text": text}
    for key, pattern in FIELDS.items():
        m = re.search(pattern, text)
        if m:
            row[key] = float(m.group(1))
    for tag in ("seen", "unseen"):
        m = re.search(rf"\b{tag}\s*:\s*n=\s*(\d+)\s+acc=([\d.]+)\s+macro\s*F1 \(classes with support, k=\d+\)=([\d.]+)",
                      text)
        if m:
            row[f"{tag}_n"] = int(m.group(1))
            row[f"{tag}_acc"] = float(m.group(2))
            row[f"{tag}_macro_f1"] = float(m.group(3))
    row["per_class"] = {}
    if "[CLASSIFICATION REPORT]" in text:
        for line in text.split("[CLASSIFICATION REPORT]", 1)[1].splitlines():
            if line.strip().startswith(("accuracy", "micro avg")):
                break
            m = CLASS_LINE.match(line)
            if m and m.group(1).strip() not in {"macro avg", "weighted avg"}:
                row["per_class"][m.group(1).strip()] = float(m.group(4))
    return row


def parse_summary(path):
    """One dict per section of a summary*.txt file (TF-IDF files hold one section per classifier)."""
    with open(path, encoding="utf-8") as f:
        text = "\n" + f.read()
    parts = SECTION_HEADER.split(text)
    if len(parts) < 3:
        return [_parse_section(os.path.basename(path), text)]
    return [_parse_section(parts[i], parts[i + 1]) for i in range(1, len(parts) - 1, 2)]


def summaries(runs_dir, run):
    """Parsed sections of every summary file in one run folder, tagged with the folder name."""
    rows = []
    for path in sorted(glob.glob(os.path.join(runs_dir, run, "summary*.txt"))):
        sections = parse_summary(path)
        for s in sections:
            s.update(run_dir=run, file=os.path.basename(path), n_sections=len(sections))
        rows += sections
    return rows

# ----------------------------------------------------------------------------- test labels


class TestSet:
    """Gold labels of the EICD test set as integer codes; code K (= number of categories)
    stands for any answer outside the label set (INVALID)."""

    def __init__(self, data_dir):
        self.records = load_jsonl(os.path.join(data_dir, "test.jsonl"))
        self.categories = load_categories(os.path.join(data_dir, "categories.json"))
        self.K = len(self.categories)
        self.code = {c: i for i, c in enumerate(self.categories)}
        self.y = np.array([self.code[r["category"]] for r in self.records])
        self.N = len(self.y)
        self.support = np.bincount(self.y, minlength=self.K)
        self.eval_classes = np.where(self.support > 0)[0]

    def encode(self, predictions):
        """Prediction codes, or None if the file does not follow the order of test.jsonl."""
        if len(predictions) != self.N or any(p["item_name"] != t["item_name"]
                                             for p, t in zip(predictions, self.records)):
            return None
        return np.array([self.code.get(p["predicted_category"], self.K) for p in predictions])

# ----------------------------------------------------------------------------- statistics


def bootstrap_indices(N, B, seed):
    return np.random.default_rng(seed).integers(0, N, size=(B, N))


def confusion_batch(codes, K1, B):
    """codes: (B, N) ints true*K1 + pred -> (B, K1, K1) confusion matrices (rows = true)."""
    offs = (np.arange(B) * K1 * K1)[:, None]
    return np.bincount((codes + offs).ravel(), minlength=B * K1 * K1).reshape(B, K1, K1)


def metrics_from_cm(cm, eval_classes, n_classes):
    tp = np.einsum("bii->bi", cm)[:, :n_classes].astype(float)
    pred_cnt = cm.sum(axis=1)[:, :n_classes].astype(float)
    true_cnt = cm.sum(axis=2)[:, :n_classes].astype(float)
    denom = pred_cnt + true_cnt
    f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)
    acc = np.einsum("bii->b", cm).astype(float) / cm.sum(axis=(1, 2)).astype(float)
    return {"acc": acc, "macro_f1_9": f1[:, eval_classes].mean(axis=1),
            "weighted_f1": (f1 * true_cnt).sum(axis=1) / true_cnt.sum(axis=1)}


def bootstrap_metrics(test, yhat, idx):
    """Metrics of one prediction vector on each bootstrap resample (rows of idx)."""
    K1 = test.K + 1
    return metrics_from_cm(confusion_batch((test.y * K1 + yhat)[idx], K1, len(idx)), test.eval_classes, test.K)


def two_sided_p(diffs):
    """Bootstrap p-value of a paired difference: twice the share of resamples on the smaller side of 0."""
    return min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))


def holm(pvals):
    """Holm (1979) step-down adjusted p-values, in input order."""
    pvals = np.asarray(pvals, dtype=float)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(np.argsort(pvals, kind="stable")):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj