"""Every number reported in the paper, recomputed from the test predictions (and, for cost and
speed, from the summary files). Writes paper_numbers.txt to --out_dir."""
import argparse
import os
import re
import statistics as st

import numpy as np

from analysis.common import (TestSet, bootstrap_indices, bootstrap_metrics, classifier_of, holm,
                             prediction_files, runs_of, summaries, two_sided_p)
from eicd_common.data import load_jsonl, name_set, norm_name

# (name in the paper, run-folder prefix); runs are prefix or prefix_seedNN
MODELS = [
    ("DistilBERT", "final_distilbert-base-uncased"),
    ("BERT-base", "final_bert-base-uncased"),
    ("PGKD (BERT-base)", "final_pgkd_bert"),
    ("DeBERTa-v3-base", "final_deberta-v3-base"),
    ("DeBERTa-v3-base (cw)", "final_deberta-v3-base_cw"),
    ("Qwen2.5-0.5B LoRA", "final_qwen0.5B"),
    ("Qwen2.5-1.5B LoRA", "final_qwen1.5B"),
    ("Qwen0.5B-Instruct 0-shot", "zs_qwen0.5B_k0"),
    ("Qwen0.5B-Instruct 16-shot", "zs_qwen0.5B_k16"),
    ("Qwen1.5B-Instruct 0-shot", "zs_qwen1.5B_k0"),
    ("Qwen1.5B-Instruct 16-shot", "zs_qwen1.5B_k16"),
    ("Claude 16-shot", "zs_claude_k16"),
]
TFIDF_RUN = "final_tfidf"
REFERENCE = "Qwen2.5-1.5B LoRA"
# comparisons of Table 5; Holm is applied over these, per metric
PAIRED = ["TF-IDF | logreg", "TF-IDF | linsvc", "DistilBERT", "BERT-base", "PGKD (BERT-base)",
          "DeBERTa-v3-base (cw)", "Qwen2.5-0.5B LoRA", "Qwen1.5B-Instruct 16-shot", "Claude 16-shot"]
TFIDF_VS_ENCODERS = (["TF-IDF | logreg", "TF-IDF | linsvc"], ["DistilBERT", "BERT-base", "DeBERTa-v3-base (cw)"])
SPEED_PAIRS = [("Qwen1.5B-Instruct 0-shot", "Qwen2.5-1.5B LoRA"), ("Qwen1.5B-Instruct 16-shot", "Qwen2.5-1.5B LoRA"),
               ("Qwen0.5B-Instruct 0-shot", "Qwen2.5-0.5B LoRA"), ("Qwen0.5B-Instruct 16-shot", "Qwen2.5-0.5B LoRA"),
               ("Claude 16-shot", "Qwen2.5-1.5B LoRA")]
METRIC_KEY = {"acc": "acc", "macro_f1_9": "mf1_9"}


class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, line=""):
        print(line)
        self.lines.append(line)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")


def mean_sd(values, nd=3):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.{nd}f}"
    return f"{st.mean(values):.{nd}f}±{st.stdev(values):.{nd}f}"


def per_class_stats(y, yhat, K):
    tp = np.array([np.sum((y == k) & (yhat == k)) for k in range(K)], float)
    pred = np.array([np.sum(yhat == k) for k in range(K)], float)
    true = np.array([np.sum(y == k) for k in range(K)], float)
    f1 = np.where(pred + true > 0, 2 * tp / np.maximum(pred + true, 1), 0.0)
    precision = np.where(pred > 0, tp / np.maximum(pred, 1), 0.0)
    recall = np.where(true > 0, tp / np.maximum(true, 1), 0.0)
    return f1, precision, recall, true


def point_metrics(test, yhat, seen):
    y, K = test.y, test.K
    f1, _, _, true = per_class_stats(y, yhat, K)
    m = {"acc": float(np.mean(y == yhat)), "wf1": float((f1 * true).sum() / true.sum()),
         "mf1_9": float(f1[test.eval_classes].mean()), "mf1_12": float(f1.mean()), "f1": f1}
    for tag, mask in (("seen", seen), ("unseen", ~seen)):
        f1s, _, _, trues = per_class_stats(y[mask], yhat[mask], K)
        m[f"{tag}_acc"] = float(np.mean(y[mask] == yhat[mask]))
        m[f"{tag}_mf1"] = float(f1s[trues > 0].mean())
    return m


class Results:
    """Per model: point metrics of each run, its predictions, the bootstrap of the run-mean,
    and the parsed summary sections."""

    def __init__(self, args, test, seen, out):
        self.test, self.seen, self.out = test, seen, out
        self.idx = bootstrap_indices(test.N, args.B, args.seed)
        self.models = {}
        for name, prefix in MODELS:
            runs = runs_of(args.runs_dir, prefix)
            files = [os.path.join(args.runs_dir, r, "test_predictions.jsonl") for r in runs]
            files = [f for f in files if os.path.exists(f)]
            if files:
                self.add(name, files, summaries_of=[s for r in runs for s in summaries(args.runs_dir, r)])
            else:
                out(f"[missing] {name}: no {prefix}*/test_predictions.jsonl")
        self.tfidf = []
        for path in prediction_files(args.runs_dir, TFIDF_RUN):
            name = f"TF-IDF | {classifier_of(path)}"
            self.tfidf.append(name)
            self.add(name, [path], summaries_of=[])
        self.tfidf_summaries = summaries(args.runs_dir, TFIDF_RUN)
        chosen = [n for n in self.tfidf if args.tfidf_clf.lower() in n.lower()]
        self.tfidf_main = chosen[0] if chosen else (self.tfidf[0] if self.tfidf else None)
        out(f"TF-IDF classifiers found: {self.tfidf}; used in paired table: {self.tfidf_main}")
        self.order = [n for n in self.tfidf + [n for n, _ in MODELS] if n in self.models]

    def add(self, name, files, summaries_of):
        runs, yhats, boot = [], [], {"acc": [], "macro_f1_9": [], "weighted_f1": []}
        for path in files:
            yhat = self.test.encode(load_jsonl(path))
            if yhat is None:
                self.out(f"[SKIP] {path}: order/length does not match test.jsonl")
                continue
            m = point_metrics(self.test, yhat, self.seen)
            clf = classifier_of(path)
            own = [s for s in summaries(os.path.dirname(path), "") if not clf or clf in s["title"]]
            m["summ_unseen_mf1"] = own[0].get("unseen_macro_f1") if own else None
            m["summ_seen_n"] = own[0].get("seen_n") if own else None
            m["file"] = path
            runs.append(m)
            yhats.append(yhat)
            b = bootstrap_metrics(self.test, yhat, self.idx)
            for k in boot:
                boot[k].append(b[k])
        if runs:
            self.models[name] = {"runs": runs, "yhats": yhats, "summ": summaries_of,
                                 "boot": {k: np.mean(v, axis=0) for k, v in boot.items()}}

    def __contains__(self, name):
        return name in self.models

    def col(self, name, key):
        return [m[key] for m in self.models[name]["runs"]]

    def mean(self, name, key):
        return st.mean(self.col(name, key)) if name in self.models else float("nan")

    def ci(self, name, metric):
        return np.percentile(self.models[name]["boot"][metric], [2.5, 97.5])

    def paired(self, a, b, metric):
        """a minus b: point difference of run-means, bootstrap 95% CI and two-sided p."""
        d = self.models[a]["boot"][metric] - self.models[b]["boot"][metric]
        lo, hi = np.percentile(d, [2.5, 97.5])
        key = METRIC_KEY[metric]
        return self.mean(a, key) - self.mean(b, key), lo, hi, two_sided_p(d)

    def summary_values(self, name, key):
        return [s[key] for s in self.models[name]["summ"] if key in s] if name in self.models else []


# ----------------------------------------------------------------------------- sections

def main_results(r, out):
    out("\n[1] table_main_results  (mean±SD over runs; CI = bootstrap 95% CI of Macro-F1(9) run-mean)")
    out(f"{'model':28s} {'n':>2s} {'Accuracy':>13s} {'Weighted F1':>13s} {'Macro-F1(9)':>13s} {'95% CI':>16s} "
        f"{'Macro-F1(12)':>13s}")
    for n in r.order:
        lo, hi = r.ci(n, "macro_f1_9")
        out(f"{n[:28]:28s} {len(r.col(n, 'acc')):>2d} {mean_sd(r.col(n, 'acc')):>13s} "
            f"{mean_sd(r.col(n, 'wf1')):>13s} {mean_sd(r.col(n, 'mf1_9')):>13s} {f'[{lo:.3f}, {hi:.3f}]':>16s} "
            f"{mean_sd(r.col(n, 'mf1_12')):>13s}")
    out("  accuracy CI:")
    for n in r.order:
        lo, hi = r.ci(n, "acc")
        out(f"    {n[:28]:28s} [{lo:.3f}, {hi:.3f}]")


def paired_table(r, out, pairs, title):
    """Paired bootstrap of each (a, b) in pairs, Holm-adjusted over the pairs, per metric."""
    out(title)
    for metric, label in (("acc", "Accuracy"), ("macro_f1_9", "Macro-F1(9)")):
        rows = [(a, b) + r.paired(a, b, metric) for a, b in pairs]
        out(f"  {label}")
        out(f"    {'model':28s} {'compared with':26s} {'Delta':>7s} {'95% CI':>18s} {'p_raw':>7s} {'p_Holm':>7s}")
        for (a, b, dp, lo, hi, p), ph in zip(rows, holm([row[5] for row in rows])):
            out(f"    {a[:28]:28s} {b[:26]:26s} {dp:+.3f} {f'[{lo:+.3f}, {hi:+.3f}]':>18s} {p:7.4f} {ph:7.4f}")


def comparisons(r, out, B):
    if REFERENCE in r:
        pairs = [(REFERENCE, c) for c in PAIRED if c in r]
        paired_table(r, out, pairs, f"\n[2] table_paired_bootstrap  (Delta = first minus second; B={B}; "
                                    f"Holm over m={len(pairs)} per metric; p = 0 means p < 1/B = {1 / B:.4f})")
        for prompt, lora in (("Qwen1.5B-Instruct 0-shot", REFERENCE), ("Qwen0.5B-Instruct 0-shot", "Qwen2.5-0.5B LoRA")):
            if prompt in r:
                dp, lo, hi, p = r.paired(lora, prompt, "macro_f1_9")
                out(f"  extra: {lora} minus {prompt}, Macro-F1(9): {dp:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.4f}")

    if "PGKD (BERT-base)" in r and "BERT-base" in r:
        out("\n[3] PGKD minus BERT-base (paired bootstrap, raw p, not Holm-adjusted)")
        for metric in ("acc", "macro_f1_9"):
            dp, lo, hi, p = r.paired("PGKD (BERT-base)", "BERT-base", metric)
            out(f"  {metric:12s} {dp:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.4f}")

    tf, enc = ([n for n in group if n in r] for group in TFIDF_VS_ENCODERS)
    if tf and enc:
        pairs = [(t, e) for t in tf for e in enc]
        paired_table(r, out, pairs, f"\n[3b] TF-IDF minus fine-tuned encoder (paired bootstrap; "
                                    f"Holm over m={len(pairs)} per metric)")


def seen_unseen(r, out):
    out("\n[4] table_seen_unseen  (mean over runs from predictions; last two columns = summary files, cross-check)")
    out(f"{'model':28s} {'seen acc':>9s} {'seen MF1':>9s} {'unseen acc':>11s} {'unseen MF1':>11s} "
        f"{'gap MF1':>8s} {'summ unseenMF1':>15s} {'summ seen n':>12s}")
    for n in r.order:
        sa, sf, ua, uf = (st.mean(r.col(n, k)) for k in ("seen_acc", "seen_mf1", "unseen_acc", "unseen_mf1"))
        su = [v for v in r.col(n, "summ_unseen_mf1") if v is not None]
        sn = sorted({v for v in r.col(n, "summ_seen_n") if v is not None})
        out(f"{n[:28]:28s} {sa:9.3f} {sf:9.3f} {ua:11.3f} {uf:11.3f} {sf - uf:8.3f} "
            f"{(f'{st.mean(su):.3f}' if su else '-'):>15s} {'/'.join(map(str, sn)) or '-':>12s}")


def per_category(r, out):
    t = r.test
    classes = list(t.eval_classes)
    out("\n[5] table_per_category_f1  (mean F1 over runs, categories with test support)")
    out(f"{'model':28s} " + " ".join(f"{t.categories[i][:10]:>10s}" for i in classes))
    out(f"{'(test support)':28s} " + " ".join(f"{t.support[i]:>10d}" for i in classes))
    for n in r.order:
        f1 = np.mean(r.col(n, "f1"), axis=0)
        out(f"{n[:28]:28s} " + " ".join(f"{f1[i]:>10.2f}" for i in classes))
    for n in r.order:
        f1 = np.array(r.col(n, "f1"))
        if len(f1) > 1:
            out(f"  SD {n[:24]:24s} " + " ".join(f"{s:.2f}" for s in f1.std(axis=0, ddof=1)[classes]))


def per_run(r, out, runs_dir):
    out("\n[6] Appendix B: per-run results")
    out(f"{'model':28s} {'run':34s} {'acc':>6s} {'wF1':>6s} {'MF1(9)':>7s} {'MF1(12)':>8s} {'unseenMF1':>10s}")
    for n in r.order:
        for m in r.models[n]["runs"]:
            run = os.path.relpath(os.path.dirname(m["file"]), runs_dir)
            out(f"{n[:28]:28s} {run[:34]:34s} {m['acc']:6.3f} {m['wf1']:6.3f} "
                f"{m['mf1_9']:7.3f} {m['mf1_12']:8.3f} {m['unseen_mf1']:10.3f}")
        v = r.col(n, "mf1_9")
        if len(v) > 1:
            out(f"{'':28s} {'range Macro-F1(9)':34s} {min(v):.3f} to {max(v):.3f}")


def cost_speed(r, out):
    out("\n[7] Params, training time, latency (from summary files; median over runs)")
    out(f"{'model':28s} {'total params':>14s} {'trainable':>12s} {'train h (med)':>14s} {'ms/item med':>12s} "
        f"{'ms/item min-max':>18s}")
    latency = {}
    for n in (name for name, _ in MODELS if name in r):
        tp, tr, ts, mi = (r.summary_values(n, k) for k in ("total_params", "trainable_params", "train_seconds",
                                                           "ms_per_item"))
        latency[n] = (st.median(mi), min(mi), max(mi)) if mi else None
        out(f"{n[:28]:28s} {f'{int(tp[0]):,}' if tp else '-':>14s} {f'{int(tr[0]):,}' if tr else '-':>12s} "
            f"{f'{st.median(ts) / 3600:.2f}' if ts else '-':>14s} {f'{st.median(mi):.3f}' if mi else '-':>12s} "
            f"{f'{min(mi):.1f}-{max(mi):.1f}' if mi else '-':>18s}")
    for s in r.tfidf_summaries:
        out(f"  TF-IDF section '{s['title'][:40]}': ms/item={s.get('ms_per_item', '-')} "
            f"train_s={s.get('train_seconds', '-')}")
    out("  Speed ratios (prompting ms/item divided by LoRA ms/item, same model size):")
    for prompt, lora in SPEED_PAIRS:
        if latency.get(prompt) and latency.get(lora):
            p, l = latency[prompt], latency[lora]
            out(f"    {prompt:28s} / {lora:18s}: median {p[0] / l[0]:6.1f}x   "
                f"(range over runs {p[1] / l[2]:.1f}x to {p[2] / l[1]:.1f}x)")


def prompting_extras(r, out):
    t = r.test
    out("\n[8] Prompting extras")
    for n in (name for name, _ in MODELS if name.startswith(("Qwen0.5B-I", "Qwen1.5B-I", "Claude"))):
        if n in r:
            invalid = [int(np.sum(yhat == t.K)) for yhat in r.models[n]["yhats"]]
            out(f"  answers outside label set, {n:28s}: per run {invalid}, mean {st.mean(invalid):.1f}")
    if "Claude 16-shot" not in r:
        return
    other = [i for i, c in enumerate(t.categories) if norm_name(c) == "other"]
    if other:
        o = other[0]
        stats = []
        for yhat in r.models["Claude 16-shot"]["yhats"]:
            _, precision, recall, _ = per_class_stats(t.y, yhat, t.K)
            stats.append((precision[o], recall[o], int(np.sum(yhat == o))))
        out("  Claude, category Other: precision / recall / #predicted per run: "
            + "; ".join(f"{p:.2f}/{rc:.2f}/{c}" for p, rc, c in stats))
        out(f"    mean precision {st.mean(x[0] for x in stats):.2f}, mean recall {st.mean(x[1] for x in stats):.2f}, "
            f"test support {t.support[o]}")


def pgkd_appendix(r, out, runs_dir):
    out("\n[9] Appendix D: PGKD per seed")
    test_names = name_set(r.test.records)
    pgkd = {m["file"]: m for m in r.models.get("PGKD (BERT-base)", {"runs": []})["runs"]}
    for run in runs_of(runs_dir, "final_pgkd_bert"):
        sections = summaries(runs_dir, run)
        dev = sections[0].get("best_dev_macro_f1", "-") if sections else "-"
        step = re.search(r"best_step\s*:\s*(\d+)", sections[0]["text"]) if sections else None
        synthetic = os.path.join(runs_dir, run, "synthetic_samples.jsonl")
        if os.path.exists(synthetic):
            rows = load_jsonl(synthetic)
            syn = f"synthetic rows {len(rows)}, overlap with test names {len(name_set(rows) & test_names)}"
        else:
            syn = "no synthetic_samples.jsonl"
        m = pgkd.get(os.path.join(runs_dir, run, "test_predictions.jsonl"))
        test_mf1 = f"{m['mf1_9']:.3f}" if m else "-"
        out(f"  {run}: best KD step {step.group(1) if step else '-'}; best dev Macro-F1 {dev}; test Macro-F1(9) {test_mf1}; {syn}")


def quoted_numbers(r, out):
    out("\n[10] Numbers quoted in the text")
    q, b = REFERENCE, "BERT-base"
    out(f"  {q} Macro-F1(9) = {r.mean(q, 'mf1_9'):.4f} +- {st.stdev(r.col(q, 'mf1_9')):.4f}; "
        f"accuracy = {r.mean(q, 'acc'):.4f} +- {st.stdev(r.col(q, 'acc')):.4f}")
    out(f"  Macro-F1(12): {q} {r.mean(q, 'mf1_12'):.4f}, {b} {r.mean(b, 'mf1_12'):.4f}, "
        f"difference {r.mean(q, 'mf1_12') - r.mean(b, 'mf1_12'):.3f}")
    out(f"  vs published BERT-base 0.243: {q} {r.mean(q, 'mf1_12') - 0.243:+.3f}, "
        f"{b} {r.mean(b, 'mf1_12') - 0.243:+.3f}")
    if r.tfidf_main:
        out(f"  {q} minus {r.tfidf_main}, Macro-F1(9): {r.mean(q, 'mf1_9') - r.mean(r.tfidf_main, 'mf1_9'):.3f}")
    encoders = [n for n in ("DistilBERT", "BERT-base", "DeBERTa-v3-base (cw)", "PGKD (BERT-base)") if n in r]
    out("  unseen Macro-F1 of the encoders: " + ", ".join(f"{n} {r.mean(n, 'unseen_mf1'):.3f}" for n in encoders))


def main(args):
    out = Report()
    test = TestSet(args.data_dir)
    train = load_jsonl(args.train_file)
    out(f"seen reference: {args.train_file} ({len(train)} rows, the training subset)")
    train_names = name_set(train)
    seen = np.array([norm_name(t["item_name"]) in train_names for t in test.records])
    out("\n[0] DATA CHECK")
    out(f"test N = {test.N}; categories K = {test.K}; with test support = {len(test.eval_classes)}")
    out(f"seen = {seen.sum()} ({seen.mean() * 100:.1f}%), unseen = {(~seen).sum()} ({(~seen).mean() * 100:.1f}%)"
        "   <- paper: 362 (13.8%) / 2,260 (86.2%)")

    r = Results(args, test, seen, out)
    main_results(r, out)
    comparisons(r, out, args.B)
    seen_unseen(r, out)
    per_category(r, out)
    per_run(r, out, args.runs_dir)
    cost_speed(r, out)
    prompting_extras(r, out)
    pgkd_appendix(r, out, args.runs_dir)
    quoted_numbers(r, out)

    os.makedirs(args.out_dir, exist_ok=True)
    out.save(os.path.join(args.out_dir, "paper_numbers.txt"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/eicd/data")
    ap.add_argument("--train_file", default="data/dev_split_s42/train_sub.jsonl",
                    help="training subset that defines seen test items")
    ap.add_argument("--runs_dir", default="outputs/experiments")
    ap.add_argument("--out_dir", default="outputs/analysis")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tfidf_clf", default="log", help="substring of the TF-IDF classifier used in Table 5")
    main(ap.parse_args())