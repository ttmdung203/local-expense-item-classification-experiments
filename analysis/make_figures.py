"""Figures of the paper and the helper tables used to check them.

Reads results_by_model.csv, bootstrap_ci.csv and bootstrap_paired_vs_<ref>.csv from
--analysis_dir (written by collect_results.py and bootstrap_ci.py) and the test predictions
from --runs_dir. Writes PNG/PDF figures and CSV/Markdown tables to --outdir."""
import argparse
import csv
import math
import os
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.common import holm, runs_of  # noqa: E402
from eicd_common.data import load_categories, load_jsonl, name_set, norm_name  # noqa: E402

TFIDF_LOGREG = "final_tfidf | TF-IDF char(2-5) + logreg"
TFIDF_LINSVC = "final_tfidf | TF-IDF char(2-5) + linsvc"
# configurations reported in the paper, in table order: trained on EICD, then prompted
DISPLAY = {
    TFIDF_LOGREG: "TF-IDF + LogReg",
    TFIDF_LINSVC: "TF-IDF + LinearSVM",
    "final_distilbert-base-uncased": "DistilBERT",
    "final_bert-base-uncased": "BERT-base",
    "final_deberta-v3-base_cw": "DeBERTa-v3-base (class weights)",
    "final_pgkd_bert": "BERT-base + PGKD",
    "final_qwen0.5B": "Qwen2.5-0.5B + LoRA",
    "final_qwen1.5B": "Qwen2.5-1.5B + LoRA",
    "zs_qwen0.5B_k0": "Qwen2.5-0.5B-Instruct, zero-shot",
    "zs_qwen0.5B_k16": "Qwen2.5-0.5B-Instruct, 16-shot",
    "zs_qwen1.5B_k0": "Qwen2.5-1.5B-Instruct, zero-shot",
    "zs_qwen1.5B_k16": "Qwen2.5-1.5B-Instruct, 16-shot",
    "zs_claude_k16": "Claude, 16-shot",
}
PAPER_MODELS = list(DISPLAY)
# the nine comparisons of Table 5
FOREST_MODELS = [TFIDF_LOGREG, TFIDF_LINSVC, "final_distilbert-base-uncased", "final_bert-base-uncased",
                 "final_deberta-v3-base_cw", "final_pgkd_bert", "final_qwen0.5B", "zs_qwen1.5B_k16", "zs_claude_k16"]

SHORT_CAT = {
    "Food and beverage": "F&B", "Groceries": "Groceries", "Transportation": "Transport",
    "Shopping": "Shopping", "Entertainment": "Entertain.",
    "Health, Wellness and Personal Care": "Health", "Housing": "Housing",
    "Utilities": "Utilities", "Education": "Education", "Travel": "Travel",
    "Financial": "Financial", "Other": "Other",
}
GROUP_STYLE = {
    "Lexical": "tab:gray", "Encoder": "tab:blue", "LLM + LoRA": "tab:red",
    "LLM, prompted (local)": "tab:orange", "Commercial LLM, prompted": "tab:purple",
}
# parameter counts of the prompted local models (their summaries do not record them)
KNOWN_PARAMS = {"zs_qwen0.5B": 494e6, "zs_qwen1.5B": 1.54e9}
# fig_pareto label offsets (points) and alignment
LABEL_POS = {
    TFIDF_LOGREG: (7, 4, "left"), TFIDF_LINSVC: (7, -4, "left"),
    "final_distilbert-base-uncased": (-8, 0, "right"), "final_bert-base-uncased": (0, -14, "center"),
    "final_deberta-v3-base_cw": (8, -2, "left"), "final_pgkd_bert": (8, 5, "left"),
    "final_qwen0.5B": (8, -4, "left"), "final_qwen1.5B": (-8, 4, "right"),
    "zs_qwen0.5B_k0": (-8, -6, "right"), "zs_qwen0.5B_k16": (8, 4, "left"),
    "zs_qwen1.5B_k0": (-8, -6, "right"), "zs_qwen1.5B_k16": (8, 5, "left"),
    "zs_claude_k16": (-10, 0, "right"),
}
# forest plot colour by the 95% CI of ref − model: above 0, below 0, crossing 0
FOREST_POS, FOREST_NEG, FOREST_NS = "#1f5fa8", "#d0661c", "#888888"


def group_of(model):
    if "tfidf" in model:
        return "Lexical"
    if model.startswith("zs_claude"):
        return "Commercial LLM, prompted"
    if model.startswith("zs_"):
        return "LLM, prompted (local)"
    if "qwen" in model:
        return "LLM + LoRA"
    return "Encoder"


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def read_csv(path):
    if not os.path.exists(path):
        print(f"[missing] {path}")
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def paper_models(available):
    return [m for m in PAPER_MODELS if m in available]


def save(fig, outdir, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"), dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    print(f"wrote {name}.png / .pdf")


def write_table(rows, header, outdir, name):
    with open(os.path.join(outdir, f"{name}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    with open(os.path.join(outdir, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(x) for x in r) + " |\n")
    print(f"wrote {name}.csv / .md")


def mean_sd(mean, sd, n):
    if mean is None:
        return ""
    return f"{mean:.4f}" if (n is None or n <= 1 or sd in (None, 0)) else f"{mean:.4f} ± {sd:.4f}"


def fmt_p(p, floor=0.01):
    return f"<{floor:g}" if p < floor else f"{p:.3f}"


class Inputs:
    """CSV outputs of collect_results.py and bootstrap_ci.py, keyed by the collect_results model
    name (bootstrap_ci names TF-IDF rows 'final_tfidf | logreg'; they are mapped to the full title)."""

    def __init__(self, analysis_dir, ref):
        self.by_model = {r["model"]: r for r in read_csv(os.path.join(analysis_dir, "results_by_model.csv"))}
        self.ci = {(self.key(r["model"]), r["metric"]): (fnum(r["ci_low"]), fnum(r["ci_high"]))
                   for r in read_csv(os.path.join(analysis_dir, "bootstrap_ci.csv"))}
        self.paired = {(self.key(r["other"]), r["metric"]): tuple(fnum(r[k]) for k in
                                                                  ("diff_point", "ci_low", "ci_high", "p_two_sided"))
                       for r in read_csv(os.path.join(analysis_dir, f"bootstrap_paired_vs_{ref}.csv"))}

    def key(self, model):
        if model.startswith("final_tfidf | "):
            clf = model.split("| ")[1]
            return next((m for m in self.by_model if m.startswith("final_tfidf") and m.endswith(clf)), model)
        return model

    def value(self, model, column):
        return fnum(self.by_model.get(model, {}).get(column))


# ----------------------------------------------------------------------------- figures

def fig_pareto(inp, outdir):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    used_groups, points = set(), []
    for m in paper_models(inp.by_model):
        x, y = inp.value(m, "ms_per_item_median"), inp.value(m, "macro_f1_9_mean")
        if x is None or y is None or x <= 0:
            continue
        g = group_of(m)
        color = GROUP_STYLE[g]
        params = inp.value(m, "total_params_mean") or KNOWN_PARAMS.get(m.split("_k")[0])
        size = 160 if params is None else 20 + 25 * max(0.0, math.log10(params) - 5)
        lo, hi = inp.ci.get((m, "macro_f1_9"), (None, None))
        if lo is not None:
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=color, alpha=0.5, lw=1)
        points.append((x, y))
        ax.scatter(x, y, s=size, marker="o", color=color, edgecolor="black", linewidth=0.5,
                   label=g if g not in used_groups else None, zorder=3)
        used_groups.add(g)
        dx, dy, ha = LABEL_POS.get(m, (6, 3, "left"))
        ax.annotate(DISPLAY[m], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=9, ha=ha, va="center")
    front, best = [], -1.0  # models for which no other model is both faster and better
    for x, y in sorted(points):
        if y > best:
            front.append((x, y))
            best = y
    if len(front) > 1:
        fx, fy = zip(*front)
        ax.step(fx, fy, where="post", color="0.4", ls="--", lw=1, zorder=1, label="Pareto front")
    ax.set_xscale("log")
    ax.set_xlabel("Latency (ms per item)", fontsize=11)
    ax.set_ylabel("Macro-F1(9)", fontsize=11)
    ax.tick_params(labelsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.set_xlim(right=ax.get_xlim()[1] * 30)
    leg = ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
    for h in leg.legend_handles:
        if hasattr(h, "set_sizes"):
            h.set_sizes([50])
    save(fig, outdir, "fig_pareto")


def fig_seen_unseen(inp, outdir):
    models = [m for m in paper_models(inp.by_model) if inp.value(m, "seen_macro_f1_mean") is not None]
    if not models:
        return
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(max(7, 0.7 * len(models)), 4.5))
    ax.bar(x - 0.2, [inp.value(m, "seen_macro_f1_mean") for m in models], 0.4, label="Seen", color="#9ecae1")
    ax.bar(x + 0.2, [inp.value(m, "unseen_macro_f1_mean") for m in models], 0.4, label="Unseen", color="#1f5fa8")
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[m] for m in models], rotation=45, ha="right", fontsize=10)
    ax.set_ylabel("Macro-F1", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    save(fig, outdir, "fig_seen_unseen")


def per_category_f1(runs_dir, gold, eval_cats):
    """Mean per-category F1 over runs, from the predictions (unrounded, as in paper_numbers.py)."""
    result = {}
    for m in PAPER_MODELS:
        if m.startswith("final_tfidf | "):
            files = [os.path.join(runs_dir, "final_tfidf", f"test_predictions_{m.rsplit(' + ', 1)[1]}.jsonl")]
        else:
            files = [os.path.join(runs_dir, r, "test_predictions.jsonl") for r in runs_of(runs_dir, m)]
        files = [f for f in files if os.path.exists(f)]
        if not files:
            continue
        f1s = defaultdict(list)
        for f in files:
            pred = [r["predicted_category"] for r in load_jsonl(f)]
            for c in eval_cats:
                tp = sum(g == c and p == c for g, p in zip(gold, pred))
                n = sum(g == c for g in gold) + sum(p == c for p in pred)
                f1s[c].append(2 * tp / n if n else 0.0)
        result[m] = {c: float(np.mean(v)) for c, v in f1s.items()}
    return result


def fig_heatmap(per_class, cats, support, outdir):
    models = paper_models(per_class)
    data = np.array([[per_class[m].get(c, np.nan) for c in cats] for m in models])
    fig, ax = plt.subplots(figsize=(1.05 * len(cats) + 4, 0.55 * len(models) + 1.6))
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(models)):
        for j in range(len(cats)):
            if not np.isnan(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=10,
                        color="white" if data[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([f"{SHORT_CAT.get(c, c)}\n(n = {support[c]:,})" for c in cats], rotation=0, ha="center",
                       fontsize=9)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([DISPLAY[m] for m in models], fontsize=10)
    for t, m in zip(ax.get_yticklabels(), models):
        if m == "final_qwen1.5B":
            t.set_fontweight("bold")
    n_trained = sum(1 for m in models if not m.startswith("zs_"))
    if 0 < n_trained < len(models):
        ax.axhline(n_trained - 0.5, color="black", lw=1.5)
    fig.colorbar(im, ax=ax).ax.tick_params(labelsize=10)
    save(fig, outdir, "fig_per_class_heatmap")


def fig_confusion(runs_dir, model, categories, eval_cats, outdir):
    """Row-normalised confusion matrix summed over the runs of one model, plus its most frequent errors."""
    files = [os.path.join(runs_dir, r, "test_predictions.jsonl") for r in runs_of(runs_dir, model)]
    files = [f for f in files if os.path.exists(f)]
    if not files:
        print(f"[skip confusion] no predictions for {model}")
        return
    counts = Counter()
    for f in files:
        counts.update((r["category"], r["predicted_category"]) for r in load_jsonl(f))
    pred_cats = [c for c in categories if any(counts[(t, c)] for t in eval_cats)]
    pred_cats += sorted({p for (_, p) in counts if p not in categories})
    mat = np.array([[counts[(t, p)] for p in pred_cats] for t in eval_cats], dtype=float)
    norm = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(0.8 * len(pred_cats) + 2.5, 0.7 * len(eval_cats) + 1.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(eval_cats)):
        for j in range(len(pred_cats)):
            if norm[i, j] >= 0.005:
                ax.text(j, i, f"{100 * norm[i, j]:.0f}", ha="center", va="center", fontsize=10,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(pred_cats)))
    ax.set_xticklabels([SHORT_CAT.get(c, c) for c in pred_cats], rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(eval_cats)))
    ax.set_yticklabels([SHORT_CAT.get(c, c) for c in eval_cats], fontsize=10)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Gold", fontsize=11)
    cb = fig.colorbar(im, ax=ax)
    cb.ax.tick_params(labelsize=10)
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    cb.set_ticklabels(["0", "25", "50", "75", "100"])
    save(fig, outdir, f"fig_confusion_{model}")
    errors = Counter({k: v for k, v in counts.items() if k[0] != k[1]})
    write_table([[t, p, n] for (t, p), n in errors.most_common(30)],
                ["gold", "predicted", f"count (sum over {len(files)} runs)"], outdir, f"confusion_pairs_{model}")


def fig_forest(inp, ref, outdir):
    """Paired differences (ref − model) with 95% CIs; also written as tableA_paired_bootstrap."""
    metrics = {k for (_, k) in inp.paired}
    panels = [("macro_f1_9", "Δ Macro-F1(9)")] + ([("acc", "Δ Accuracy")] if "acc" in metrics else [])
    models = [m for m in FOREST_MODELS if (m, "macro_f1_9") in inp.paired]
    if not models:
        print("[skip forest] no paired results")
        return
    y = np.arange(len(models))[::-1]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels) + 1.6, 0.42 * len(models) + 1.2),
                             sharey=True)
    axes = np.atleast_1d(axes)
    table = {m: [DISPLAY[m]] for m in models}
    for ax, (metric, title) in zip(axes, panels):
        res = {m: inp.paired[(m, metric)] for m in models if (m, metric) in inp.paired}
        p_adj = dict(zip(res, holm([v[3] for v in res.values()])))
        for yi, m in zip(y, models):
            if m not in res:
                table[m] += ["", ""]
                continue
            d, lo, hi, _ = res[m]
            color = FOREST_POS if lo > 0 else FOREST_NEG if hi < 0 else FOREST_NS
            ax.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="none", ecolor=color, lw=1.5, capsize=3)
            ax.scatter(d, yi, marker="o", s=36, color=color, zorder=3)
            table[m] += [f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]", fmt_p(p_adj[m])]
        ax.axvline(0, color="black", lw=0.8, ls="--")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", alpha=0.3)
        ax.tick_params(axis="x", labelsize=10)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([DISPLAY[m] for m in models], fontsize=10)
    fig.tight_layout()
    save(fig, outdir, "fig_forest_paired")
    header = ["Compared with"] + [h for _, title in panels for h in (f"{title} [95% CI]", "p (Holm)")]
    write_table([table[m] for m in models], header, outdir, "tableA_paired_bootstrap")


# ----------------------------------------------------------------------------- tables

def params_label(inp, m):
    p = inp.value(m, "total_params_mean")
    if not p and m == "final_pgkd_bert":  # the PGKD student is BERT-base
        p = inp.value("final_bert-base-uncased", "total_params_mean")
    if not p:
        return "n/a (proprietary)" if "claude" in m else ""
    return f"{p / 1e6:.2f}M weights" if "tfidf" in m else f"{p / 1e6:.0f}M"


def table_main(inp, ref, outdir):
    rows = []
    for m in paper_models(inp.by_model):
        if m.startswith("zs_") and m != "zs_claude_k16":
            continue
        n = int(inp.value(m, "n_runs") or 1)
        lo, hi = inp.ci.get((m, "macro_f1_9"), (None, None))
        d = inp.paired.get((m, "macro_f1_9"))
        unseen, ms = inp.value(m, "unseen_macro_f1_mean"), inp.value(m, "ms_per_item_median")
        rows.append([
            DISPLAY[m], n,
            mean_sd(inp.value(m, "acc_mean"), inp.value(m, "acc_sd"), n),
            mean_sd(inp.value(m, "weighted_f1_mean"), inp.value(m, "weighted_f1_sd"), n),
            mean_sd(inp.value(m, "macro_f1_9_mean"), inp.value(m, "macro_f1_9_sd"), n),
            f"[{lo:.4f}, {hi:.4f}]" if lo is not None else "",
            (f"{-d[0]:+.4f} [{-d[2]:+.4f}, {-d[1]:+.4f}], {'p<0.001' if d[3] == 0 else f'p={d[3]:.3f}'}"
             if d else ("reference" if m == ref else "")),
            f"{unseen:.4f}" if unseen is not None else "",
            f"{ms:.3f}" if ms is not None else "",
            params_label(inp, m),
        ])
    write_table(rows, ["Model", "Runs", "Accuracy", "Weighted-F1", "Macro-F1(9)", "Macro-F1 95% CI",
                       f"Δ Macro-F1 vs {DISPLAY[ref]} (other − ref) [95% CI]", "Unseen Macro-F1", "ms/item",
                       "Params"], outdir, "table3_main")


def table_prompt(inp, outdir):
    rows = []
    for m in paper_models(inp.by_model):
        if not m.startswith(("zs_", "final_qwen")):
            continue
        invalid = inp.by_model[m].get("invalid_mean")
        rows.append([DISPLAY[m], "none (prompt)" if m.startswith("zs_") else "LoRA on EICD",
                     f"{inp.value(m, 'macro_f1_9_mean'):.4f}", f"{inp.value(m, 'acc_mean'):.4f}",
                     ("n/a (classification head)" if m.startswith("final_") else "")
                     if invalid in (None, "") else int(float(invalid)),
                     f"{inp.value(m, 'ms_per_item_median'):.1f}"])
    write_table(rows, ["Model", "Training on EICD", "Macro-F1(9)", "Accuracy", "INVALID answers", "ms/item"],
                outdir, "table4_prompt_vs_finetune")


def error_tables(runs_dir, model, train_names, outdir):
    """Unseen errors of seed 42 (most confident first), all INVALID prompting answers, and the
    items Claude labels Other wrongly."""
    path = os.path.join(runs_dir, f"{model}_seed42", "test_predictions.jsonl")
    if os.path.exists(path):
        rows = [[r["item_name"], r["category"], r["predicted_category"], round(r.get("confidence", float("nan")), 4)]
                for r in load_jsonl(path)
                if r["category"] != r["predicted_category"] and norm_name(r["item_name"]) not in train_names]
        rows.sort(key=lambda x: 0 if math.isnan(x[3]) else -x[3])
        write_table(rows, ["item_name", "gold", "predicted", "confidence"], outdir, f"errors_{model}")
    invalid = [[run, r["item_name"], r["category"], r.get("raw_answer", "")]
               for run in sorted(n for n in os.listdir(runs_dir) if n.startswith("zs_"))
               if os.path.exists(os.path.join(runs_dir, run, "test_predictions.jsonl"))
               for r in load_jsonl(os.path.join(runs_dir, run, "test_predictions.jsonl"))
               if r.get("predicted_category") == "INVALID"]
    write_table(invalid, ["run", "item_name", "gold", "raw_answer"], outdir, "invalid_answers")
    path = os.path.join(runs_dir, "zs_claude_k16", "test_predictions.jsonl")
    if os.path.exists(path):
        rows = [[r["item_name"], r["category"]] for r in load_jsonl(path)
                if r["predicted_category"] == "Other" and r["category"] != "Other"]
        write_table(rows, ["item_name", "gold (Claude predicted Other)"], outdir, "claude_other_overprediction")


def main(args):
    outdir = args.outdir or os.path.join(args.analysis_dir, "paper_figures")
    os.makedirs(outdir, exist_ok=True)
    inp = Inputs(args.analysis_dir, args.ref)
    categories = load_categories(os.path.join(args.data_dir, "categories.json"))
    test = load_jsonl(os.path.join(args.data_dir, "test.jsonl"))
    support = Counter(r["category"] for r in test)
    eval_cats = [c for c in categories if support[c] > 0]

    if inp.by_model:
        fig_pareto(inp, outdir)
        fig_seen_unseen(inp, outdir)
        if inp.paired:
            fig_forest(inp, args.ref, outdir)
        table_main(inp, args.ref, outdir)
        table_prompt(inp, outdir)
    per_class = per_category_f1(args.runs_dir, [r["category"] for r in test], eval_cats)
    if per_class:
        fig_heatmap(per_class, eval_cats, support, outdir)
    fig_confusion(args.runs_dir, args.cm_model, categories, eval_cats, outdir)
    error_tables(args.runs_dir, args.cm_model, name_set(load_jsonl(args.train_file)), outdir)
    print(f"All outputs in {outdir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/eicd/data")
    ap.add_argument("--train_file", default="data/dev_split_s42/train_sub.jsonl",
                    help="training subset that defines unseen items in the error table")
    ap.add_argument("--runs_dir", default="outputs/experiments")
    ap.add_argument("--analysis_dir", default="outputs/analysis", help="CSV outputs of the other analysis scripts")
    ap.add_argument("--outdir", default=None, help="default: <analysis_dir>/paper_figures")
    ap.add_argument("--ref", default="final_qwen1.5B", help="reference model of the paired comparisons")
    ap.add_argument("--cm_model", default="final_qwen1.5B", help="model for the confusion matrix and error table")
    main(ap.parse_args())