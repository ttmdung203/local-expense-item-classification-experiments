from sklearn.metrics import classification_report, confusion_matrix

from eicd_common.data import norm_name


def class_report(y, yhat, categories, as_dict=True):
    return classification_report(y, yhat, labels=categories, output_dict=as_dict, zero_division=0)


def macro_f1_supported(report, categories):
    """Macro-F1 over the categories with test support (9 of the 12 EICD categories)."""
    f1s = [report[c]["f1-score"] for c in categories if report[c]["support"] > 0]
    return sum(f1s) / len(f1s), len(f1s)


def accuracy(y, yhat):
    return sum(a == b for a, b in zip(y, yhat)) / len(y)


def seen_unseen_lines(categories, train_names, names, y, yhat):
    seen = [norm_name(n) in train_names for n in names]
    lines = ["[SEEN vs UNSEEN ITEM NAMES (relative to the training records used)]"]
    for tag, keep in (("seen", True), ("unseen", False)):
        idx = [i for i, s in enumerate(seen) if s == keep]
        if not idx:
            lines.append(f"  {tag:6s}: n=0")
            continue
        yt, yp = [y[i] for i in idx], [yhat[i] for i in idx]
        mf1, k = macro_f1_supported(class_report(yt, yp, categories), categories)
        lines.append(f"  {tag:6s}: n={len(idx):5d}  acc={accuracy(yt, yp):.4f}  "
                     f"macro F1 (classes with support, k={k})={mf1:.4f}")
    return lines


def confusion_lines(y, yhat, categories):
    cm = confusion_matrix(y, yhat, labels=categories)
    lines = ["[CONFUSION MATRIX] (rows = gold, columns = predicted)",
             " " * 30 + "  ".join(c[:10].ljust(10) for c in categories)]
    for c, row in zip(categories, cm):
        lines.append(f"{c[:28].ljust(28)}  " + "  ".join(str(v).ljust(10) for v in row))
    return lines


def summary_lines(title, config, categories, y, yhat, names, train_names, extra=()):
    """One summary section. analysis/collect_results.py parses this layout."""
    report = class_report(y, yhat, categories)
    mf1_9, k = macro_f1_supported(report, categories)
    lines = ["=" * 60, title, "=" * 60, "", "[CONFIG]"]
    lines += [f"  {key:<14}: {value}" for key, value in config.items()]
    lines += list(extra)
    lines += ["", "[OVERALL ACCURACY]",
              f"  accuracy    : {accuracy(y, yhat):.4f}",
              f"  macro F1    : {report['macro avg']['f1-score']:.4f}",
              f"  macro F1 ({k} categories, test support > 0)   : {mf1_9:.4f}",
              f"  weighted F1 : {report['weighted avg']['f1-score']:.4f}",
              "", "[CLASSIFICATION REPORT]", class_report(y, yhat, categories, as_dict=False)]
    lines += confusion_lines(y, yhat, categories)
    lines += [""] + seen_unseen_lines(categories, train_names, names, y, yhat) + [""]
    return lines


def write_summary(path, sections):
    text = "\n".join(line for section in sections for line in section) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)