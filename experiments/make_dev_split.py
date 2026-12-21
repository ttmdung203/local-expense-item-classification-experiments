"""Hold out a development split from the EICD training set, grouped by normalised item name,
so that no name occurs in both train_sub and dev."""
import argparse
import os
from collections import Counter, defaultdict

from sklearn.model_selection import StratifiedGroupKFold

from eicd_common.data import load_categories, load_jsonl, norm_name, write_jsonl


def split(train, dev_ratio, seed):
    groups = [norm_name(r["item_name"]) for r in train]
    labels = [r["category"] for r in train]
    n_splits = max(2, round(1 / dev_ratio))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, dev_idx = next(iter(sgkf.split(train, labels, groups)))
    dev_idx = set(dev_idx.tolist())
    train_sub = [r for i, r in enumerate(train) if i not in dev_idx]
    dev = [r for i, r in enumerate(train) if i in dev_idx]
    shared = {norm_name(r["item_name"]) for r in train_sub} & {norm_name(r["item_name"]) for r in dev}
    assert not shared, f"{len(shared)} names occur in both train_sub and dev"
    return train_sub, dev, n_splits


def report(args, categories, train, train_sub, dev, test, test_seen, n_splits):
    labels_per_name = defaultdict(set)
    for r in train:
        labels_per_name[norm_name(r["item_name"])].add(r["category"])
    conflicting = {n: sorted(v) for n, v in labels_per_name.items() if len(v) > 1}
    count = lambda records: Counter(r["category"] for r in records)
    c_train, c_sub, c_dev, c_test, c_seen = map(count, (train, train_sub, dev, test, test_seen))
    dev_names = defaultdict(set)
    for r in dev:
        dev_names[r["category"]].add(norm_name(r["item_name"]))

    lines = [f"seed={args.seed} dev_ratio={args.dev_ratio} n_splits={n_splits}",
             f"train(original)={len(train)} train_sub={len(train_sub)} dev={len(dev)} "
             f"({100 * len(dev) / len(train):.1f}%) test={len(test)}",
             f"unique names in train: {len(labels_per_name)}; names with >1 label: {len(conflicting)}", "",
             f"{'Category':36s}{'train':>7s}{'sub':>7s}{'dev':>6s}{'devNames':>9s}{'test':>6s}{'testSeen%':>10s}"]
    for c in categories:
        seen_pct = 100 * c_seen[c] / c_test[c] if c_test[c] else float("nan")
        lines.append(f"{c[:35]:36s}{c_train[c]:7d}{c_sub[c]:7d}{c_dev[c]:6d}{len(dev_names[c]):9d}"
                     f"{c_test[c]:6d}{seen_pct:10.1f}")
    lines += ["", f"TEST items whose normalised name appears in train: "
                  f"{len(test_seen)}/{len(test)} = {100 * len(test_seen) / len(test):.1f}%",
              f"TEST unseen items: {len(test) - len(test_seen)}"]
    if conflicting:
        lines += ["", "Names with conflicting labels in train (up to 30):"]
        lines += [f"  {n!r}: {v}" for n, v in list(conflicting.items())[:30]]
    return "\n".join(lines)


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    categories = load_categories(os.path.join(args.data_dir, "categories.json"))
    train = load_jsonl(os.path.join(args.data_dir, "train.jsonl"))
    test = load_jsonl(os.path.join(args.data_dir, "test.jsonl"))

    train_sub, dev, n_splits = split(train, args.dev_ratio, args.seed)
    train_names = {norm_name(r["item_name"]) for r in train}
    test_seen = [r for r in test if norm_name(r["item_name"]) in train_names]
    test_unseen = [r for r in test if norm_name(r["item_name"]) not in train_names]
    for name, records in (("train_sub", train_sub), ("dev", dev),
                          ("test_seen", test_seen), ("test_unseen", test_unseen)):
        write_jsonl(os.path.join(args.out_dir, f"{name}.jsonl"), records)

    text = report(args, categories, train, train_sub, dev, test, test_seen, n_splits)
    print(text)
    with open(os.path.join(args.out_dir, "split_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/eicd/data")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--dev_ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())