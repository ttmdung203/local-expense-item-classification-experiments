import json
import re


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_category_data(path):
    """Category records ({"name", "description"}) in the order of categories.json."""
    return load_json(path)["categories"]


def load_categories(path):
    return [c["name"] for c in load_category_data(path)]


def norm_name(name):
    """Normalised item name used to decide whether a test item was seen in training."""
    return re.sub(r"\s+", " ", name.strip().lower())


def name_set(records):
    return {norm_name(r["item_name"]) for r in records}