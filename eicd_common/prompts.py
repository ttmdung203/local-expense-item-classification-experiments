from eicd_common.data import load_json


def load_rules(path):
    return load_json(path)["rules"]


def build_taxonomy_block(category_data, rules=None):
    lines = ["Categories (name: description):"]
    lines += [f"- {c['name']}: {c['description']}" for c in category_data]
    block = "\n".join(lines)
    if rules:
        rule_lines = ["\nDisambiguation rules (apply in this priority order when the category is ambiguous):"]
        rule_lines += [f"{r['id']} - {r['name']}: {r['description']}" for r in rules]
        block += "\n" + "\n".join(rule_lines)
    return block