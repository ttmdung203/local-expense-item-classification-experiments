"""Prompt an instruction-tuned model (local Qwen or Claude) with the EICD taxonomy, the
disambiguation rules and k labelled examples; no training on EICD."""
import argparse
import json
import os
import random
import time

from eicd_common.data import load_category_data, load_jsonl, name_set, write_jsonl
from eicd_common.prompts import build_taxonomy_block, load_rules
from eicd_common.reporting import summary_lines, write_summary

TASK_INSTRUCTION = ("Classify the receipt item name given by the user into exactly one of the "
                    "categories above. Reply with the category name only.")
INVALID = "INVALID"


def build_messages(few_shot, item_name):
    msgs = []
    for ex in few_shot:
        msgs.append({"role": "user", "content": f"Item name: {ex['item_name']}"})
        msgs.append({"role": "assistant", "content": ex["category"]})
    msgs.append({"role": "user", "content": f"Item name: {item_name}"})
    return msgs


def map_to_category(text, categories):
    """Exact match, then a unique category the answer starts with or contains, then a unique
    category the answer is a prefix of (>= 4 characters); otherwise INVALID."""
    t = text.strip().strip("\"'`*.:").strip().lower()
    by_lower = {c.lower(): c for c in categories}
    if t in by_lower:
        return by_lower[t]
    for match in ([c for c in categories if t.startswith(c.lower())],
                  [c for c in categories if c.lower() in t],
                  [c for c in categories if len(t) >= 4 and c.lower().startswith(t)]):
        if len(match) == 1:
            return match[0]
    return INVALID


def run_qwen(args, system_text, few_shot, test, categories):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from eicd_common.training import pick_device, synchronize

    device = pick_device()
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device).eval()
    prompts = [tok.apply_chat_template([{"role": "system", "content": system_text}]
                                       + build_messages(few_shot, r["item_name"]),
                                       tokenize=False, add_generation_prompt=True) for r in test]

    raw = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(prompts), args.batch_size):
            enc = tok(prompts[i:i + args.batch_size], return_tensors="pt", padding=True).to(device)
            out = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id)
            raw.extend(tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    synchronize(device)
    return raw, 1000 * (time.perf_counter() - t0) / len(test)


def run_claude(args, system_text, few_shot, test, categories):
    """One API call per item. The system prompt and the few-shot turns are marked for prompt
    caching. After --guard_n items the run stops if the INVALID rate exceeds --guard_max."""
    import anthropic
    client = anthropic.Anthropic()
    system = [{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}]

    def messages_for(item_name):
        msgs = build_messages(few_shot, item_name)
        if few_shot:
            last = len(msgs) - 2
            msgs[last] = {"role": "assistant", "content": [
                {"type": "text", "text": msgs[last]["content"], "cache_control": {"type": "ephemeral"}}]}
        return msgs

    raw = []
    tokens = {"in": 0, "cache_write": 0, "cache_read": 0, "out": 0, "thinking": 0}
    stopped_at_max_tokens = 0
    t0 = time.perf_counter()
    for i, r in enumerate(test):
        for attempt in range(5):
            try:
                resp = client.messages.create(model=args.model, max_tokens=args.max_tokens,
                                              system=system, messages=messages_for(r["item_name"]))
                break
            except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError) as e:
                print(f"  API error ({e}); retry in {2 ** attempt}s")
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError("API failed 5 times")

        raw.append("".join(b.text for b in resp.content if getattr(b, "type", "") == "text"))
        u = resp.usage
        details = getattr(u, "output_tokens_details", None)
        tokens["in"] += u.input_tokens
        tokens["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0
        tokens["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
        tokens["out"] += u.output_tokens
        tokens["thinking"] += (getattr(details, "thinking_tokens", 0) or 0) if details else 0
        stopped_at_max_tokens += resp.stop_reason == "max_tokens"

        if i + 1 == args.guard_n:
            invalid = sum(map_to_category(t, categories) == INVALID for t in raw) / len(raw)
            print(f"  guard check after {args.guard_n} items: INVALID rate {invalid:.1%}, tokens {tokens}")
            if invalid > args.guard_max:
                raise SystemExit(f"ABORT: INVALID rate {invalid:.1%} > {args.guard_max:.0%}")
        if i % 100 == 0:
            print(f"  {i}/{len(test)} tokens={tokens}")
    ms_per_item = 1000 * (time.perf_counter() - t0) / len(test)
    with open(os.path.join(args.output_dir, "api_usage.json"), "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "max_tokens": args.max_tokens, "tokens": tokens,
                   "stopped_at_max_tokens": stopped_at_max_tokens, "n_items": len(test)}, f, indent=2)
    return raw, ms_per_item


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    category_data = load_category_data(os.path.join(args.data_dir, "categories.json"))
    categories = [c["name"] for c in category_data]
    train = load_jsonl(args.train_file)
    test = load_jsonl(os.path.join(args.data_dir, "test.jsonl"))
    if args.limit:
        test = test[:args.limit]

    few_shot = random.Random(args.fewshot_seed).sample(train, args.k) if args.k > 0 else []
    system_text = build_taxonomy_block(category_data, load_rules(args.rules_file)) + "\n\n" + TASK_INSTRUCTION
    with open(os.path.join(args.output_dir, "prompt_used.txt"), "w", encoding="utf-8") as f:
        f.write("=== SYSTEM ===\n" + system_text + "\n\n=== FEW-SHOT (user/assistant turns) ===\n")
        f.writelines(f"Item name: {ex['item_name']}  ->  {ex['category']}\n" for ex in few_shot)

    run = run_qwen if args.backend == "qwen" else run_claude
    raw, ms_per_item = run(args, system_text, few_shot, test, categories)
    preds = [map_to_category(t, categories) for t in raw]
    write_jsonl(os.path.join(args.output_dir, "test_predictions.jsonl"),
                [{"item_name": r["item_name"], "category": r["category"], "raw_answer": t, "predicted_category": p}
                 for r, t, p in zip(test, raw, preds)])

    config = {"model": args.model, "backend": args.backend, "k": args.k, "fewshot_seed": args.fewshot_seed,
              "rules_file": args.rules_file, "train_file": args.train_file, "n_test": len(test),
              "test_infer_ms_per_item": f"{ms_per_item:.2f}",
              "INVALID answers (not mappable to a category, scored as wrong)": preds.count(INVALID)}
    write_summary(os.path.join(args.output_dir, "summary_zeroshot.txt"), [summary_lines(
        f"{args.model} ({args.backend}) — {args.k}-shot, no training on EICD", config, categories,
        [r["category"] for r in test], preds, [r["item_name"] for r in test], name_set(train))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/eicd/data")
    ap.add_argument("--train_file", default="data/dev_split_s42/train_sub.jsonl",
                    help="source of the few-shot examples; also defines seen items")
    ap.add_argument("--rules_file", default="data/prompts/rules_classification.json")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--backend", required=True, choices=["qwen", "claude"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", type=int, default=0, help="number of few-shot examples (0 = zero-shot)")
    ap.add_argument("--fewshot_seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=8, help="qwen only")
    ap.add_argument("--max_tokens", type=int, default=1024, help="claude only; leaves room for thinking")
    ap.add_argument("--guard_n", type=int, default=50, help="claude only")
    ap.add_argument("--guard_max", type=float, default=0.05, help="claude only")
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N test items")
    main(ap.parse_args())