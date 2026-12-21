"""Fine-tune a sequence classifier on EICD item names (full fine-tuning or LoRA),
select the epoch on the development split, then predict the test set."""
import argparse
import json
import os
import shutil
import time

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from eicd_common.data import load_categories, load_jsonl, name_set, write_jsonl
from eicd_common.reporting import summary_lines, write_summary
from eicd_common.training import (ItemDataset, balanced_class_weights, build_trainer, count_params,
                                  default_dtype, pick_device, set_seed, timed_predict)


def load_model(args, categories, dtype):
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint, num_labels=len(categories), dtype=dtype,
        id2label=dict(enumerate(categories)), label2id={c: i for i, c in enumerate(categories)})
    model.config.pad_token_id = tokenizer.pad_token_id
    if args.method == "lora":
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_CLS, r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, target_modules=args.target_modules, bias="none"))
    return tokenizer, model


def main(args):
    set_seed(args.seed)
    device = pick_device()
    dtype = default_dtype(device)
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"device={device} dtype={dtype}")

    categories = load_categories(os.path.join(args.data_dir, "categories.json"))
    label2id = {c: i for i, c in enumerate(categories)}
    train, dev = load_jsonl(args.train_file), load_jsonl(args.dev_file)
    test = load_jsonl(os.path.join(args.data_dir, "test.jsonl"))
    print(f"train={len(train)} dev={len(dev)} test={len(test)}")

    tokenizer, model = load_model(args, categories, dtype)
    total_params, trainable_params = count_params(model)
    model.to(device)

    class_weights = balanced_class_weights(train, label2id) if args.class_weight == "balanced" else None
    ckpt_dir = os.path.join(args.output_dir, "_ckpt")
    trainer = build_trainer(
        model, ItemDataset(train, label2id, tokenizer, args.max_len),
        ItemDataset(dev, label2id, tokenizer, args.max_len), ckpt_dir,
        batch_size=args.batch_size, epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
        seed=args.seed, patience=args.inner_patience, bf16=dtype == torch.bfloat16,
        data_collator=DataCollatorWithPadding(tokenizer), class_weights=class_weights)

    t0 = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - t0
    history = [{k: round(v, 4) if isinstance(v, float) else v for k, v in h.items()}
               for h in trainer.state.log_history if "eval_macro_f1" in h]
    with open(os.path.join(args.output_dir, "dev_history.json"), "w", encoding="utf-8") as f:
        json.dump({"best_checkpoint": trainer.state.best_model_checkpoint, "per_epoch": history}, f, indent=2)
    best = trainer.evaluate()
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(f"best dev loss={best['eval_loss']:.4f} macro_f1={best['eval_macro_f1']:.4f}")

    config = {"checkpoint": args.checkpoint, "method": args.method, "seed": args.seed, "lr": args.lr,
              "class_weight": args.class_weight, "train_file": args.train_file, "dev_file": args.dev_file}
    if args.skip_test:
        with open(os.path.join(args.output_dir, "dev_result.json"), "w", encoding="utf-8") as f:
            json.dump({**config, "best_dev": {k: round(v, 4) if isinstance(v, float) else v
                                              for k, v in best.items()},
                       "train_seconds": round(train_seconds, 1)}, f, indent=2)
        return

    scored, ms_per_item = timed_predict(trainer.model, tokenizer, test, dict(enumerate(categories)),
                                        args.max_len, device, args.eval_batch_size)
    write_jsonl(os.path.join(args.output_dir, "test_predictions.jsonl"), scored)

    config.update({
        "max_len": args.max_len, "batch_size": args.batch_size, "epochs": args.epochs,
        "weight_decay": args.weight_decay, "inner_patience": args.inner_patience,
        **({"lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "lora_dropout": args.lora_dropout,
            "target_modules": args.target_modules} if args.method == "lora" else {}),
        "dtype": str(dtype), "device": str(device),
        "total_params": total_params, "trainable_params": trainable_params,
        "train_seconds": round(train_seconds, 1), "test_infer_ms_per_item": round(ms_per_item, 3),
        "best_val_loss": round(best["eval_loss"], 4), "best_val_macro_f1": round(best["eval_macro_f1"], 4),
    })
    short_name = args.checkpoint.split("/")[-1]
    title = f"{short_name} ({args.method} fine-tuning, epoch selected on dev Macro-F1) — EICD"
    write_summary(os.path.join(args.output_dir, f"summary_{args.method}_{short_name}.txt"), [summary_lines(
        title, config, categories, [s["category"] for s in scored], [s["predicted_category"] for s in scored],
        [s["item_name"] for s in scored], name_set(train))])

    if args.save_model:
        trainer.model.save_pretrained(os.path.join(args.output_dir, "model_best"))
        tokenizer.save_pretrained(os.path.join(args.output_dir, "model_best"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/eicd/data")
    ap.add_argument("--train_file", default="data/dev_split_s42/train_sub.jsonl")
    ap.add_argument("--dev_file", default="data/dev_split_s42/dev.jsonl")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--method", required=True, choices=["full", "lora"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--class_weight", default="none", choices=["none", "balanced"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--inner_patience", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=32)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    ap.add_argument("--skip_test", action="store_true", help="learning-rate sweep: dev only, no test")
    ap.add_argument("--save_model", action="store_true", help="save the selected model (LoRA: adapter + head)")
    main(ap.parse_args())