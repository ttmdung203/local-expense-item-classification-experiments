"""Performance-guided knowledge distillation (PGKD): a BERT-base student is retrained after
each round in which Claude generates labelled items targeted at the student's errors. The round
with the best dev Macro-F1 is kept and scored on test."""
import argparse
import copy
import json
import os
import random
import shutil
import time

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from eicd_common.data import load_category_data, load_jsonl, name_set, norm_name, write_jsonl
from eicd_common.prompts import build_taxonomy_block, load_rules
from eicd_common.reporting import class_report, summary_lines, write_summary
from eicd_common.training import (FixedLengthItemDataset, build_trainer, pick_device, predict, set_seed,
                                  timed_predict)
from experiments.pgkd_teacher import ClaudeTeacher


class Student:
    def __init__(self, args, categories, device):
        self.args = args
        self.categories = categories
        self.label2id = {c: i for i, c in enumerate(categories)}
        self.id2label = dict(enumerate(categories))
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)

    def new_model(self):
        return AutoModelForSequenceClassification.from_pretrained(
            self.args.checkpoint, num_labels=len(self.categories),
            id2label=self.id2label, label2id=self.label2id).to(self.device)

    def fit(self, train, dev):
        """Train a fresh model; returns it with its best dev metrics."""
        a = self.args
        ckpt_dir = os.path.join(a.output_dir, "_ckpt")
        dataset = lambda records: FixedLengthItemDataset(records, self.label2id, self.tokenizer, a.max_len)
        trainer = build_trainer(self.new_model(), dataset(train), dataset(dev), ckpt_dir,
                                batch_size=a.batch_size, epochs=a.epochs, lr=a.lr,
                                weight_decay=a.weight_decay, seed=a.seed, patience=a.inner_patience)
        trainer.train()
        metrics = trainer.evaluate()
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        return trainer.model, metrics

    def predict(self, model, records):
        return predict(model, self.tokenizer, records, self.id2label, self.args.max_len, self.device)

    def mine(self, model, records, seed):
        """Correct, incorrect and most confident incorrect predictions on a sample of the training pool."""
        a = self.args
        rng = random.Random(seed)
        pool = records if len(records) <= a.sample_pool_size else rng.sample(records, a.sample_pool_size)
        scored = self.predict(model, pool)
        correct = [s for s in scored if s["category"] == s["predicted_category"]]
        incorrect = [s for s in scored if s["category"] != s["predicted_category"]]
        hard = sorted(incorrect, key=lambda s: -s["confidence"])[:a.n_hard_neg]
        rng.shuffle(correct)
        rng.shuffle(incorrect)
        return correct[:a.n_correct], incorrect[:a.n_incorrect], hard

    def dev_report(self, model, dev):
        scored = self.predict(model, dev)
        return class_report([s["category"] for s in scored], [s["predicted_category"] for s in scored],
                            self.categories, as_dict=False)


def main(args):
    set_seed(args.seed)
    device = pick_device()
    os.makedirs(args.output_dir, exist_ok=True)

    category_data = load_category_data(os.path.join(args.data_dir, "categories.json"))
    categories = [c["name"] for c in category_data]
    train, dev = load_jsonl(args.train_file), load_jsonl(args.dev_file)
    test = load_jsonl(os.path.join(args.data_dir, "test.jsonl"))
    print(f"train={len(train)} dev={len(dev)} test={len(test)}")

    teacher = ClaudeTeacher(args.teacher_model, args.prompt_template)
    taxonomy_block = build_taxonomy_block(category_data, load_rules(args.rules_file) if args.use_rules else None)
    student = Student(args, categories, device)
    rng = random.Random(args.seed)

    history, synthetic, steps = list(train), [], []
    t0 = time.perf_counter()
    model, ev = student.fit(history, dev)
    best_f1, best_step, best_state, patience = ev["eval_macro_f1"], 0, copy.deepcopy(model.state_dict()), 0
    steps.append({"step": 0, "n_train": len(history), "dev_macro_f1": round(ev["eval_macro_f1"], 4),
                  "dev_acc": round(ev["eval_accuracy"], 4)})
    print(f"step 0 dev_macro_f1={best_f1:.4f}")

    for step in range(1, args.num_kd_steps + 1):
        correct, incorrect, hard = student.mine(model, history, args.seed + step)
        report = student.dev_report(model, dev)
        few_shot = rng.sample(train, min(args.few_shot_k, len(train)))
        new = teacher.generate(set(categories), args.pgkd_batch_size, taxonomy_block=taxonomy_block,
                               few_shot=few_shot, dev_report=report, correct=correct, incorrect=incorrect,
                               hard_negative=hard, already_generated=[s["item_name"] for s in synthetic])
        print(f"step {step}: teacher returned {len(new)} samples")
        history.extend(new)
        synthetic.extend(new)

        model, ev = student.fit(history, dev)
        f1 = ev["eval_macro_f1"]
        steps.append({"step": step, "n_train": len(history), "n_new": len(new),
                      "dev_macro_f1": round(f1, 4), "dev_acc": round(ev["eval_accuracy"], 4)})
        print(f"step {step} dev_macro_f1={f1:.4f} (best {best_f1:.4f} at step {best_step})")
        if f1 > best_f1:
            best_f1, best_step, best_state, patience = f1, step, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
        write_jsonl(os.path.join(args.output_dir, "synthetic_samples.jsonl"), synthetic)
        with open(os.path.join(args.output_dir, "kd_steps.json"), "w", encoding="utf-8") as f:
            json.dump(steps, f, indent=2)
        if patience > args.patience_limit:
            print(f"step {step}: early stopping")
            break
    train_seconds = time.perf_counter() - t0

    model = student.new_model()
    model.load_state_dict(best_state)
    scored, ms_per_item = timed_predict(model, student.tokenizer, test, student.id2label, args.max_len, device)
    write_jsonl(os.path.join(args.output_dir, "test_predictions.jsonl"), scored)

    synth_names = name_set(synthetic)
    contaminated = sum(norm_name(r["item_name"]) in synth_names for r in test)
    config = {"checkpoint": args.checkpoint, "seed": args.seed, "lr": args.lr, "epochs_per_step": args.epochs,
              "batch_size": args.batch_size, "use_rules": args.use_rules, "num_kd_steps": args.num_kd_steps,
              "pgkd_batch_size": args.pgkd_batch_size, "patience_limit": args.patience_limit,
              "teacher_model": args.teacher_model, "train_file": args.train_file, "dev_file": args.dev_file,
              "best_step": best_step, "best_dev_macro_f1": round(best_f1, 4),
              "n_synthetic_total": len(synthetic),
              "n_synthetic_in_best_model": sum(s.get("n_new", 0) for s in steps[:best_step + 1]),
              "train_seconds_total": round(train_seconds, 1), "test_infer_ms_per_item": round(ms_per_item, 3),
              "test items generated by the teacher": f"{contaminated}/{len(test)}"}
    write_summary(os.path.join(args.output_dir, f"summary_pgkd_{'rules' if args.use_rules else 'norules'}.txt"),
                  [summary_lines(f"{os.path.basename(args.checkpoint)} + PGKD — EICD", config, categories,
                                 [s["category"] for s in scored], [s["predicted_category"] for s in scored],
                                 [s["item_name"] for s in scored], name_set(train))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/eicd/data")
    ap.add_argument("--train_file", default="data/dev_split_s42/train_sub.jsonl")
    ap.add_argument("--dev_file", default="data/dev_split_s42/dev.jsonl")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--prompt_template", default="data/prompts/pgkd_prompt_template.txt")
    ap.add_argument("--rules_file", default="data/prompts/rules_classification.json")
    ap.add_argument("--use_rules", action="store_true")
    ap.add_argument("--teacher_model", default="claude-sonnet-5")
    ap.add_argument("--checkpoint", default="bert-base-uncased")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--inner_patience", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=32)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--num_kd_steps", type=int, default=20)
    ap.add_argument("--patience_limit", type=int, default=15)
    ap.add_argument("--pgkd_batch_size", type=int, default=96)
    ap.add_argument("--few_shot_k", type=int, default=16)
    ap.add_argument("--n_correct", type=int, default=16)
    ap.add_argument("--n_incorrect", type=int, default=16)
    ap.add_argument("--n_hard_neg", type=int, default=16)
    ap.add_argument("--sample_pool_size", type=int, default=1500)
    main(ap.parse_args())