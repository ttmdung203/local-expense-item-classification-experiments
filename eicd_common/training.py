import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import Dataset
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_dtype(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": (preds == labels).mean(),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels, preds, average="weighted", zero_division=0),
    }


class ItemDataset(Dataset):
    """Item names tokenised once, padded per batch by DataCollatorWithPadding."""

    def __init__(self, records, label2id, tokenizer, max_len):
        self.enc = tokenizer([r["item_name"] for r in records],
                             max_length=max_len, truncation=True, padding=False)
        self.labels = [label2id[r["category"]] for r in records]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.enc.items()}
        item["labels"] = self.labels[idx]
        return item


class FixedLengthItemDataset(Dataset):
    """Item names padded to max_len (the PGKD student is trained this way)."""

    def __init__(self, records, label2id, tokenizer, max_len):
        self.records = records
        self.label2id = label2id
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        enc = self.tokenizer(r["item_name"], max_length=self.max_len, padding="max_length",
                             truncation=True, return_tensors="pt")
        return {"input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": torch.tensor(self.label2id[r["category"]], dtype=torch.long)}


def balanced_class_weights(records, label2id):
    """sklearn-style n_samples / (n_present_classes * count_c); absent classes get 0."""
    counts = torch.zeros(len(label2id))
    for r in records:
        counts[label2id[r["category"]]] += 1
    present = counts > 0
    w = torch.zeros(len(label2id))
    w[present] = counts.sum() / (present.sum() * counts[present])
    return w


class WeightedLossTrainer(Trainer):
    def __init__(self, *args, class_weights, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs["labels"]
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        logits = outputs.logits.float()
        loss = F.cross_entropy(logits, labels, weight=self.class_weights.to(logits.device))
        return (loss, outputs) if return_outputs else loss


def build_trainer(model, train_ds, dev_ds, output_dir, *, batch_size, epochs, lr, weight_decay,
                  seed, patience, bf16=False, data_collator=None, class_weights=None):
    """Dev-protocol trainer: evaluate every epoch, keep the epoch with the best dev Macro-F1,
    stop after `patience` epochs without improvement; warmup = 10% of the optimiser steps."""
    steps = math.ceil(len(train_ds) / batch_size) * epochs
    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        learning_rate=lr,
        weight_decay=weight_decay,
        warmup_steps=int(0.1 * steps),
        max_grad_norm=1.0,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        seed=seed,
        bf16=bf16,
        report_to="none",
    )
    kwargs = dict(model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
                  data_collator=data_collator, compute_metrics=compute_metrics,
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)])
    if class_weights is None:
        return Trainer(**kwargs)
    return WeightedLossTrainer(class_weights=class_weights, **kwargs)


@torch.no_grad()
def predict(model, tokenizer, records, id2label, max_len, device, batch_size=64):
    """Per item: gold, prediction, confidence and the full probability vector."""
    model.eval()
    out = []
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        enc = tokenizer([r["item_name"] for r in batch], max_length=max_len,
                        padding=True, truncation=True, return_tensors="pt").to(device)
        probs = F.softmax(model(**enc).logits.float(), dim=-1)
        conf, idx = probs.max(dim=-1)
        for r, c, p, pv in zip(batch, conf.tolist(), idx.tolist(), probs.tolist()):
            out.append({"item_name": r["item_name"], "category": r["category"],
                        "predicted_category": id2label[p], "confidence": c,
                        "probs": [round(x, 6) for x in pv]})
    return out


def timed_predict(model, tokenizer, records, id2label, max_len, device, batch_size=64):
    t0 = time.perf_counter()
    scored = predict(model, tokenizer, records, id2label, max_len, device, batch_size)
    synchronize(device)
    return scored, 1000.0 * (time.perf_counter() - t0) / len(records)