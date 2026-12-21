#!/usr/bin/env bash
# Development split check, TF-IDF, encoder fine-tuning and (RUN_SWEEPS=1) their sweeps.
#   conda activate eicd_env && bash scripts/run_tfidf_encoders.sh
source "$(dirname "$0")/_common.sh"
require_env "$EICD_ENV"

log "Development split: regenerate and compare with $SPLIT_DIR"
python experiments/make_dev_split.py --out_dir "$EXP_DIR/dev_split_check"
for f in train_sub.jsonl dev.jsonl; do
    cmp -s "$SPLIT_DIR/$f" "$EXP_DIR/dev_split_check/$f" && echo "  $f identical" \
        || echo "  WARNING: $f differs from $SPLIT_DIR/$f"
done

log "TF-IDF"
done_before "$EXP_DIR/final_tfidf" "test_predictions_*.jsonl" \
    || python experiments/tfidf_baseline.py --output_dir "$EXP_DIR/final_tfidf"

log "Encoder fine-tuning"
# name|checkpoint|lr|class weight (lr selected on the development set)
while IFS='|' read -r name ckpt lr cw; do
    for seed in $SEEDS; do
        out="$EXP_DIR/final_${name}_seed${seed}"
        done_before "$out" test_predictions.jsonl && continue
        python experiments/finetune_classifier.py --method full --checkpoint "$ckpt" --lr "$lr" \
            --class_weight "$cw" --seed "$seed" --output_dir "$out"
    done
done <<'LIST'
distilbert-base-uncased|distilbert-base-uncased|1e-4|none
bert-base-uncased|bert-base-uncased|1e-4|none
deberta-v3-base|microsoft/deberta-v3-base|2e-5|none
deberta-v3-base_cw|microsoft/deberta-v3-base|2e-5|balanced
LIST

if [ "$RUN_SWEEPS" = "1" ]; then
    log "Sweeps (seed 42, development set only)"
    # name|checkpoint|learning rates|selected lr (also run with class weights)
    while IFS='|' read -r name ckpt lrs best; do
        for lr in $lrs; do
            out="$EXP_DIR/sweep_${name}_lr${lr}"
            done_before "$out" dev_result.json || python experiments/finetune_classifier.py --method full \
                --checkpoint "$ckpt" --lr "$lr" --seed 42 --skip_test --output_dir "$out"
        done
        out="$EXP_DIR/sweep_${name}_lr${best}_cw"
        done_before "$out" dev_result.json || python experiments/finetune_classifier.py --method full \
            --checkpoint "$ckpt" --lr "$best" --class_weight balanced --seed 42 --skip_test --output_dir "$out"
    done <<'LIST'
distilbert-base-uncased|distilbert-base-uncased|2e-5 5e-5 1e-4 2e-4 5e-4|1e-4
bert-base-uncased|bert-base-uncased|2e-5 5e-5 1e-4 2e-4|1e-4
deberta-v3-base|microsoft/deberta-v3-base|1e-5 2e-5 5e-5 1e-4|2e-5
LIST
fi

log "Done. Results in $EXP_DIR"