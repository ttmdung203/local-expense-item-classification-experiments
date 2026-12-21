#!/usr/bin/env bash
# Qwen2.5 + LoRA, prompted Qwen2.5-Instruct and (RUN_SWEEPS=1) the LoRA sweeps.
#   conda activate eicd_env && bash scripts/run_qwen_lora_prompting.sh
source "$(dirname "$0")/_common.sh"
require_env "$EICD_ENV"

lora() {  # lora <checkpoint> <lr> <seed> <output_dir> [extra args]
    local ckpt="$1" lr="$2" seed="$3" out="$4"
    shift 4
    python experiments/finetune_classifier.py --method lora --checkpoint "$ckpt" --lr "$lr" --seed "$seed" \
        --output_dir "$out" "$@"
}

log "Qwen2.5 + LoRA"
for size in 0.5B 1.5B; do
    for seed in $SEEDS; do
        out="$EXP_DIR/final_qwen${size}_seed${seed}"
        done_before "$out" test_predictions.jsonl || lora "Qwen/Qwen2.5-${size}" 5e-4 "$seed" "$out" --save_model
    done
done

log "Prompted Qwen2.5-Instruct"
for size in 0.5B 1.5B; do
    model="Qwen/Qwen2.5-${size}-Instruct"
    out="$EXP_DIR/zs_qwen${size}_k0"
    done_before "$out" test_predictions.jsonl \
        || python experiments/zero_shot_classify.py --backend qwen --model "$model" --k 0 --output_dir "$out"
    for seed in $SEEDS; do
        out="$(prompt_run "zs_qwen${size}_k16" "$seed")"
        done_before "$out" test_predictions.jsonl || python experiments/zero_shot_classify.py --backend qwen \
            --model "$model" --k 16 --fewshot_seed "$seed" --output_dir "$out"
    done
done

if [ "$RUN_SWEEPS" = "1" ]; then
    log "Sweeps (seed 42, development set only)"
    for size in 0.5B 1.5B; do
        for lr in 1e-4 2e-4 5e-4 1e-3 2e-3; do
            out="$EXP_DIR/sweep_qwen${size}_lr${lr}"
            done_before "$out" dev_result.json || lora "Qwen/Qwen2.5-${size}" "$lr" 42 "$out" --skip_test
        done
        out="$EXP_DIR/sweep_qwen${size}_lr5e-4_cw"
        done_before "$out" dev_result.json \
            || lora "Qwen/Qwen2.5-${size}" 5e-4 42 "$out" --skip_test --class_weight balanced
    done
    out="$EXP_DIR/sweep_qwen1.5B_lr5e-4_ep8"
    done_before "$out" dev_result.json || lora Qwen/Qwen2.5-1.5B 5e-4 42 "$out" --skip_test --epochs 8
fi
log "Done. Results in $EXP_DIR"