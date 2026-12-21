#!/usr/bin/env bash
# Experiments that call the Claude API: 16-shot prompting and PGKD (Claude as teacher).
# They cost money and Claude's answers vary between calls, so a rerun does not reproduce the
# paper numbers exactly. Existing result folders are skipped unless FORCE=1.
#   conda activate eicd_env && export ANTHROPIC_API_KEY=... && bash scripts/run_claude_pgkd.sh
#   PARTS="prompt" or PARTS="pgkd" runs one part only.
source "$(dirname "$0")/_common.sh"
require_env "$EICD_ENV"
PARTS="${PARTS:-prompt pgkd}"
CLAUDE_MODEL="${CLAUDE_MODEL:-claude-sonnet-5}"
[ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "Export ANTHROPIC_API_KEY first."; exit 1; }

if [[ " $PARTS " == *" prompt "* ]]; then
    log "Claude 16-shot prompting ($CLAUDE_MODEL)"
    for seed in $SEEDS; do
        out="$(prompt_run zs_claude_k16 "$seed")"
        done_before "$out" test_predictions.jsonl || python experiments/zero_shot_classify.py --backend claude \
            --model "$CLAUDE_MODEL" --k 16 --fewshot_seed "$seed" --output_dir "$out"
    done
fi

if [[ " $PARTS " == *" pgkd "* ]]; then
    log "BERT-base + PGKD (teacher $CLAUDE_MODEL)"
    for seed in $SEEDS; do
        out="$EXP_DIR/final_pgkd_bert_seed${seed}"
        done_before "$out" test_predictions.jsonl || python experiments/pgkd.py --checkpoint bert-base-uncased \
            --lr 1e-4 --use_rules --teacher_model "$CLAUDE_MODEL" --num_kd_steps 20 --pgkd_batch_size 96 \
            --patience_limit 15 --seed "$seed" --output_dir "$out"
    done
fi
log "Done. Results in $EXP_DIR"