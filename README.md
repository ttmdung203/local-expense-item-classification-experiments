# Local expense item classification: experiments

Code for the paper *Privacy-Conscious Expense Analytics: Local Expense Item Classification with LoRA-Tuned Language Models*.

## Setup

```bash
git clone --recurse-submodules https://github.com/ttmdung203/local-expense-item-classification-experiments.git
cd local-expense-item-classification-experiments
bash env_setup.sh
conda activate eicd_env
```

## Run

```bash
bash scripts/run_tfidf_encoders.sh          # TF-IDF and fine-tuned encoders
bash scripts/run_qwen_lora_prompting.sh     # Qwen2.5 + LoRA and prompted Qwen2.5-Instruct
bash scripts/run_claude_pgkd.sh             # Claude prompting and PGKD (needs ANTHROPIC_API_KEY)
bash scripts/run_analysis.sh                # all tables, numbers and figures of the paper
```

Results are written to `outputs/experiments/` (one folder per run) and `outputs/analysis/`.