# Sourced by the run scripts. Paths are relative to the repository root.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

EICD_ENV="${EICD_ENV:-eicd_env}"
DATA_DIR="data/eicd/data"
SPLIT_DIR="data/dev_split_s42"
EXP_DIR="outputs/experiments"
ANALYSIS_DIR="outputs/analysis"
SEEDS="${SEEDS:-42 44 45 46 47}"
FORCE="${FORCE:-0}"
RUN_SWEEPS="${RUN_SWEEPS:-0}"
mkdir -p "$EXP_DIR" "$ANALYSIS_DIR"

require_env() {
    local prefix
    prefix="$(python -c 'import sys; print(sys.prefix)')"
    if [ "${CONDA_DEFAULT_ENV:-}" != "$1" ] || [ "$(basename "$prefix")" != "$1" ]; then
        echo "Run this script in conda env '$1' (active: '${CONDA_DEFAULT_ENV:-none}', python: $prefix)"
        exit 1
    fi
}

# true if <dir> already holds <file> and FORCE is not 1; lets a long script resume
done_before() {
    if [ "$FORCE" != "1" ] && compgen -G "$1/$2" > /dev/null; then
        echo "  [skip] $1 (FORCE=1 to rerun)"
        return 0
    fi
    return 1
}

# folder name of a prompting run: the seed-42 run has no suffix
prompt_run() { [ "$2" = "42" ] && echo "$EXP_DIR/$1" || echo "$EXP_DIR/$1_seed$2"; }

log() { echo; echo "=== $(date '+%H:%M:%S') $* ==="; }