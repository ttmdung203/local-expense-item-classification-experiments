#!/usr/bin/env bash
# Creates the conda environment used for every experiment in the paper:
# Python 3.10, PyTorch 2.14.1, Transformers 5.19.0, PEFT 0.21.2, Accelerate 1.15.0, scikit-learn 1.7.2.
#   bash env_setup.sh            -> environment "eicd_env"
#   bash env_setup.sh my_env     -> other name (then: export EICD_ENV=my_env before the run scripts)
set -euo pipefail

ENV_NAME="${1:-eicd_env}"
REQ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/envs/requirements.txt"

source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "$ENV_NAME already exists. Use it, or remove it first:  conda env remove -n $ENV_NAME"
    exit 1
fi

conda create -y -n "$ENV_NAME" -c conda-forge --override-channels python=3.10
conda activate "$ENV_NAME"
python -m pip install --no-cache-dir -r "$REQ"
python -c "import torch, transformers, peft, sklearn; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| scikit-learn', sklearn.__version__, '| MPS', torch.backends.mps.is_available())"
echo "Done. Activate with:  conda activate $ENV_NAME"