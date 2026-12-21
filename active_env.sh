#!/usr/bin/env bash


source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cord_env
export KMP_DUPLICATE_LIB_OK=TRUE

#to run: source activate_env.sh