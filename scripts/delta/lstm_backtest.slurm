#!/bin/bash
# LSTM month-ahead backtest on NCSA Delta: one job-array task per (rate class, month) = 132 tasks.
# Each task trains 6 small models (plain + peak-weighted, 3 seeds) for one class and one month,
# so the whole backtest finishes in about the time of one task plus queue wait.
#
# Before submitting, edit the two lines marked CHANGE ME:
#   - --account: run `accounts` on a Delta login node and use the name under "Project"
#   - the module / environment lines, if `module avail python` shows different names
#
# One-time setup on a Delta login node (do NOT run training on the login node):
#   ssh YOURUSERNAME@dt-login.delta.ncsa.illinois.edu      # password + Duo
#   # copy this repo and the unzipped data/raw/Data folder here (scp, rsync or git clone)
#   module avail python                                    # find a Python / anaconda module
#   python3 -m venv ~/jcpl-env && source ~/jcpl-env/bin/activate
#   pip install -r requirements.txt torch
#
# Submit from the repo root:
#   mkdir -p logs && sbatch scripts/delta/lstm_backtest.slurm
#   squeue -u $USER                       # progress
#   python -m scripts.delta.merge_results # afterwards: combine results/lstm_*_scores.csv
#
# The model is small, so it uses the CPU partition (no GPU). Worst case: 132 tasks x 4 cores x 2 h
# = 1,056 core-hours (about 3% of the remaining balance); most tasks should end far sooner.

#SBATCH --job-name=jcpl-lstm
#SBATCH --account=CHANGE_ME-delta-cpu            # CHANGE ME (from the `accounts` command)
#SBATCH --partition=cpu
#SBATCH --array=0-131%44                         # 11 classes x 12 months, 44 running at once
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/lstm_%A_%a.out

CLASSES=(Res GPC GPI GSC GSI GSTC GSTI GTC GTI CIEP RSCP)
MONTHS=(2023-06 2023-07 2023-08 2023-09 2023-10 2023-11 2023-12 2024-01 2024-02 2024-03 2024-04 2024-05)
RATE=${CLASSES[$((SLURM_ARRAY_TASK_ID / 12))]}
MONTH=${MONTHS[$((SLURM_ARRAY_TASK_ID % 12))]}

# module load python                              # CHANGE ME if you use a module instead of a venv
source ~/jcpl-env/bin/activate
cd "$SLURM_SUBMIT_DIR"

# Longer training than the laptop run (up to 60 epochs, early stopping) and 3 seeds.
python -m src.lstm_model --classes "$RATE" --origins "$MONTH" --epochs 60 --patience 8 \
    --seeds 1 2 3 --threads "$SLURM_CPUS_PER_TASK" --out "lstm_${RATE}_${MONTH}"
