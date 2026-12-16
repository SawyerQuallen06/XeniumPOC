#!/bin/bash
#SBATCH --job-name=rb_s1eval
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-6
#SBATCH --output=/home/%u/celljigsaw/logs/%x_%A_%a.out
# Stage-1 OT/FGW: tune on the 5 tuning windows, then test once (10 windows x 3 seeds)
source $HOME/celljigsaw/rebaseline_code/rb_env.sh
set -e
CONFIGS=(s1_pcs s1_pcs_size s1_cls_genes s1_genes s1_genes_shuffle a0_ridge_genes type_oracle)
python stage1_eval.py --root $RB --config ${CONFIGS[$SLURM_ARRAY_TASK_ID]}
