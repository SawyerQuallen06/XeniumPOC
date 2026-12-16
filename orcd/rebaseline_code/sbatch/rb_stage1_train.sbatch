#!/bin/bash
#SBATCH --job-name=rb_s1train
#SBATCH --partition=mit_normal_gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --array=0-4
#SBATCH --output=/home/%u/celljigsaw/logs/%x_%A_%a.out
# Stage-1 heads (GPU) and the ridge baseline (task 4, CPU work on the GPU node)
source $HOME/celljigsaw/rebaseline_code/rb_env.sh
set -e
case $SLURM_ARRAY_TASK_ID in
  0) python stage1_heads.py --root $RB --features cls+c4 --feature-file $TOK --target-expr pcs   --tag pcs_c4 ;;
  1) python stage1_heads.py --root $RB --features cls+c4 --feature-file $TOK --target-expr genes --tag genes_c4 ;;
  2) python stage1_heads.py --root $RB --features cls                       --target-expr genes --tag genes_cls ;;
  3) python stage1_heads.py --root $RB --features cls+c4 --feature-file $TOK --target-expr genes --tag genes_c4_shuffle --shuffle-within cell_type ;;
  4) python stage1_ridge.py --root $RB --feature-file $TOK ;;
esac
