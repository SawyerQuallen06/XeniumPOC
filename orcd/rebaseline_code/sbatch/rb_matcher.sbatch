#!/bin/bash
#SBATCH --job-name=rb_matcher
#SBATCH --partition=mit_normal_gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --array=0-14
#SBATCH --output=/home/%u/celljigsaw/logs/%x_%A_%a.out
# Stage-2 matcher on the v2 dataset; every run evaluates itself on the v2 test windows (3 dissection seeds)
# with the variants ot / no_ot / shuffle_type / shuffle_type_size  -> $RB/results/matcher_<tag>.csv
source $HOME/celljigsaw/rebaseline_code/rb_env.sh
set -e
REG="--input-dropout 0.3 --dropout 0.2 --wd 0.05 --img-hidden 256 --lr 1e-4 --warmup 200 --eval-every 100 --patience 20 --steps 20000"
C="--dataset $RB/dataset.npz --feature-file $TOK --windows-root $RB $REG"
G="--piece-expr genes"
NOTOTAL="--dapi-cols log_mean,cv,p10,p90,skew,grad,lap,bright_frac"
case $SLURM_ARRAY_TASK_ID in
  0)  python superglue_cells.py $C --tag pcs --seed 0 ;;
  1)  python superglue_cells.py $C $G --tag genes_s0 --seed 0 ;;
  2)  python superglue_cells.py $C $G --tag genes_s1 --seed 1 ;;
  3)  python superglue_cells.py $C $G --tag genes_s2 --seed 2 ;;
  4)  python superglue_cells.py $C $G --tag genes_shuffle_s0 --seed 0 --shuffle-within cell_type ;;
  5)  python superglue_cells.py $C $G --tag genes_shuffle_s1 --seed 1 --shuffle-within cell_type ;;
  6)  python superglue_cells.py $C $G --tag genes_shuffle_s2 --seed 2 --shuffle-within cell_type ;;
  7)  python superglue_cells.py $C $G --tag big_genes --seed 0 --dim 256 --layers 8 --heads 8 ;;
  8)  python superglue_cells.py $C $G --tag nuclear --seed 0 --genes-file $RB/genes_nuclear.npz ;;
  9)  python superglue_cells.py $C $G --tag nuclear_depth --seed 0 --genes-file $RB/genes_depth.npz ;;
  10) python superglue_cells.py $C $G --tag dapi_core_s0 --seed 0 --dapi-file $RB/dapi_features_core.npz $NOTOTAL ;;
  11) python superglue_cells.py $C $G --tag dapi_core_s1 --seed 1 --dapi-file $RB/dapi_features_core.npz $NOTOTAL ;;
  12) python superglue_cells.py $C $G --tag dapi_core_s2 --seed 2 --dapi-file $RB/dapi_features_core.npz $NOTOTAL ;;
  13) python superglue_cells.py $C $G --tag mb_nototal --seed 0 --dapi-file $OLD_DS/dapi_features_mb.npz $NOTOTAL ;;
  14) python superglue_cells.py $C $G --tag mb --seed 0 --dapi-file $OLD_DS/dapi_features_mb.npz ;;
esac
