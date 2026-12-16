#!/bin/bash
#SBATCH --job-name=rb_dapi
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/celljigsaw/logs/%x_%j.out
# geometry-blind DAPI: features in a fixed 2-um core disk (masked blur), then the H&E->DAPI leak check
source $HOME/celljigsaw/rebaseline_code/rb_env.sh
set -e
python dapi_cell_features.py --dataset $RB/dataset.npz --dapi $XDAPI/outs/morphology_focus.ome.tif \
    --nuclei $XDAPI/outs/nucleus_boundaries.parquet --blur-um 0.75 --core-disk-um 2.0 --out dapi_features_core.npz
python dapi_leak_check.py --dataset $RB/dataset.npz --feature-file $TOK --dapi $RB/dapi_features_core.npz $OLD_DS/dapi_features_mb.npz
