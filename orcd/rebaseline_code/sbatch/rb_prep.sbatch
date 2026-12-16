#!/bin/bash
#SBATCH --job-name=rb_prep
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/celljigsaw/logs/%x_%j.out
# v2 dataset (300-um buffer, train-only preprocessing) + windows/dissections for seeds 0,1,2
source $HOME/celljigsaw/rebaseline_code/rb_env.sh
set -e
python rebuild_dataset_v2.py --data $DATA --embeddings $EMB --test-regions $OLD_DS/test_regions.csv --out $RB
python windows_v2.py --root $RB --seeds 0,1,2
