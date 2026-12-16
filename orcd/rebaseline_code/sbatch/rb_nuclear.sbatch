#!/bin/bash
#SBATCH --job-name=rb_nuclear
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/celljigsaw/logs/%x_%j.out
# A2: nucleus-only and depth-matched gene expression (needs rb_prep's dataset.npz + genes.npz)
source $HOME/celljigsaw/rebaseline_code/rb_env.sh
set -e
python nuclear_genes.py --transcripts $XDAPI/outs/transcripts.parquet --dataset $RB/dataset.npz
