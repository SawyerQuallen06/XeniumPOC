#!/bin/bash
#SBATCH --job-name=rb_collect
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/home/%u/celljigsaw/logs/%x_%j.out
source $HOME/celljigsaw/rebaseline_code/rb_env.sh
python collect_results.py --root $RB
