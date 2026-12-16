#!/bin/bash
# Submit the whole v2 re-baseline as one dependency chain. Run from ~/celljigsaw/rebaseline_code:   bash run_rebaseline.sh
#   prep (dataset + windows) -> nuclear genes, DAPI core features, Stage-1 training
#   Stage-1 training -> Stage-1 evaluation;  prep + nuclear + DAPI -> matcher runs
#   everything -> collect (runs even if some jobs failed, so you always get a results_master.csv)
set -e
cd $HOME/celljigsaw/rebaseline_code
P=$(sbatch --parsable sbatch/rb_prep.sbatch)
N=$(sbatch --parsable --dependency=afterok:$P sbatch/rb_nuclear.sbatch)
D=$(sbatch --parsable --dependency=afterok:$P sbatch/rb_dapi.sbatch)
S=$(sbatch --parsable --dependency=afterok:$P sbatch/rb_stage1_train.sbatch)
E=$(sbatch --parsable --dependency=afterok:$S sbatch/rb_stage1_eval.sbatch)
M=$(sbatch --parsable --dependency=afterok:$P:$N:$D sbatch/rb_matcher.sbatch)
C=$(sbatch --parsable --dependency=afterany:$E:$M sbatch/rb_collect.sbatch)
echo "submitted: prep $P | nuclear $N | dapi $D | stage1 train $S | stage1 eval $E | matcher $M | collect $C"
echo "check with: squeue -u $USER"
