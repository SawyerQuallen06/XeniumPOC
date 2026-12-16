# paths for the v2 re-baseline (sourced by every rb_*.sbatch)
export PROJECT=$HOME/celljigsaw
export DATA=$PROJECT/data                                                   # outs/, regions.csv, cell_groups.csv
export OLD_DS=$PROJECT/datasets/phikon-v2_0.27mpp_224px                    # test_regions.csv, dapi_features_mb.npz
export EMB=$PROJECT/embeddings/phikon-v2_0.27mpp_224px/embeddings.npz
export TOK=$PROJECT/embeddings/phikon-v2_0.27mpp_224px_tok/embeddings.npz
export XDAPI=$HOME/xenium_dapi                                              # Xenium zip + extracted outs/
export RB=$PROJECT/rebaseline
mkdir -p $PROJECT/logs $RB
module load miniforge
conda activate celljigsaw
cd $PROJECT/rebaseline_code
