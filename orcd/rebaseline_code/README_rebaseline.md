# CellJigsaw v2 re-baseline (ORCD)

What changed vs v1: 300-um buffer around every tuning/test window (same 5 + 10 windows); expression
preprocessing (normalisation target, gene z-score, 30-PC PCA) fit on TRAIN cells only; 3 dissection seeds;
3 training seeds for headline matcher runs; one shared metrics schema -> results_master.csv.

| Step | Script | Output (in ~/celljigsaw/rebaseline) |
|---|---|---|
| splits + preprocessing | rebuild_dataset_v2.py | dataset.npz, genes.npz, preprocess_model_train.npz, windows.csv, split_map.png |
| windows + dissections | windows_v2.py | windows/<name>.npz (C_cell, C_loc, seeds 0-2) |
| nuclear-only genes (A2) | nuclear_genes.py | genes_nuclear.npz, genes_depth.npz |
| geometry-blind DAPI (A3) | dapi_cell_features.py --core-disk-um 2 | dapi_features_core.npz (+ dapi_leak_check.csv) |
| Stage-1 heads / ridge (A0, A1) | stage1_heads.py, stage1_ridge.py | stage1/<tag>/ |
| Stage-1 OT/FGW (tune, then test) | stage1_eval.py | results/stage1_<config>.csv, tuning_*.csv, chosen_*.json |
| matcher (Stage 2) | superglue_cells.py --windows-root | results/matcher_<tag>.csv |
| collect | collect_results.py | results/results_master.csv, results_summary.csv, results_paired.csv |

Run everything: `bash run_rebaseline.sh` (from ~/celljigsaw/rebaseline_code). Paths live in rb_env.sh.
Shared helpers: rb_common.py (windows, costs, solvers, metrics, test-time shuffles), identity_eval.py, run_ot.py,
evaluate.py, cell_features.py, superglue_data.py.
