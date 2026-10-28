# CellJigsaw Simulation Plan: Xenium + H&E

**Goal:** Take a tissue where both the H&E image and per-cell expression are measured, "dissect" the cells (hide their positions), and map them back onto nuclei segmented from the H&E. Every cell's true location is known, so every result can be scored exactly.

---

## Phase 0 — Data

- [ ] Pick one 10x Xenium dataset with a post-Xenium H&E of the same section (start with the human breast dataset from Janesick et al. 2023)
- [ ] Download and identify each file:
  - [ ] Cell table (cell IDs, centroids)
  - [ ] Expression matrix (cells × genes)
  - [ ] Cell and nucleus boundaries
  - [ ] H&E image
  - [ ] Alignment / transform between H&E pixels and Xenium coordinates
  - [ ] Published cell-type annotations (if provided)
- [ ] Load everything into Python (AnnData for expression)
- [ ] **Check:** overlay Xenium cell centroids on the H&E. They should sit on nuclei.
- [ ] Note the gene panel size and the total number of cells

---

## Phase 1 — Build the board (locations)

### Segmentation
- [ ] Crop a small H&E region (~500–2,000 cells) to work on first
- [ ] Run an off-the-shelf nucleus segmentation model (StarDist or Cellpose to start)
- [ ] **Check:** overlay predicted nuclei on the H&E crop and spot-check quality

### Per-nucleus features
- [ ] Centroid (x, y)
- [ ] Area (size)
- [ ] Mean color (RGB or a stain-separated version)
- [ ] (Optional) simple texture features

### Ground truth
- [ ] Transform nucleus centroids into Xenium coordinates
- [ ] Match each nucleus to its nearest Xenium cell (with a distance cutoff)
- [ ] Record unmatched nuclei and unmatched cells
- [ ] **Check:** report the match rate (how "one-to-one" the ground truth really is)

### Location cost
- [ ] Build C_loc from nucleus centroids (Euclidean distances, or kNN graph + shortest paths)
- [ ] Normalize it

---

## Phase 2 — Make the pieces (the "dissection")

- [ ] For each cell in the crop, take its Xenium expression
- [ ] Simulate "sorter image" features (size, color) for each cell:
  - [ ] Add noise to size
  - [ ] Shift / perturb color (different instrument and stain)
  - [ ] Drop shape information (dissociated cells round up)
- [ ] **Check for leakage:** confirm perturbed features don't trivially identify each cell's true nucleus
- [ ] Hide coordinates and shuffle the cells
- [ ] Save the answer key (piece → true nucleus) separately, for evaluation only
- [ ] Write a function that produces a fresh crop + dissection on demand (many test regions)

### Expression structure cost
- [ ] Log-normalize expression
- [ ] PCA
- [ ] Build C_cell (kNN graph in PCA space + shortest paths), normalized

---

## Phase 3 — Feature cost M

### M_morph (size + color)
- [ ] Distance between each cell's simulated (size, color) and each nucleus's (size, color)
- [ ] Rescale to [0, 1]

### M_type (cell type)
- [ ] Run an H&E nucleus classifier (HoVer-Net or CellViT) → class probabilities per nucleus (h)
- [ ] Annotate cell types from expression (dataset labels, or Leiden + marker genes, or CellTypist)
- [ ] Write a mapping table: fine expression types → coarse H&E classes
- [ ] Build class probabilities per cell (q) over the same classes
- [ ] Compute M_type = −log(q · hᵀ + ε), then rescale
- [ ] **Check:** confusion matrix of expression class vs. H&E class on ground-truth pairs
- [ ] Record which classes the H&E can and can't distinguish

### Combine
- [ ] M = w₁·M_morph + w₂·M_type (each term rescaled first)
- [ ] **Check:** compare the magnitudes of M and the structure terms before solving

---

## Phase 4 — Matching baselines

- [ ] **A:** M_morph only (OT / partial OT)
- [ ] **B:** C_cell + C_loc only (de novo entropic GW)
- [ ] **C:** M_morph + C_cell + C_loc (FGW, entropic and Frank–Wolfe)
- [ ] **D:** C + M_type (FGW)
- [ ] Use partial OT wherever nuclei and cells don't match one-to-one
- [ ] Sweep α (feature vs. structure weight)
- [ ] Sweep ε (entropic runs)

---

## Phase 5 — Evaluation

- [ ] Accuracy@1, @5, @10
- [ ] Neighborhood preservation (do true neighbors stay neighbors?)
- [ ] Cell-type accuracy at placed positions
- [ ] Reliability diagram (confidence vs. accuracy)
- [ ] Per-cell entropy / uncertainty map on the tissue
- [ ] Comparison table across baselines A–D
- [ ] **Sanity check:** if baseline A is near-perfect, the perturbation in Phase 2 is too weak

---

## Phase 6 — Learned cross-modal M

- [ ] Split regions/sections into train vs. test (no overlap)
- [ ] Extract H&E crop features with a pathology foundation model (UNI)
- [ ] Train a small expression encoder + projection, contrastive (BLEEP / CLIP-style) on ground-truth pairs
- [ ] Build M_learned from embedding distances on test regions
- [ ] Rerun the best baseline with M_learned added
- [ ] Compare against baselines A–D

---

## Phase 7 — Uncertainty and region fallback

- [ ] Gumbel sampling or ε sweeps for placement distributions
- [ ] Calibrate (temperature / ε tuning on held-out regions)
- [ ] Identify ambiguous regions (high entropy)
- [ ] Implement region-level fallback for ambiguous cells
- [ ] Measure whether fallback improves reliability

---

## Scaling (later)

- [ ] Move from small crops to larger regions / whole slides
- [ ] Hierarchical matching (regions first, then cells within regions)
- [ ] GPU / low-memory OT (POT PyTorch backend or OTT-JAX)
- [ ] Repeat on additional datasets (other Xenium tissues, HEST-1k)

---

## Reading list

**Data**
- [ ] Janesick et al. 2023, *Nature Communications* (10x breast: Xenium + H&E)
- [ ] Jaume et al. 2024, HEST-1k (NeurIPS)

**Segmentation and classification**
- [ ] Cellpose (Stringer et al. 2021)
- [ ] StarDist (Schmidt et al. 2018)
- [ ] HoVer-Net (Graham et al. 2019)
- [ ] CellViT (Hörst et al. 2024)

**H&E ↔ expression**
- [ ] ST-Net (He et al. 2020)
- [ ] BLEEP (Xie et al., NeurIPS 2023)
- [ ] GHIST and DeepSpot2Cell (from the proposal)
- [ ] UNI (Chen et al. 2024)
- [ ] CLIP (Radford et al. 2021)

**Matching baselines**
- [ ] CytoSPACE (Vahid et al. 2023)
- [x] novoSpaRc
- [x] PASTE2
- [x] Gumbel-Sinkhorn
