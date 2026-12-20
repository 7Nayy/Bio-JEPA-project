# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Bio-JEPA adapts the I-JEPA (Joint-Embedding Predictive Architecture) framework for molecular drug discovery — specifically predicting protein-ligand binding affinity (pChEMBL values) from molecular graphs without supervised signal during pre-training.

## Environment Setup

```bash
# Activate the local venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# On macOS Apple Silicon (MPS)
pip install torch torchvision
pip install torch-geometric
pip install rdkit pandas scipy pyyaml tqdm chembl-webresource-client
```

## Common Commands

```bash
# Quick smoke test (synthetic data, no downloads)
python train.py --demo

# Pre-train on ChEMBL251 (downloads automatically, 300 epochs)
python train.py --target CHEMBL251

# Pre-train on ChEMBL251 with custom epochs, skip MLP probe eval
python train.py --target CHEMBL251 --epochs 50 --no-eval

# Pre-train from a local CSV (columns: 'smiles', 'pchembl_value')
python train.py --csv path/to/molecules.csv

# Transfer learning: pre-train on ZINC250k (Phase 1)
python pretrain.py  # uses configs/pretrain_zinc.yaml

# Supervised GNN baseline (same architecture, same splits)
python baseline.py --target CHEMBL251

# Fingerprint baseline (ECFP + Random Forest / Gradient Boosting) — CPU only,
# ~20s for the full few-shot sweep, reuses the exact same split
python fingerprint_baseline.py --target CHEMBL251 \
  --save-json results/fingerprint_baseline.json
python fingerprint_baseline.py --model gbm \
  --save-json results/fingerprint_baseline_gbm.json

# Comparison table across every method evaluated on CHEMBL251
python scripts/comparer_methodes.py [--metrique rmse] [--markdown]

# Scaffold split + 5 split seeds with 95% CIs (thesis objective O2)
python fingerprint_baseline.py --split scaffold --split-seeds 42,43,44,45,46 \
  --save-json results/fingerprint_scaffold_5seeds.json
python few_shot_eval.py --checkpoint checkpoints/zinc_pretrained.pt \
  --split scaffold --split-seeds 42,43,44,45,46 \
  --save-json results/few_shot_scaffold.json

# Few-shot evaluation: Bio-JEPA frozen encoder vs GNN from scratch
python few_shot_eval.py \
  --checkpoint checkpoints/best_model.pt \
  --target CHEMBL251 \
  --save-json results/few_shot.json

# Transfer few-shot (after pretrain.py on ZINC)
python few_shot_eval.py \
  --checkpoint checkpoints/zinc_pretrained.pt \
  --target CHEMBL251 \
  --save-json results/few_shot_transfer.json

# Demo interface (Gradio, 4 tabs, non-technical) → http://127.0.0.1:7860
python app.py
```

## Architecture

### JEPA Training Loop (train.py / pretrain.py → training/trainer.py)
1. **Curriculum masking**: `mask_ratio` increases 10%→30% via cosine schedule over training
2. `context_encoder(masked_graph)` → `z_context` [with gradient]
3. `target_encoder(full_graph)` → `z_target` [EMA updated, no gradient]
4. `predictor(z_context)` → `z_pred`
5. Loss = MSE(`z_pred`, `z_target.detach()`) in L2-normalized latent space

### Key Model Components
- **`models/gnn_encoder.py`**: `GNNEncoder` — 4-layer GINEConv with residual connections, `global_mean_pool + global_max_pool` concatenated → 2× `embedding_dim`
- **`models/predictor.py`**: `Predictor` — MLP with GELU, BatchNorm, Dropout mapping `z_context → z̃_target`
- **`models/bio_jepa.py`**: `BioJEPA` — assembles context encoder (trained), target encoder (EMA copy, frozen), and predictor
- **`training/ema.py`**: `EMAUpdater` — cosine EMA momentum schedule (0.996→1.0), copies BatchNorm buffers
- **`training/trainer.py`**: `BioJEPATrainer` — AdamW + CosineAnnealingLR, Pearson r monitoring via numpy lstsq

### Data Pipeline
- **`data/mol_graph.py`**: SMILES → PyG `Data` object; `ATOM_FEATURE_DIM=29`, `BOND_FEATURE_DIM=7`
- **`data/chembl_dataset.py`**: `ChEMBLDataset` (PyG `InMemoryDataset`) + `creer_dataset_demo()` for synthetic testing
- **`data/zinc_dataset.py`**: `ZINCDataset` for unsupervised pre-training on ZINC250k

### Evaluation
- **`evaluation/metrics.py`**: `SondeMLP` (2-layer MLP probe on frozen embeddings) + `evaluer_sonde_mlp()` + `calculer_metriques()` (Pearson r, Spearman ρ, RMSE, MAE)
- **`fingerprint_baseline.py`**: ECFP (Morgan) + RandomForest/GradientBoosting under the *same* few-shot protocol. `split_identique()` replays `torch.randperm` with the same seed, so the test set is bit-for-bit the one `few_shot_eval.py` uses (asserted in `tests/`, and `--verifier-split` cross-checks against `creer_dataloaders` at runtime). No GPU, no checkpoint.
- **`data/splits.py`**: shared train/val/test splits — `creer_split(type, smiles, ...)` with `random` (replays `creer_dataloaders` exactly), `scaffold` (Bemis-Murcko, groups shuffled by seed, so repeats give a real CI) and `scaffold_tri` (deterministic, MoleculeNet-style). `resumer_split()` reports shared scaffolds and the fraction of test with an unseen scaffold.
- **`evaluation/results_io.py`**: canonical v2 schema for `results/*.json` — `construire_resultats()`, `sauver_resultats()`, `charger_resultats()` (auto-migrates legacy formats), `extraire_courbe()`, `construire_provenance()`
- For inference, use `model.encode(batch, encoder='target')` — returns L2-normalized embeddings

### Configs
- `configs/default.yaml`: ChEMBL training (batch=32, 300 epochs)
- `configs/pretrain_zinc.yaml`: ZINC250k pre-training (batch=256, 100 epochs, 95/5 split, no sonde eval)

## Key Dimensions
- `ATOM_FEATURE_DIM = 29` (11 atom type + 6 formal charge + 6 hybridization + 1 aromatic + 5 Hs)
- `BOND_FEATURE_DIM = 7` (5 bond type + 1 conjugated + 1 ring)
- `embedding_dim = 256`, `hidden_dim = 128`, `num_gnn_layers = 4`

## Two Training Protocols

**Protocol 1 — Single-target (default)**:
`train.py` → pre-trains Bio-JEPA on ChEMBL target → MLP probe evaluation

**Protocol 2 — Transfer learning**:
`pretrain.py` on ZINC250k → `few_shot_eval.py` with `--checkpoint zinc_pretrained.pt`

## Device Support
Auto-detected: CUDA → MPS (Apple Silicon) → CPU. No code changes needed.

## Demo Interface (app.py)
Gradio app for non-technical presentations (no ML/chemistry jargon in the UI). Loads `checkpoints/best_model.pt` + the local ChEMBL251 cache at startup, trains a fresh `SondeMLP` probe in-process (few seconds), then serves 4 tabs:
1. Live prediction — SMILES → predicted affinity + nearest known molecules (with name lookup via ChEMBL API, cached, 5s timeout, falls back to a local name table for the built-in examples if offline).
2. Few-shot comparison — Bio-JEPA vs. **GraphMAE/MolCLR/AttrMasking** (`results/baselines_graphmae_molclr.json`, `results/attrmasking_fewshot.json`), *not* vs. the supervised-from-scratch GNN baseline. On this dataset the supervised GNN outperforms every frozen-encoder+probe approach at every N (verified directly, not just via `results/few_shot_*.json` which are inconsistent — see below), so a fair "does pre-training help" story requires comparing against other pre-training methods, which Bio-JEPA does win once N ≥ 200.
3. UMAP — serves the precomputed `results/umap_*.png` figures as-is.
4. Drug repositioning — reads `results/repositioning_results.json` (FDA screening) into a table + bar chart.

**Results schema** — every few-shot curve in `results/` now uses one canonical schema (v2), defined in `evaluation/results_io.py`. Never parse these files with raw `json.load`; use `charger_resultats()` / `extraire_courbe()`, which migrate the legacy formats transparently.

```python
from evaluation.results_io import extraire_courbe
N, means, stds = extraire_courbe('results/few_shot_1000ep.json', 'bio_jepa')
```

- `agreger_avec_ic(valeurs)` turns per-seed measurements into `{mean, std, n, ci95_low, ci95_high}` (Student t). With one seed it returns no interval rather than a fake one.
- Writing results: `construire_resultats()` + `sauver_resultats()`; every file carries a `provenance` block (git commit, dirty flag, timestamp, library versions) for reproducibility (thesis objective O1).
- Top-level `bio_jepa` / `gnn_supervise` keys are kept as **deprecated aliases** of `methods[...]` so the Colab notebooks keep working.
- `python scripts/migrer_resultats.py [--dry-run]` rewrites legacy files on disk; `python scripts/verifier_resultats.py [--strict]` validates everything in `results/` and is the check to run in CI.

## Baseline results (CHEMBL251 / A2A, random 80/10/10 seed=42, 5 runs, Pearson r)

| Method | N=10 | N=50 | N=100 | N=200 | N=500 | N=1000 |
|---|---|---|---|---|---|---|
| **ECFP4 + Random Forest** | **0.228** | **0.532** | **0.574** | **0.606** | **0.694** | **0.738** |
| ECFP4 + Gradient Boosting | 0.125 | 0.523 | 0.542 | 0.574 | 0.663 | 0.715 |
| GNN supervised | 0.063 | 0.345 | 0.457 | 0.528 | 0.656 | 0.708 |
| Bio-JEPA (frozen + probe) | 0.045 | 0.130 | 0.174 | 0.278 | 0.464 | 0.540 |
| MolCLR | 0.093 | 0.173 | 0.223 | 0.239 | 0.259 | 0.260 |
| GraphMAE | 0.194 | 0.186 | 0.175 | 0.187 | 0.187 | 0.216 |
| AttrMasking | 0.120 | 0.128 | 0.098 | 0.102 | 0.117 | 0.107 |

**The fingerprint baseline wins at every N**, in 21 s of CPU against GPU-hours
of pre-training. This is the central caveat for the thesis write-up (O4/O5):
Bio-JEPA beats the other *SSL* methods from N ≥ 200, but neither it nor any
frozen-encoder approach beats ECFP4+RF here. Do not state "pre-training helps"
without this row in the table. Note this is still the *random* split — the
scaffold split (O2) is the next thing that could change the ranking.

## Random vs scaffold split (ECFP4+RF, 5 split seeds, Pearson r, 95% CI)

| N | random | scaffold |
|---|---|---|
| 10 | 0.307 [0.234, 0.380] | 0.305 [0.162, 0.448] |
| 50 | 0.523 [0.513, 0.532] | 0.520 [0.464, 0.577] |
| 100 | 0.578 [0.563, 0.593] | 0.608 [0.554, 0.662] |
| 200 | 0.634 [0.612, 0.656] | 0.647 [0.596, 0.698] |
| 500 | 0.708 [0.685, 0.732] | 0.700 [0.647, 0.753] |
| 1000 | 0.752 [0.729, 0.775] | 0.732 [0.698, 0.765] |

The scaffold split is verified clean: 0 scaffolds shared between train and test,
100% of test molecules have a scaffold unseen in train. Yet **the fingerprint
baseline barely degrades** (0.752 → 0.732 at N=1000). What the scaffold split
*does* change is the spread: confidence intervals are 2–4× wider, so single-seed
numbers on this dataset are not trustworthy.

This weakens the TD1's premise that random splits are strongly optimistic — at
least for a fingerprint model on A2A. The open question is whether Bio-JEPA and
the other graph methods degrade more, which needs a Colab run of
`few_shot_eval.py --split scaffold` with the real checkpoint.

**Still open on the data itself** (the schema work did not invent values): `few_shot_100ep.json` and `few_shot_transfer.json` were byte-identical before migration — one of the two runs was overwritten and must be regenerated. Their `provenance.avertissement` records this. Legacy files also have `spearman_r`/`rmse` set to `null` (never recorded) and some have `target: null`.
