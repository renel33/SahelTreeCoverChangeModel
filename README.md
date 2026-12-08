# Sahel Tree Cover Change Model

U-Net model for predicting tree canopy cover from Landsat 7/8/9 satellite imagery at 15 m resolution. This repository accompanies:

> **Expansion of Trees on Croplands in the Sahel of Niger Is Consistent with Farmer Managed Natural Regeneration** — *Nature Sustainability* (under review)

The model is trained using high-resolution PlanetScope canopy maps as pseudo-labels and applied to Landsat 7/8/9 time series to produce annual tree cover predictions across the Sahel (2000–2023). Outputs feed directly into the statistical analysis in:
https://github.com/renel33/SahelLandsatTreeCoverChangeAnalysis

Landsat preprocessing (GEE download pipeline):
https://github.com/renel33/gee_landsat_preprocessing_and_download

---

## System requirements

**Operating system:** Linux (tested on Ubuntu 20.04 and 22.04)

**Python:** 3.8 – 3.11 (tested on 3.10.12)

**GPU:** CUDA-compatible GPU required for training (tested on NVIDIA A100 and V100). Inference can run on CPU but is significantly slower (~10× per tile).

**RAM:** ≥16 GB system RAM; ≥20 GB GPU VRAM for training

Python package dependencies (exact versions tested in parentheses):

| Package | Tested version | Purpose |
|---|---|---|
| `torch` | 2.0.1+cu118 | Model training and inference |
| `torchvision` | 0.15.2 | Data transforms |
| `torchmetrics` | 1.0.3 | Evaluation metrics |
| `albumentations` | 1.3.1 | Training augmentations |
| `rasterio` | 1.3.8 | Raster I/O |
| `numpy` | 1.24.3 | Array operations |
| `scikit-image` | 0.21.0 | Image processing |

---

## Installation

```bash
git clone https://github.com/renel33/vegetation_mask_model.git
cd vegetation_mask_model
pip install -r requirements.txt
```

Install PyTorch with CUDA (recommended — replace `cu118` with your CUDA version):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**Typical install time on a normal desktop computer: ~10 minutes** (PyTorch download ~2 GB).

---

## Model weights

The trained model weights (`pytorch_model/silver_sweep_9.pt`, 124 MB) are archived at:

> **Zenodo DOI**: [10.5281/zenodo.20448197](https://doi.org/10.5281/zenodo.20448197)

Download and place in `pytorch_model/` before running inference.

---

## Demo

An end-to-end demo notebook runs the full pipeline on a 512×512 px crop of tile 9_15_3 (Maradi, Niger) — the Sahel tile with the strongest positive tree cover trend in the study — covering 23 years (2000–2023, Landsat 7 and 8/9). All required input data is included in `demo_data/`.

**Instructions:**

1. Download model weights from Zenodo ([DOI: 10.5281/zenodo.20448197](https://doi.org/10.5281/zenodo.20448197)) and place at `pytorch_model/silver_sweep_9.pt`
2. Open the notebook:

```bash
jupyter notebook demo_end_to_end.ipynb
```

Run all cells in order (Kernel → Restart & Run All).

**Expected output:** Time series plot of annual canopy cover (2000–2023), panchromatic image, early vs. late canopy cover maps, and a significance map. Summary statistics are printed in the final cell.

**Expected run time: ~5 minutes on GPU; ~20 minutes on CPU.**

---

## Repository structure

```
vegetation_mask_model/
├── demo_end_to_end.ipynb          # End-to-end demo (START HERE)
├── demo_data/
│   ├── chips_9_15_3.npy           # 512×512 px Landsat chips, 2000–2023 (24 years × 8 bands)
│   ├── all_years.npy              # Year labels for chips
│   ├── precomputed_preds_9_15_3.npy   # Reference predictions for 8 years
│   └── precomputed_years.npy      # Year labels for reference predictions
├── src/
│   ├── model.py          # U-Net architecture
│   ├── dataset.py        # PyTorch dataset class
│   ├── losses.py         # Custom loss functions (SmoothL1 + masking)
│   ├── config.py         # Training hyperparameters
│   └── core.py           # U-Net building blocks
├── scripts/
│   ├── train_unet.py     # Training entry point
│   ├── batch_predict.py  # Batch inference on Landsat tiles
│   ├── batch_predict_queue.py   # Multi-process inference queue
│   └── build_training_dataset.py # Assemble training data from PlanetScope labels
├── pytorch_model/
│   └── silver_sweep_9.pt # Trained weights (download from Zenodo — see Model weights above)
├── stats/                # Normalisation statistics for input imagery
├── predict.py            # Single-tile inference script
├── train.py              # Training script (WandB integration)
├── sweeps.py             # WandB hyperparameter sweep configuration
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Instructions for use on your own data

### Training

Edit `src/config.py` to set your data paths, then:

```bash
python train.py
```

Training uses WandB for logging — set your WandB API key or disable with `wandb.init(mode="disabled")`. **Expected run time: ~12 hours for 100 epochs on a single A100.**

### Inference (batch)

Edit the path variables at the top of `scripts/batch_predict.py`:

```python
landsat_dir = '/path/to/landsat_tiles'  # preprocessed Landsat chips from gee repo
output_dir  = '/path/to/output'
model_path  = 'pytorch_model/silver_sweep_9.pt'
```

Then:
```bash
python scripts/batch_predict.py
```

**Expected run time: ~6 hours for 4,000 Sahel tiles on 4 GPUs.**

---

## License

MIT — see [LICENSE](LICENSE).

## Citation

```
[BibTeX to be added upon publication]
```

## Contact

Rene Arum Lee — rene.arum.lee@gmail.com
