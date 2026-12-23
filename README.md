# Fine-tune or calibrate?

Code, data splits and result tables for the study
**"Fine-tune or calibrate? Spending a small field-label budget for reliable laboratory-to-field plant disease classification with conformal prediction"**.

Six ImageNet backbones (MobileNetV3-L, EfficientNet-B0, ResNet-50, ConvNeXt-T, Swin-T, DINOv2 ViT-S/14; 3 seeds each) are trained on
PlantVillage and tested on field images from PlantDoc (27 matched classes). A budget of *B* labelled field images per class
(*B* ∈ {6, 10, 20}) is spent on calibration only (S0), fine-tuning + calibration (S1, S2) or fine-tuning only (S3), and split conformal
prediction (LAC, RAPS; α ∈ {0.05, 0.10, 0.20}) is evaluated on held-out field images.

## Contents

| Folder | Files |
|---|---|
| `code/` | `prepare.py` (class matching, group-aware splits, duplicate audit), `train.py` (source models), `conformal.py` (conformal analysis of source models), `finetune.py` (label-budget fine-tuning), `budget_analysis.py` (S0–S3 evaluation), `cross_sim.py` (cross-dataset near-duplicate check), `config.json`, `requirements.txt` |
| `splits/` | `classes_used.csv` (27-class mapping), `pv_split.csv` (PlantVillage train/val/lab-cal/lab-test with group IDs), `pd_pool.csv` (PlantDoc pool with group IDs), duplicate-audit summaries |
| `results/` | `source_metrics.csv`, `conformal_summary_source.csv`, `budget_summary.csv`, `budget_raw.csv.gz` (one row per run), `cross_max_sim.csv` |

The scripts check the SHA-256 of the three split files, so results can be reproduced with exactly these splits.

## Data

The images are not redistributed here. Download them from the original sources and keep their licences:

- PlantVillage (without augmentation): https://data.mendeley.com/datasets/tywbtsjrjv/1
- PlantDoc: https://github.com/pratikkayal/PlantDoc-Dataset

## Running

The experiments were run on Google Colab (NVIDIA L4/A100), Python 3 and PyTorch with `timm`.

```bash
pip install -r code/requirements.txt
python code/prepare.py   --work-dir work --out-dir out
python code/train.py     --work-dir work --out-dir out
python code/conformal.py --help
python code/finetune.py  --work-dir work --out-dir out
python code/budget_analysis.py --help
```

Each script resumes from finished items in its output folder. See `--help` of each script for all options.

## Licence

Code: MIT (see `LICENSE`). Split files and result tables: CC BY 4.0.
