# SimCLR + ResNet-32 Thesis Experiment

This repository contains an experimental pipeline for a thesis focused on image classification with:
- small labeled subsets,
- large unlabeled data,
- self-supervised pretraining with SimCLR,
- and downstream classifier training on CIFAR-10.

The workflow supports:
1. SimCLR pretraining,
2. frozen linear evaluation,
3. warm-started joint fine-tuning,
4. full supervised fine-tuning baseline,
5. summary tables and thesis-ready visual reports.

## Project goals

- Compare representation quality and downstream performance across training strategies.
- Measure how augmentation strength and labeled subset size affect accuracy.
- Produce reproducible outputs for thesis tables, charts, and analysis.

## Main entry points

- Full pipeline:
  - `python main_pipeline.py`
- Documented step-by-step pipeline runner:
  - `python run_pipeline_step_by_step.py`
- SimCLR only:
  - `python main_simclr.py --device cuda --num-workers 6`
- Classifier only:
  - `python main_classifier.py <model_path>`

## Experiment setup (current conventions)

- Augmentation levels: `low`, `medium`, `high`
- Labeled subset sizes: `500`, `1000`, `5000`, `10000`
- Classifier modes:
  - `frozen`
  - `encoder_finetune_frozen_cls`
  - `finetune`

## Requirements

Python 3.10+ is recommended.

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick start

### 1) Clone and enter repository

```bash
git clone <your-repo-url>
cd resnet32
```

### 2) Create and activate a virtual environment (optional but recommended)

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3) Install dependencies

```bash
pip install -r requirements.txt
```

### 4) Run a fast rebuild of classifier stages (reuse existing SimCLR checkpoint)

```bash
python run_pipeline_step_by_step.py --cleanup-classifiers --skip-simclr --num-workers 6
```

### 5) Run full pipeline from scratch

```bash
python main_pipeline.py
```

## Data

The repository expects CIFAR-10 under:
- `data/cifar-10-batches-py/`

If missing, scripts may attempt to download CIFAR-10 automatically.

## Repository structure

- `main_pipeline.py` - authoritative end-to-end pipeline orchestrator.
- `run_pipeline_step_by_step.py` - executable runbook for each pipeline stage.
- `main_simclr.py` - standalone SimCLR pretraining entry point.
- `main_classifier.py` - standalone downstream classifier training.
- `data.py` - CIFAR-10 dataset handling and augmentation policy.
- `models.py` - ResNet-32 backbone and model heads.
- `trainers.py` - training/evaluation loops.
- `models/` - generated checkpoints and summaries.
- `diagrams/` - generated thesis diagrams and charts.
- `thesis/` - thesis assets and templates.

## Outputs

Typical generated artifacts include:
- model checkpoints (`.pth`) in `models/`
- pipeline state in `models/pipeline_state.json`
- comparison summaries in text/JSON/CSV
- plots and diagrams in `diagrams/`

## Reproducibility and resume

- Seed handling is integrated in the pipeline.
- Resume state is stored in `models/pipeline_state.json`.
- Multi-seed runs are supported via `run_pipeline_step_by_step.py --seeds ...`.

## Notes

- Running the full pipeline is compute-heavy and may overwrite generated outputs.
- For iterative work, prefer `--skip-simclr` with an existing SimCLR checkpoint.
- Use GPU (`--device cuda`) when available for practical training time.

## License

Add your preferred license (for example MIT) in a `LICENSE` file.

## Author

Thesis project by: [Your Name]
