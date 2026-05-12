# LeafyCare Windows Local Setup

This repository can run without the missing Git LFS checkpoint:

`EfficientNetV2S/models/best_model.pth`

That file was a trained model artifact only. It is not required to train a new model. The project now defaults to training from scratch and only uses ImageNet weights if you explicitly pass `--pretrained-imagenet`.

## What This Project Contains

- `train_efficientnet.py`: main training pipeline for image classification.
- `predict.py`: single-image or folder inference script.
- `data_preparation/`: dataset audit, cleanup, curation, and train/val/test splitting tools.
- `configs/dataset_curation/`: class merge/drop rules.
- `EfficientNetV2S/`, `EfficientNetB0/`, `MobileNetV3Large/`, `ConvNeXtTiny/`: training output folders created by the trainer.

## Model Architecture

The default trainer uses a torchvision backbone with a custom classifier head:

- `efficientnet_v2_s` by default.
- Optional: `efficientnet_b0`, `mobilenet_v3_large`, `convnext_tiny`.
- The classifier head is replaced to match the number of class folders found in `data_split/train`.
- From-scratch training keeps the backbone trainable from the first epoch.
- Transfer learning is optional with `--pretrained-imagenet`.

## Dataset Requirements

The raw dataset must be a class-folder image dataset:

```text
data/
  Tomato___healthy/
    image001.jpg
  Tomato___early_blight/
    image002.jpg
  Potato___healthy/
    image003.png
```

After preparation, training expects:

```text
data_split/
  train/
    ClassName/
  val/
    ClassName/
  test/
    ClassName/
```

The class name is taken directly from the folder name. The model can train on the full 101-class Leafy dataset, a curated subset, or a small demo dataset, as long as this structure is followed.

## Recommended Python Version

Use Python 3.11 on Windows. Python 3.10 should also work, but 3.11 is the safest current choice for PyTorch and the supporting packages.

Verify Python is installed:

```powershell
py -3.11 --version
```

If `py` is unavailable, install Python from https://www.python.org/downloads/windows/ and enable "Add python.exe to PATH".

## Environment Setup

From the repository root:

```powershell
cd C:\Users\Asus\LeafyCare
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install CPU-only PyTorch for the broadest Windows compatibility:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

For NVIDIA GPU training, install the CUDA PyTorch build instead of the CPU command. Use the command from https://pytorch.org/get-started/locally/ that matches your CUDA version, then run:

```powershell
pip install -r requirements.txt
```

## Dataset Download / Setup

This repo does not include the training images. You have two practical options.

Option A: full or curated dataset

1. Download the source dataset manually from Kaggle or your dataset provider.
2. Extract it so each class is a direct child folder under:

```text
C:\Users\Asus\LeafyCare\data
```

3. Run the preparation pipeline:

```powershell
python data_preparation\dataset_audit.py --data-dir .\data --report-json .\reports\audit.json
python data_preparation\clean_dataset.py --data-dir .\data --delete
python data_preparation\curate_dataset.py --source-data-dir .\data --output-dir .\data_curated --overwrite
python data_preparation\prepare_dataset.py --source-data-dir .\data_curated --output-dir .\data_split --min-images-per-class 80 --overwrite --report-json .\reports\split.json
```

Option B: quick custom demo dataset

Create at least two class folders under `data`, with several images in each:

```text
data/
  Healthy/
  Diseased/
```

Then split with a lower threshold:

```powershell
python data_preparation\prepare_dataset.py --source-data-dir .\data --output-dir .\data_split --min-images-per-class 2 --overwrite
```

Option C: small Chili demo dataset from Kaggle

```powershell
python download_chili_source.py --output-dir .\data --overwrite
python data_preparation\prepare_dataset.py --source-data-dir .\data --output-dir .\data_split --min-images-per-class 2 --overwrite
```

This requires `kagglehub` and may require Kaggle access depending on your account/session.

## Laptop Demo Training

This is the fastest local smoke test. It trains from scratch, uses CPU-safe settings, skips W&B, and avoids the LR finder:

```powershell
python train_efficientnet.py --architecture mobilenet_v3_large --data-dir .\data_split --output-dir .\MobileNetDemo --device cpu --demo --no-wandb
```

Expected outputs:

```text
MobileNetDemo/
  models/
    best_model.pth
    class_names.json
    inference_config.json
    model.onnx
  images/
    training_history.png
    confusion_matrix.png
    per_class_metrics.png
  logs/
    full_training_log.txt
    classification_report.txt
```

## Full Training

EfficientNetV2-S from scratch:

```powershell
python train_efficientnet.py --architecture efficientnet_v2_s --data-dir .\data_split --output-dir .\EfficientNetV2S --no-wandb --skip-lr-finder
```

Optional transfer learning with ImageNet weights:

```powershell
python train_efficientnet.py --architecture efficientnet_v2_s --data-dir .\data_split --output-dir .\EfficientNetV2S --pretrained-imagenet --no-wandb
```

Use transfer learning only if torchvision can download or already has cached ImageNet weights. It is not required for this repo to function.

## Inference On A Custom Leaf Image

After training, run:

```powershell
python predict.py --image .\path\to\leaf.jpg --model-path .\EfficientNetV2S\models\best_model.pth --config-path .\EfficientNetV2S\models\inference_config.json --device cpu --top-k 5
```

For a demo model trained with `--output-dir .\MobileNetDemo`:

```powershell
python predict.py --image .\path\to\leaf.jpg --model-path .\MobileNetDemo\models\best_model.pth --config-path .\MobileNetDemo\models\inference_config.json --device cpu --top-k 5
```

Predict a folder of images and save JSON:

```powershell
python predict.py --image .\test_images --model-path .\MobileNetDemo\models\best_model.pth --config-path .\MobileNetDemo\models\inference_config.json --device cpu --output-json .\reports\predictions.json
```

## Where Models Are Saved

The trainer writes artifacts under the output folder:

- Final checkpoint: `OUTPUT_DIR\models\best_model.pth`
- Stage 1 checkpoint: `OUTPUT_DIR\models\best_model_Stage1_FeatureExtraction.pth`
- Stage 2 checkpoint: `OUTPUT_DIR\models\best_model_Stage2_FineTuning.pth`
- Class names: `OUTPUT_DIR\models\class_names.json`
- Inference settings: `OUTPUT_DIR\models\inference_config.json`

To load the model later, pass both `best_model.pth` and `inference_config.json` to `predict.py`.

## Exact Command Order

```powershell
cd C:\Users\Asus\LeafyCare
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Put class-folder images under .\data first.
python data_preparation\dataset_audit.py --data-dir .\data --report-json .\reports\audit.json
python data_preparation\clean_dataset.py --data-dir .\data --delete
python data_preparation\curate_dataset.py --source-data-dir .\data --output-dir .\data_curated --overwrite
python data_preparation\prepare_dataset.py --source-data-dir .\data_curated --output-dir .\data_split --min-images-per-class 80 --overwrite --report-json .\reports\split.json

python train_efficientnet.py --architecture mobilenet_v3_large --data-dir .\data_split --output-dir .\MobileNetDemo --device cpu --demo --no-wandb
python predict.py --image .\path\to\leaf.jpg --model-path .\MobileNetDemo\models\best_model.pth --config-path .\MobileNetDemo\models\inference_config.json --device cpu --top-k 5
```

## Likely Failure Points And Fixes

- `python` or `py` is not recognized: install Python 3.11 and enable PATH, then reopen PowerShell.
- PowerShell blocks venv activation: run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.
- `EfficientNetV2S/models/best_model.pth` is missing: this is expected after the LFS failure. Train a new model first.
- `Training directory not found`: run `prepare_dataset.py` and confirm `data_split\train`, `data_split\val`, and `data_split\test` exist.
- `No class folders found`: your dataset is nested one folder too deep. Move class folders directly under `data`.
- Very slow CPU training: use `--architecture mobilenet_v3_large --demo --device cpu --skip-lr-finder`.
- Out of memory: lower `--s1-batch`, `--s2-batch`, `--s1-img-size`, and `--s2-img-size`, or use `--demo`.
- W&B login prompt or network errors: add `--no-wandb`.
- ImageNet download error: remove `--pretrained-imagenet`; from-scratch training does not need it.
- `kagglehub` errors: install with `pip install kagglehub` and authenticate Kaggle if the dataset requires it.
