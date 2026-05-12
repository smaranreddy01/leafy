# LeafyCare

LeafyCare is a plant leaf disease classification workspace. It trains image classifiers from a class-folder dataset and exports local PyTorch checkpoints for later inference.

The repository does not require the missing Git LFS checkpoint:

```text
EfficientNetV2S/models/best_model.pth
```

That file was a previously trained model artifact. If it is unavailable, train a new model locally from scratch.

## Quick Start On Windows

See [WINDOWS_SETUP.md](WINDOWS_SETUP.md) for the complete Windows setup, training, inference, and troubleshooting guide.

Minimal command flow:

```powershell
cd C:\Users\Asus\LeafyCare
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Prepare data:

```powershell
python data_preparation\dataset_audit.py --data-dir .\data --report-json .\reports\audit.json
python data_preparation\clean_dataset.py --data-dir .\data --delete
python data_preparation\curate_dataset.py --source-data-dir .\data --output-dir .\data_curated --overwrite
python data_preparation\prepare_dataset.py --source-data-dir .\data_curated --output-dir .\data_split --min-images-per-class 80 --overwrite --report-json .\reports\split.json
```

Train a laptop-friendly demo model from scratch:

```powershell
python train_efficientnet.py --architecture mobilenet_v3_large --data-dir .\data_split --output-dir .\MobileNetDemo --device cpu --demo --no-wandb
```

Predict a custom image:

```powershell
python predict.py --image .\path\to\leaf.jpg --model-path .\MobileNetDemo\models\best_model.pth --config-path .\MobileNetDemo\models\inference_config.json --device cpu --top-k 5
```

## Dataset Structure

Raw data must be organized as one folder per class:

```text
data/
  Tomato___healthy/
    image001.jpg
  Tomato___early_blight/
    image002.jpg
```

Training expects split data:

```text
data_split/
  train/
  val/
  test/
```

Use `data_preparation/prepare_dataset.py` to create the split structure.

## Training Pipeline

`train_efficientnet.py`:

- auto-detects classes from `data_split/train`
- computes dataset mean and standard deviation
- builds a torchvision model head for the detected class count
- trains in two stages
- evaluates on `data_split/test`
- exports checkpoints, plots, logs, class names, and inference config

Supported architectures:

| Architecture | Notes |
| --- | --- |
| `efficientnet_v2_s` | Default, strongest but slower |
| `efficientnet_b0` | Smaller EfficientNet baseline |
| `mobilenet_v3_large` | Best laptop demo choice |
| `convnext_tiny` | Strong alternate backbone |

By default, training starts from random initialization. To opt into torchvision ImageNet weights, pass `--pretrained-imagenet`.

## Outputs

Training writes to the selected output folder:

```text
OUTPUT_DIR/
  models/
    best_model.pth
    best_model_Stage1_FeatureExtraction.pth
    best_model_Stage2_FineTuning.pth
    class_names.json
    inference_config.json
    model.onnx
  images/
  logs/
```

Use `OUTPUT_DIR\models\best_model.pth` with `predict.py`.

## Important Notes

- Missing `.pth` files from Git LFS do not block training.
- The full dataset is not included in the repository.
- CPU training works, but use `mobilenet_v3_large --demo` for quick local testing.
- Add `--no-wandb` to avoid Weights & Biases login/network prompts.
