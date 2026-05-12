#!/usr/bin/env python3
"""Run Leafy image classification inference on one image or a folder."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from train_efficientnet import build_model, get_eval_transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(description="Predict plant disease classes")
    parser.add_argument(
        "--image",
        "--input",
        dest="input_path",
        required=True,
        help="Path to a leaf image or a directory of images",
    )
    parser.add_argument(
        "--model-path",
        default="./EfficientNetV2S/models/best_model.pth",
        help="Path to a trained PyTorch checkpoint",
    )
    parser.add_argument(
        "--config-path",
        default=None,
        help="Path to inference_config.json. Defaults to the checkpoint folder.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of classes to show")
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional path to save predictions as JSON",
    )
    return parser.parse_args()


def choose_device(requested):
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but PyTorch cannot see a CUDA GPU.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_json(path):
    with open(path, "r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def find_config_path(model_path, config_path):
    if config_path:
        return Path(config_path)
    candidate = model_path.parent / "inference_config.json"
    return candidate if candidate.exists() else None


def image_paths(input_path):
    input_path = Path(input_path)
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            path
            for path in input_path.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    raise FileNotFoundError(f"Input image or directory not found: {input_path}")


def load_model(config, checkpoint, device):
    architecture = config.get("architecture") or checkpoint.get("architecture")
    class_names = config.get("class_names") or checkpoint.get("class_names")
    if not architecture:
        raise ValueError("Missing architecture in checkpoint/config.")
    if not class_names:
        raise ValueError("Missing class_names in checkpoint/config.")

    model = build_model(
        architecture,
        len(class_names),
        device,
        pretrained=False,
        freeze_backbone=False,
    )
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    cleaned_state_dict = {
        key.replace("_orig_mod.", ""): value for key, value in state_dict.items()
    }
    model.load_state_dict(cleaned_state_dict)
    model.eval()
    return model, architecture, class_names


def predict_image(model, transform, class_names, path, top_k, device):
    with Image.open(path) as image:
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = F.softmax(logits, dim=1)[0]

    k = min(top_k, len(class_names))
    scores, indices = torch.topk(probabilities, k)
    return [
        {
            "class_name": class_names[index.item()],
            "confidence": float(score.item()),
        }
        for score, index in zip(scores.cpu(), indices.cpu())
    ]


def main():
    args = parse_args()
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}. Train first with train_efficientnet.py."
        )

    device = choose_device(args.device)
    checkpoint = load_checkpoint(model_path, device)
    config_path = find_config_path(model_path, args.config_path)
    config = load_json(config_path) if config_path else {}

    model, architecture, class_names = load_model(config, checkpoint, device)
    image_size = int(config.get("image_size") or checkpoint.get("image_size") or 224)
    mean = config.get("mean") or [0.485, 0.456, 0.406]
    std = config.get("std") or [0.229, 0.224, 0.225]
    transform = get_eval_transforms(image_size, mean, std)

    paths = image_paths(args.input_path)
    if not paths:
        raise FileNotFoundError(f"No supported image files found under: {args.input_path}")

    print(f"Model: {model_path}")
    print(f"Architecture: {architecture}")
    print(f"Classes: {len(class_names)}")
    print(f"Device: {device}")
    print("")

    results = []
    for path in paths:
        predictions = predict_image(model, transform, class_names, path, args.top_k, device)
        results.append({"image": str(path), "predictions": predictions})
        best = predictions[0]
        print(f"{path}")
        print(f"  top-1: {best['class_name']} ({best['confidence']:.2%})")
        for prediction in predictions[1:]:
            print(f"         {prediction['class_name']} ({prediction['confidence']:.2%})")
        print("")

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved JSON predictions to: {output_path}")


if __name__ == "__main__":
    main()
