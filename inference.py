from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model import UNet


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_state_dict(checkpoint):
    # Supports either a raw state_dict or common wrapped checkpoint formats.
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model", "net"):
            value = checkpoint.get(key)
            if isinstance(value, dict) and value:
                return value
        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint
    raise ValueError(
        "Unsupported checkpoint format. Expected a state_dict or a dictionary "
        "containing model_state_dict/state_dict."
    )


def load_model(checkpoint_path, config, device):
    base = int(config.get("base_channels", config.get("base", 16)))
    model = UNet(base=base).to(device)

    # weights_only is supported by current PyTorch; fallback keeps compatibility
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    state = _extract_state_dict(checkpoint)

    # Handle DataParallel checkpoints, if present.
    if state and all(k.startswith("module.") for k in state.keys()):
        state = {k[len("module."):]: v for k, v in state.items()}

    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def predict_image(model, image_pil, image_size, threshold, device):
    """Returns original grayscale image, full-resolution probabilities and binary mask."""
    original = image_pil.convert("L")
    original_array = np.asarray(original, dtype=np.uint8)
    width, height = original.size

    resized = original.resize(
        (image_size, image_size),
        Image.Resampling.BILINEAR
    )
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = model(tensor)
        probs_small = torch.sigmoid(logits)
        probs = F.interpolate(
            probs_small,
            size=(height, width),
            mode="bilinear",
            align_corners=False
        )[0, 0].cpu().numpy()

    mask = probs >= float(threshold)
    return original_array, probs, mask


def make_overlay(gray_image, mask, alpha=0.55):
    rgb = np.repeat(gray_image[..., None], 3, axis=2).astype(np.uint8)
    red = np.zeros_like(rgb)
    red[..., 0] = 255
    result = rgb.copy()
    result[mask] = (
        (1 - alpha) * rgb[mask].astype(np.float32)
        + alpha * red[mask].astype(np.float32)
    ).clip(0, 255).astype(np.uint8)
    return result
