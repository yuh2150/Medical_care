"""Gradient attribution for CNNs. It explains model output, not clinical correctness."""

from io import BytesIO

import numpy as np
import torch
from PIL import Image


def explain(model, tensor, original, *, target_index=None, method="gradcam"):
    if method not in {"gradcam", "gradcam++"}:
        raise ValueError("Unsupported XAI method")
    activation = None

    def capture(_module, _inputs, output):
        nonlocal activation
        activation = output
        activation.retain_grad()

    handle = model.gradcam_layer.register_forward_hook(capture)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            values = model(tensor)
            index = int(values.argmax(1)) if target_index is None else int(target_index)
            if not 0 <= index < values.shape[1]:
                raise ValueError("Invalid attribution target")
            values[0, index].backward()
        gradient = activation.grad
        if method == "gradcam++":
            squared, cubed = gradient.square(), gradient.pow(3)
            denominator = 2 * squared + (activation * cubed).sum((2, 3), keepdim=True)
            alpha = torch.where(
                denominator.abs() > torch.finfo(denominator.dtype).tiny,
                squared
                / torch.where(
                    denominator.abs() > torch.finfo(denominator.dtype).tiny, denominator, torch.ones_like(denominator)
                ),
                0,
            )
            weights = (alpha * gradient.relu()).sum((2, 3), keepdim=True)
        else:
            weights = gradient.mean((2, 3), keepdim=True)
        heatmap = (weights * activation).sum(1)[0].relu()
        if not torch.isfinite(heatmap).all() or float(heatmap.max().detach()) <= 0:
            raise RuntimeError("Attribution unavailable: zero or invalid gradients")
        pixels = np.uint8((heatmap / heatmap.max()).detach().cpu().numpy() * 255)
        heat = Image.fromarray(pixels).resize(original.size)
        color = np.zeros_like(np.asarray(original))
        color[..., 0] = np.asarray(heat)
        overlay = Image.fromarray(np.uint8(np.clip(np.asarray(original) * 0.55 + color * 0.45, 0, 255)))
        outputs = {}
        for name, image in {"original": original, "heatmap": heat, "overlay": overlay}.items():
            stream = BytesIO()
            image.save(stream, format="PNG")
            outputs[name] = stream.getvalue()
        return outputs
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
