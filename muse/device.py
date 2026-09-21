"""Pick the torch device. CUDA is used when an NVIDIA GPU is visible."""

from __future__ import annotations

import torch


def select_device(name: str | None = "auto") -> torch.device:
    requested = (name or "auto").strip().lower()
    if requested in {"cpu"}:
        return torch.device("cpu")
    if requested in {"cuda", "gpu", "auto"}:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if requested != "auto":
            raise RuntimeError("CUDA was requested but this PyTorch build cannot see an NVIDIA GPU.")
        return torch.device("cpu")
    return torch.device(requested)


def device_label(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        return f"{device}  {torch.cuda.get_device_name(device)}"
    return str(device)
