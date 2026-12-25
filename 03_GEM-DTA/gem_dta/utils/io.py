from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def resolve_path(path: str | Path, *roots: str | Path | None) -> Path:
    candidate = Path(path)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    for root in roots:
        if root is None:
            continue
        joined = Path(root) / candidate
        if joined.exists():
            return joined
        if candidate.is_absolute():
            basename_joined = Path(root) / candidate.name
            if basename_joined.exists():
                return basename_joined
    return candidate


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: str | Path, payload: dict[str, Any]) -> Path:
    out = Path(path)
    ensure_dir(out.parent)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return out


def load_array(
    path: str | Path,
    esm_layer: int = 36,
    require_residue_embeddings: bool = False,
) -> np.ndarray:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path, mmap_mode=None)
    elif suffix == ".npz":
        data = np.load(path)
        arr = data[data.files[0]]
    elif suffix in {".pt", ".pth"}:
        arr = _load_torch_array(path, esm_layer=esm_layer, require_residue_embeddings=require_residue_embeddings)
    else:
        raise ValueError(f"Unsupported feature file type: {path}")
    arr = np.asarray(arr, dtype=np.float32)
    if require_residue_embeddings and (arr.ndim != 2 or arr.shape[0] < 2):
        raise ValueError(f"Expected residue-level features in {path}, got {arr.shape}")
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D feature array after loading {path}, but got shape {tuple(arr.shape)}")
    return arr


def _load_torch_array(path: Path, esm_layer: int, require_residue_embeddings: bool) -> np.ndarray:
    obj: Any = torch.load(path, weights_only=True, map_location="cpu")
    if isinstance(obj, torch.Tensor):
        return _to_numpy(obj)
    if not isinstance(obj, dict):
        raise TypeError(f"Unsupported torch object in {path}: {type(obj)}")

    if "residue_embeddings" in obj:
        return _to_numpy(obj["residue_embeddings"])
    if "embeddings" in obj:
        arr = _to_numpy(obj["embeddings"])
        if require_residue_embeddings and arr.ndim < 2:
            raise ValueError(f"{path} only contains pooled embeddings, but residue embeddings are required.")
        return arr
    if "representations" in obj and esm_layer in obj["representations"]:
        return _to_numpy(obj["representations"][esm_layer])
    if "mean_representations" in obj and esm_layer in obj["mean_representations"]:
        if require_residue_embeddings:
            raise ValueError(
                f"{path} only contains mean_representations[{esm_layer}], but residue embeddings are required."
            )
        return _to_numpy(obj["mean_representations"][esm_layer])

    if require_residue_embeddings:
        raise ValueError(f"{path} does not contain residue-level embeddings.")
    first = next(iter(obj.values()))
    return _to_numpy(first)


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)
