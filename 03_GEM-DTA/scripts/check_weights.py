"""Offline smoke test of the released residue-level model using synthetic inputs."""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gem_dta.scripts.common import build_model
from gem_dta.utils.config import load_config


def main():
    torch.manual_seed(42)
    cfg = load_config(ROOT / "configs/review.yaml")
    model = build_model(cfg)
    state = torch.load(ROOT / "weights/geminimol_state.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    with torch.inference_mode():
        out = model(torch.randn(2, 2048), torch.randn(2, 16, 2560))
    if out["mu"].shape != (2,) or not all(torch.isfinite(v).all() for v in out.values()):
        raise ValueError("Invalid deployment model output")
    print(f"Strictly loaded {len(state)} tensors. Synthetic CPU forward pass OK.")


if __name__ == "__main__":
    main()
