from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from gem_dta.data import build_dataloaders
from gem_dta.scripts.common import build_model, make_device, normalize_paths
from gem_dta.utils.config import load_config_with_overrides
from gem_dta.utils.io import ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GEM-DTA inference.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Path to best.ckpt or state dict.")
    parser.add_argument("--output", required=True, help="Prediction CSV path.")
    parser.add_argument("--split", default="test", help="Split to predict. Defaults to test.")
    parser.add_argument("--override", nargs="*", default=None, help="Dotlist config overrides.")
    args = parser.parse_args()

    cfg = normalize_paths(load_config_with_overrides(args.config, args.override))
    device = make_device(cfg)
    loaders, _, data_info = build_dataloaders(cfg["data"], int(cfg.get("seed", 42)))
    if args.split not in loaders:
        raise ValueError(f"Split {args.split!r} not available. Built splits: {list(loaders)}")

    cfg.setdefault("model", {})
    if str(cfg["model"].get("mol_dim", "auto")).lower() == "auto":
        cfg["model"]["mol_dim"] = int(data_info["mol_dim"])
    if str(cfg["model"].get("prot_dim", "auto")).lower() == "auto":
        cfg["model"]["prot_dim"] = int(data_info["prot_dim"])
    model = build_model(cfg).to(device)
    ckpt = torch.load(args.checkpoint, weights_only=True, map_location=device)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    rows = []
    with torch.no_grad():
        for batch in loaders[args.split]:
            compound_ids = batch["compound_id"]
            target_ids = batch["target_id"]
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            outputs = model(
                mol_feats=batch["mol_feats"],
                prot_feats=batch["prot_feats"],
                residue_mask=batch["residue_mask"],
                pocket_mask=batch["pocket_mask"],
            )
            mu = outputs["mu"].detach().cpu().numpy()
            logvar = outputs["logvar"].detach().cpu().numpy()
            for i in range(len(mu)):
                rows.append(
                    {
                        "compound_id": compound_ids[i],
                        "target_id": target_ids[i],
                        "pred_pic50": float(mu[i]),
                        "pred_logvar": float(logvar[i]),
                    }
                )
    output_path = Path(args.output)
    ensure_dir(output_path.parent)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Wrote predictions to {output_path}")


if __name__ == "__main__":
    main()
