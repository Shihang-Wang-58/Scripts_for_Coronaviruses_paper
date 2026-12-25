"""Run the pooled model on the fixed assay panel with explicitly supplied weights."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import build, objective

HERE = Path(__file__).resolve().parent


def data():
    with (HERE / "splits.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    mol = np.load(HERE.parent / "data/compounds/features.npy", allow_pickle=False)
    result = {}
    with np.load(HERE / "pooled.npz", allow_pickle=False) as pool:
        for split, size in [("train", 116), ("valid", 68), ("test", 28)]:
            items = [r for r in rows if r["split"] == split]
            protein = np.stack([pool[r["target_id"]] for r in items])
            ligand = mol[[int(r["feature_row"]) for r in items]]
            labels = np.array([float(r["negative_log_nm"]) for r in items])
            if protein.shape != (size, 2560) or ligand.shape != (size, 2048):
                raise ValueError(f"Unexpected feature shapes for {split}")
            tensors = tuple(torch.as_tensor(v, dtype=torch.float32) for v in (protein, ligand, labels))
            if not all(torch.isfinite(v).all() for v in tensors):
                raise ValueError(f"Invalid features or labels in {split}")
            result[split] = tensors
    return result, [r for r in rows if r["split"] == "test"]


def fit(model, splits, args):
    loader = DataLoader(TensorDataset(*splits["train"]), batch_size=args.batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.95, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best = math.inf
    for epoch in range(args.epochs):
        model.train()
        for protein, ligand, labels in loader:
            opt.zero_grad()
            loss = objective(model(protein, ligand), labels)
            loss.backward()
            opt.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            protein, ligand, labels = splits["valid"]
            rmse = (model(protein, ligand) - labels).square().mean().sqrt().item()
        if not math.isfinite(rmse):
            raise ValueError("Non-finite validation RMSE")
        if rmse < best:
            best = rmse
            torch.save(model.state_dict(), args.output / "best.pt")
            print(f"Epoch {epoch+1}, validation RMSE {best:.6f}")
    model.load_state_dict(torch.load(args.output / "best.pt", map_location="cpu", weights_only=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="Check the supplied pretrained weights and features")
    action.add_argument("--pretrained", type=Path, help="Pooled model state before fine-tuning")
    action.add_argument("--checkpoint", type=Path, help="Fine-tuned pooled state for the 28 test rows")
    ap.add_argument("--output", type=Path, default=HERE.parent / "outputs/pooled")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    splits, rows = data()
    model = build()
    if args.check:
        state = torch.load(HERE / "pretrained.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        with torch.no_grad():
            for split, (p, l, y) in splits.items():
                output = model(p, l)
                if output.shape != y.shape or not torch.isfinite(objective(output, y)):
                    raise ValueError(f"Failed model check on {split}")
                print(f"{split}: {len(y)} pooled feature pairs OK")
        return
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        ap.error("epochs, batch size and learning rate must be positive")
    if args.pretrained and args.pretrained.resolve() == (args.output / "best.pt").resolve():
        ap.error("Use a separate destination for the fine-tuned checkpoint")
    state = torch.load(args.checkpoint or args.pretrained, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.pretrained:
        fit(model, splits, args)
    model.eval()
    with torch.no_grad():
        p, l, _ = splits["test"]
        pred = model(p, l).tolist()
    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["compound_id", "target_id", "pred_negative_log_nm", "pred_nM"])
        for row, value in zip(rows, pred, strict=True):
            writer.writerow([row["compound_id"], row["target_id"], value, 10 ** (-value)])


if __name__ == "__main__":
    main()
