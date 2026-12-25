from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_toy_data(output_dir: str | Path, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    output_dir = Path(output_dir)
    mol_dir = output_dir / "mol"
    prot_dir = output_dir / "prot"
    pocket_dir = output_dir / "pocket"
    mol_dir.mkdir(parents=True, exist_ok=True)
    prot_dir.mkdir(parents=True, exist_ok=True)
    pocket_dir.mkdir(parents=True, exist_ok=True)

    mol_dim = 32
    prot_dim = 48
    mol_features = {}
    prot_features = {}
    for c in range(12):
        feat = rng.normal(size=mol_dim).astype(np.float32)
        mol_features[f"cmp_{c:02d}"] = feat
        np.save(mol_dir / f"cmp_{c:02d}.npy", feat)
    for t in range(8):
        length = int(rng.integers(18, 34))
        feat = rng.normal(size=(length, prot_dim)).astype(np.float32)
        pocket = np.zeros(length, dtype=np.float32)
        pocket[: max(2, length // 5)] = 1.0
        rng.shuffle(pocket)
        prot_features[f"target_{t:02d}"] = feat
        np.save(prot_dir / f"target_{t:02d}.npy", feat)
        np.save(pocket_dir / f"target_{t:02d}.npy", pocket)

    rows = []
    for t in range(8):
        target = f"target_{t:02d}"
        split = "train" if t < 6 else "val" if t == 6 else "test"
        prot_signal = prot_features[target][:, :4].mean()
        for c in range(12):
            compound = f"cmp_{c:02d}"
            mol_signal = mol_features[compound][:4].mean()
            y = 6.5 + 0.8 * mol_signal + 0.9 * prot_signal + rng.normal(scale=0.12)
            rows.append(
                {
                    "compound_id": compound,
                    "target_id": target,
                    "smiles": f"C{c}N",
                    "sequence": "M" * (30 + t),
                    "y": y,
                    "split": split,
                    "assay_id": target,
                    "geminimol_feat_path": f"mol/{compound}.npy",
                    "prot_embed_path": f"prot/{target}.npy",
                    "pocket_mask_path": f"pocket/{target}.npy",
                }
            )
    csv_path = output_dir / "toy.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create synthetic GEM-DTA toy data.")
    parser.add_argument("--output-dir", default="outputs/toy_data")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    path = make_toy_data(args.output_dir, args.seed)
    print(f"Wrote toy data to {path}")


if __name__ == "__main__":
    main()
