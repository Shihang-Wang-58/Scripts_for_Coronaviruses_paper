from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gem_dta.data import prepare_bindingdb_interactions


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare canonical BindingDB interaction tables for GEM-DTA.")
    parser.add_argument("--input", default="data/raw/bindingdb/cleaned_bindingdb_data_20241216.tsv")
    parser.add_argument("--fasta", default="data/raw/bindingdb/BindingDBTargetSequences.fasta")
    parser.add_argument("--output-dir", default="data/processed/bindingdb")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    args = parser.parse_args()

    outputs = prepare_bindingdb_interactions(
        PROJECT_ROOT / args.input,
        PROJECT_ROOT / args.fasta,
        PROJECT_ROOT / args.output_dir,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    for key, value in outputs.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
