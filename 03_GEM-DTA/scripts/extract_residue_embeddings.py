from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gem_dta.utils.io import ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract ESM2 3B residue embeddings for GEM-DTA targets.")
    parser.add_argument("--input", required=True, help="Target table containing target_id and sequence.")
    parser.add_argument("--output-dir", required=True, help="Directory where per-target .pt files are written.")
    parser.add_argument("--model-name", default="facebook/esm2_t36_3B_UR50D")
    parser.add_argument("--target-id-column", default="target_id")
    parser.add_argument("--sequence-column", default="sequence")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "transformers is required for residue embedding extraction. Install it on the cluster before running this script."
        ) from exc

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    ensure_dir(output_dir)

    sep = "\t" if input_path.suffix.lower() in {".tsv", ".tab"} else ","
    df = pd.read_csv(input_path, sep=sep, low_memory=False)
    if args.target_id_column not in df.columns or args.sequence_column not in df.columns:
        raise KeyError(
            f"Input table must contain {args.target_id_column!r} and {args.sequence_column!r} columns."
        )
    df = df[[args.target_id_column, args.sequence_column]].copy()
    if df.isna().any().any() or args.batch_size < 1:
        raise ValueError("Supply complete target records and a positive batch size.")
    df[args.target_id_column] = df[args.target_id_column].astype(str).str.strip()
    df[args.sequence_column] = df[args.sequence_column].astype(str).str.strip()
    df = df.drop_duplicates().reset_index(drop=True)
    ids = df[args.target_id_column]
    if ids.str.casefold().duplicated().any() or not ids.str.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._ -]*").all():
        raise ValueError("Each target must have a distinct, filename-safe ID and one sequence.")
    if not df[args.sequence_column].str.fullmatch(r"[A-Za-z]+").all():
        raise ValueError("Supply nonempty, unaligned protein sequences.")

    device = _make_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name)
    model.to(device)
    model.eval()

    with torch.no_grad():
        for start in range(0, len(df), args.batch_size):
            batch_df = df.iloc[start : start + args.batch_size]
            sequences = batch_df[args.sequence_column].tolist()
            encoded = tokenizer(sequences, return_tensors="pt", padding=True, truncation=False)
            encoded = {key: value.to(device) for key, value in encoded.items()}
            outputs = model(**encoded)
            hidden = outputs.last_hidden_state.detach().cpu()
            attention_mask = encoded["attention_mask"].detach().cpu()
            for row_idx, (_, row) in enumerate(batch_df.iterrows()):
                seq = row[args.sequence_column]
                target_id = row[args.target_id_column]
                token_count = int(attention_mask[row_idx].sum().item())
                residue_len = max(token_count - 2, 0)
                residue_embeddings = hidden[row_idx, 1 : 1 + residue_len].float().clone()
                if residue_embeddings.shape[0] != len(seq):
                    raise ValueError(
                        f"Tokenizer residue length mismatch for target {target_id}: "
                        f"expected {len(seq)}, got {residue_embeddings.shape[0]}"
                    )
                payload = {
                    "target_id": target_id,
                    "sequence": seq,
                    "model_name": args.model_name,
                    "residue_embeddings": residue_embeddings,
                    "mean_representations": {36: residue_embeddings.mean(dim=0)},
                }
                torch.save(payload, output_dir / f"{target_id}.pt")
                print(f"Wrote {target_id}.pt")


def _make_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


if __name__ == "__main__":
    main()
