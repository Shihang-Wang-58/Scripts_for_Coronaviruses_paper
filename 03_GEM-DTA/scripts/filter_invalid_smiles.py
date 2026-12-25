from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_table(path: Path) -> tuple[pd.DataFrame, str]:
    sep = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    return pd.read_csv(path, sep=sep, low_memory=False), sep


def resolve_path(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter rows with invalid SMILES from a table.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument("--invalid-report", default=None)
    args = parser.parse_args()

    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output)
    invalid_report = resolve_path(args.invalid_report) if args.invalid_report else None

    df, sep = read_table(input_path)
    if args.smiles_column not in df.columns:
        raise KeyError(f"Column {args.smiles_column!r} not found in {input_path}")

    RDLogger.DisableLog("rdApp.error")
    RDLogger.DisableLog("rdApp.warning")

    smiles_series = df[args.smiles_column].astype(str)
    validity_map: dict[str, bool] = {}
    invalid_rows: list[dict[str, str]] = []
    keep_mask: list[bool] = []
    for smiles in smiles_series:
        is_valid = validity_map.get(smiles)
        if is_valid is None:
            is_valid = Chem.MolFromSmiles(smiles) is not None
            validity_map[smiles] = is_valid
            if not is_valid:
                invalid_rows.append({args.smiles_column: smiles})
        keep_mask.append(bool(is_valid))

    filtered = df.loc[keep_mask].reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(output_path, index=False, sep=sep)

    if invalid_report is not None:
        invalid_report.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(invalid_rows).to_csv(invalid_report, index=False)

    print(f"Input rows: {len(df)}")
    print(f"Output rows: {len(filtered)}")
    print(f"Removed rows: {len(df) - len(filtered)}")
    print(f"Unique invalid SMILES: {len(invalid_rows)}")
    print(f"Wrote: {output_path}")
    if invalid_report is not None:
        print(f"Invalid report: {invalid_report}")


if __name__ == "__main__":
    main()
