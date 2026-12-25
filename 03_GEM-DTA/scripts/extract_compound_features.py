from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gem_dta.features import ArrayFeatureStore, encode_ecfp4


def read_table(path: Path) -> pd.DataFrame:
    sep = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    return pd.read_csv(path, sep=sep, low_memory=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an on-disk compound feature store for GEM-DTA.")
    parser.add_argument("--input", required=True, help="Compound table or interaction table path.")
    parser.add_argument("--output-dir", required=True, help="Directory containing index.csv/features.npy/meta.json.")
    parser.add_argument("--backend", choices=["ecfp4", "geminimol", "table"], required=True)
    parser.add_argument("--key-column", default="smiles")
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument("--feature-prefix", default=None, help="For backend=table, e.g. GM_ or FP_.")
    parser.add_argument("--geminimol-repo", default="external/GeminiMol")
    parser.add_argument("--geminimol-model", default=None, help="Path to GeminiMol model directory containing GeminiMol.pt.")
    parser.add_argument(
        "--store-dtype",
        default="auto",
        choices=["auto", "float32", "float16", "uint8"],
        help="Persisted feature dtype. auto uses uint8 for ECFP4 and float32 otherwise.",
    )
    parser.add_argument(
        "--invalid-policy",
        default="error",
        choices=["error", "skip"],
        help="How to handle invalid SMILES for ECFP4 extraction.",
    )
    parser.add_argument(
        "--invalid-report",
        default=None,
        help="Optional CSV path used to save invalid rows when --invalid-policy=skip.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    df = read_table(input_path)
    if args.key_column not in df.columns:
        raise KeyError(f"Input table does not contain key column {args.key_column!r}")
    key_series = df[args.key_column].astype(str)
    unique_df = df.loc[~key_series.duplicated()].reset_index(drop=True)
    if args.backend == "ecfp4":
        if args.smiles_column not in unique_df.columns:
            raise KeyError(f"Input table does not contain smiles column {args.smiles_column!r}")
        unique_df, features = build_ecfp4_features(
            unique_df,
            key_column=args.key_column,
            smiles_column=args.smiles_column,
            invalid_policy=args.invalid_policy,
            invalid_report=resolve_optional_output(args.invalid_report),
        )
        index_df = unique_df[[args.key_column, args.smiles_column]].copy()
    elif args.backend == "table":
        prefix = args.feature_prefix or _infer_prefix(unique_df.columns.tolist())
        feature_columns = [col for col in unique_df.columns if str(col).startswith(prefix)]
        if not feature_columns:
            raise ValueError(f"No feature columns found with prefix {prefix!r}")
        features = unique_df[feature_columns].to_numpy(dtype=np.float32)
        keep_columns = [args.key_column]
        if args.smiles_column in unique_df.columns and args.smiles_column not in keep_columns:
            keep_columns.append(args.smiles_column)
        index_df = unique_df[keep_columns].copy()
    else:
        features = encode_with_geminimol(
            unique_df,
            smiles_column=args.smiles_column,
            repo_root=(PROJECT_ROOT / args.geminimol_repo).resolve(),
            model_path=_require_path(args.geminimol_model),
        )
        index_df = unique_df[[args.key_column, args.smiles_column]].copy()

    features = cast_features(features, backend=args.backend, store_dtype=args.store_dtype)
    index_df = index_df.reset_index(drop=True)
    index_df["row_idx"] = np.arange(len(index_df), dtype=int)
    meta = {
        "backend": args.backend,
        "key_column": args.key_column,
        "smiles_column": args.smiles_column,
        "feature_dim": int(features.shape[1]),
        "num_rows": int(features.shape[0]),
        "feature_dtype": str(features.dtype),
    }
    store = ArrayFeatureStore.write(output_dir, features, index_df, meta=meta)
    print(f"Wrote feature store to {store.store_dir}")
    print(f"Feature dim: {store.feature_dim}")


def encode_with_geminimol(
    df: pd.DataFrame,
    *,
    smiles_column: str,
    repo_root: Path,
    model_path: Path,
) -> np.ndarray:
    repo_pkg = repo_root / "geminimol"
    if not repo_pkg.exists():
        raise FileNotFoundError(f"GeminiMol package directory not found: {repo_pkg}")
    if not (model_path / "GeminiMol.pt").exists():
        raise FileNotFoundError(f"GeminiMol weights not found under: {model_path}")
    sys.path.insert(0, str(repo_pkg))
    try:
        from model.GeminiMol import GeminiMol
    except OSError as exc:
        raise RuntimeError(
            "Failed to import GeminiMol dependencies. This usually means the current DGL/CUDA runtime "
            "does not match the installed GeminiMol stack. GeminiMol's upstream environment expects "
            "torch==1.13.1+cu116, dgl==1.1.1+cu116, dgllife==0.3.2, and a visible CUDA 11 runtime. "
            "If you see 'libcudart.so.11.0' missing, first check whether it exists under "
            "$CONDA_PREFIX/lib and then export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH. "
            "In practice, using a separate conda environment just for GeminiMol feature extraction is "
            "the most reliable option."
        ) from exc
    except ImportError as exc:
        raise RuntimeError(
            "GeminiMol Python dependencies are incomplete. Please install the GeminiMol stack "
            "(dgl, dglgo, dgllife, and the matching torch/CUDA build) before running "
            "compound feature extraction with backend=geminimol."
        ) from exc

    encoder = GeminiMol(
        str(model_path),
        depth=0,
        custom_label=None,
        extrnal_label_list=["Cosine", "Pearson", "RMSE", "Manhattan"],
    )
    features_df = encoder.extract_features(df[[smiles_column]].copy(), smiles_column=smiles_column)
    return features_df.to_numpy(dtype=np.float32)


def _infer_prefix(columns: list[str]) -> str:
    for prefix in ["GM_", "FP_", "mol_feat_"]:
        if any(str(column).startswith(prefix) for column in columns):
            return prefix
    raise ValueError("Could not infer feature prefix. Please provide --feature-prefix explicitly.")


def _require_path(raw: str | None) -> Path:
    if not raw:
        raise ValueError("--geminimol-model is required for backend=geminimol")
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def cast_features(features: np.ndarray, *, backend: str, store_dtype: str) -> np.ndarray:
    resolved = store_dtype
    if resolved == "auto":
        resolved = "uint8" if backend == "ecfp4" else "float32"
    if resolved == "float32":
        return np.asarray(features, dtype=np.float32)
    if resolved == "float16":
        return np.asarray(features, dtype=np.float16)
    if resolved == "uint8":
        return np.asarray(features, dtype=np.uint8)
    raise ValueError(f"Unsupported store dtype: {store_dtype}")


def build_ecfp4_features(
    df: pd.DataFrame,
    *,
    key_column: str,
    smiles_column: str,
    invalid_policy: str,
    invalid_report: Path | None,
) -> tuple[pd.DataFrame, np.ndarray]:
    RDLogger.DisableLog("rdApp.error")
    RDLogger.DisableLog("rdApp.warning")
    valid_indices: list[int] = []
    invalid_rows: list[dict[str, str]] = []
    feature_rows: list[np.ndarray] = []
    for row_idx, row in df.iterrows():
        smiles = str(row[smiles_column])
        try:
            feature_rows.append(encode_ecfp4(smiles))
            valid_indices.append(int(row_idx))
        except ValueError as exc:
            if invalid_policy == "error":
                raise
            invalid_rows.append(
                {
                    key_column: str(row.get(key_column, "")),
                    smiles_column: smiles,
                    "error": str(exc),
                }
            )
    if not feature_rows:
        raise ValueError("No valid SMILES remained after ECFP4 featurization.")
    filtered_df = df.iloc[valid_indices].reset_index(drop=True)
    features = np.stack(feature_rows, axis=0)
    if invalid_rows:
        report_path = invalid_report or (PROJECT_ROOT / "outputs" / "invalid_smiles_report.csv")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(invalid_rows).to_csv(report_path, index=False)
        print(f"Skipped {len(invalid_rows)} invalid SMILES. Report: {report_path}")
    return filtered_df, features


def resolve_optional_output(raw: str | None) -> Path | None:
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


if __name__ == "__main__":
    main()
