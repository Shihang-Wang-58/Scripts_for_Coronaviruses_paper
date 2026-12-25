from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from gem_dta.features import ECFP4Featurizer, open_feature_store
from gem_dta.utils.io import load_array, resolve_path


CANONICAL_ALIASES = {
    "compound_id": ["compound_id", "BindingDB Reactant_set_id", "ID", "Compound", "compound"],
    "target_id": ["target_id", "Target ID", "Target Name", "target", "Protein"],
    "target_name": ["target_name", "Target Name"],
    "smiles": ["smiles", "SMILES", "Ligand SMILES", "Ligand_SMILES"],
    "sequence": ["sequence", "Sequence"],
    "y": ["y", "pIC50", "pic50", "Negative Log Affinity", "Affinity (nM)"],
    "split": ["split", "data_split"],
    "assay_id": ["assay_id", "Assay ID", "kind"],
    "geminimol_feat_path": ["geminimol_feat_path", "mol_feat_path", "compound_feature_path"],
    "prot_embed_path": ["prot_embed_path", "Feature File Path", "protein_feature_path"],
    "pocket_mask_path": ["pocket_mask_path"],
}


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    sep = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    return pd.read_csv(path, sep=sep, low_memory=False)


def canonicalize_columns(
    df: pd.DataFrame,
    column_map: dict[str, str] | None = None,
    label_column: str | None = None,
) -> pd.DataFrame:
    df = df.copy()
    column_map = column_map or {}
    renames: dict[str, str] = {}
    valid_targets = set(CANONICAL_ALIASES)
    for left, right in column_map.items():
        if left in valid_targets and right in df.columns:
            renames[right] = left
        elif right in valid_targets and left in df.columns:
            renames[left] = right
    if label_column:
        if label_column in df.columns:
            renames[label_column] = "y"
        elif label_column in CANONICAL_ALIASES and label_column in df.columns:
            renames[label_column] = "y"
    if renames:
        df = df.rename(columns=renames)
    for target, aliases in CANONICAL_ALIASES.items():
        if target in df.columns:
            continue
        for alias in aliases:
            if alias in df.columns:
                df = df.rename(columns={alias: target})
                break
    return df


def transform_y(series: pd.Series, transform: str) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if transform == "pic50_from_nm":
        values = values.where(values > 0)
        return 9.0 - np.log10(values)
    if transform == "negative_log_nm_to_pic50":
        return values + 9.0
    if transform == "already_pic50":
        return values
    if transform == "none":
        return values
    raise ValueError(f"Unknown y_transform: {transform}")


def aggregate_duplicates(df: pd.DataFrame, method: str) -> pd.DataFrame:
    if method == "none":
        return df
    group_cols = [col for col in ["compound_id", "target_id", "assay_id"] if col in df.columns]
    if len(group_cols) < 2:
        return df
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    first_cols = [c for c in df.columns if c not in numeric_cols and c not in group_cols]
    grouped = df.groupby(group_cols, dropna=False)
    if method == "mean":
        numeric = grouped[numeric_cols].mean(numeric_only=True).reset_index()
    elif method == "median":
        numeric = grouped[numeric_cols].median(numeric_only=True).reset_index()
    elif method == "keep_best":
        idx = grouped["y"].idxmax()
        return df.loc[idx].reset_index(drop=True)
    else:
        raise ValueError(f"Unknown duplicate aggregation: {method}")
    first = grouped[first_cols].first().reset_index()
    return pd.merge(first, numeric, on=group_cols, how="left")


def split_dataframe(df: pd.DataFrame, cfg: dict[str, Any], seed: int) -> dict[str, pd.DataFrame]:
    split_col = cfg.get("split_column", "split")
    if split_col in df.columns:
        return {
            "train": df[df[split_col].astype(str).str.lower().eq("train")].reset_index(drop=True),
            "val": df[df[split_col].astype(str).str.lower().isin(["val", "valid", "validation"])].reset_index(drop=True),
            "test": df[df[split_col].astype(str).str.lower().eq("test")].reset_index(drop=True),
        }

    rng = np.random.default_rng(seed)
    val_ratio = float(cfg.get("val_ratio", 0.1))
    test_ratio = float(cfg.get("test_ratio", 0.1))
    strategy = cfg.get("split_strategy", "random")
    split_key = cfg.get("split_key", "target_id")
    if strategy == "target" and split_key in df.columns:
        units = np.asarray(sorted(df[split_key].dropna().astype(str).unique()))
        rng.shuffle(units)
        n_test = max(1, int(round(len(units) * test_ratio)))
        n_val = max(1, int(round(len(units) * val_ratio)))
        test_units = set(units[:n_test])
        val_units = set(units[n_test : n_test + n_val])
        key_values = df[split_key].astype(str)
        return {
            "train": df[~key_values.isin(test_units | val_units)].reset_index(drop=True),
            "val": df[key_values.isin(val_units)].reset_index(drop=True),
            "test": df[key_values.isin(test_units)].reset_index(drop=True),
        }

    perm = rng.permutation(len(df))
    n_test = int(round(len(df) * test_ratio))
    n_val = int(round(len(df) * val_ratio))
    test_idx = perm[:n_test]
    val_idx = perm[n_test : n_test + n_val]
    train_idx = perm[n_test + n_val :]
    return {
        "train": df.iloc[train_idx].reset_index(drop=True),
        "val": df.iloc[val_idx].reset_index(drop=True),
        "test": df.iloc[test_idx].reset_index(drop=True),
    }


def prepare_dataframe(path: str | Path, cfg: dict[str, Any], seed: int) -> dict[str, pd.DataFrame]:
    df = canonicalize_columns(read_table(path), cfg.get("column_map"), cfg.get("label_column"))
    required = ["compound_id", "target_id", "y"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after canonicalization: {missing}")
    df["compound_id"] = df["compound_id"].astype(str)
    df["target_id"] = df["target_id"].astype(str)
    if "smiles" in df.columns:
        df["smiles"] = df["smiles"].astype(str).str.strip()
    if "sequence" in df.columns:
        df["sequence"] = df["sequence"].astype(str).str.strip()
    if "assay_id" not in df.columns:
        df["assay_id"] = df["target_id"]
    df["y"] = transform_y(df["y"], cfg.get("y_transform", "already_pic50"))
    df = df.dropna(subset=["compound_id", "target_id", "y"]).reset_index(drop=True)
    df = aggregate_duplicates(df, cfg.get("duplicate_aggregation", "none"))
    return split_dataframe(df, cfg, seed)


class DTADataset(Dataset):
    def __init__(self, df: pd.DataFrame, cfg: dict[str, Any], base_dir: str | Path) -> None:
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.base_dir = Path(base_dir)
        self.compound_backend = str(cfg.get("compound_backend", "auto")).lower()
        self.compound_feature_key = str(cfg.get("compound_feature_key", "smiles"))
        self.compound_feature_store = open_feature_store(cfg.get("compound_feature_store"), self.compound_feature_key)
        self.compound_feature_path_column = str(cfg.get("compound_feature_path_column", "geminimol_feat_path"))
        self.mol_feature_root = cfg.get("mol_feature_root")
        self.prot_feature_root = cfg.get("prot_feature_root")
        self.pocket_mask_root = cfg.get("pocket_mask_root")
        self.esm_layer = int(cfg.get("esm_layer", 36))
        self.require_residue_embeddings = bool(cfg.get("require_residue_embeddings", False))
        self.protein_path_column = str(cfg.get("protein_path_column", "prot_embed_path"))
        self.protein_path_template = cfg.get("protein_path_template")
        prefixes = cfg.get("mol_feature_prefixes")
        if prefixes is None:
            prefixes = [cfg.get("mol_feature_prefix", "mol_feat_"), "GM_", "FP_"]
        self.mol_feature_prefixes = [prefix for prefix in prefixes if prefix]
        self.mol_columns = cfg.get("mol_feature_columns") or [
            c for c in self.df.columns if any(str(c).startswith(prefix) for prefix in self.mol_feature_prefixes)
        ]
        prot_prefixes = cfg.get("prot_feature_prefixes")
        if prot_prefixes is None:
            prot_prefixes = [cfg.get("prot_feature_prefix", "prot_feat_")]
        self.prot_columns = cfg.get("prot_feature_columns") or [
            c for c in self.df.columns if any(str(c).startswith(prefix) for prefix in prot_prefixes if prefix)
        ]
        self.ecfp4 = ECFP4Featurizer(
            radius=int(cfg.get("ecfp4_radius", 2)),
            n_bits=int(cfg.get("ecfp4_bits", 2048)),
        )
        self._path_cache: dict[tuple[Path, bool], np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        mol = self._load_mol(row)
        prot = self._load_protein(row)
        pocket = self._load_pocket(row, prot.shape[0])
        return {
            "mol_feats": torch.tensor(mol, dtype=torch.float32),
            "prot_feats": torch.tensor(prot, dtype=torch.float32),
            "pocket_mask": torch.tensor(pocket, dtype=torch.float32),
            "y": torch.tensor(float(row["y"]), dtype=torch.float32),
            "compound_id": str(row.get("compound_id", idx)),
            "target_id": str(row.get("target_id", "")),
            "assay_id": str(row.get("assay_id", row.get("target_id", ""))),
        }

    def _load_mol(self, row: pd.Series) -> np.ndarray:
        key_value = row.get(self.compound_feature_key)
        if self.compound_feature_store is not None and pd.notna(key_value) and str(key_value) in self.compound_feature_store:
            return self.compound_feature_store.get(str(key_value))

        if self.compound_feature_path_column in row and pd.notna(row[self.compound_feature_path_column]):
            path = resolve_path(row[self.compound_feature_path_column], self.mol_feature_root, self.base_dir)
            return np.asarray(self._load_cached(path)).reshape(-1).astype(np.float32)

        if self.mol_columns:
            return row[self.mol_columns].to_numpy(dtype=np.float32)

        if self.compound_backend == "ecfp4" or (
            self.compound_backend == "auto" and "smiles" in row and pd.notna(row["smiles"])
        ):
            smiles = str(row.get("smiles", "")).strip()
            if not smiles:
                raise ValueError("SMILES is required to compute ECFP4 features on the fly.")
            return self.ecfp4.encode(smiles)

        raise ValueError(
            "No molecular features found. Provide a compound feature store, geminimol_feat_path, "
            "feature columns, or set compound_backend=ecfp4 with valid SMILES."
        )

    def _load_protein(self, row: pd.Series) -> np.ndarray:
        if self.protein_path_column in row and pd.notna(row[self.protein_path_column]):
            path = resolve_path(row[self.protein_path_column], self.prot_feature_root, self.base_dir)
            return self._load_cached(path, protein=True)

        if self.prot_feature_root and self.protein_path_template:
            path = Path(self.protein_path_template.format(**{k: str(v) for k, v in row.items()}))
            resolved = resolve_path(path, self.prot_feature_root, self.base_dir)
            return self._load_cached(resolved, protein=True)

        if self.prot_columns:
            arr = row[self.prot_columns].to_numpy(dtype=np.float32)
            return arr[None, :]

        raise ValueError("No protein features found. Provide prot_embed_path, a template, or prot_feat_* columns.")

    def _load_pocket(self, row: pd.Series, length: int) -> np.ndarray:
        if "pocket_mask_path" in row and pd.notna(row["pocket_mask_path"]):
            path = resolve_path(row["pocket_mask_path"], self.pocket_mask_root, self.base_dir)
            mask = self._load_cached(path).reshape(-1).astype(np.float32)
            if len(mask) != length:
                raise ValueError(f"Pocket mask length {len(mask)} does not match protein length {length}: {path}")
            return mask
        return np.zeros(length, dtype=np.float32)

    def _load_cached(self, path: Path, *, protein: bool = False) -> np.ndarray:
        key = (Path(path), protein)
        if key not in self._path_cache:
            self._path_cache[key] = load_array(
                path,
                esm_layer=self.esm_layer,
                require_residue_embeddings=protein and self.require_residue_embeddings,
            )
        return self._path_cache[key]


def collate_dta(batch: list[dict[str, Any]]) -> dict[str, Any]:
    mol = torch.stack([item["mol_feats"] for item in batch], dim=0)
    y = torch.stack([item["y"] for item in batch], dim=0)
    max_len = max(item["prot_feats"].shape[0] for item in batch)
    prot_dim = batch[0]["prot_feats"].shape[-1]
    prot = torch.zeros(len(batch), max_len, prot_dim, dtype=torch.float32)
    residue_mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    pocket = torch.zeros(len(batch), max_len, dtype=torch.float32)
    for i, item in enumerate(batch):
        length = item["prot_feats"].shape[0]
        prot[i, :length] = item["prot_feats"]
        residue_mask[i, :length] = True
        pocket[i, :length] = item["pocket_mask"]
    return {
        "mol_feats": mol,
        "prot_feats": prot,
        "residue_mask": residue_mask,
        "pocket_mask": pocket,
        "y": y,
        "compound_id": [item["compound_id"] for item in batch],
        "target_id": [item["target_id"] for item in batch],
        "assay_id": [item["assay_id"] for item in batch],
    }


def build_dataloaders(
    cfg: dict[str, Any],
    seed: int,
) -> tuple[dict[str, DataLoader], dict[str, pd.DataFrame], dict[str, Any]]:
    data_path = Path(cfg["path"]).resolve()
    split_frames = prepare_dataframe(data_path, cfg, seed)
    loaders: dict[str, DataLoader] = {}
    sample_item: dict[str, Any] | None = None
    for split, frame in split_frames.items():
        if frame.empty:
            continue
        dataset = DTADataset(frame, cfg, data_path.parent)
        if sample_item is None and len(dataset) > 0:
            sample_item = dataset[0]
        use_pin_memory = bool(cfg.get("pin_memory", True)) and torch.cuda.is_available()
        loaders[split] = DataLoader(
            dataset,
            batch_size=int(cfg.get("batch_size", 16)),
            shuffle=(split == "train"),
            num_workers=int(cfg.get("num_workers", 0)),
            pin_memory=use_pin_memory,
            collate_fn=collate_dta,
        )
    if sample_item is None:
        raise ValueError(f"No usable samples were built from {data_path}")
    data_info = {
        "mol_dim": int(sample_item["mol_feats"].shape[-1]),
        "prot_dim": int(sample_item["prot_feats"].shape[-1]),
        "split_sizes": {split: int(len(frame)) for split, frame in split_frames.items()},
    }
    return loaders, split_frames, data_info
