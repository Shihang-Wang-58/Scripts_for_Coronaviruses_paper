from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gem_dta.utils.io import ensure_dir, load_json, save_json


def encode_ecfp4(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    Chem, DataStructs, _ = _require_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES for ECFP4 featurization: {smiles!r}")
    bitvect = _get_morgan_generator(radius=radius, n_bits=n_bits).GetFingerprint(mol)
    arr = np.zeros((n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bitvect, arr)
    return arr


@dataclass(frozen=True)
class ECFP4Featurizer:
    radius: int = 2
    n_bits: int = 2048

    @lru_cache(maxsize=200_000)
    def encode(self, smiles: str) -> np.ndarray:
        return encode_ecfp4(smiles, radius=self.radius, n_bits=self.n_bits)


class ArrayFeatureStore:
    """A lightweight feature store backed by index.csv + features.npy."""

    def __init__(self, store_dir: str | Path, key_column: str = "smiles") -> None:
        self.store_dir = Path(store_dir)
        self.key_column = key_column
        self.index_path = self.store_dir / "index.csv"
        self.matrix_path = self.store_dir / "features.npy"
        self.meta_path = self.store_dir / "meta.json"
        if not self.index_path.exists():
            raise FileNotFoundError(f"Feature index not found: {self.index_path}")
        if not self.matrix_path.exists():
            raise FileNotFoundError(f"Feature matrix not found: {self.matrix_path}")
        index_df = pd.read_csv(self.index_path)
        resolved_key_column = key_column
        if resolved_key_column not in index_df.columns:
            resolved_key_column = next(
                (column for column in index_df.columns if str(column).lower() == key_column.lower()),
                "",
            )
        if not resolved_key_column:
            raise KeyError(f"Feature index {self.index_path} does not contain key column {key_column!r}")
        if "row_idx" not in index_df.columns:
            raise KeyError(f"Feature index {self.index_path} does not contain required column 'row_idx'")
        self.key_column = resolved_key_column
        index_df[resolved_key_column] = index_df[resolved_key_column].astype(str)
        self.lookup = dict(zip(index_df[resolved_key_column], index_df["row_idx"].astype(int)))
        self.matrix = np.load(self.matrix_path, mmap_mode="r")
        self.meta = load_json(self.meta_path) if self.meta_path.exists() else {}
        self.feature_dim = int(self.matrix.shape[1])

    def __contains__(self, key: str) -> bool:
        return str(key) in self.lookup

    def get(self, key: str) -> np.ndarray:
        row_idx = self.lookup[str(key)]
        return np.asarray(self.matrix[row_idx], dtype=np.float32)

    @classmethod
    def write(
        cls,
        output_dir: str | Path,
        features: np.ndarray,
        index_df: pd.DataFrame,
        meta: dict[str, Any] | None = None,
    ) -> "ArrayFeatureStore":
        output_dir = ensure_dir(output_dir)
        index_path = output_dir / "index.csv"
        matrix_path = output_dir / "features.npy"
        meta_path = output_dir / "meta.json"
        feature_array = np.asarray(features)
        np.save(matrix_path, feature_array)
        meta = dict(meta or {})
        meta.setdefault("feature_dtype", str(feature_array.dtype))
        index_df.to_csv(index_path, index=False)
        save_json(meta_path, meta)
        key_column = str(meta.get("key_column", "smiles"))
        return cls(output_dir, key_column=key_column)


def open_feature_store(store_dir: str | Path | None, key_column: str) -> ArrayFeatureStore | None:
    if not store_dir:
        return None
    return ArrayFeatureStore(store_dir, key_column=key_column)


def make_compound_cache_name(smiles: str) -> str:
    return hashlib.sha1(smiles.encode("utf-8")).hexdigest()[:20]


@lru_cache(maxsize=8)
def _get_morgan_generator(radius: int, n_bits: int):
    _, _, GetMorganGenerator = _require_rdkit()
    return GetMorganGenerator(radius=radius, fpSize=n_bits)


@lru_cache(maxsize=1)
def _require_rdkit():
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
    except Exception as exc:
        raise RuntimeError(
            "RDKit could not be imported. This is only required when computing compound fingerprints on the fly. "
            "If you are training with a precomputed compound feature store, make sure the feature store exists and "
            "that the current run does not need to featurize SMILES at runtime. If you do need RDKit in this "
            "environment, reinstall it against a NumPy<2 stack."
        ) from exc
    return Chem, DataStructs, GetMorganGenerator
