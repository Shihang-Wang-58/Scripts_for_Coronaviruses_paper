from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gem_dta.utils.io import ensure_dir, save_json


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip()).lower()


def sanitize_id(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    return text.strip("_") or "unknown"


def sequence_hash(sequence: str, length: int = 12) -> str:
    return hashlib.sha1(sequence.encode("utf-8")).hexdigest()[:length]


def parse_fasta(path: str | Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append(_build_fasta_record(header, "".join(chunks)))
                header = line[1:]
                chunks = []
            else:
                chunks.append(line)
    if header is not None:
        records.append(_build_fasta_record(header, "".join(chunks)))
    return records


def _build_fasta_record(header: str, sequence: str) -> dict[str, str]:
    alias = header.split("_", 2)[2] if header.count("_") >= 2 else header
    alias = alias.replace("_", " ")
    return {
        "header": header,
        "alias": alias,
        "alias_norm": normalize_text(alias),
        "sequence": sequence,
    }


def clean_affinity_nm(value: Any) -> float | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.startswith(">"):
        return None
    if text.startswith("<"):
        text = text[1:].strip()
    try:
        parsed = float(text)
    except ValueError:
        return None
    if parsed <= 0:
        return None
    return parsed


def affinity_nm_to_pic50(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    numeric = numeric.where(numeric > 0)
    return 9.0 - np.log10(numeric)


def negative_log_nm_to_pic50(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric + 9.0


def prepare_bindingdb_interactions(
    input_path: str | Path,
    fasta_path: str | Path,
    output_dir: str | Path,
    *,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, Path]:
    raw = pd.read_csv(input_path, sep="\t", low_memory=False)
    raw = raw.rename(
        columns={
            "BindingDB Reactant_set_id": "compound_id",
            "Ligand SMILES": "smiles",
            "Target Name": "target_name",
            "Affinity (nM)": "affinity_nm",
            "UniProt (SwissProt) Primary ID of Target Chain": "uniprot_id",
        }
    )
    raw["compound_id"] = raw["compound_id"].astype(str)
    raw["smiles"] = raw["smiles"].astype(str).str.strip()
    raw["target_name"] = raw["target_name"].astype(str).str.strip()
    raw["affinity_nm"] = raw["affinity_nm"].apply(clean_affinity_nm)
    raw = raw.dropna(subset=["compound_id", "smiles", "target_name", "affinity_nm"]).reset_index(drop=True)

    fasta_records = parse_fasta(fasta_path)
    exact_map = {record["alias_norm"]: record for record in fasta_records}
    fallback_records = [(record["alias_norm"], record) for record in fasta_records]

    matches: list[dict[str, str] | None] = []
    unmatched: list[str] = []
    for target_name in raw["target_name"]:
        norm = normalize_text(target_name)
        record = exact_map.get(norm)
        if record is None:
            record = next(
                (candidate for alias, candidate in fallback_records if norm in alias or alias in norm),
                None,
            )
        matches.append(record)
        if record is None:
            unmatched.append(target_name)
    raw["sequence"] = [match["sequence"] if match else None for match in matches]
    raw["target_alias"] = [match["alias"] if match else None for match in matches]
    raw["fasta_header"] = [match["header"] if match else None for match in matches]

    unmatched_df = raw[raw["sequence"].isna()].copy()
    raw = raw.dropna(subset=["sequence"]).reset_index(drop=True)
    raw["target_id"] = raw.apply(_bindingdb_target_id, axis=1)
    raw["assay_id"] = raw["target_id"]
    raw["y"] = affinity_nm_to_pic50(raw["affinity_nm"])
    raw = raw.dropna(subset=["y"]).reset_index(drop=True)

    split_map = _target_split_map(sorted(raw["target_id"].unique()), val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)
    raw["split"] = raw["target_id"].map(split_map)
    raw["prot_embed_path"] = raw["target_id"].apply(lambda value: f"{value}.pt")

    interactions = raw[
        [
            "compound_id",
            "target_id",
            "target_name",
            "smiles",
            "sequence",
            "y",
            "split",
            "assay_id",
            "affinity_nm",
            "uniprot_id",
            "fasta_header",
            "prot_embed_path",
        ]
    ].copy()

    targets = (
        raw[["target_id", "target_name", "sequence", "uniprot_id", "fasta_header", "prot_embed_path"]]
        .drop_duplicates("target_id")
        .reset_index(drop=True)
    )
    compounds = raw[["compound_id", "smiles"]].drop_duplicates("smiles").reset_index(drop=True)
    summary = {
        "num_rows": int(len(interactions)),
        "num_compounds": int(len(compounds)),
        "num_targets": int(len(targets)),
        "num_unmatched_targets": int(len(unmatched_df)),
    }

    output_dir = ensure_dir(output_dir)
    paths = {
        "interactions": output_dir / "bindingdb_interactions.tsv",
        "compounds": output_dir / "bindingdb_compounds.tsv",
        "targets": output_dir / "bindingdb_targets.tsv",
        "unmatched_targets": output_dir / "bindingdb_unmatched_targets.tsv",
        "summary": output_dir / "bindingdb_summary.json",
    }
    interactions.to_csv(paths["interactions"], sep="\t", index=False)
    compounds.to_csv(paths["compounds"], sep="\t", index=False)
    targets.to_csv(paths["targets"], sep="\t", index=False)
    unmatched_df.to_csv(paths["unmatched_targets"], sep="\t", index=False)
    save_json(paths["summary"], summary)
    return paths


def _bindingdb_target_id(row: pd.Series) -> str:
    sequence = str(row["sequence"])
    uniprot = str(row.get("uniprot_id", "")).strip()
    if uniprot and uniprot.lower() != "nan":
        return sanitize_id(f"{uniprot}_{sequence_hash(sequence, length=8)}")
    return sanitize_id(f"seq_{sequence_hash(sequence, length=12)}")


def prepare_mpro_interactions(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    dataset_name: str,
    sequence_lookup: dict[str, str] | None = None,
) -> dict[str, Path]:
    raw = pd.read_csv(input_path, low_memory=False)
    raw = raw.rename(
        columns={
            "ID": "compound_id",
            "BindingDB Reactant_set_id": "compound_id",
            "Target Name": "target_name",
            "Sequence": "sequence",
            "Compound": "compound_name",
            "Ligand SMILES": "smiles",
            "Feature File Path": "legacy_prot_embed_path",
            "data_split": "split",
            "Affinity (nM)": "affinity_nm",
            "Negative Log Affinity": "negative_log_nm",
        }
    )
    raw["compound_id"] = raw["compound_id"].astype(str)
    raw["smiles"] = raw["smiles"].astype(str).str.strip()
    raw["target_name"] = raw["target_name"].astype(str).str.strip()
    if "sequence" not in raw.columns:
        raw["sequence"] = None
    raw["sequence"] = raw["sequence"].astype(str).str.strip()
    raw["split"] = raw.get("split", pd.Series(["train"] * len(raw))).astype(str).str.strip().str.lower()

    if sequence_lookup:
        basenames = raw.get("legacy_prot_embed_path", pd.Series([None] * len(raw))).apply(_basename_or_none)
        for idx, basename in basenames.items():
            if basename and (not raw.at[idx, "sequence"] or raw.at[idx, "sequence"].lower() == "none" or raw.at[idx, "sequence"].lower() == "nan"):
                raw.at[idx, "sequence"] = sequence_lookup.get(basename, raw.at[idx, "sequence"])

    affinity_nm = raw["affinity_nm"].apply(clean_affinity_nm) if "affinity_nm" in raw.columns else pd.Series(np.nan, index=raw.index)
    neg_log_nm = pd.to_numeric(raw.get("negative_log_nm"), errors="coerce")
    raw["y"] = affinity_nm_to_pic50(affinity_nm)
    raw.loc[raw["y"].isna() & neg_log_nm.notna(), "y"] = negative_log_nm_to_pic50(neg_log_nm[raw["y"].isna() & neg_log_nm.notna()])
    raw = raw.dropna(subset=["compound_id", "smiles", "sequence", "y"]).reset_index(drop=True)
    raw["target_id"] = raw.apply(_mpro_target_id, axis=1)
    raw["assay_id"] = raw["target_id"]
    raw["prot_embed_path"] = raw["target_id"].apply(lambda value: f"{value}.pt")

    if "compound_name" not in raw.columns:
        raw["compound_name"] = raw["compound_id"]
    if "negative_log_nm" not in raw.columns:
        raw["negative_log_nm"] = np.nan
    interactions = raw[
        [
            "compound_id",
            "target_id",
            "target_name",
            "smiles",
            "sequence",
            "y",
            "split",
            "assay_id",
            "compound_name",
            "affinity_nm",
            "negative_log_nm",
            "legacy_prot_embed_path",
            "prot_embed_path",
        ]
    ].copy()
    targets = (
        raw[["target_id", "target_name", "sequence", "legacy_prot_embed_path", "prot_embed_path"]]
        .drop_duplicates("target_id")
        .reset_index(drop=True)
    )
    compounds = raw[["compound_id", "smiles", "compound_name"]].drop_duplicates("smiles").reset_index(drop=True)
    summary = {
        "dataset_name": dataset_name,
        "num_rows": int(len(interactions)),
        "num_compounds": int(len(compounds)),
        "num_targets": int(len(targets)),
    }

    output_dir = ensure_dir(output_dir)
    prefix = sanitize_id(dataset_name)
    paths = {
        "interactions": output_dir / f"{prefix}_interactions.csv",
        "compounds": output_dir / f"{prefix}_compounds.csv",
        "targets": output_dir / f"{prefix}_targets.csv",
        "summary": output_dir / f"{prefix}_summary.json",
    }
    interactions.to_csv(paths["interactions"], index=False)
    compounds.to_csv(paths["compounds"], index=False)
    targets.to_csv(paths["targets"], index=False)
    save_json(paths["summary"], summary)
    return paths


def _mpro_target_id(row: pd.Series) -> str:
    name = sanitize_id(row.get("target_name", "target"))
    seq_id = sequence_hash(str(row["sequence"]), length=8)
    return sanitize_id(f"{name}_{seq_id}")


def _target_split_map(target_ids: list[str], *, val_ratio: float, test_ratio: float, seed: int) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    target_ids = list(target_ids)
    rng.shuffle(target_ids)
    n_test = max(1, int(round(len(target_ids) * test_ratio)))
    n_val = max(1, int(round(len(target_ids) * val_ratio)))
    test_ids = set(target_ids[:n_test])
    val_ids = set(target_ids[n_test : n_test + n_val])
    split_map: dict[str, str] = {}
    for target_id in target_ids:
        if target_id in test_ids:
            split_map[target_id] = "test"
        elif target_id in val_ids:
            split_map[target_id] = "val"
        else:
            split_map[target_id] = "train"
    return split_map


def _basename_or_none(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    return Path(text).name
