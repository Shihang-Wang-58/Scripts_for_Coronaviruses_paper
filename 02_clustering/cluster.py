"""Recompute the exploratory grouping from per-sequence ESM-2 mean vectors."""
from pathlib import Path
import argparse
import csv

import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score


def load_matrix(folder):
    paths = sorted(folder.glob("*.pt"))
    if not paths:
        raise ValueError(f"No .pt files found in {folder}")
    import torch
    vectors = []
    for path in paths:
        stored = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(stored, dict) and 36 in stored.get("mean_representations", {}):
            v = stored["mean_representations"][36].float().numpy()
        elif isinstance(stored, dict) and "residue_embeddings" in stored:
            v = stored["residue_embeddings"].float().mean(dim=0).numpy()
        else:
            raise ValueError(f"{path} lacks layer 36 means or residue embeddings")
        if v.shape != (2560,) or not np.isfinite(v).all():
            raise ValueError(f"Expected a finite 2560-dimensional vector in {path}")
        vectors.append(v)
    return [p.stem for p in paths], np.stack(vectors)


def compute(matrix, k, seed, perplexity):
    if not 1 < k < len(matrix) or not 0 < perplexity < len(matrix):
        raise ValueError("Require 1 < k < sample count and 0 < perplexity < sample count")
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(matrix)
    if len(np.unique(labels)) != k:
        raise ValueError("Fewer distinct clusters than requested")
    xy = TSNE(n_components=2, random_state=seed, init="pca", perplexity=perplexity,
              learning_rate="auto").fit_transform(matrix)
    if not np.isfinite(xy).all():
        raise ValueError("Non-finite t-SNE coordinates")
    return labels, xy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perplexity", type=float, default=30)
    args = parser.parse_args()
    names, matrix = load_matrix(args.embeddings)
    labels, xy = compute(matrix, args.k, args.seed, args.perplexity)
    archive = Path(__file__).with_name("clusters.csv")
    with archive.open(encoding="utf-8", newline="") as f:
        archived = {r["record_id"]: int(r["cluster"]) for r in csv.DictReader(f)}
    # FASTA conversion uses the first token of each header.
    short_ids = {key.split()[0]: label for key, label in archived.items()}
    if set(names) != archived.keys() and len(short_ids) == len(archived):
        archived = short_ids
    if set(names) == archived.keys():
        ari = adjusted_rand_score([archived[k] for k in names], labels)
        print(f"Adjusted Rand index against archived labels = {ari:.6f}")
    else:
        print("Different ID sets. No comparison with the archive.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["record_id", "cluster", "tsne1", "tsne2"])
        for key, label, (x, y) in zip(names, labels, xy, strict=True):
            writer.writerow([key, label, x, y])
    print(f"Wrote {len(names)} assignments to {args.output}")


if __name__ == "__main__":
    main()
