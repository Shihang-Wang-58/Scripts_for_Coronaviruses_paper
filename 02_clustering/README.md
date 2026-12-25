# ESM-2 clustering

[clusters.csv](clusters.csv) records 14 K-means clusters for 205 Mpro sequences. Clustering uses the 2,560-dimensional ESM-2 embeddings. The `tsne1` and `tsne2` columns are for visualization. The final 15 groups also incorporate sequence and structural comparisons.

With the [representative sequences](../01_sequences/README.md) and ESM-2 3B encoder available, run from the repository root.

```bash
python -m pip install -r requirements-extraction.txt
python 03_GEM-DTA/scripts/extract_residue_embeddings.py --input ../work/seq/representatives.csv --output-dir ../work/embeddings
python 02_clustering/cluster.py --embeddings work/embeddings --output work/recomputed.csv
```

When the record IDs match, the script compares the two partitions using the adjusted Rand index.
