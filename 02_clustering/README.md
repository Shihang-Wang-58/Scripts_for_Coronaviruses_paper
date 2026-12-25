# Sequence embeddings and clustering

[clusters.csv](clusters.csv) contains 205 unique records. The numeric labels and coordinates come from the numeric assignment sheet in the study's plotting workbook. The labels agree with the independently stored 205-record compound pairing table. The export drops the feature filename suffix and retains the original identifiers, including spaces in two names.

| Field | Meaning |
| --- | --- |
| `record_id` | Stem of the archived embedding filename |
| `cluster` | Original K-means label, from 0 through 13 |
| `tsne1`, `tsne2` | Archived two-dimensional coordinates for visualization |

Several points overlap. The table has 205 records and 193 distinct coordinate pairs. The labels are arbitrary indices. They do not encode the final group numbers.

## Replot the archived data

From the root, run `python plot.py` after installing `requirements.txt`. The left panel of `work/overview.png` plots the stored coordinates directly. The [overview](../figures/overview.png) uses the original cluster IDs.

## Recompute from features

The manuscript describes 2,560-dimensional ESM-2 representations and reports 14 clusters after consideration of silhouette, elbow and gap statistics. The original model-selection runs and seeds are unavailable. The reconstruction fits K-means in embedding space and runs t-SNE independently for display, following the Results. It fixes the seed at 42, uses 10 K-means initializations and sets perplexity to 30. These are rerun defaults.

If local embedding files are available, put one `.pt` file per record in `work/embeddings/`. Each file should contain `mean_representations[36]` or an unpadded `residue_embeddings` matrix from the final layer. The script averages rows only for the latter format.

To generate files from the [representative table](../01_sequences/README.md), install the optional requirements and make the `facebook/esm2_t36_3B_UR50D` weights available. The encoder is large. The extraction script resolves relative paths against `03_GEM-DTA/`. Run these commands from the repository root.

```bash
python -m pip install -r requirements-extraction.txt
python 03_GEM-DTA/scripts/extract_residue_embeddings.py --input ../work/seq/representatives.csv --output-dir ../work/embeddings
```

Then run clustering with the following command from the repository root.

```bash
python 02_clustering/cluster.py --embeddings work/embeddings --output work/recomputed.csv
```

When all identifiers match the archive, the script reports an adjusted Rand index to compare partitions independently of label numbering. New t-SNE coordinates can differ in rotation, scale and layout. The final 15 groups in Fig. 1D also use alignment, structural inspection, substrate-binding-site conservation and phylogenetic context. The original per-record mapping to those groups is unavailable.
