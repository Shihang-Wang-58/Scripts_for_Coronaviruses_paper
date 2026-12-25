# GEM-DTA and coronavirus main protease classification

Code and data for *AI-based structural analysis facilitates discovery of specific antivirals against emerging coronaviruses*.

The sequence analysis groups 205 coronavirus main proteases (Mpro) by their ESM-2 representations. The drug–target affinity analysis compares predictions with IC₅₀ measurements for seven compounds across four held-out targets.

![Archived K-means clusters and Pearson correlations for the five models in Fig. S8C](figures/overview.png)

## Verify the manuscript results

From the repository root, run the following command with Python 3.10 or later. It uses the standard library and local files only.

```bash
python review.py --report work/correlations.csv
```

The script verifies [file checksums](SHA256SUMS), counts the 205 records and 14 clusters, checks the assay splits, and matches all 28 test pairs by target and compound. It recomputes Pearson correlations from the row-level predictions. The GEM-DTA result is **r = 0.936763** on the nM scale, which rounds to **0.937** in Fig. S8C.

| Manuscript section | Files to inspect | What can be reproduced |
| --- | --- | --- |
| Fig. 1A | [Sequence processing](01_sequences/README.md) | Workflow and input checks. The original FASTA files are unavailable. |
| Fig. 1B | [Cluster table](02_clustering/clusters.csv) and [analysis](02_clustering/README.md) | Plot the archived labels and t-SNE coordinates. The 15 final groups in Fig. 1D incorporate additional evidence. |
| Fig. S8A | [GEM-DTA](03_GEM-DTA/README.md) | Inspect the study model, fine-tune from pretrained weights, and test the separate deployment model. |
| Fig. S8B–C | [28 pairs](04_evaluation/paper.csv) and [evaluation notes](04_evaluation/README.md) | Replot the four profiles and recompute all five reported correlations. |

**Model versions.** The study used pooled protein features. The original fine-tuned state for Fig. S8 is unavailable. Its predictions are archived. The later deployment model uses residue features and has [separate predictions](04_evaluation/deployment.csv) and weights. Use the study table to check the manuscript values.

## Run the code

Install the [analysis and model dependencies](requirements.txt) in a fresh Python environment. The following commands regenerate both figures under `work/` and run the offline checks.

```bash
python -m pip install -r requirements.txt
python plot.py
python -m unittest discover -s tests -v
python 03_GEM-DTA/paper/run.py --check
python 03_GEM-DTA/scripts/check_weights.py
```

The [model guide](03_GEM-DTA/README.md) covers fine-tuning and inference. Additional dependencies are required only for fresh feature extraction. The figures here are redrawn from the archived tables. Colors and numeric cluster IDs follow this repository's plotting code.

## Data availability

This repository includes the cluster table, processed assay features and splits, pretrained pooled-model parameters, the GeminiMol deployment state, and the two evaluation tables. The raw sequence search, original sequence-level embedding directory, complete BindingDB snapshot and external feature encoders are outside this archive. The [evaluation notes](04_evaluation/README.md) explain the two WU-04 values reported as lower bounds in Table S1.

For questions about the study or access to additional materials, contact the corresponding authors listed in the manuscript.
