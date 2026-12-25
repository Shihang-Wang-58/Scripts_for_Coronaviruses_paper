# Affinity evaluation

[paper.csv](paper.csv) contains the 28 predictions per model for the external test set. Fig. S8B uses `−log10(IC50 in nM)`. Fig. S8C reports Pearson correlations between each model's scores and `observed_nM` across all 28 pairs.

The calculation uses the numeric WU-04 values for Jingmen and Longquan in the study table. Table S1 reports both as >100 µM.

Run from the repository root to recompute the study results and the separate [deployment results](deployment.csv).

```bash
python review.py --report work/correlations.csv
```
