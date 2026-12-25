# Evaluation of the 28 held-out pairs

[paper.csv](paper.csv) contains the study comparison. Each row pairs one target with one compound. The export joins the experimental reference, GEM-DTA and four baseline scores by name. It retains the source precision. `CCoV` denotes CCoV-HuPn-2018, `SWDO407` denotes SWD0407 and `WU04` denotes WU-04. The supplementary caption uses GEMBind for the study model called GEM-DTA in the main text.

![Four measured and predicted activity profiles redrawn from the study comparison](../figures/profiles.png)

## Fig. S8B and S8C use different scales

The profiles use `−log10(IC50 in nM)`. For Fig. S8C the script correlates each archived score column with `observed_nM` across the entire 4 × 7 panel. The GEM-DTA column is in nM. The baseline columns retain each model's original score scale. Only GEM-DTA's concentration output is used for the profile plots.

| Model | Pearson r against the numeric IC₅₀ reference | Pairs |
| --- | ---: | ---: |
| GEM-DTA | 0.936763 | 28 |
| DeepConvDTI | 0.266693 | 28 |
| AIBind | 0.264211 | 28 |
| DrugBAN | 0.238876 | 28 |
| MGraphDTA | 0.172245 | 28 |

**Reference values.** Table S1 reports WU-04 against Jingmen and Longquan as >100 µM. The study's numeric evaluation table uses 148,351 and 174,928.0001 nM, respectively. These are the inputs to the archived analysis. The censored values in Table S1 alone cannot establish those exact numbers. Other entries can also differ at the rounding precision of Table S1. The code uses the archived values unchanged.

## Deployment comparison

[deployment.csv](deployment.csv) gives `observed_pIC50` and `predicted_pIC50` for the later GeminiMol deployment run. The conversion is `pIC50 = 9 − log10(IC50 in nM)`. Pearson r is 0.887282 on pIC₅₀ and 0.752959 after conversion to nM. A nonlinear transform can change the correlation. These values are kept separate from the study comparison.

From the repository root, run `python review.py --report work/correlations.csv`. The output identifies the source, model, reference scale, number of pairs and Pearson r. The checks reject duplicate keys, incomplete panels, non-finite scores and inconsistent units. To draw the figures from the same tables, run `python plot.py`.
