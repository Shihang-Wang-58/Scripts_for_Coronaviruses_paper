# GEM-DTA

Run the commands below from `03_GEM-DTA/` after installing [the dependencies](../requirements.txt).

## Study model

The [model](paper/model.py) combines pooled ESM-2 protein features with GeminiMol compound features through bidirectional attention and an MLP. Fine-tuning starts from the BindingDB weights in `paper/pretrained.pt`. The checkpoint with the lowest validation RMSE is used for testing.

The [development data](paper/splits.csv) comprise 116 training and 68 validation measurements split by target ID. One sequence appears under different IDs in the two sets.

The [external test set](data/test.csv) covers four targets collected independently at a later stage, with seven compounds per target (28 pairs).

```bash
python paper/run.py --check
python paper/run.py --pretrained paper/pretrained.pt --output outputs/pooled
```

The run writes `best.pt` and `predictions.csv`. Use the [saved study predictions](../04_evaluation/paper.csv) to verify Fig. S8.

## Deployment model

The [deployment model](gem_dta/models/gem_dta.py) uses residue-level ESM-2 features and predicts pIC₅₀. To evaluate its weights on the [test panel](data/test.csv), run the following with the ESM-2 3B encoder available.

```bash
python -m pip install -r ../requirements-extraction.txt
python scripts/extract_residue_embeddings.py --input data/targets.csv --output-dir outputs/test_embeddings
python scripts/predict.py --config configs/review.yaml --checkpoint weights/geminimol_state.pt --output outputs/predictions.csv
python scripts/compare.py outputs/predictions.csv
```
