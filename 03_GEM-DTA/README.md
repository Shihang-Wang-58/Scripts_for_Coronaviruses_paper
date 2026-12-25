# GEM-DTA

This directory contains two model versions. The study files support a new fine-tuning run on archived features. The deployment files contain a separate trained predictor. Both can be inspected and checked on CPU.

| | Study model | Deployment model |
| --- | --- | --- |
| Architecture | [Pooled feature model](paper/model.py) | [Residue-level model](gem_dta/models/gem_dta.py) |
| Protein input | One 2,560-dimensional ESM-2 vector per target | One 2,560-dimensional vector per residue |
| Compound input | 2,048 GeminiMol features | 2,048 GeminiMol features for the supplied state |
| Model output | Negative base-10 log of IC₅₀ in nM | pIC₅₀ and log variance |
| Weights | `paper/pretrained.pt` before fine-tuning | `weights/geminimol_state.pt` after fine-tuning |
| Archived predictions | [Fig. S8 table](../04_evaluation/paper.csv) | [Deployment table](../04_evaluation/deployment.csv) |

Run the commands below **inside `03_GEM-DTA/`**, after installing `../requirements.txt`.

## Study model

The manuscript describes pretraining on BindingDB followed by fine-tuning on Mpro assays. The study's prediction script projects the two inputs to 1,024 dimensions, applies the same eight-head attention module in both directions, concatenates the results, and passes them through an MLP. [model.py](paper/model.py) preserves this implementation and its state dictionary keys. Each attention direction has a single key token. The implementation is more specific than the concatenation schematic in Fig. S8A.

The [split table](paper/splits.csv) preserves all 212 assay rows. The training, validation and test sets have 116, 68 and 28 rows from 17, 16 and 4 target IDs, respectively. Two validation pairs have repeated measurements. Each assay row keeps its own `compound_id`, even when a compound occurs more than once. `feature_row` indexes the seven vectors in `data/compounds/features.npy`. `target_id` keys the 37 pooled vectors in `paper/pooled.npz`. `negative_log_nm` is the training label. No raw Python pickle is needed to read the feature arrays.

Check the input shapes and the model objective on all splits. This command uses an untrained initialization and reports only validation of the data and code.

```bash
python paper/run.py --check
```

To exercise loading, training, validation, saving and prediction with the supplied pretrained state, run one epoch.

```bash
python paper/run.py --pretrained paper/pretrained.pt --epochs 1 --output outputs/check_pooled
python paper/run.py --checkpoint outputs/check_pooled/best.pt --output outputs/reloaded
```

For a new fine-tuning run, use the following command.

```bash
python paper/run.py --pretrained paper/pretrained.pt --output outputs/pooled
```

The runner uses AdamW, cosine learning rate decay, MSE plus the original listwise loss, and checkpoint selection by validation RMSE. The training log records 1,000 epochs and a starting learning rate of 0.00005. The runner uses a batch size of 128 and a seed of 42 as reproducible defaults. It updates the model parameters as in the archived training code. Test predictions are written after reloading the best validation state.

**Provenance.** The pretraining state matches the filename recorded in the study's fine-tuning log and loads strictly into the pooled architecture. The provided feature cache matches the processed labels, split assignments and compound features. The original prediction log identifies a fine-tuned checkpoint dated 16 March 2025. That state is unavailable. A fresh run produces new predictions. Use [the archived evaluation](../04_evaluation/README.md) to verify the reported 0.937.

## Deployment model

The [deployment package](gem_dta/) contains the data loaders, feature store, molecular and protein branches, cross-attention blocks, gated fusion, losses, trainer and prediction entry point. The state file retains the 87 model tensors from the GeminiMol checkpoint at epoch 31. The optimizer and machine-specific configuration were removed. The weights require residue-level inputs. The pooled study vectors cannot substitute for these.

The following commands check the state dictionary with random tensors, then run a separate synthetic training and prediction example. No model download is required.

```bash
python scripts/check_weights.py
python scripts/run_toy.py
python scripts/predict.py --config configs/toy.yaml --checkpoint outputs/toy/best.ckpt --output outputs/toy/predictions.csv
```

### Evaluate the deployment state on the fixed panel

The [test table](data/test.csv) uses the 28 held-out pairs. [targets.csv](data/targets.csv) contains their four target sequences. The seven compound vectors and SMILES index are in [data/compounds](data/compounds/). To rebuild the missing residue embeddings, install the optional dependencies and make the external ESM-2 3B encoder available. This step requires substantially more memory than the offline checks.

```bash
python -m pip install -r ../requirements-extraction.txt
python scripts/extract_residue_embeddings.py --input data/targets.csv --output-dir outputs/test_embeddings
python scripts/predict.py --config configs/review.yaml --checkpoint weights/geminimol_state.pt --output outputs/predictions.csv
python scripts/compare.py outputs/predictions.csv
```

The comparison matches both IDs, reports pIC₅₀ correlation and measures the largest prediction difference from the deployment table. It does not use the paper predictions as its reference.

### Training source and dependencies

`scripts/prepare_bindingdb.py` reads a cleaned interaction TSV and target FASTA. The `pretrain_bindingdb_*` and `finetune_yang_ic50_*` configuration files document the training paths and settings for the residue-level code. They require external interaction tables and feature stores. The full BindingDB data, historical training environment, ECFP4 weights and third-party encoders are outside the archive. `scripts/extract_compound_features.py` supports precomputed tables, RDKit ECFP4 and an external GeminiMol installation. The bundled compound vectors are sufficient for the fixed panel.

The offline checks were exercised on CPU with Python 3.13.3, PyTorch 2.9.0, NumPy 2.3.1, pandas 2.3.1, PyYAML 6.0.3, scikit-learn 1.7.2 and Matplotlib 3.10.6.
