# Experiment specification

## Prediction unit and labels

The unit is one aligned four-molecule cycle, one unordered target pair, one
measurement endpoint (IC50 or Ki), and one source document. The interaction is
`eta = y11 - y10 - y01 + y00` for log-molar activity. A positive event has opposite
interaction signs, both magnitudes at least 0.5, and an absolute cross-target
contrast exceeding the endpoint-specific training quantile of same-target
assay spans. The primary quantile is 0.99; sensitivity analyses use 0.95 and 0.995.
The stored full-data exploratory label is never substituted for the
training-partition label during full evaluation.

## Partitions and input permissions

- Five folds group complete cycles by `chem_key`. For test fold `f`, validation
  is `(f+1) % 5`; the remaining three folds train the model. Molecules, edits,
  documents and targets can recur across partitions.
- Seeds are 11, 23 and 37. The 15 chemical results are paired by fold and seed.
  The earlier CEI/direct/previous temporal bootstrap additionally averages seeds
  53 and 71; those inputs are retained. The unified GraphCliff comparison uses
  only the three common seeds. Their temporal point estimates can consequently differ.
- Time training ends in 2019, validation covers 2020–2021, and testing uses
  later documents with cycle exclusion across stages. All three seeds share
  the same time test set.
- Each noise threshold uses only the corresponding training partition.
- BindingDB records exclude ChEMBL imports and overlapping ChEMBL source
  documents. Locked CEI, previous-model and original-direct scores use **seed 11**
  across the five chemical-fold models. GraphCliff external scores average the
  three fixed seeds within each fold. External activities construct evaluation labels;
  they do not enter model training or features.
- GraphCliff regression reconstructs the event score from activity predictions.
  GraphCliff-Direct uses the same permitted event labels and target context.
  Pretrained supervised checkpoints are not loaded.

## Features and controls

`build_base_features.py` creates 1,044 chemical features and 485 target features.
The seven molecular views use chiral Morgan fingerprints at radii 1, 2 and 3,
hashed atom pairs, topological torsions, MACCS keys, and nine physicochemical
descriptors. Five symmetry-invariant cycle blocks give 7,280 additional chemical
features; their concatenation with the base gives 8,324.

The final relation correction uses alpha 0.25, prior strength 1, and support-gate
exponent 1. The no-gate control sets the exponent to 0 and follows the original
control's calibration settings. Other controls use a wide single Morgan view,
sorted corner aggregates without cycle geometry, or only target-pair/edit
frequencies. `reproduce.py --help` exposes the command groups; all detailed model
and validation settings are in the corresponding standalone scripts.

The base representation does not require pretrained protein language models.
Its target features combine amino-acid and dipeptide compositions, log sequence
length and a 64-component reduction of hashed protein 3–5-mers.

## Metrics and statistics

AP measures positive retrieval across ranking thresholds. ROC AUC measures
positive–negative ordering. Top-1% enrichment divides precision among the
highest-scored 1% by the test prevalence. Class probabilities and relation
scores in the saved predictions use the same definitions as the training code.

Run-level summaries average the 15 chemical or three temporal metrics.
Block analyses first average seed scores within a fold, pool its held-out rows,
then resample whole cycles or source documents. The same resampling weights are
used for each model in a comparison. The default is 10,000 bootstrap draws.
The time test set has 21 source documents. Undefined draws and zero-positive
strata follow the implementations in `paired_bootstrap.py` and `robustness.py`.

## Entry points

| Analysis | Script | Bundled output |
|:--|:--|:--|
| Event counts and noise labels | `analyze_cycles.py` | `results/cycle_audit/` |
| Cross-/same-target rate comparison | `bootstrap_heterogeneity.py` | `results/bootstrap_heterogeneity/` |
| CEI and direct representations | `train_cei.py` | `results/cei/`, `results/previous/` |
| GraphCliff adaptations | `graphcliff.py` | `results/graphcliff/` |
| Key controls | `summarize_controls.py` | `results/control_summary/` |
| Noise, chemical reuse, source concentration | `robustness.py` | `results/robustness/` |
| CEI/direct/previous paired comparisons | `paired_bootstrap.py` | `results/paired_statistics/` |
| Unified graph baseline comparison | `summarize_graphcliff.py` | `results/graphcliff_summary/` |
| BindingDB label and score assembly | `extract_bindingdb.py`, `evaluate_bindingdb.py` | `results/bindingdb*/` |

All commands accept repository-relative paths. `--repo-root` restricts writes
to the chosen checkout. Precomputed feature matrices are intentionally omitted
because they can be regenerated from the released structures and sequences.
