# CEI

Code and processed data for retrieving cross-target reversals of nonadditive
molecular-edit interactions. CEI scores an aligned four-compound cycle on a pair
of known protein targets using molecular features and training-derived relation
frequencies.

## What is included

- Fixed chemical folds, source documents, molecular structures, activity values,
  and same-target assay spans for reconstructing training-only event labels.
- CEI, its design controls, and the GraphCliff regression/direct adaptations.
- Predictions and metrics for five chemical folds and seeds **11, 23, 37**,
  forward-time evaluation, and source-separated BindingDB replication.
- Auxiliary temporal seeds **53, 71** for the original five-seed CEI/direct/previous
  paired analysis; the unified GraphCliff comparison uses only 11, 23, 37.
- Paired block bootstrap and robustness analyses, with executable commands.

The release contains processed inputs and predictions. Large original databases,
feature caches and neural-network checkpoints are rebuilt as needed.

## Installation

Use Python **3.13** for the tested core environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`. A mirror can be selected with
`python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt`.

GraphCliff uses a separate environment with `requirements-graph.txt` and one
compatible CUDA device. The original graph encoder is included under its MIT
license. All neural weights are trained on the permitted training partition;
released ChEMBL-supervised checkpoints are not used.

## Verify the released results

```bash
python scripts/verify_results.py
python scripts/check_orientation.py
python scripts/smoke_features.py
```

These commands check real saved predictions, cycle orientation and feature
invariance. The feature smoke test injects an interruption, resumes the same
computation, and compares it with an uninterrupted result. It writes only under
`validation_output/` and uses no GPU.

## Reproduce the experiments

```bash
# Generate base, second-order, multiview and capacity-control feature matrices.
python reproduce.py features --threads 2

# One run first; --force retrains instead of reusing bundled completed outputs.
python reproduce.py main --protocol chemistry --folds 0 --seeds 11 --force --threads 2

# Full main evaluation, previous representation, design controls and thresholds.
python reproduce.py main --force --threads 8
python reproduce.py main --model previous --force --threads 8
python reproduce.py controls --force --threads 8

# In the graph environment, select exactly one available GPU explicitly.
python reproduce.py graphcliff --device 0 --force --threads 4

# Rebuild external scores and paired statistics from the released predictions.
python reproduce.py external --replicates 10000 --threads 2
python reproduce.py statistics --replicates 10000 --threads 2
```

The launcher runs tasks sequentially, bounds each subprocess with a timeout,
and reuses completed run outputs after interruption. Use `--dry-run` to inspect
commands. Feature builders checkpoint completed chunks. The graph regressor
supports epoch checkpoints; an interrupted direct-event head restarts from its
fixed seed. CPU jobs use the requested affinity where supported and reserve at
least 30 logical CPUs when available. GPU selection is explicit and single-device.

Linux is the tested training platform. Numerical differences can arise across
RDKit, tree-library and CUDA versions; the original predictions remain available
for independent metric verification.

## Results

| Protocol | CEI AP | GraphCliff-Direct AP | GraphCliff-Regression AP |
|:--|:--:|:--:|:--:|
| Chemical-cycle holdout, mean of 15 runs | 0.20478 | 0.11031 | 0.01771 |
| Forward time, mean of 3 seeds | 0.05441 | 0.03514 | 0.02521 |
| BindingDB, locked external scoring | 0.20502 | 0.12149 | 0.01564 |

AP is average precision. Mean run AP and AP from pooled, seed-averaged
predictions are distinct estimands. Forward-time evaluation shares one test
period across seeds; document-block uncertainty accompanies its scores.
The external CEI/previous scores use seed 11 across all five chemical folds;
the external GraphCliff scores average seeds 11, 23 and 37 within each fold.
See [experiment details](docs/REPRODUCIBILITY.md),
[data reconstruction](docs/DATA.md), [release validation](docs/VALIDATION.md),
and [third-party attribution](THIRD_PARTY.md).

## Layout

| Path | Contents |
|:--|:--|
| `scripts/` | Data preparation, feature construction, training and evaluation |
| `data/processed/` | Fixed panel, aligned cycles and target/document metadata |
| `results/cei/`, `results/graphcliff/` | Per-run predictions and metrics |
| `results/control_summary/`, `results/robustness/` | Attribution and sensitivity results |
| `results/paired_statistics/`, `results/graphcliff_summary/` | Paired intervals and unified comparisons |
| `data/contents.json` | Sizes and checksums for the released scientific data files |

Original code is MIT licensed. ChEMBL-derived data retain CC BY-SA 3.0, and
BindingDB-derived records retain their source licenses; see [DATA.md](docs/DATA.md).
