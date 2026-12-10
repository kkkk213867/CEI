# Release validation

The exported code and scientific files were checked before publication:

- All **579** scientific-file checksums passed.
- **662** saved model/metric rows were recomputed from predictions for AP and ROC AUC.
- All **54** unified-comparison run records and the three BindingDB model AP
  values matched the released tables.
- The locked external CEI, previous-relation and original-direct score vectors
  matched their five-fold seed-11 prediction sources exactly.
- Chemical folds assign each complete cycle to exactly one fold.
- Cycle-orientation checks passed for all eight square symmetries and detected
  an invalid alternative diagonal.
- Molecular-feature dimensions and cycle-feature invariance passed.
- A feature-builder interruption after a durable chunk was injected; resuming
  produced the same numerical chunk matrices as an uninterrupted run.
- The subprocess timeout terminated its test child.
- The 15-run design-control aggregation and both paired-statistics entry points
  ran successfully. The statistics smoke used ten bootstrap draws; the archived
  scientific intervals remain the original 10,000-draw results.
- Python sources passed syntax checks. Text, Parquet string columns and
  serialization metadata were checked for private paths and credentials.

These checks verify the exported artifacts and execution paths. The release
validation did not retrain the entire benchmark or rerun every 10,000-draw
bootstrap. Installation and execution instructions are in the root README.
