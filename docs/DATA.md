# Data and provenance

## Bundled data

The chemical panel has 140,003 target-specific rows, representing 48,246 cycles
and 167 targets. The cross-target comparison panel has 108,842 rows. Structures,
original activity measurements, source IDs and split assignments are retained.
`enriched_cycles/assay_cycles_enriched.parquet` is a column projection of the
aligned-cycle export: all rows and the columns needed by the analysis, panel
builder and graph regression join are preserved. Redundant source-SMILES and
intermediate measurement-join columns were omitted to reduce size.

`data/contents.json` records released file checksums. Parquet files use lossless
Zstandard compression and contain no producer-specific serialization metadata.

## Sources and licenses

- **ChEMBL 37**, https://www.ebi.ac.uk/chembl/ . The database and these adapted
  ChEMBL records are distributed under **CC BY-SA 3.0 Unported**:
  https://creativecommons.org/licenses/by-sa/3.0/ . Source attribution and
  licensing details: https://chembl.gitbook.io/chembl-interface-documentation/frequently-asked-questions/general-questions .
  Relevant database reference: https://doi.org/10.1093/nar/gkad1004 .
- **BindingDB**, the October 2026 TSV snapshot. Download archive:
  https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp . The external
  extraction excludes ChEMBL imports and overlapping source documents.
  BindingDB describes staff-curated data as CC BY 4.0 in its database paper:
  https://doi.org/10.1093/nar/gkae1075 . Imported records retain their source
  terms. See the current download notice for those source distinctions.

The software MIT license does not replace the data licenses. Scientific source
identifiers are retained to make provenance and document exclusion checkable.

## Rebuild from source databases

The bundled processed data support training directly. To reconstruct the
upstream extraction, obtain the ChEMBL 37 SQLite database and the dated BindingDB
TSV archive from their providers. Place downloads under `data/raw/` (ignored by
Git), then run these steps from the repository root:

```bash
python scripts/export_chembl.py --db data/raw/chembl_37.db \
  --output-dir data/processed/chembl37 --repo-root .
python scripts/export_target_metadata.py --db data/raw/chembl_37.db \
  --output-dir data/processed/target_metadata --repo-root .
python scripts/prepare_cycle_inputs.py \
  --curated data/processed/chembl37/curated_measurements.parquet \
  --output-dir data/interim/cycle_inputs --repo-root .
```

Install the optional extraction dependencies with
`python -m pip install -r requirements-data.txt`, then continue:

```bash
python scripts/run_cycle_extraction.py --manifest data/interim/cycle_inputs/manifest.csv \
  --outputs-root data/interim/cycle_outputs --threads 2
python scripts/collect_cycles.py --outputs-root data/interim/cycle_outputs \
  --manifest data/interim/cycle_inputs/manifest.csv \
  --output-dir data/processed/cycles --repo-root .
python scripts/enrich_cycles.py --cycles data/processed/cycles/dtcs.parquet \
  --measurements data/processed/chembl37/curated_measurements.parquet \
  --output-dir data/processed/enriched_cycles --repo-root . --source-label ChEMBL37
```

The bundled Apache-2.0
NonadditivityAnalysis dependency includes the mmpdb 3 compatibility and bounded
worker/cache-resume adaptations used for extraction.

After cycle enrichment, the benchmark can be rebuilt with:

```bash
python scripts/analyze_cycles.py \
  --assay-cycles data/processed/enriched_cycles/assay_cycles_enriched.parquet \
  --output-dir validation_output/cycle_audit --repo-root .
python scripts/build_panel.py \
  --assay-cycles data/processed/enriched_cycles/assay_cycles_enriched.parquet \
  --target-metadata data/processed/target_metadata/target_metadata.parquet \
  --output-dir validation_output/panel --repo-root .
```

These validation paths preserve the released folds while allowing an independent
comparison before replacing any input. To rebuild BindingDB matches after the
ChEMBL export, run:

```bash
python scripts/extract_bindingdb.py --bindingdb-zip data/raw/BindingDB_All_202610_tsv.zip \
  --panel data/processed/panel_benchmark/panel_benchmark.parquet \
  --chembl-measurements data/processed/chembl37/curated_measurements.parquet \
  --output-dir validation_output/bindingdb --repo-root .
```

Extraction is resumable. The complete archive is omitted because the required
replicated pairs and cycles are included in `results/bindingdb/`.
