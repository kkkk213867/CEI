# Third-party software and scientific data

- `third_party/GraphCliff/` contains `model.py` and `dataset_utils.py` from
  https://github.com/dmis-lab/GraphCliff , commit
  `d18857db0303346c0be715a56febf71da1768592`. Its original MIT license is retained
  in that directory. The task adaptations are in `scripts/graphcliff.py`.
  No released supervised weights are bundled or required.
- `third_party/python/nonadditivity/` contains the NonadditivityAnalysis 2.0.1
  source used for cycle extraction, originally from
  https://github.com/Roche/NonadditivityAnalysis . Its Apache-2.0 license is
  retained in `third_party/python/NONADDITIVITY_LICENSE`. The extraction copy
  adapts mmpdb 3 invocation, enforces worker limits from CPU affinity, and writes
  resumed fragment caches via a temporary sibling file. The public worker-count
  variable is `CEI_MMPDB_JOBS`. The bundled source also supplies a version fallback
  when used without installed package metadata.
- RDKit, LightGBM, scikit-learn, PyTorch and PyTorch Geometric are installed as
  dependencies and retain their own licenses.
- ChEMBL- and BindingDB-derived data retain their source licenses and attribution
  as described in [docs/DATA.md](docs/DATA.md).

Third-party attribution identifies those upstream projects and does not imply
endorsement or authorship of CEI.
