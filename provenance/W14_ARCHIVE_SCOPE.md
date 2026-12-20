# RAQML W14 — Reproducibility and provenance archive

This is a frozen evidence archive for the **original research** article, not QREL-AI. It contains previously completed outputs, original scripts and later read-only evidence analyses. No original experiment was rerun during W14. The archive does not claim complete independent replication.

## Layout and origin

- `original/native_sources/`: recovered RQ-E01, randomized and robust variants, RQ-E03 certificate and adaptive solvers, M05 and its acceptance tests, C6–C8 source scripts. Download suffixes such as (1) are preserved. The M05 and C6–C8 bytes match the reported SHA-256 digests.
- `original/aggregate_records/`: five recovered RQ-E01/RQ-E03 summaries from 16 December 2026 and the original PREPARE_ONLY summary from 19 December 2026. `reported_terminal_fields.json` is explicitly transcribed from reported terminal output; it is not an original experiment-produced JSON.
- `original/tabular/`: original C1/C2 tables and intact C4/C5 zip archives. C4 contains case decisions, calibration split and selected policies; C5 contains weights and joint-shift summaries. These archives retain their original internal structure and hashes.
- `original/hardware_preparation/`: saved transpiled QPY, original prepare/H1/H2 scripts. These scripts can submit real IBM jobs and are included for inspection **only**. Do not run them as part of verification.
- `W12_hardware_evidence/`: raw H1 counts (counts(1).json), raw H2 counts (counts.json), circuit manifest, 180 frozen mixtures, original replay outputs, finite-shot outputs, and W12 joint-certificate code and derived tables. W12 was a secondary analysis of original counts, not another physical experiment.
- `secondary_analysis/`: W07 figure-generation script and archived plot data. The script has historical relative paths and is provided as provenance, not as a standalone executable pipeline in this archive.
- `audit_history/`: prior reporting and revision notes.

## Verify without running experiments

Extract the archive and from the extracted directory run `python verify_archive.py` (Python 3.11 or newer; standard library only). It checks recorded file integrity, original published-in-project digests, stored count and key consistency, and recorded endpoint flags. It does not fit, simulate, solve or submit any jobs and does not recompute statistical intervals.

The original preparation report records Qiskit 2.6.3 and qiskit-ibm-runtime 0.53.0. Other exact package versions and the original environment lock are not available in this archive. The original script filenames contain download suffixes and inter-script imports can expect unsuffixed names. No executable end-to-end rerun is asserted. No credentials or external services are required for the read-only verifier.

## Missing or incomplete original records

1. RQ-E01/RQ-E03 complete case-level outcomes and original state/constraint manifests, single-environment source/output and scalability source are not fully recovered. The five original aggregate JSON files and recovered scripts are retained; exact per-case runtime and full solver rerun are not claimed.
2. C1–C3 original dataset snapshot, exact split manifests, fitted model checkpoints, complete classical hyperparameter record, source configurations and complete noisy predictions are not present. C4/C5 archives retain the available decision/calibration and shift evidence. C1/C2 metrics are not a substitute for raw predictions.
3. C6–C8 full original case tables and all frozen mixtures outside the hardware subset are missing. These stages are backed by exact recovered source digests plus the reported aggregates and saved hardware subset. C7/C8 use matched evaluations; they are not independent replications.
4. The matched numerical free-collective-POVM comparison remains unmeasured. No numerical tightness or efficiency advantage over such a comparator is asserted.
5. The H2 certificate assumes the specified sampling model and covers the fixed replay family, not live adaptive hardware execution, future drift or arbitrary input predictions.

These gaps are disclosed rather than filled with reconstructed or simulated records. For submission, provide any already-existing missing original files where available; do not rerun completed experiments solely to fill archival gaps.
