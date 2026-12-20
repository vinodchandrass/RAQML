# Reproducibility and scope

The reference source is the frozen W14 evidence archive (SHA-256 in PUBLIC_PROJECTION.json). This release is a documented public projection, not a byte-identical copy of the entire private archive. Its selected original scientific files preserve their bytes except two job-identifier redactions. The original W14 verifier checks an exact full tree and is deliberately not run against a reduced projection. All retained original pinned digests are checked by the new release verifier; the original complete digest list is separately preserved.

## What is supported
- Inspection of numerical methods, recorded summary outcomes and saved C1/C2 metrics.
- Inspection of the five-dataset C4/C5 aggregate comparisons, selected policies and source code. Selected archive members retain their exact bytes and provenance.
- Verification of H1/H2 counts against setting manifests; 96 settings and 1,024 shots per setting in each batch; 180 policy mixtures.
- Verification of 2,880 matched stored hardware replay, interval, and joint certificate rows. The check covers key consistency and agreement of selected recorded endpoints and flags. It is not a new statistical calculation or proof audit.
- Verification that retained files have not changed from the release manifest.

## What is not supported
- Complete end-to-end replication of original experiments: complete original datasets/splits, configuration records, some model checkpoints and per-case RQ-E01/RQ-E03 and C6–C8 records are unavailable.
- Complete C4/C5 case-level data reconstruction from this public release. Original case-level decisions, calibration labels and sample IDs, and test-case probabilities/weights remain outside this release pending source-version and rights checks. The original private archives are unchanged.
- Claims of prospective generalisation, real-time quantum feedback, independent hardware trials across replay configurations or unconditional quantum advantage.
- A measured matched collective-measurement comparator. The mathematical relaxation is not a measured numerical efficiency result.

Some historical scripts use Windows paths, historical filenames and unsuffixed sibling imports. The exact complete dependency lock was not recovered. Qiskit and IBM Runtime versions are retained only where recorded. These scripts are archived rather than presented as a turnkey runnable package. The current verifier uses no third-party modules, network access or credentials.

Do not rerun completed experiments merely to fill missing archive records.
