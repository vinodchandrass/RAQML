# RAQML — Reliability-aware quantum machine learning

Research artefacts for the original RAQML study by Vinod Chandra S S, Department of Computer Science, University of Kerala, India. The research examines when additional quantum information is worth acquiring under reliability requirements and acquisition costs. It develops finite-environment, finite-horizon bounds, certificate-first stopping and recursive policy construction, followed by policy-level reliability certification.

The repository is an evidence release, not a software product or a claim of full independent replication. The accompanying manuscript is under author review; no publication or DOI is claimed. RAQML is independent of the QREL-AI review project.

## Read-only verification

Python 3.11 or later is sufficient. From the repository root:

```sh
python verification/verify_release.py
```

This command uses only the Python standard library. It checks file integrity, retained historical digests, archived measurement counts and replay endpoints; it does not run simulation, training, optimisation, intervals, or quantum-device jobs. Historical hardware-acquisition scripts are included solely for inspection. **Do not run them to verify the results.**

## Contents

| Path | Contents |
| --- | --- |
| `evidence/original/native_sources/` | Recovered finite-horizon optimisation, transfer and quantum-native sources, with original filenames |
| `evidence/original/aggregate_records/` | Archived native experiment summaries; transcribed terminal fields are explicitly labelled |
| `evidence/original/tabular/` | Saved C1/C2 metrics and selected C4/C5 code and aggregate outputs |
| `evidence/original/hardware_preparation/` | Historical QPU preparation and acquisition code; saved QPY circuit batch |
| `evidence/W12_hardware_evidence/` | Two recorded hardware batches, measurement and policy manifests, frozen-policy replay, finite-shot results and recorded secondary analyses |
| `evidence/secondary_analysis/` | Plot data and historical plotting script |
| `provenance/` | Original W14 reference manifests, exact release projection, omissions and hashes |
| `verification/` | Offline release integrity and stored endpoint checks |

## Scope of evidence

The two IBM Fez batches contain 96 circuits each and 98,304 shots per batch. They support hardware-informed **replay** of frozen policies, not live adaptive quantum execution. The simultaneous finite-shot certificate is conditional on its specified sampling model and frozen-policy family. Comparisons on five tabular datasets include negative results: classical selective prediction remained preferable under the recorded objective. There is no claim of unconditional quantum advantage.

This release omits benchmark case-level label, ID and probability files where precise original data-version and distribution conditions are not established. Raw benchmark features, trained checkpoints, and several historical case-level quantum-native records are unavailable. The original private W14 archive remains unchanged. See [reproducibility and limitations](docs/REPRODUCIBILITY.md), [data attribution and access](docs/DATA_AND_ACCESS.md), and the [projection record](provenance/PUBLIC_PROJECTION.json). Two files have only job-identifying metadata redacted; the original numerical data and recorded hashes are retained as documented.

## Citation and licence

Use [CITATION.cff](CITATION.cff) to cite this research artefact. Citation metadata identifies a repository version, not a published paper. The [MIT licence](LICENSE) applies **only to original RAQML software**; the separate [data and access notice](docs/DATA_AND_ACCESS.md) governs the release scope. Third-party packages and datasets retain their own terms.
