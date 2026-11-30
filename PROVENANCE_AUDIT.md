# Provenance cross-check — 2026-11-29

## Finding
The historical `strengthened_results_manifest.json` is **not** a valid current checksum ledger for every `results_strengthened/` file. Of 175 result files listed under that prefix, 80 differ from their July-14 manifest SHA-256 digests. For example, `results_strengthened/archives/BayesSA_external_archive_seed0.csv` was last modified July 15, 2026, at 12:33 local time, after the historical manifest timestamp (July 14, 2026, 23:15). Other historical mismatches are likewise in July 2026.

This pre-existing mismatch was found during the November 29 JCM revision. It does **not** demonstrate that the current revision changed those files: the observed modification times precede the current work by several months. It does mean that the original July-14 checksum manifest must not be presented as a fully verified description of today's historical directory.

## Protection policy
- All historical conference manuscript files, `results_strengthened/`, `results_snm/`, `results_snm_c/`, `results_rivals_tuned/`, and old pilot/tuning results are retained in place.
- This revision's search results are written only under `results_jcm_revision/` (seeds 9000–9023); smoke results are isolated in `results_jcm_smoke/`.
- Historical hash manifest is retained unchanged as an archival document. We have not rewritten it to hide the mismatch.
- The new audit test verifies the 175 historical result files existed and their modification times pre-date November 29; it does not assert validity of the July-14 checksum ledger.
- The independently generated `historical_results_snapshot_2026_11_29.json` records the current SHA-256 digest, file size and last-modified UTC time for all 175 historical result files. A new regression test verifies these digests without altering the July-14 ledger. A future public release should include its source commit and a new checksum ledger for the complete release tree.

## Reproducibility evidence
The new three-scenario extension completed 360 search runs with exactly 1,200 charged candidate evaluations each, and 1,800 MNL estimation fits. Generated CSVs include seed-level selected-design metrics and comparisons. The original reported conference and earlier JCM results have not been overwritten.
