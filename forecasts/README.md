# Registered forecasts

Each file here was written by `--register`, which refuses to overwrite an existing file. The git
commit time is the timestamp. Nothing in this folder is ever edited after it is committed.

| file | engine | registered | note |
|---|---|---|---|
| 2026-12-09.json | v4 no-hedge (LLM elicitation + committee Monte Carlo) | Nov 3, 20:19 CT (commit 49913bd) | main forecast |
| 2026-12-09_v5.json | v5 (20-year Bayesian model + LLM) | Nov 3, 21:14 CT (commit f891666) | INVALID: the December model fit on disk was made by an older version of ideal_points.py (before the sized-dissent anchor and era thresholds). Kept for the record; superseded by `_v5b`. A guard now refuses fits from older versions. |
| 2026-12-09_v5b.json | v5, refitted with the current model (gamma 0.43, era shift -0.64) | Nov 3, 21:18 CT (commit b9d0a29) | structural model forecast; fused: hold 50%, hike 25bp 39% |

A byte-identical copy of the v5 file (`2026-12-09_v5 2.json`, a Finder duplicate) was committed by accident at 21:17 and removed; `cmp` confirmed the two files were identical.
