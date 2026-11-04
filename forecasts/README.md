# Registered forecasts

Each file here was written by `--register`, which refuses to overwrite an existing file. The git
commit time is the timestamp. Nothing in this folder is ever edited after it is committed.

| file | engine | registered | note |
|---|---|---|---|
| 2026-12-09.json | v4 no-hedge (LLM elicitation + committee Monte Carlo) | Nov 3, 20:19 CT | main forecast |
| 2026-12-09_v5.json | v5 (20-year Bayesian model + LLM) | Nov 3, 21:15 CT | INVALID: the December model fit on disk was made by an older version of ideal_points.py (before the sized-dissent anchor and era thresholds). Kept for the record; superseded by `_v5b`. A guard now refuses fits from older versions. |
| 2026-12-09_v5b.json | v5, refitted with the current model | (pending) | |
