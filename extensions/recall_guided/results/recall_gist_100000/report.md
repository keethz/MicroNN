# Recall-guided search: gist, N=100,000

Held-out queries: 150; k=100; recall target=0.9; batch/fixed nprobe=8.

Empty-ground-truth filters are excluded from the main table. Intervals are 95% query-cluster bootstrap intervals for target attainment, not recall guarantees.

| Method | Median ms | p95 ms | Mean recall | Target attained (95% CI) | Mean partitions | Exact fallback | Predictor ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| adaptive | 31.10 | 156.47 | 0.994 | 97.9% (97.3%–98.5%) | 13.2 | 85.9% | 0.000 |
| post | 9.11 | 18.17 | 0.291 | 4.0% (2.0%–6.2%) | 8.0 | 0.0% | 0.000 |
| pre | 20.07 | 290.85 | 1.000 | 100.0% (100.0%–100.0%) | 0.0 | 0.0% | 0.000 |
| recall_guided | 44.87 | 146.53 | 0.995 | 99.9% (99.9%–100.0%) | 44.8 | 58.3% | 0.445 |
| recall_no_geometry | 63.11 | 160.25 | 0.998 | 100.0% (100.0%–100.0%) | 55.6 | 58.3% | 0.541 |

Predictor time includes checkpoint feature construction and scoring. Total latency includes this overhead and any scans performed before fallback. Pre-filter is exact and reports zero IVF partitions. Fewer partitions alone does not imply less work.

Empty filters excluded: 2.

Compare latency only alongside target attainment; a faster method missing more targets has not demonstrated an equal-quality speedup. Threshold 1.1 disables learned stops.

Same filters across disjoint query splits; not unseen-filter generalization.
Empirical thresholds, not a per-query recall guarantee.
Warm/mixed cache, one timed run per query-method pair.
