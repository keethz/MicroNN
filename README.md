# MicroNN implementation

**🎥 Demo video:** [Watch the recorded presentation and demo](https://drive.google.com/file/d/1OgIsj6epj1VzxJ_GpIC4D7tAgytQ5iWJ/view?usp=sharing) 
**📊 Slides:** [CS257_MicroNN_Presentation.pdf](reports/CS257_MicroNN_Presentation.pdf)
**📄 Final report:** [CS257_Final_Report.pdf](reports/CS257_Final_Report.pdf)

A scaled-down Python + SQLite re-implementation of *MicroNN: An On-device Disk-resident Updatable Vector Database* (Pound et al., SIGMOD-Companion '25), with experiments that test the paper's claims and three research extensions on filtered search: correlation-aware selectivity estimation (A), adaptive filtered search (B) and recall-guided search (C).

- [REPORT.md](REPORT.md) — the write-up for the re-implementation and research extension A (claims, results, verdicts)
- [results/NOTES.md](results/NOTES.md) — running lab notes, including bugs found along the way
- [results/adaptive_sift_1000000_report.md](results/adaptive_sift_1000000_report.md) — adaptive filtered search on SIFT1M (research extension B)
- [results/adaptive_synthetic-sift_100000_report.md](results/adaptive_synthetic-sift_100000_report.md) — the same experiment on synthetic data
- [extensions/recall_guided/](extensions/recall_guided/) — recall-guided search on GIST (research extension C)

## What is MicroNN?

Apps increasingly search by meaning rather than exact words. A model turns each photo, note or message into a list of numbers (a *vector*), and items with similar content get vectors that are close together. A *vector database* stores these and finds the closest ones to a query.

MicroNN is a vector database designed by Apple researchers to run on the device itself, such as a phone or laptop. It keeps its index on disk in SQLite, groups similar vectors into partitions, and reads only the few partitions nearest each query.

## What problem does it solve?

Vector search systems usually assume a server with plenty of memory and data that rarely changes. A personal device is different:

| On-device constraint | MicroNN's approach |
|---|---|
| Memory is small and shared with other apps | Keep the index on disk and load one partition at a time |
| Data changes constantly | New vectors go to a delta store, searchable at once and merged later |
| Searches have conditions ("from Seattle, before 2020") | An optimizer chooses to filter before or after the vector search |
| Many searches may run together | Batched queries share partition reads |
| The app can crash or be closed at any time | SQLite transactions protect the data |

## Uses and importance

This kind of database suits features such as photo search by content, finding related notes or documents, recommendations, and retrieving personal context for an on-device AI assistant. Running locally means personal data need not leave the device, search can work offline, and there is no server round trip or server cost.

## Why this project?

A paper's results are more trustworthy when someone else can reproduce them. This project:

1. **Re-implements MicroNN** from the paper's description, in Python and SQLite.
2. **Tests nine of its claims**, mainly on SIFT1M (1 million vectors). Six hold, one holds approximately, one holds partially and one does not hold in our Python version. For example, a search used about 10 MB of memory at 1 million vectors, and we found that it must read a consistent snapshot to stay correct during merges. See [REPORT.md](REPORT.md).
3. **Goes beyond the paper** on filtered search, where its optimizer assumes filter conditions are independent. Real attributes are often related, which can mislead the choice of plan. Extension A estimates how many items match with correlation in mind. Extension B adapts the search while it runs. On SIFT1M it reached near-exact recall (0.999 or higher) faster than always filtering first, though slower than the optimizer's quicker, less accurate settings.

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip install -r requirements.txt
.venv/bin/python -m pytest -q                    # all tests should pass
```

On Windows, use `.venv\Scripts\python` (or just `python`) wherever this README says `.venv/bin/python`.

Datasets are not in the repo (they are too large). Put them under `data/`:

| Dataset | Where to get it | Put it in |
|---|---|---|
| SIFT1M | http://corpus-texmex.irisa.fr/ (`sift.tar.gz`) | `data/sift/` |
| GloVe-200 | http://ann-benchmarks.com/glove-200-angular.hdf5 (1,183,514 × 200, 10K queries, same as the paper's Table 2) | `data/glove/` |
| GIST1M | http://corpus-texmex.irisa.fr/ (`gist.tar.gz`) | `data/gist/` |

## Reproducing the experiments (SIFT1M)

Each step writes JSON and a log to `results/`. Run them in this order, since later steps reuse databases built
by earlier ones (under `data/db/`, about 4 GB in total).

### Speed, memory and index building

```bash
.venv/bin/python -m bench.exp_search --dataset sift --n 1000000 --n-query 200 --scaling 125000,250000,500000,1000000
```

| Claim from the paper | What we got on SIFT1M | Verdict |
|---|---|---|
| Top-100 at 90% recall in under 7 ms | 89% recall at 7.1 ms; 96% at 14.5 ms | Holds approximately |
| About 10 MB of memory, about 100× less than an in-memory index | 10.8 MB vs 655 MB (61–86× less) | Holds |
| Disk-resident latency is close to in-memory | About 7.5× slower at equal recall | Does not hold (in Python) |
| Index builds in bounded memory with balanced partitions | Build peak 94 MiB; partition size spread (std) fell from 491 to 101, at some cost in recall | Holds |

### Filtered search

```bash
.venv/bin/python -m bench.exp_filter --dataset sift --n 1000000 --n-query 50
```

| Claim from the paper | What we got on SIFT1M | Verdict |
|---|---|---|
| Pre-filtering is exact and wins for selective filters; post-filtering wins for broad ones | Pre-filter recall was 1.00 throughout; the two cross over at about 1% selectivity | Holds |
| The optimizer picks the right plan | Within about 10% of the fastest plan, but recall was only 0.73–0.90 for filters matching 1–10% | Holds partially |

### Batched queries

```bash
.venv/bin/python -m bench.exp_batch --dataset sift --n 1000000
```

| Claim from the paper | What we got on SIFT1M | Verdict |
|---|---|---|
| Batching 1024 queries cuts average latency by about 33% | Cut by 92% (nprobe 16) and 95% (nprobe 32), same recall | Holds, much stronger |

### Updates

```bash
.venv/bin/python -m bench.exp_updates --dataset sift --n 1000000
```

| Claim from the paper | What we got on SIFT1M | Verdict |
|---|---|---|
| Updates through the delta store keep queries fast and correct | After adding 500K vectors: 10–28 ms with recall about 0.90 when merged; 230–237 ms if never merged | Holds, if the delta is merged |

### Transactions

This claim is checked by the unit tests rather than a benchmark script.

```bash
.venv/bin/python -m pytest -q
```

| Claim from the paper | What we got | Verdict |
|---|---|---|
| SQLite gives ACID transactions and consistent reads for free | Merges are crash-safe; concurrent reads were consistent only after we fixed a bug | Holds, but not "for free" |

### Research extension A: correlation-aware estimates

```bash
.venv/bin/python -m bench.exp_research --dataset sift --n 1000000
```

**Question:** does accounting for related filter conditions help the optimizer?

**Result:** assuming independence misestimated correlated filters by up to 90×. Correlation-aware statistics fixed the estimates and cut latency by 22–30% at equal recall. Even perfect estimates picked the best plan only 83% of the time. See [the report](results/research_sift_1000000_report.md).

### Research extension B: adaptive filtered search

```bash
.venv/bin/python -m bench.exp_adaptive --dataset sift --n 1000000
```

**Question:** can the search decide its plan while it runs?

**Result:** adaptive search (e=1) reached 1.000 mean recall at 120 ms. Always pre-filtering also reached 1.000 but took 175 ms. The fastest optimizer setting took 32 ms with 0.873 recall. See [the report](results/adaptive_sift_1000000_report.md).

## Reproducing the experiments (GloVe-200)

The same scripts run on GloVe with `--dataset glove`. These runs were done on a Windows laptop, so compare
ratios and recall with SIFT1M, not milliseconds. Full notes: [results/NOTES.md](results/NOTES.md) (Milestone 7).

```bash
python -m bench.exp_search   --dataset glove --n 1183514 --n-query 200 --runs 1
python -m bench.exp_filter   --dataset glove --n 1183514 --n-query 50
python -m bench.exp_research --dataset glove --n 1183514
python -m bench.exp_adaptive --dataset glove --n 1183514
python -m bench.exp_batch    --dataset glove --n 1183514 --n-query 512 --runs 1
python -m bench.exp_updates  --dataset glove --n 1000000
```

| Claim | What we got on GloVe-200 | Verdict |
|---|---|---|
| 90% recall in under 7 ms | Recall 0.67 at nprobe 16; 0.92 needs nprobe 256 | Does not hold: GloVe is much harder to search than SIFT |
| ~10 MB, ~100× less memory | 8.7 MB vs 1,575 MB (90–181× less) | Holds, more strongly than on SIFT |
| Disk close to in-memory | About 7× slower, same gap as SIFT | Does not hold (in Python) |
| Balanced partitions | Size std 905 → 16 (without balancing, 262 of 1,088 partitions are nearly empty) | Holds |
| Pre/post-filter trade-off | Pre exact; post-filter recall never above 0.71 | Holds, but post is never accurate enough |
| Optimizer picks the right plan | Picks post above 1% selectivity → recall 0.36–0.71 | Holds partially |
| Batching | 92% less time per query at batch 1024 | Holds, much stronger |
| Updates | 53–199 ms with merges; 1.6 s if never merged | Holds, if merged |

**Extensions on GloVe.** Extension A fixes the estimates (correlated filters: 18× median error → about 1×), but better
estimates did not give better plans here (60% vs 52% of queries on target), a negative result that supports the SIFT
finding. Extension B reached 97% of queries at recall ≥ 0.9, 20% faster than always pre-filtering, but fell back to
pre-filter on 31 of 35 filters because GloVe does not cluster well.

### Plots and tables

```bash
.venv/bin/python -m bench.plot_search results/search_sift_1000000.json
```

```bash
.venv/bin/python -m bench.plot_filter results/filter_sift_1000000.json
```

```bash
.venv/bin/python -m bench.plot_updates results/batch_sift_1000000.json results/updates_sift_1000000.json
```

```bash
.venv/bin/python -m bench.analyze_research results/research_sift_1000000.json
```

```bash
.venv/bin/python -m bench.analyze_adaptive results/adaptive_sift_1000000.json
```
Every script also accepts `--dataset synthetic --n 100000` for a quick run without downloading SIFT, or
`--dataset synthetic-sift` for synthetic data at SIFT1M's recall/nprobe operating point (use `--nprobe 10`).

## Team contributions

Each of us ran the paper's experiments on one of its datasets and built one research extension on top of the re-implementation. The project proposal, the Milestone 1 status report, the final report, the slides and the demo were done by all three of us together.

**Keerthana Sudheer** — Re-implemented MicroNN from the paper in Python and SQLite: the disk-resident storage layout, mini-batch k-means clustering, partition search, pre- and post-filter plans, the optimizer and cost model, batched queries, the delta store with merges and rebuilds, and snapshot-consistent transactions, along with the core test suite. Ran the paper's experiments on **SIFT1M** and built **research extension A**, correlation-aware selectivity estimation (column-group, sample and stratified estimators).

**Aishwarya Ramanath Shanbhag** — Ran the paper's experiments and both research extensions on **GloVe-200** (1.18M vectors, the ANN-Benchmarks file that matches the paper's Table 2), and made the benchmark scripts run on Windows. Built **research extension B**, adaptive filtered search (`plan="adaptive"` in `micronn/index.py`), which decides between pre- and post-filtering while the query runs, with its tests, experiment and analysis scripts, a SIFT-like synthetic benchmark and the live demo script (`demo_adaptive.py`).

**Anushka Siri Raghunandan** — Added **GIST1M** support, with a loader and a focused workflow on 100K and 200K subsets (`bench/exp_gist.py`), and ran the recall and extension A experiments on GIST. Built **research extension C**, recall-guided search, which uses what the scan has seen so far (distances, filter densities, match counts and top-k stability) to decide whether to keep scanning or switch to the exact pre-filter.

## Use of AI tools

We used an AI assistant (Claude) as a writing and coding aid. It helped us generate some of the diagrams, the presentation, the UML diagrams and parts of the code. Every part of the code was reviewed and tested by us, all experiments are our own runs, and we take full responsibility for the work.
