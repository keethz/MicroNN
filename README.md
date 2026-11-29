# MicroNN implementation

A scaled-down Python + SQLite re-implementation of *MicroNN: An On-device Disk-resident Updatable Vector Database* (Pound et al., SIGMOD-Companion '25), with experiments that test the paper's claims and two research extensions on filtered search: correlation-aware selectivity estimation (A) and adaptive filtered search (B).

- [REPORT.md](REPORT.md) — the write-up for the re-implementation and research extension A (claims, results, verdicts)
- [results/NOTES.md](results/NOTES.md) — running lab notes, including bugs found along the way
- [results/adaptive_sift_1000000_report.md](results/adaptive_sift_1000000_report.md) — adaptive filtered search on SIFT1M (research extension B)
- [results/adaptive_synthetic-sift_100000_report.md](results/adaptive_synthetic-sift_100000_report.md) — the same experiment on synthetic data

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
3. **Goes beyond the paper** on filtered search, where its optimizer assumes filter conditions are independent. Real attributes are often related, which can mislead the choice of plan. Extension A estimates how many items match with correlation in mind. Extension B adapts the search while it runs, On SIFT1M it reached near-exact recall (0.999 or higher) faster than always filtering first, though slower than the optimizer's quicker, less accurate settings.

## Reproducing the experiments (SIFT1M)

Each step writes JSON and a log to `results/`. Run them in this order, since later steps reuse databases built
by earlier ones (under `data/db/`, about 4 GB in total).

### C1–C4: speed, memory and index building

```bash
.venv/bin/python -m bench.exp_search --dataset sift --n 1000000 --n-query 200 --scaling 125000,250000,500000,1000000
```

| Claim | What the paper says | What we got on SIFT1M | Verdict |
|---|---|---|---|
| C1 | Top-100 at 90% recall in under 7 ms | 89% recall at 7.1 ms; 96% at 14.5 ms | Holds approximately |
| C2 | About 10 MB of memory, about 100× less than an in-memory index | 10.8 MB vs 655 MB (61–86× less) | Holds |
| C3 | Disk-resident latency is close to in-memory | About 7.5× slower at equal recall | Does not hold (in Python) |
| C4 | Index builds in bounded memory with balanced partitions | Build peak 94 MiB; partition size spread (std) fell from 491 to 101, at some cost in recall | Holds |

### C5–C6: filtered search

```bash
.venv/bin/python -m bench.exp_filter --dataset sift --n 1000000 --n-query 50
```

| Claim | What the paper says | What we got on SIFT1M | Verdict |
|---|---|---|---|
| C5 | Pre-filtering is exact and wins for selective filters; post-filtering wins for broad ones | Pre-filter recall was 1.00 throughout; the two cross over at about 1% selectivity | Holds |
| C6 | The optimizer picks the right plan | Within about 10% of the fastest plan, but recall was only 0.73–0.90 for filters matching 1–10% | Holds partially |

### C7: batched queries

```bash
.venv/bin/python -m bench.exp_batch --dataset sift --n 1000000
```

| Claim | What the paper says | What we got on SIFT1M | Verdict |
|---|---|---|---|
| C7 | Batching 1024 queries cuts average latency by about 33% | Cut by 92% (nprobe 16) and 95% (nprobe 32), same recall | Holds, much stronger |

### C8: updates

```bash
.venv/bin/python -m bench.exp_updates --dataset sift --n 1000000
```

| Claim | What the paper says | What we got on SIFT1M | Verdict |
|---|---|---|---|
| C8 | Updates through the delta store keep queries fast and correct | After adding 500K vectors: 10–28 ms with recall about 0.90 when merged; 230–237 ms if never merged | Holds, if the delta is merged |

### C9: transactions

This claim is checked by the unit tests rather than a benchmark script.

```bash
.venv/bin/python -m pytest -q
```

| Claim | What the paper says | What we got  | Verdict |
|---|---|---|---|
| C9 | SQLite gives ACID transactions and consistent reads for free | Merges are crash-safe; concurrent reads were consistent only after we fixed a bug | Holds, but not "for free" |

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
