"""Extension C: train/calibrate/test query-aware recall-guided filtered search.

python -m bench.exp_recall --dataset gist --n 100000 --n-query 600
Use --n-query 60 --filter-limit 4 for a pipeline smoke test, not research claims.
The source IVF database is reused; a separate *_recall.sqlite holds attributes.
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from bench.datasets import ground_truth
from bench.exp_research import mask_of, prepare, workload
from bench.exp_search import RESULTS, db_path, load
from micronn import MicroNN
from micronn.index import SearchStats
from micronn.recall import RecallModel, calibrate_threshold


def query_split(queries, seed=42):
    """Split unique query vectors before snapshots; reject duplicate identities."""
    fingerprints = [hashlib.sha256(q.tobytes()).hexdigest() for q in queries]
    if len(set(fingerprints)) != len(queries):
        raise ValueError("duplicate query vectors: deduplicate before splitting")
    if len(queries) < 12:
        raise ValueError("need at least 12 queries for train/calibration/test splits")
    order = np.random.default_rng(seed).permutation(len(queries))
    a, b = len(order) // 2, 3 * len(order) // 4
    return dict(train=order[:a].tolist(), calibration=order[a:b].tolist(),
                test=order[b:].tolist())


def recall(ids, gt):
    truth = set(int(v) for v in gt if v >= 0)
    return len(truth.intersection(ids)) / len(truth) if truth else 1.0


def filtered_truth(base, queries, k, mask):
    """Compute only matching distances; map subset-local IDs back to database IDs."""
    ids = np.flatnonzero(mask)
    out = np.full((len(queries), k), -1, dtype=np.int64)
    if len(ids):
        selected = base[ids]
        for start in range(0, len(queries), 64):
            local = ground_truth(selected, queries[start:start + 64], k)
            valid = local >= 0
            block = out[start:start + len(local)]
            block[valid] = ids[local[valid]]
    return out


def measure(db, q, f, k, nprobe, plan, gt):
    st = SearchStats()
    ids, _ = db.search(q, k, nprobe, filter=f, plan=plan, stats=st)
    return dict(ms=1000 * st.seconds, recall=recall(ids.tolist(), gt),
                partitions=st.partitions_probed,
                fallback=st.adaptive_fallback or st.recall_fallback,
                predictor_ms=1000 * st.predictor_seconds,
                predictor_calls=st.predictor_calls, stop_reason=st.recall_stop_reason)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="gist")
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--n-query", type=int, default=600)
    ap.add_argument("--nprobe", type=int, default=8, help="batch size; also fixed-post nprobe")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--max-miss-rate", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--filter-limit", type=int, default=0, help="smoke tests only; 0 = all")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args(argv)
    if (args.n < 1 or args.nprobe < 1 or args.k < 1 or args.n_query < 12
            or not 0 < args.target <= 1 or not 0 <= args.max_miss_rate < 1
            or args.filter_limit < 0):
        ap.error("invalid dataset size, query count, k, nprobe, target, or miss budget")
    if args.dataset == "gist" and args.n not in (100_000, 200_000):
        ap.error("GIST experiments use --n 100000 or 200000")
    base, queries = load(args.dataset, args.n, args.n_query)
    if len(base) != args.n or len(queries) != args.n_query:
        raise ValueError("dataset has fewer rows/queries than requested")
    _, query_source_indices = np.unique(queries, axis=0, return_index=True)
    query_source_indices = np.sort(query_source_indices)
    queries = queries[query_source_indices]
    splits = query_split(queries, args.seed)
    print(f"[queries] loaded={args.n_query} unique={len(queries)} "
          f"duplicates_removed={args.n_query - len(queries)} "
          f"train={len(splits['train'])} calibration={len(splits['calibration'])} "
          f"test={len(splits['test'])}", flush=True)
    root = args.output or Path(RESULTS) / f"recall_{args.dataset}_{args.n}"
    root.mkdir(parents=True, exist_ok=True)
    source = db_path(args.dataset, args.n, 0.0)
    if not Path(source).exists():
        print("[build] creating source IVF database", flush=True)
        db = MicroNN.create(source, dim=base.shape[1])
        try:
            db.add(np.arange(len(base)), base)
            db.build()
        finally:
            db.close()
    db, attrs = prepare(args, base, suffix="recall")
    try:
        filters = workload(attrs)
        if args.filter_limit:
            filters = filters[:args.filter_limit]
        records, train_x, train_y, calibration = [], [], [], []
        started = time.perf_counter()
        for category, name, f in filters:
            mask = mask_of(f, attrs)
            gt = filtered_truth(base, queries, args.k, mask)
            records.append(dict(category=category, name=name, filter=f, gt=gt,
                                empty_truth=not bool(mask.any()), true_sel=float(mask.mean())))
            # Empty truth is measured separately and never teaches an easy positive label.
            if not mask.any():
                continue
            for split_name in ("train", "calibration"):
                for qi in splits[split_name]:
                    states = db.trace_recall(queries[qi], args.k, args.nprobe, f)
                    for state in states:
                        state["recall"] = recall(state.pop("ids"), gt[qi])
                    if split_name == "train":
                        for s in states:
                            if s["eligible"] and not s["complete"]:
                                train_x.append(s["features"])
                                train_y.append(s["recall"])
                    else:
                        calibration.append(dict(query_id=qi, states=states))
            print(f"[traces] {name} train_states={len(train_x)}", flush=True)
        if not train_x or not calibration:
            raise ValueError("no trainable states; use more data/filters or smaller --nprobe")
        models, calibration_info = {}, {}
        for name, geometry in (("recall_guided", True), ("recall_no_geometry", False)):
            model = RecallModel.fit(train_x, train_y, k=args.k, target=args.target, geometry=geometry,
                                    batch_size=args.nprobe, dimension=base.shape[1])
            calibration_info[name] = calibrate_threshold(model, calibration, args.max_miss_rate)
            model.save(root / f"{name}_model.json")
            models[name] = model
            print(f"[calibration] {name} threshold={model.threshold:g}", flush=True)
        preparation_seconds = time.perf_counter() - started
        # Save calibration diagnostics before potentially lengthy held-out measurement.
        (root / "calibration.json").write_text(json.dumps(calibration_info, indent=2) + "\n")
        output = []
        rng = np.random.default_rng(args.seed + 1)
        for record in records:
            out = dict(category=record["category"], name=record["name"],
                       empty_truth=record["empty_truth"], true_sel=record["true_sel"], strategies={})
            names = ["pre", "post", "adaptive", *models]
            for qi in splits["test"]:
                # Randomized paired method order reduces systematic warm-cache order bias.
                for name in rng.permutation(names):
                    if name in models:
                        db.recall_model = models[name]
                    row = measure(db, queries[qi], record["filter"], args.k, args.nprobe,
                                  "recall_guided" if name in models else name, record["gt"][qi])
                    dest = out["strategies"].setdefault(name, {key: [] for key in row})
                    for key, value in row.items():
                        dest[key].append(value)
            output.append(out)
            print(f"[test] {record['name']}", flush=True)
        res = dict(dataset=args.dataset, n=args.n, k=args.k, target=args.target,
                   nprobe=args.nprobe, n_query=len(splits["test"]), splits=splits,
                   seed=args.seed, calibration=calibration_info, filters=output,
                   requested_n_query=args.n_query, unique_n_query=len(queries),
                   query_source_indices=query_source_indices.tolist(),
                   preparation_seconds=preparation_seconds,
                   environment=dict(python=platform.python_version(), numpy=np.__version__,
                                    platform=platform.platform(), processor=platform.processor()),
                   limitations=["Same filters across disjoint query splits; not unseen-filter generalization.",
                                "Empirical thresholds, not a per-query recall guarantee.",
                                "Warm/mixed cache, one timed run per query-method pair."])
        path = root / "results.json"
        path.write_text(json.dumps(res, indent=2) + "\n")
        print("wrote", path, flush=True)
    finally:
        db.close()


if __name__ == "__main__":
    main()
