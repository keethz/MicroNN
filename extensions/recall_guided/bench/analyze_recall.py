"""Held-out recall-guided benchmark tables and plots (no model selection here).

python -m bench.analyze_recall results/recall_gist_100000/results.json
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def summarize(filters, target, seed=42):
    active = [f for f in filters if not f["empty_truth"]]
    if not active:
        return []
    rows = []
    for name in sorted(active[0]["strategies"]):
        data = {key: np.array([f["strategies"][name][key] for f in active])
                for key in ("ms", "recall", "partitions", "fallback", "predictor_ms")}
        # Queries (columns) are the independent units; keep all filters together.
        per_query = (data["recall"] >= target).mean(axis=0)
        rng = np.random.default_rng(seed)
        samples = rng.integers(0, len(per_query), size=(1000, len(per_query)))
        ci = np.quantile(per_query[samples].mean(axis=1), [0.025, 0.975])
        rows.append(dict(strategy=name, median_ms=float(np.median(data["ms"])),
                         p95_ms=float(np.percentile(data["ms"], 95)),
                         mean_recall=float(data["recall"].mean()),
                         target_fraction=float(per_query.mean()), target_ci=ci.tolist(),
                         mean_partitions=float(data["partitions"].mean()),
                         fallback_fraction=float(data["fallback"].mean()),
                         mean_predictor_ms=float(data["predictor_ms"].mean())))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    args = ap.parse_args(argv)
    result = json.loads(args.path.read_text())
    rows = summarize(result["filters"], result["target"], result["seed"])
    if not rows:
        raise ValueError("no nonempty filters to summarize")
    report = [f"# Recall-guided search: {result['dataset']}, N={result['n']:,}", "",
              f"Held-out queries: {result['n_query']}; k={result['k']}; recall target={result['target']}; "
              f"batch/fixed nprobe={result['nprobe']}.", "",
              "Empty-ground-truth filters are excluded from the main table. Intervals are 95% "
              "query-cluster bootstrap intervals for target attainment, not recall guarantees.", "",
              "| Method | Median ms | p95 ms | Mean recall | Target attained (95% CI) | Mean partitions | Exact fallback | Predictor ms |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lo, hi = r["target_ci"]
        report.append(f"| {r['strategy']} | {r['median_ms']:.2f} | {r['p95_ms']:.2f} | "
                      f"{r['mean_recall']:.3f} | {r['target_fraction']:.1%} ({lo:.1%}–{hi:.1%}) | "
                      f"{r['mean_partitions']:.1f} | {r['fallback_fraction']:.1%} | {r['mean_predictor_ms']:.3f} |")
    report += ["", "Predictor time includes checkpoint feature construction and scoring. Total latency "
               "includes this overhead and any scans performed before fallback. Pre-filter is exact "
               "and reports zero IVF partitions. Fewer partitions alone does not imply less work.", "",
               f"Empty filters excluded: {sum(f['empty_truth'] for f in result['filters'])}.", "",
               "Compare latency only alongside target attainment; a faster method missing more targets "
               "has not demonstrated an equal-quality speedup. Threshold 1.1 disables learned stops.", "",
               *result["limitations"]]
    root = args.path.parent
    (root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    (root / "report.md").write_text("\n".join(report) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in rows:
        center = 100 * r["target_fraction"]
        lo, hi = np.array(r["target_ci"]) * 100
        axes[0].errorbar(r["median_ms"], center,
                         yerr=[[max(0, center - lo)], [max(0, hi - center)]],
                         fmt="o", capsize=3, label=r["strategy"])
    axes[0].set(xlabel="Median latency (ms)", ylabel="Queries meeting recall target (%)",
                ylim=(0, 105), title="Held-out quality vs latency")
    axes[0].legend(fontsize=8, loc="best")
    axes[1].barh([r["strategy"] for r in rows], [r["mean_partitions"] for r in rows])
    axes[1].set(xlabel="Mean IVF partitions scanned", title="Partition work (pre-filter scans separately)")
    fig.tight_layout()
    fig.savefig(root / "tradeoff.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("\n".join(report))
    print("wrote", root / "report.md", root / "tradeoff.png")


if __name__ == "__main__":
    main()
