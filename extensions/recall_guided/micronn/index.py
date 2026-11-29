"""MicroNN index: IVF partitions stored in SQLite (PLAN.md sections 2-3).

Lifecycle:
  db = MicroNN.create(path, dim, attributes)
  db.add(vids, vecs, attrs)     # lands in the delta store
  db.build(n_partitions)        # mini-batch k-means, writes clustered partitions
  db.search(q, k, nprobe)       # probes nearest partitions + always scans delta
  db.analyze()                  # attribute statistics for the filter optimizer
  db.search(q, k, nprobe, filter=[eq("city", "Seattle")])   # hybrid query, plan="auto"|"pre"|"post"
  db.add(...); db.delete(...); db.maintain(policy)          # updates (PLAN.md section 6)

Every search runs inside one read transaction, so it sees a single WAL snapshot even while
another connection inserts, merges or rebuilds. The `epoch` meta key changes whenever
partitions are rewritten; a reader that sees a new epoch reloads its cached centroids.
"""
import contextlib
import json
import math
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .clustering import balanced_assign, minibatch_kmeans, sqdist
from .filters import Filter, to_sql
from .optimizer import CostModel, Estimator, Optimizer, Plan, calibrate
from .storage import DELTA_PARTITION, DTYPE, Store, to_blob


@dataclass
class SearchStats:
    partitions_probed: int = 0
    vectors_scanned: int = 0
    delta_scanned: int = 0
    seconds: float = 0.0
    plan: Optional[Plan] = None
    adaptive_fallback: bool = False   # plan="adaptive" gave up on post-filter and ran pre
    recall_fallback: bool = False
    recall_stop_reason: Optional[str] = None
    recall_score: Optional[float] = None
    predictor_seconds: float = 0.0
    predictor_calls: int = 0


@dataclass
class MaintenancePolicy:
    """When to fold the delta store into the index.

    delta_max:       merge once the delta store holds this many vectors (0 = never merge)
    rebuild_factor:  full rebuild once the largest partition exceeds this multiple of the
                     largest partition at the last build (0 = never rebuild). Relative to the
                     built maximum, not the average, because plain k-means already leaves some
                     partitions several times the average size.
    """
    delta_max: int = 10_000
    rebuild_factor: float = 1.5


@dataclass
class BuildStats:
    n_vectors: int = 0
    n_partitions: int = 0
    seconds: float = 0.0
    sizes: np.ndarray = field(default_factory=lambda: np.empty(0))


def topk(d: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k smallest entries of a 1-D array, sorted ascending."""
    if len(d) <= k:
        return np.argsort(d)
    idx = np.argpartition(d, k - 1)[:k]
    return idx[np.argsort(d[idx])]


def _qdist(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Squared L2 from one query to each row of x, without materializing x**2."""
    return np.einsum("ij,ij->i", x, x) - 2 * (x @ q) + q @ q


def _merge_topk(v1, d1, v2, d2, k):
    v = np.concatenate([v1, v2])
    d = np.concatenate([d1, d2])
    best = topk(d, k)
    return v[best], d[best]


class MicroNN:
    def __init__(self, store: Store):
        self.store = store
        self._centroids: Optional[np.ndarray] = None
        self._centroid_ids: Optional[np.ndarray] = None
        self._c_sq: Optional[np.ndarray] = None
        self._n_indexed = 0
        self._epoch: Optional[str] = None
        self.optimizer: Optional[Optimizer] = None
        self.recall_model = None  # attach a trained/calibrated micronn.recall.RecallModel
        self.reload_centroids()
        self._load_optimizer()

    @classmethod
    def create(cls, path: str, dim: int, attributes: Optional[Dict[str, str]] = None,
               cache_kib: int = 2048) -> "MicroNN":
        store = Store(path, cache_kib=cache_kib)
        store.create(dim, attributes)
        return cls(store)

    @classmethod
    def open(cls, path: str, cache_kib: int = 2048) -> "MicroNN":
        return cls(Store(path, cache_kib=cache_kib))

    @property
    def dim(self) -> int:
        return self.store.dim

    @property
    def n_partitions(self) -> int:
        return 0 if self._centroids is None else len(self._centroids)

    def reload_centroids(self) -> None:
        self._epoch = self.store.get_meta("epoch")
        ids, c = self.store.read_centroids()
        if len(ids):
            self._centroid_ids, self._centroids = ids, np.array(c)
            self._c_sq = (self._centroids ** 2).sum(1)
            self._n_indexed = self.store.conn.execute("SELECT SUM(size) FROM centroids").fetchone()[0] or 0
        else:
            self._centroid_ids = self._centroids = self._c_sq = None
            self._n_indexed = 0

    @property
    def avg_partition_size(self) -> float:
        return self._n_indexed / max(self.n_partitions, 1)

    # ---------- statistics / optimizer ----------
    def _load_optimizer(self) -> None:
        stats = self.store.get_meta("attr_stats")
        if stats is None:
            self.optimizer = None
            return
        cost = self.store.get_meta("cost_model")
        self.optimizer = Optimizer(Estimator.from_json(stats),
                                   CostModel(**json.loads(cost)) if cost else None)

    def analyze(self, calibrate_costs: bool = True) -> None:
        """Collect attribute statistics (and per-row access costs) for the optimizer."""
        est = Estimator.analyze(self.store.conn, self.store.attribute_columns())
        with self.store.transaction():
            self.store.set_meta("attr_stats", est.to_json())
            if calibrate_costs and self.n_partitions:
                self.store.set_meta("cost_model", json.dumps(asdict(calibrate(self))))
        self._load_optimizer()

    # ---------- writes ----------
    def add(self, vids: Sequence[int], vecs: np.ndarray,
            attrs: Optional[Sequence[Sequence]] = None, batch_size: int = 10_000) -> None:
        vecs = np.asarray(vecs, dtype=DTYPE)
        for s in range(0, len(vids), batch_size):
            with self.store.transaction():
                self.store.insert_delta(vids[s:s + batch_size], vecs[s:s + batch_size],
                                        None if attrs is None else attrs[s:s + batch_size])

    def delete(self, vids: Sequence[int]) -> int:
        """Delete vectors (indexed or delta) and their attributes. Returns rows removed."""
        removed = 0
        with self.store.transaction() as conn:
            for vid in vids:
                row = conn.execute("SELECT partition_id FROM vid_map WHERE vid = ?", (int(vid),)).fetchone()
                if row is None:
                    continue
                if row[0] == DELTA_PARTITION:
                    conn.execute("DELETE FROM delta WHERE vid = ?", (int(vid),))
                else:
                    conn.execute("DELETE FROM vectors WHERE partition_id = ? AND vid = ?", (row[0], int(vid)))
                    conn.execute("UPDATE centroids SET size = size - 1 WHERE partition_id = ?", (row[0],))
                conn.execute("DELETE FROM vid_map WHERE vid = ?", (int(vid),))
                conn.execute("DELETE FROM attributes WHERE vid = ?", (int(vid),))
                removed += 1
        self.reload_centroids()
        return removed

    def merge_delta(self, move_centroids: bool = True) -> int:
        """Incremental merge: assign every delta vector to its nearest centroid and move it
        into that partition, in one transaction. With move_centroids, each centroid becomes
        the running mean of its old members and the new ones. Returns vectors merged."""
        if self._centroids is None:
            raise RuntimeError("build() before merge_delta()")
        with self.store.transaction() as conn:
            if self.store.get_meta("epoch") != self._epoch:
                self.reload_centroids()  # another connection rebuilt since we cached centroids
            vids, x = self.store.read_delta()
            if len(vids) == 0:
                return 0
            a = self._centroid_ids[sqdist(x, self._centroids, self._c_sq).argmin(1)]
            conn.executemany("INSERT INTO vectors VALUES(?, ?, ?)",
                             ((int(p), int(v), to_blob(r)) for p, v, r in zip(a, vids, x)))
            conn.executemany("UPDATE vid_map SET partition_id = ? WHERE vid = ?",
                             ((int(p), int(v)) for p, v in zip(a, vids)))
            conn.execute("DELETE FROM delta")
            sizes = dict(conn.execute("SELECT partition_id, size FROM centroids"))
            for pid in np.unique(a):
                members = x[a == pid]
                old = sizes[int(pid)]
                i = int(np.flatnonzero(self._centroid_ids == pid)[0])
                c = self._centroids[i]
                if move_centroids:
                    c = (c * old + members.sum(0)) / (old + len(members))
                conn.execute("UPDATE centroids SET size = ?, vec = ? WHERE partition_id = ?",
                             (old + len(members), to_blob(c), int(pid)))
            self._bump_epoch()
        self.reload_centroids()
        return len(vids)

    def maintain(self, policy: MaintenancePolicy) -> str:
        """Apply the policy. Returns "none", "merge" or "rebuild"."""
        _, n_delta = self.store.count()
        action = "none"
        if policy.delta_max and n_delta >= policy.delta_max:
            self.merge_delta()
            action = "merge"
        if policy.rebuild_factor and self._centroids is not None:
            biggest = self.store.conn.execute("SELECT MAX(size) FROM centroids").fetchone()[0] or 0
            built_max = float(self.store.get_meta("build_max_size") or biggest)
            if biggest > policy.rebuild_factor * built_max:
                self.build(n_partitions=None)
                action = "rebuild"
        return action

    def _bump_epoch(self) -> None:
        self.store.set_meta("epoch", int(self.store.get_meta("epoch") or 0) + 1)

    def build(self, n_partitions: Optional[int] = None, n_epochs: int = 3, balance: float = 0.0,
              batch_size: int = 10_000, seed: int = 0) -> BuildStats:
        """(Re)cluster every vector (indexed + delta) and rewrite the partitions.

        Memory is bounded by batch_size and n_partitions, not N: training streams from SQLite,
        and the final assignment streams from a second WAL-snapshot connection while this
        connection writes the new partitions.
        """
        t0 = time.perf_counter()
        n_idx, n_delta = self.store.count()
        n = n_idx + n_delta
        k = n_partitions or max(1, int(round(math.sqrt(n))))

        def stream():
            return self.store.iter_all_vectors(batch_size)

        centroids, n = minibatch_kmeans(stream, k, n_epochs=n_epochs, balance=balance, seed=seed)
        c_sq = (centroids ** 2).sum(1)
        sizes = np.zeros(k)

        reader = sqlite3.connect(self.store.path)
        reader.execute("BEGIN")  # pin the snapshot we are about to rewrite
        cur = reader.execute("SELECT vid, vec FROM vectors UNION ALL SELECT vid, vec FROM delta")
        with self.store.transaction() as conn:
            conn.execute("DELETE FROM vectors")
            conn.execute("DELETE FROM delta")
            seen = 0
            while True:
                rows = cur.fetchmany(batch_size)
                if not rows:
                    break
                vids = np.array([r[0] for r in rows], dtype=np.int64)
                x = np.frombuffer(b"".join(r[1] for r in rows), dtype=DTYPE).reshape(len(rows), -1)
                seen += len(x)
                a = balanced_assign(sqdist(x, centroids, c_sq), sizes, expected=seen / k, lam=balance)
                conn.executemany("INSERT INTO vectors VALUES(?, ?, ?)",
                                 ((int(p), int(v), b) for p, v, b in zip(a, vids, (r[1] for r in rows))))
                conn.executemany("INSERT OR REPLACE INTO vid_map VALUES(?, ?)",
                                 ((int(v), int(p)) for v, p in zip(vids, a)))
            self.store.write_centroids(centroids, sizes.astype(int))
            self.store.set_meta("n_partitions", k)
            self.store.set_meta("build_max_size", int(sizes.max()))
            self._bump_epoch()
        reader.execute("COMMIT")
        reader.close()
        self.reload_centroids()
        return BuildStats(n_vectors=n, n_partitions=k, seconds=time.perf_counter() - t0,
                          sizes=sizes.astype(int))

    # ---------- reads ----------
    def probe(self, q: np.ndarray, nprobe: int) -> np.ndarray:
        """Partition ids of the nprobe centroids nearest to q."""
        if self._centroids is None:
            return np.empty(0, dtype=np.int64)
        d = sqdist(q[None, :], self._centroids, self._c_sq)[0]
        return self._centroid_ids[topk(d, min(nprobe, len(d)))]

    def search(self, q: np.ndarray, k: int = 100, nprobe: int = 8,
               filter: Optional[Filter] = None, plan: str = "auto",
               stats: Optional[SearchStats] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Approximate top-k by squared L2. Returns (vids, distances), nearest first.

        With a filter, plan is "pre" (filter via attribute index, then exact distances:
        100% recall), "post" (scan the nprobe nearest partitions joined with the filter), or
        "auto" (the optimizer picks; requires analyze()). "adaptive" uses local
        selectivity; "recall_guided" requires an attached RecallModel and uses
        nprobe as its incremental scan batch size. Learned stops are empirical,
        not an exact-recall guarantee; exact fallback remains available."""
        t0 = time.perf_counter()
        q = np.asarray(q, dtype=DTYPE)
        st = stats if stats is not None else SearchStats()
        with self.snapshot():
            res = self._search(q, k, nprobe, filter, plan, st)
        st.seconds += time.perf_counter() - t0
        return res

    @contextlib.contextmanager
    def snapshot(self):
        """Run reads in one transaction (one WAL snapshot); reload centroids if another
        connection rewrote the partitions since we last looked."""
        conn = self.store.conn
        own = not conn.in_transaction
        if own:
            conn.execute("BEGIN")
        try:
            if self.store.get_meta("epoch") != self._epoch:
                self.reload_centroids()
            yield
        finally:
            if own:
                conn.execute("COMMIT")

    def _search(self, q, k, nprobe, filter, plan, st):
        if filter:
            if plan == "auto":
                if self.optimizer is None:
                    raise RuntimeError("call analyze() before plan='auto'")
                st.plan = self.optimizer.choose(filter, k, nprobe, self.avg_partition_size,
                                                probed=self.probe(q, nprobe))
                plan = st.plan.name
            if plan == "pre":
                res = self._search_pre(q, k, filter, st)
            elif plan == "post":
                res = self._search_ivf(q, k, nprobe, filter, st)
            elif plan == "adaptive":
                res = self._search_adaptive(q, k, nprobe, filter, st)
            elif plan == "recall_guided":
                if self.recall_model is None:
                    raise RuntimeError("attach a calibrated RecallModel before recall_guided search")
                if self.recall_model.k != k:
                    raise ValueError("recall model was trained for a different k")
                if self.recall_model.batch_size not in (0, nprobe):
                    raise ValueError("recall model was trained for a different nprobe batch size")
                if self.recall_model.dimension not in (0, self.dim):
                    raise ValueError("recall model was trained for a different vector dimension")
                res = self._scan_recall(q, k, nprobe, filter, st, self.recall_model)
            else:
                raise ValueError(plan)
        else:
            res = self._search_ivf(q, k, nprobe, None, st)
        return res

    def _search_ivf(self, q, k, nprobe, f: Optional[Filter], st: SearchStats):
        # Stream one partition at a time into a running top-k, so peak memory is one
        # partition + k rows regardless of nprobe or N.
        pids = self.probe(q, nprobe)
        if f:
            # CROSS JOIN pins the join order: scan the partition, then check each row's
            # attributes -- a true post-filter, not an attribute-index lookup.
            where, params = to_sql(f, "a", self.store.attribute_columns())
            part_sql = ("SELECT v.vid, v.vec FROM vectors v CROSS JOIN attributes a ON a.vid = v.vid "
                        f"WHERE v.partition_id = ? AND {where}")
            delta_sql = f"SELECT d.vid, d.vec FROM delta d CROSS JOIN attributes a ON a.vid = d.vid WHERE {where}"
        else:
            params = []
            part_sql = "SELECT vid, vec FROM vectors WHERE partition_id = ?"
            delta_sql = "SELECT vid, vec FROM delta"
        best_v = np.empty(0, dtype=np.int64)
        best_d = np.empty(0, dtype=DTYPE)
        conn = self.store.conn
        for pid in pids:
            rows = conn.execute(part_sql, [int(pid), *params]).fetchall()
            best_v, best_d, n = self._merge_rows(q, k, rows, best_v, best_d)
            st.vectors_scanned += n
        rows = conn.execute(delta_sql, params).fetchall()
        best_v, best_d, n = self._merge_rows(q, k, rows, best_v, best_d)
        st.delta_scanned += n
        st.partitions_probed += len(pids)
        return best_v, best_d

    # ---------- adaptive filtered search (research extension B) ----------
    # Defaults for plan="adaptive"; change on the instance to experiment.
    adaptive_expand: float = 1.0     # scan expand * nprobe / (observed local selectivity) partitions
    adaptive_budget: float = 1.0     # fall back to pre-filter once post would cost budget x pre's cost

    def _search_adaptive(self, q, k, nprobe, f: Filter, st: SearchStats):
        """Post-filter that decides *during* the scan instead of before it.

        The fixed plans fail in opposite ways: post-filter scans exactly nprobe partitions, so a
        selective or vector-correlated filter returns too few matches (low recall); pre-filter is
        exact but slow for broad filters. The optimizer must guess in advance which one wins, and
        even with exact selectivities that guess is often wrong (results/NOTES.md, milestone 5).

        Here partitions are scanned nearest-first with the filter applied:
          1. Scan until k matches are found, then measure the *local* selectivity s: the share
             of rows scanned so far that passed the filter. The filtered top-k are roughly the
             top k/s unfiltered neighbours, which are spread over about nprobe/s partitions, so
             the scan continues to expand * nprobe / s partitions. Because s is measured near
             the query, this also handles filters correlated with vector location, which a
             global estimate gets wrong.
          2. Fall back to pre-filter (exact) when post would cost more than budget * the
             estimated pre-filter cost: either k matches are still missing and the rows read so
             far already exceed that, or k matches were found but finishing the scan up to the
             target would exceed it. Without statistics there is no budget.
        Matches are counted, so no selectivity estimate is needed for the stopping rule; the
        estimate is only used to size the fallback budget."""
        where, params = to_sql(f, "a", self.store.attribute_columns())
        part_sql = ("SELECT v.vid, v.vec FROM vectors v CROSS JOIN attributes a ON a.vid = v.vid "
                    f"WHERE v.partition_id = ? AND {where}")
        conn = self.store.conn
        order = self.probe(q, self.n_partitions)

        budget_rows = math.inf
        if self.optimizer is not None:
            est, cost = self.optimizer.est, self.optimizer.cost
            pre_cost = est.filter_selectivity(f) * est.n_total * cost.point
            budget_rows = self.adaptive_budget * pre_cost / cost.scan

        sizes = dict(conn.execute("SELECT partition_id, size FROM centroids"))
        order_sizes = np.array([sizes.get(int(p), 0) for p in order], dtype=np.int64)
        prefix = np.concatenate([[0], np.cumsum(order_sizes)])   # rows in the first i partitions

        def fallback():
            st.partitions_probed += n_scanned
            st.vectors_scanned += rows_read
            st.adaptive_fallback = True
            return self._search_pre(q, k, f, st)

        best_v = np.empty(0, dtype=np.int64)
        best_d = np.empty(0, dtype=DTYPE)
        rows_read, matches, n_scanned, target = 0, 0, 0, None
        for i, pid in enumerate(order):
            if target is not None and n_scanned >= target:
                break
            if target is None and rows_read + order_sizes[i] > budget_rows:
                return fallback()      # still short of k matches and already as costly as pre
            rows = conn.execute(part_sql, [int(pid), *params]).fetchall()
            best_v, best_d, n = self._merge_rows(q, k, rows, best_v, best_d)
            rows_read += int(order_sizes[i])
            matches += n
            n_scanned += 1
            if target is None and matches >= k:
                local_sel = matches / max(rows_read, 1)   # observed near this query, not estimated
                target = min(len(order), max(n_scanned, math.ceil(self.adaptive_expand * nprobe / local_sel)))
                if prefix[target] > budget_rows:
                    return fallback()  # k found, but finishing the scan would cost more than pre
        delta_sql = f"SELECT d.vid, d.vec FROM delta d CROSS JOIN attributes a ON a.vid = d.vid WHERE {where}"
        best_v, best_d, n = self._merge_rows(q, k, conn.execute(delta_sql, params).fetchall(), best_v, best_d)
        st.delta_scanned += n
        st.partitions_probed += n_scanned
        st.vectors_scanned += rows_read
        return best_v, best_d

    def trace_recall(self, q, k=100, nprobe=8, filter=None):
        """Offline full-scan snapshots for training; never used by timed inference.

        Contains IDs/features, no labels. The benchmark computes labels from
        exact ground truth outside this method. Runs in one read snapshot.
        """
        if not filter:
            raise ValueError("trace_recall requires a filter")
        states = []
        with self.snapshot():
            self._scan_recall(np.asarray(q, dtype=DTYPE), k, nprobe, filter,
                              SearchStats(), observer=states.append)
        return states

    def _scan_recall(self, q, k, batch, f, st, model=None, observer=None):
        """Scan batches of nearest partitions; delta is included BEFORE decisions.

        Only observed partition densities are features. No filter lookup in
        unvisited partitions, ground truth, or exact total match count is used.
        Compare the next batch's estimated cost with a fresh exact search;
        already-spent work is sunk cost. Without statistics, scan to exhaustion.
        """
        if k < 1 or batch < 1:
            raise ValueError("k and nprobe must be positive")
        conn = self.store.conn
        where, params = to_sql(f, "a", self.store.attribute_columns())
        part_sql = ("SELECT v.vid, v.vec FROM vectors v CROSS JOIN attributes a ON a.vid=v.vid "
                    f"WHERE v.partition_id=? AND {where}")
        delta_sql = ("SELECT d.vid, d.vec FROM delta d CROSS JOIN attributes a ON a.vid=d.vid "
                     f"WHERE {where}")
        best_v, best_d = np.empty(0, dtype=np.int64), np.empty(0, dtype=DTYPE)
        best_v, best_d, n = self._merge_rows(q, k, conn.execute(delta_sql, params).fetchall(),
                                            best_v, best_d)
        st.delta_scanned += n
        matches = n
        order = self.probe(q, self.n_partitions)
        if len(order) == 0:
            st.recall_stop_reason = "exhausted"
            return best_v, best_d
        feature_start = time.perf_counter()
        distances = np.maximum(0, _qdist(q, self._centroids))
        by_pid = dict(zip(self._centroid_ids.tolist(), distances.tolist()))
        cd = np.array([by_pid[int(p)] for p in order])
        st.predictor_seconds += time.perf_counter() - feature_start
        sizes = dict(conn.execute("SELECT partition_id, size FROM centroids"))
        pre_cost, scan_cost = math.inf, 1.0
        if self.optimizer is not None:
            est, cost = self.optimizer.est, self.optimizer.cost
            pre_cost = est.filter_selectivity(f) * est.n_total * cost.point
            scan_cost = cost.scan
        rows_read, partition_matches = 0, 0
        densities = []
        blocked = False
        previous = best_v.copy()
        for start in range(0, len(order), batch):
            stop = min(start + batch, len(order))
            next_rows = sum(sizes[int(p)] for p in order[start:stop])
            blocked = blocked or next_rows * scan_cost > pre_cost
            if model is not None and blocked:
                st.recall_fallback = True
                st.recall_stop_reason = "cost_fallback"
                return self._search_pre(q, k, f, st)
            for pid in order[start:stop]:
                rows = conn.execute(part_sql, [int(pid), *params]).fetchall()
                best_v, best_d, n = self._merge_rows(q, k, rows, best_v, best_d)
                size = sizes[int(pid)]
                rows_read += size
                partition_matches += n
                matches += n
                densities.append(n / max(size, 1))
                st.partitions_probed += 1
                # Same convention as existing adaptive: full partition rows examined.
                st.vectors_scanned += size
            complete = stop == len(order)
            feature_start = time.perf_counter()
            current, nxt = cd[stop - 1], cd[min(stop, len(order) - 1)]
            kth = max(float(best_d[-1]), 1e-12) if len(best_d) else 1.0
            features = np.array([
                stop / len(order), rows_read / max(self._n_indexed, 1),
                np.log1p(matches / k), partition_matches / max(rows_read, 1),
                densities[-1], float(np.std(densities)),
                len(np.intersect1d(previous, best_v)) / max(len(best_v), 1),
                np.log1p(current), np.log1p(nxt),
                (nxt - current) / max(current, 1e-12), nxt / kth,
            ])
            previous = best_v.copy()
            eligible = len(best_v) >= k
            if model is not None and eligible and not complete:
                st.recall_score = float(model.score(features))
                st.predictor_calls += 1
            st.predictor_seconds += time.perf_counter() - feature_start
            if observer is not None:
                observer(dict(features=features.tolist(), ids=best_v.tolist(),
                              eligible=eligible, complete=complete, blocked=bool(blocked),
                              partitions=stop))
            if complete:
                st.recall_stop_reason = "exhausted"
                return best_v, best_d
            if model is not None and eligible and st.recall_score >= model.threshold:
                st.recall_stop_reason = "predicted_target"
                return best_v, best_d
        return best_v, best_d

    def _search_pre(self, q, k, f: Filter, st: SearchStats, chunk: int = 4096):
        where, params = to_sql(f, "a", self.store.attribute_columns())
        sql = ("SELECT v.vid, v.vec FROM attributes a "
               "JOIN vid_map m ON m.vid = a.vid "
               "JOIN vectors v ON v.partition_id = m.partition_id AND v.vid = m.vid "
               f"WHERE {where} "
               "UNION ALL "
               f"SELECT d.vid, d.vec FROM attributes a JOIN delta d ON d.vid = a.vid WHERE {where}")
        cur = self.store.conn.execute(sql, params + params)
        best_v = np.empty(0, dtype=np.int64)
        best_d = np.empty(0, dtype=DTYPE)
        while True:
            rows = cur.fetchmany(chunk)
            if not rows:
                break
            best_v, best_d, n = self._merge_rows(q, k, rows, best_v, best_d)
            st.vectors_scanned += n
        return best_v, best_d

    def _merge_rows(self, q, k, rows, best_v, best_d):
        if not rows:
            return best_v, best_d, 0
        v = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
        x = np.frombuffer(b"".join(r[1] for r in rows), dtype=DTYPE).reshape(len(rows), -1)
        best_v, best_d = _merge_topk(best_v, best_d, v, _qdist(q, x), k)
        return best_v, best_d, len(rows)

    def close(self) -> None:
        self.store.close()
