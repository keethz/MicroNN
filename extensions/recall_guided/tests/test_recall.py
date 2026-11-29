"""Recall policy correctness, leak-free calibration, and benchmark invariants."""
import numpy as np
import pytest

from bench.exp_recall import filtered_truth, query_split, recall
from bench.datasets import ground_truth, synthetic
from micronn import MicroNN
from micronn.filters import eq, lt
from micronn.index import SearchStats
from micronn.recall import FEATURES, GEOMETRY, RecallModel, calibrate_threshold, replay


@pytest.fixture
def db(tmp_path):
    base, queries, _ = synthetic(500, dim=8, n_clusters=12, n_query=12, seed=3)
    db = MicroNN.create(str(tmp_path / "db.sqlite"), 8, {"a": "INTEGER"})
    db.add(np.arange(len(base)), base, [(int(i % 5),) for i in range(len(base))])
    db.build(n_partitions=12)
    yield db, base, queries
    db.close()


def constant_model(k=10, threshold=1.1):
    return RecallModel(np.zeros(len(FEATURES)), np.ones(len(FEATURES)),
                       np.zeros(len(FEATURES)), 0.0, k=k, threshold=threshold)


def test_disabled_stopping_matches_exact(db):
    index, base, queries = db
    index.recall_model = constant_model()
    for f in ([lt("a", 4)], [eq("a", 99)]):
        st = SearchStats()
        ids, distances = index.search(queries[0], 10, 2, f, "recall_guided", st)
        exact, _ = index.search(queries[0], 10, filter=f, plan="pre")
        assert set(ids) == set(exact)
        assert np.all(np.diff(distances) >= 0)
        assert st.recall_stop_reason == "exhausted"
        assert st.partitions_probed == index.n_partitions


def test_prediction_stop_and_delta_are_visible(db):
    index, _, queries = db
    index.add([999], queries[0:1], [(0,)])
    index.recall_model = constant_model(threshold=0)
    st = SearchStats()
    ids, _ = index.search(queries[0], 10, 2, [lt("a", 5)], "recall_guided", st)
    assert ids[0] == 999
    assert st.delta_scanned == 1
    assert st.partitions_probed == 2
    assert st.recall_stop_reason == "predicted_target"
    assert st.predictor_calls == 1


def test_cost_fallback_matches_exact(db):
    index, _, queries = db
    index.analyze(calibrate_costs=False)
    index.recall_model = constant_model(threshold=0)
    st = SearchStats()
    ids, _ = index.search(queries[0], 10, 2, [eq("a", 99)], "recall_guided", st)
    assert len(ids) == 0 and st.recall_fallback and st.partitions_probed == 0
    assert st.recall_stop_reason == "cost_fallback"


def test_fewer_than_k_cannot_stop_early(db):
    index, _, queries = db
    index.recall_model = constant_model(k=1000, threshold=0)
    st = SearchStats()
    ids, _ = index.search(queries[0], 1000, 2, [eq("a", 1)], "recall_guided", st)
    assert len(ids) == 100 and st.recall_stop_reason == "exhausted"


def test_no_centroids_delta_only(tmp_path):
    index = MicroNN.create(str(tmp_path / "delta.sqlite"), 2, {"a": "INTEGER"})
    try:
        index.add([1], np.zeros((1, 2), np.float32), [(1,)])
        index.recall_model = constant_model(k=1)
        st = SearchStats()
        ids, _ = index.search(np.zeros(2), 1, 2, [eq("a", 1)], "recall_guided", st)
        assert ids.tolist() == [1] and st.recall_stop_reason == "exhausted"
    finally:
        index.close()


def test_missing_model_and_k_mismatch(db):
    index, _, queries = db
    with pytest.raises(RuntimeError, match="RecallModel"):
        index.search(queries[0], 10, filter=[eq("a", 1)], plan="recall_guided")
    index.recall_model = constant_model()
    with pytest.raises(ValueError, match="different k"):
        index.search(queries[0], 11, filter=[eq("a", 1)], plan="recall_guided")
    index.recall_model.batch_size = 2
    with pytest.raises(ValueError, match="different nprobe"):
        index.search(queries[0], 10, nprobe=4, filter=[eq("a", 1)], plan="recall_guided")
    index.recall_model.dimension = 960
    with pytest.raises(ValueError, match="different vector dimension"):
        index.search(queries[0], 10, nprobe=2, filter=[eq("a", 1)], plan="recall_guided")


def test_trace_first_stop_matches_live_execution(db):
    index, _, queries = db
    model = constant_model(threshold=0.5)
    index.recall_model = model
    f = [lt("a", 4)]
    truth, _ = index.search(queries[0], 10, filter=f, plan="pre")
    states = index.trace_recall(queries[0], 10, 2, f)
    for s in states:
        assert np.isfinite(s["features"]).all()
        s["recall"] = recall(s["ids"], truth)
    predicted, early = replay(model, states, model.threshold)
    ids, _ = index.search(queries[0], 10, 2, f, "recall_guided")
    assert early and predicted == recall(ids, truth)
    assert states[-1]["complete"] and states[-1]["recall"] == 1


def test_calibration_uses_first_stop_not_later_success():
    model = constant_model()
    def state(value):
        return dict(features=[0.] * len(FEATURES), eligible=True, complete=False,
                    blocked=False, recall=value)
    bad = [dict(query_id=i, states=[state(0.2), state(1)]) for i in range(40)]
    result = calibrate_threshold(model, bad)
    assert result["threshold"] == 1.1
    good = [dict(query_id=i, states=[state(1)]) for i in range(40)]
    assert calibrate_threshold(model, good)["threshold"] == 0.5
    # Many filters on one query do not satisfy minimum independent-query support.
    assert calibrate_threshold(model, [good[0]] * 100)["threshold"] == 1.1


def test_roundtrip_and_geometry_ablation(tmp_path):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(100, len(FEATURES)))
    y = (x[:, 0] > 0).astype(float)
    model = RecallModel.fit(x, y, k=10, geometry=False)
    model.threshold = 0.9
    path = tmp_path / "model.json"
    model.save(path)
    loaded = RecallModel.load(path)
    np.testing.assert_allclose(model.score(x), loaded.score(x))
    changed = x.copy()
    changed[:, GEOMETRY] += 100
    np.testing.assert_allclose(model.score(x), model.score(changed))
    assert np.mean((model.score(x) >= 0.5) == y) > 0.9


def test_splits_disjoint_and_reproducible():
    q = np.arange(240, dtype=np.float32).reshape(60, 4)
    splits = query_split(q)
    assert splits == query_split(q)
    a, b, c = (set(splits[k]) for k in ("train", "calibration", "test"))
    assert not (a & b or a & c or b & c)
    assert a | b | c == set(range(60))
    q[1] = q[0]
    with pytest.raises(ValueError, match="duplicate"):
        query_split(q)


def test_filtered_ground_truth_maps_original_ids():
    rng = np.random.default_rng(7)
    base = rng.normal(size=(30, 4)).astype(np.float32)
    queries = rng.normal(size=(4, 4)).astype(np.float32)
    for mask in (np.arange(30) % 3 == 1, np.zeros(30, dtype=bool)):
        np.testing.assert_array_equal(filtered_truth(base, queries, 15, mask),
                                      ground_truth(base, queries, 15, mask))


def test_fvecs_prefix_does_not_read_trailing_records(tmp_path):
    from bench.datasets import read_fvecs
    path = tmp_path / "prefix.fvecs"
    with path.open("wb") as fh:
        np.array([2], dtype=np.int32).tofile(fh)
        np.array([1.25, 2.5], dtype=np.float32).tofile(fh)
        fh.write(b"broken tail")
    np.testing.assert_array_equal(read_fvecs(str(path), 1), [[1.25, 2.5]])
    assert read_fvecs(str(path), 0).shape == (0, 2)
    with pytest.raises(ValueError, match="truncated"):
        read_fvecs(str(path))
