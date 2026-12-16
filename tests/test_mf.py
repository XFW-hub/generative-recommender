import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from genrec.recall.mf import (
    MatrixFactorizationRecall, implicit_loss, update_factors,
)


@pytest.fixture
def history():
    h = pd.DataFrame([
        (1, 101, 5), (1, 102, 2),
        (2, 101, 5), (2, 103, 5),
        (3, 102, 5), (3, 104, 5),
        (4, 105, 2),
    ], columns=["user_id", "movie_id", "rating"])
    h["is_positive"] = (h["rating"] >= 4).astype(int)
    h["timestamp"] = 1000000
    return h


@pytest.fixture
def model(history):
    return MatrixFactorizationRecall(factors=2, epochs=5).fit(history)


def test_als_update():
    R = sparse.csr_matrix([[1.0, 0.0, 1.0]])
    fixed = np.array([[1.0], [2.0], [3.0]])
    np.testing.assert_allclose(update_factors(R, fixed, 2, 1), [[12 / 35]])


def test_loss_matches_dense():
    R = sparse.csr_matrix([[1.0, 0.0, 1.0]])
    P = np.array([[0.4]])
    Q = np.array([[1.0], [2.0], [3.0]])
    target = R.toarray()
    expected = np.sum((1 + 2 * target) * (target - P @ Q.T) ** 2)
    expected += np.sum(P ** 2) + np.sum(Q ** 2)
    assert implicit_loss(R, P, Q, 2, 1) == pytest.approx(expected)


def test_shapes(model):
    assert model.user_factors.shape == (4, 2)
    assert model.item_factors.shape == (5, 2)
    assert model.interaction_matrix.nnz == 5


def test_loss_decreases(model):
    assert len(model.loss_history) == 5
    assert np.all(np.diff(model.loss_history) <= 1e-8)
    assert model.loss_history[-1] < model.loss_history[0]


def test_seed_reproducibility(model, history):
    other = MatrixFactorizationRecall(factors=2, epochs=5).fit(history)
    np.testing.assert_allclose(model.user_factors, other.user_factors)
    np.testing.assert_allclose(model.item_factors, other.item_factors)


def test_filters_all_seen(model):
    assert set(model.recommend(1)).isdisjoint({101, 102})


def test_pure_excludes_items_without_positive(model):
    assert 105 not in model.recommend_pure(1)


def test_cold_user(model):
    assert model.recommend_pure(999) == []
    assert model.recommend(999, 3) == model.hot_model.recommend(999, 3)


def test_warm_without_positive(model):
    assert model.recommend_pure(4) == []
    assert 105 not in model.recommend(4)
    assert model.recommend(4)


def test_no_fallback(history):
    model = MatrixFactorizationRecall(
        factors=2, epochs=2, use_hot_fallback=False
    ).fit(history)
    assert model.recommend(999) == []
    assert model.recommend(4) == []


def test_fallback_prefix_and_unique(model):
    pure = model.recommend_pure(1, 10)
    filled = model.recommend(1, 10)
    assert filled[:len(pure)] == pure
    assert len(filled) == len(set(filled)) == 3


def test_batch(model):
    assert model.recommend_batch([1, 2, 999], 2) == {
        u: model.recommend(u, 2) for u in [1, 2, 999]
    }


def test_not_fitted():
    with pytest.raises(RuntimeError):
        MatrixFactorizationRecall().recommend(1)


def test_invalid_k(model):
    with pytest.raises(ValueError):
        model.recommend(1, 0)


@pytest.mark.parametrize("kwargs", [
    {"factors": 0}, {"epochs": 0}, {"reg": 0}, {"alpha": -1},
])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        MatrixFactorizationRecall(**kwargs)


def test_empty(history):
    with pytest.raises(ValueError):
        MatrixFactorizationRecall().fit(history.iloc[:0])


def test_no_positives(history):
    history = history.assign(is_positive=0)
    model = MatrixFactorizationRecall(factors=2, epochs=2).fit(history)
    assert model.recommend_pure(1) == []
    assert model.loss_history == [0.0, 0.0]
    assert model.recommend(1)


def make_validation(history):
    val = pd.DataFrame([
        (1, 103, 5),
        (2, 104, 5),
        (4, 101, 5),
        (999, 102, 5),
    ], columns=["user_id", "movie_id", "rating"])
    return val.assign(is_positive=1, timestamp=history.timestamp.max() + 1)


def test_validation_history(history):
    val = make_validation(history)
    model = MatrixFactorizationRecall(
        factors=2, epochs=3, patience=10
    ).fit(history, validation=val)
    assert model.epochs_trained == 3
    assert model.stop_reason == "max_epochs"
    assert model.best_val_recall == max(
        r["val_recall"] for r in model.training_history
    )
    assert all(0 <= r["val_ndcg"] <= 1 for r in model.training_history)


def test_early_stop_and_restore(history):
    from unittest.mock import patch

    scores = [0.2, 0.3, 0.25, 0.24]
    metrics = [{"recall": score, "ndcg": score} for score in scores]

    with patch.object(
        MatrixFactorizationRecall, "_evaluate_validation", side_effect=metrics
    ):
        model = MatrixFactorizationRecall(
            factors=2, epochs=10, patience=2, min_delta=0
        ).fit(history, validation=make_validation(history))

    assert model.epochs_trained == 4
    assert model.best_epoch == 2
    assert model.stop_reason == "early_stopping"
    assert [r["patience_counter"] for r in model.training_history] == [0, 0, 1, 2]

    fixed = MatrixFactorizationRecall(factors=2, epochs=2).fit(history)
    np.testing.assert_allclose(model.user_factors, fixed.user_factors)
    np.testing.assert_allclose(model.item_factors, fixed.item_factors)


def test_patience_resets(history):
    from unittest.mock import patch

    scores = [0.2, 0.19, 0.3, 0.29, 0.28]
    with patch.object(
        MatrixFactorizationRecall, "_evaluate_validation",
        side_effect=[{"recall": v, "ndcg": v} for v in scores],
    ):
        model = MatrixFactorizationRecall(
            factors=2, epochs=10, patience=2
        ).fit(history, validation=make_validation(history))
    assert model.best_epoch == 3
    assert model.epochs_trained == 5
    assert [r["patience_counter"] for r in model.training_history] == [0, 1, 0, 1, 2]


def test_small_improvement_saved(history):
    from unittest.mock import patch

    scores = [0.2, 0.20005, 0.19]
    with patch.object(
        MatrixFactorizationRecall, "_evaluate_validation",
        side_effect=[{"recall": v, "ndcg": v} for v in scores],
    ):
        model = MatrixFactorizationRecall(
            factors=2, epochs=10, patience=2, min_delta=1e-4
        ).fit(history, validation=make_validation(history))
    assert model.best_epoch == 2
    assert model.best_val_recall == 0.20005
    assert model.epochs_trained == 3


def test_validation_temporal_leakage(history):
    val = make_validation(history).assign(timestamp=history.timestamp.max())
    with pytest.raises(ValueError, match="Data leakage"):
        MatrixFactorizationRecall(factors=2).fit(history, validation=val)


def test_no_warm_validation_users(history):
    val = make_validation(history)
    val = val[val.user_id == 999]
    with pytest.raises(ValueError, match="No evaluable warm"):
        MatrixFactorizationRecall(factors=2).fit(history, validation=val)


def test_warm_monitor_pure_only(history):
    from genrec.evaluation import build_evaluation_data, evaluate_at_k

    val = make_validation(history)
    model = MatrixFactorizationRecall(
        factors=2, epochs=3, monitor_k=2
    ).fit(history, validation=val)
    truth, seen, catalog = build_evaluation_data(history, val)
    warm = {u: items for u, items in truth.items() if seen.get(u)}
    recs = {u: model.recommend_pure(u, 2) for u in warm}
    metrics = evaluate_at_k(recs, warm, seen, catalog, 2)
    assert model.best_val_recall == pytest.approx(metrics["recall"])
    assert metrics["num_evaluated_users"] == 3
    assert recs[4] == []


@pytest.mark.parametrize("kwargs", [
    {"patience": 0}, {"min_delta": -1}, {"monitor_k": 0},
])
def test_invalid_early_stop_params(kwargs):
    with pytest.raises(ValueError):
        MatrixFactorizationRecall(**kwargs)
