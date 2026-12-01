
import pandas as pd
import pytest

from genrec.evaluation import (
    build_evaluation_data,
    evaluate_at_k,
)


@pytest.fixture
def sample_data():

    history = pd.DataFrame({
        "user_id": [1, 1, 2, 2],
        "movie_id": [1, 2, 3, 4],
        "timestamp": [100, 110, 120, 130],
        "is_positive": [1, 0, 1, 1],
    })

    target = pd.DataFrame({
        "user_id": [1, 1, 2, 3, 4],
        "movie_id": [3, 4, 1, 5, 6],
        "timestamp": [200, 210, 220, 230, 240],
        "is_positive": [1, 0, 1, 1, 0],
    })

    return history, target


def test_build_evaluation_data(sample_data):

    history, target = sample_data

    truth, seen, catalog = (
        build_evaluation_data(history, target)
    )

    assert truth == {
        1: {3},
        2: {1},
        3: {5},
        4: set(),
    }

    assert seen == {
        1: {1, 2},
        2: {3, 4},
    }

    assert catalog == {1, 2, 3, 4}


def test_evaluation_time_leakage(sample_data):

    history, target = sample_data

    target.loc[0, "timestamp"] = 100

    with pytest.raises(ValueError, match="Data leakage"):

        build_evaluation_data(history, target)


def test_evaluate_at_k():

    truth = {
        1: {3, 4},
        2: {9},
        3: set(),
    }

    predictions = {
        1: [3, 5],
    }

    seen = {
        1: {1},
    }

    catalog = {1, 2, 3, 4, 5}

    result = evaluate_at_k(
        predictions,
        truth,
        seen,
        catalog,
        k=2,
    )

    assert result["precision"] == 0.25
    assert result["recall"] == 0.25
    assert result["hit_rate"] == 0.5
    assert result["mrr"] == 0.5
    assert result["coverage"] == 0.4

    assert result["num_evaluated_users"] == 2
    assert result["num_skipped_users"] == 1
    assert result["num_cold_users"] == 1
    assert result["num_empty_recommendations"] == 1

    assert result["target_catalog_coverage"] == pytest.approx(
        2 / 3
    )


def test_reject_seen_items():

    with pytest.raises(ValueError, match="Previously seen"):

        evaluate_at_k(
            recommendations={1: [1, 2]},
            ground_truth={1: {2}},
            seen_items={1: {1}},
            catalog_items={1, 2, 3},
            k=2,
        )


def test_reject_items_outside_catalog():

    with pytest.raises(ValueError, match="outside catalog"):

        evaluate_at_k(
            recommendations={1: [999]},
            ground_truth={1: {2}},
            seen_items={1: {1}},
            catalog_items={1, 2, 3},
            k=1,
        )


def test_no_evaluable_users():

    with pytest.raises(ValueError, match="No evaluable users"):

        evaluate_at_k(
            recommendations={1: [2]},
            ground_truth={1: set()},
            seen_items={1: {1}},
            catalog_items={1, 2, 3},
            k=1,
        )


def test_reject_duplicate_predictions():

    with pytest.raises(ValueError, match="Duplicate"):

        evaluate_at_k(
            recommendations={1: [2, 2]},
            ground_truth={1: {2}},
            seen_items={1: {1}},
            catalog_items={1, 2, 3},
            k=2,
        )
