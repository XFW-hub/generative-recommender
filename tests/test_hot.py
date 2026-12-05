
import pandas as pd
import pytest

from genrec.recall.hot import HotRecall

from genrec.evaluation import (
    build_evaluation_data,
    evaluate_at_k,
)


@pytest.fixture
def sample_history():
    """创建微型历史交互数据集。"""

    day = 86400

    history = pd.DataFrame({
        "user_id": [
            1, 2, 3, 4,
            1, 2, 3,
            2, 3,
        ],
        "movie_id": [
            10, 10, 10, 10,
            20, 20, 20,
            30, 40,
        ],
        "rating": [
            5, 1, 2, 3,
            4, 5, 5,
            5, 2,
        ],
        "timestamp": [
            day, 2 * day, 3 * day, 4 * day,
            31 * day, 31 * day, 31 * day,
            day, 31 * day,
        ],
    })

    history["is_positive"] = (
        history["rating"] >= 4
    ).astype("int8")

    return history


def test_interaction_popularity(sample_history):

    model = HotRecall(
        strategy="interaction"
    ).fit(sample_history)

    assert model.ranked_items == [10, 20, 30, 40]

    assert model.item_scores[10] == 4
    assert model.item_scores[20] == 3


def test_positive_popularity(sample_history):

    model = HotRecall(
        strategy="positive"
    ).fit(sample_history)

    assert model.ranked_items == [20, 10, 30, 40]

    assert model.item_scores[20] == 3
    assert model.item_scores[10] == 1
    assert model.item_scores[40] == 0


def test_bayesian_popularity(sample_history):

    model = HotRecall(
        strategy="bayesian",
        bayesian_m=20,
    ).fit(sample_history)

    global_mean = sample_history["rating"].mean()

    expected_score = (
        5 + 20 * global_mean
    ) / 21

    assert model.item_scores[30] == pytest.approx(
        expected_score
    )


def test_time_decay_popularity(sample_history):

    model = HotRecall(
        strategy="time_decay",
        half_life_days=30,
    ).fit(sample_history)

    # 电影10的正反馈发生在30天之前
    assert model.item_scores[10] == pytest.approx(0.5)

    # 电影20有3条近期正反馈
    assert model.item_scores[20] == pytest.approx(3.0)

    assert model.item_scores[30] == pytest.approx(0.5)

    # 电影40没有正反馈
    assert model.item_scores[40] == 0.0


def test_filter_seen_items(sample_history):

    model = HotRecall().fit(sample_history)

    recommendations = model.recommend(
        user_id=1,
        k=10,
    )

    assert recommendations == [30, 40]

    assert not (
        set(recommendations)
        & model.seen_items[1]
    )


def test_cold_start_user(sample_history):

    model = HotRecall().fit(sample_history)

    assert model.recommend(
        user_id=999,
        k=3,
    ) == model.ranked_items[:3]


def test_batch_recommendation(sample_history):

    model = HotRecall().fit(sample_history)

    result = model.recommend_batch(
        user_ids=[1, 2, 999],
        k=2,
    )

    assert result == {
        1: [30, 40],
        2: [40],
        999: [20, 10],
    }


def test_recommend_before_fit():

    model = HotRecall()

    with pytest.raises(RuntimeError, match="fitted"):

        model.recommend(user_id=1)


def test_invalid_parameters():

    with pytest.raises(ValueError):

        HotRecall(strategy="unknown")

    with pytest.raises(ValueError):

        HotRecall(bayesian_m=-1)

    with pytest.raises(ValueError):

        HotRecall(half_life_days=0)


def test_invalid_k(sample_history):

    model = HotRecall().fit(sample_history)

    with pytest.raises(ValueError):

        model.recommend(
            user_id=1,
            k=0,
        )


def test_empty_history(sample_history):

    with pytest.raises(
        ValueError,
        match="History cannot be empty",
    ):

        HotRecall().fit(
            sample_history.iloc[:0]
        )


def test_missing_timestamps(sample_history):

    history = sample_history.copy()

    history.loc[0, "timestamp"] = None

    with pytest.raises(
        ValueError,
        match="Missing timestamps",
    ):

        HotRecall().fit(history)


def test_hot_evaluation_integration(sample_history):

    day = 86400

    target = pd.DataFrame({
        "user_id": [1, 999, 4],
        "movie_id": [30, 999, 20],
        "timestamp": [32 * day] * 3,
        "is_positive": [1, 1, 0],
    })

    truth, seen, catalog = (
        build_evaluation_data(
            sample_history,
            target,
        )
    )

    model = HotRecall().fit(sample_history)

    predictions = model.recommend_batch(
        user_ids=[1, 999, 4],
        k=2,
    )

    result = evaluate_at_k(
        predictions,
        truth,
        seen,
        catalog,
        k=2,
    )

    assert result["recall"] == pytest.approx(0.5)

    assert result["precision"] == pytest.approx(0.25)

    assert result["hit_rate"] == pytest.approx(0.5)

    assert result["coverage"] == pytest.approx(1.0)

    assert result["num_evaluated_users"] == 2

    assert result["num_skipped_users"] == 1

    assert result["num_cold_users"] == 1

    assert result["target_catalog_coverage"] == 0.5
