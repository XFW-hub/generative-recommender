
import numpy as np
import pandas as pd
import pytest

from genrec.recall.tfidf import TfidfRecall

from genrec.evaluation import (
    build_evaluation_data,
    evaluate_at_k,
)


@pytest.fixture
def sample_data():
    """构建内容召回测试数据。"""

    movies = pd.DataFrame({
        "movie_id": [10, 20, 30, 40, 50, 99],
        "title": [
            "Space Origin (1995)",
            "Space Return (1996)",
            "Love Story (1997)",
            "Quiet Days (1998)",
            "Galaxy (1999)",
            "Future (2000)",
        ],
        "genres": [
            "Action|Sci-Fi",
            "Action|Sci-Fi",
            "Romance",
            "Drama",
            "Sci-Fi",
            "Action",
        ],
    })

    history = pd.DataFrame({
        "user_id": [1, 1, 2, 2, 3, 4],
        "movie_id": [10, 30, 20, 40, 50, 40],
        "rating": [5, 2, 5, 2, 5, 1],
        "timestamp": [100, 200, 300, 400, 500, 600],
        "is_positive": [1, 0, 1, 0, 1, 0],
    })

    return history, movies


def test_history_catalog(sample_data):

    history, movies = sample_data

    model = TfidfRecall().fit(
        history, movies
    )

    assert model.movie_ids.tolist() == [
        10, 20, 30, 40, 50
    ]

    assert model.movie_to_row[20] == 1

    # 电影99没有历史交互
    assert 99 not in model.movie_to_row


def test_normalized_item_matrix(sample_data):

    history, movies = sample_data

    model = TfidfRecall().fit(
        history, movies
    )

    squared_norms = np.asarray(
        model.item_matrix
        .multiply(model.item_matrix)
        .sum(axis=1)
    ).ravel()

    assert np.allclose(
        squared_norms,
        1.0,
    )


def test_user_vector_positive_only(sample_data):

    history, movies = sample_data

    model = TfidfRecall().fit(
        history, movies
    )

    profile = model.get_user_vector(1)

    expected = model.item_matrix[
        model.movie_to_row[10]
    ]

    # 用户1只喜欢电影10
    # 电影30是负反馈，不应参与兴趣向量计算
    np.testing.assert_allclose(
        profile.toarray(),
        expected.toarray(),
    )


def test_genre_recommendation(sample_data):

    history, movies = sample_data

    model = TfidfRecall(
        text_mode="genres",
        use_hot_fallback=False,
    ).fit(history, movies)

    assert model.recommend(
        user_id=1,
        k=2,
    ) == [20, 50]


def test_title_genres_mode(sample_data):

    history, movies = sample_data

    model = TfidfRecall(
        text_mode="title_genres",
        use_hot_fallback=False,
    ).fit(history, movies)

    vocabulary = model.vectorizer.vocabulary_

    assert "space" in vocabulary
    assert "action" in vocabulary
    assert "1995" not in vocabulary

    assert model.recommend(
        user_id=1,
        k=1,
    ) == [20]


def test_cold_start_user(sample_data):

    history, movies = sample_data

    model = TfidfRecall().fit(
        history, movies
    )

    assert model.get_user_vector(999) is None

    assert model.recommend(
        user_id=999,
        k=3,
    ) == model.hot_model.recommend(
        user_id=999,
        k=3,
    )


def test_user_without_positive_feedback(sample_data):

    history, movies = sample_data

    model = TfidfRecall().fit(
        history, movies
    )

    # 用户4只有负反馈
    assert model.get_user_vector(4) is None

    recommendations = model.recommend(
        user_id=4,
        k=3,
    )

    assert len(recommendations) == 3
    assert 40 not in recommendations


def test_disable_hot_fallback(sample_data):

    history, movies = sample_data

    model = TfidfRecall(
        text_mode="genres",
        use_hot_fallback=False,
    ).fit(history, movies)

    assert model.recommend(
        user_id=999,
        k=10,
    ) == []

    # 只有两部具有正相似度的未看电影
    assert model.recommend(
        user_id=1,
        k=10,
    ) == [20, 50]


def test_seen_filter_and_fallback(sample_data):

    history, movies = sample_data

    model = TfidfRecall(
        text_mode="genres",
    ).fit(history, movies)

    result = model.recommend(
        user_id=1,
        k=10,
    )

    # 20、50由内容召回产生
    # 40由热门召回补充
    assert result == [20, 50, 40]

    assert len(result) == len(set(result))

    assert not (
        set(result)
        & model.seen_items[1]
    )


def test_batch_recommendation(sample_data):

    history, movies = sample_data

    model = TfidfRecall().fit(
        history, movies
    )

    result = model.recommend_batch(
        user_ids=[1, 2, 999],
        k=2,
    )

    assert set(result) == {1, 2, 999}

    for user_id, items in result.items():

        assert items == model.recommend(
            user_id=user_id,
            k=2,
        )


def test_invalid_parameters(sample_data):

    history, movies = sample_data

    with pytest.raises(ValueError):

        TfidfRecall(text_mode="unknown")

    model = TfidfRecall()

    with pytest.raises(RuntimeError):

        model.recommend(user_id=1)

    model.fit(history, movies)

    with pytest.raises(ValueError):

        model.recommend(user_id=1, k=0)


def test_missing_metadata(sample_data):

    history, movies = sample_data

    movies = movies[
        movies["movie_id"] != 10
    ]

    with pytest.raises(
        ValueError,
        match="Missing movie metadata",
    ):

        TfidfRecall().fit(
            history, movies
        )


def test_evaluation_integration(sample_data):

    history, movies = sample_data

    target = pd.DataFrame({
        "user_id": [1, 999],
        "movie_id": [20, 99],
        "timestamp": [1000, 1001],
        "is_positive": [1, 1],
    })

    truth, seen, catalog = (
        build_evaluation_data(
            history,
            target,
        )
    )

    model = TfidfRecall(
        text_mode="genres"
    ).fit(history, movies)

    predictions = model.recommend_batch(
        user_ids=[1, 999],
        k=2,
    )

    result = evaluate_at_k(
        recommendations=predictions,
        ground_truth=truth,
        seen_items=seen,
        catalog_items=catalog,
        k=2,
    )

    assert result["recall"] == pytest.approx(0.5)

    assert result["precision"] == pytest.approx(0.25)

    assert result["hit_rate"] == pytest.approx(0.5)

    assert result["num_cold_users"] == 1

    assert result["target_catalog_coverage"] == 0.5
