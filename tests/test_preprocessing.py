
import pandas as pd
import pytest

from genrec.data import load_processed_data

from genrec.preprocessing import (
    clean_ratings,
    global_time_split,
    validate_splits,
    cold_start_stats,
)


@pytest.fixture
def dimensions():
    users = pd.DataFrame({"user_id": [1, 2]})
    movies = pd.DataFrame({"movie_id": [1, 2, 3]})

    return movies, users


def make_ratings(timestamps):
    """生成用于测试的评分数据。"""
    n = len(timestamps)

    return pd.DataFrame({
        "user_id": [1] * n,
        "movie_id": list(range(1, n + 1)),
        "rating": [5] * n,
        "timestamp": timestamps,
        "is_positive": [1] * n,
    })


def test_clean_ratings(dimensions):
    movies, users = dimensions

    ratings = pd.DataFrame(
        [
            [1, 1, 5, 200],
            [1, 1, 5, 200],
            [2, 2, 3, 100],
            [1, 3, 6, 300],
            [99, 2, 4, 400],
            [1, 99, 4, 500],
            [1, 2, None, 600],
            [1, 2, 4.5, 700],
            [2, 3, 4, -1],
        ],
        columns=[
            "user_id",
            "movie_id",
            "rating",
            "timestamp",
        ],
    )

    result = clean_ratings(ratings, movies, users)

    assert len(result) == 2
    assert result["rating"].tolist() == [3, 5]
    assert result["is_positive"].tolist() == [0, 1]
    assert result["timestamp"].is_monotonic_increasing

    # 原始数据未被修改
    assert len(ratings) == 9
    assert "is_positive" not in ratings.columns


def test_conflicting_interactions(dimensions):
    movies, users = dimensions

    ratings = pd.DataFrame(
        [
            [1, 1, 3, 100],
            [1, 1, 5, 200],
        ],
        columns=[
            "user_id",
            "movie_id",
            "rating",
            "timestamp",
        ],
    )

    with pytest.raises(ValueError, match="Conflicting"):
        clean_ratings(ratings, movies, users)


def test_global_time_split():
    ratings = make_ratings(list(range(1, 11)))

    train, val, test = global_time_split(
        ratings,
        train_ratio=0.6,
        val_ratio=0.2,
    )

    assert len(train) == 6
    assert len(val) == 2
    assert len(test) == 2

    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max() < test["timestamp"].min()

    validate_splits(train, val, test, len(ratings))


def test_same_timestamp_boundary():
    ratings = make_ratings(
        [1, 2, 3, 4, 5, 6, 6, 8, 9, 10]
    )

    train, val, test = global_time_split(
        ratings,
        train_ratio=0.6,
        val_ratio=0.2,
    )

    assert 6 not in train["timestamp"].values
    assert (val["timestamp"] == 6).sum() == 2

    validate_splits(train, val, test, len(ratings))


def test_invalid_split_ratio():
    ratings = make_ratings(list(range(1, 11)))

    with pytest.raises(ValueError):
        global_time_split(
            ratings,
            train_ratio=0.9,
            val_ratio=0.2,
        )


def test_empty_split():
    ratings = make_ratings([100] * 10)

    with pytest.raises(ValueError, match="Empty split"):
        global_time_split(ratings)


def test_validate_time_leakage():
    ratings = make_ratings(list(range(1, 11)))

    train, val, test = global_time_split(
        ratings,
        train_ratio=0.6,
        val_ratio=0.2,
    )

    val.loc[0, "timestamp"] = train["timestamp"].max()

    with pytest.raises(ValueError, match="time leakage"):
        validate_splits(
            train, val, test, len(ratings)
        )


def test_cold_start_stats():
    history = pd.DataFrame({
        "user_id": [1, 2],
        "movie_id": [1, 2],
    })

    target = pd.DataFrame({
        "user_id": [1, 3, 1, 3],
        "movie_id": [2, 1, 3, 3],
        "is_positive": [1, 1, 0, 1],
    })

    stats = cold_start_stats(history, target)

    assert stats["new_users"] == 1
    assert stats["new_movies"] == 1
    assert stats["cold_user_interactions"] == 2
    assert stats["cold_movie_interactions"] == 2
    assert stats["cold_interactions"] == 3
    assert stats["warm_interactions"] == 1
    assert stats["positive_interactions"] == 3
    assert stats["warm_positive_interactions"] == 1


def test_load_processed_data(tmp_path):
    ratings = make_ratings(list(range(1, 11)))

    train, val, test = global_time_split(
        ratings,
        train_ratio=0.6,
        val_ratio=0.2,
    )

    train.to_csv(tmp_path / "train.csv", index=False)
    val.to_csv(tmp_path / "val.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)

    loaded_train, loaded_val, loaded_test = (
        load_processed_data(tmp_path)
    )

    assert len(loaded_train) == 6
    assert len(loaded_val) == 2
    assert len(loaded_test) == 2

    assert str(loaded_train["is_positive"].dtype) == "int8"
