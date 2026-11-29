
import pandas as pd
import pytest

from genrec.data import load_feature_snapshot

from genrec.features import (
    build_user_features,
    build_movie_metadata,
    build_movie_features,
    build_user_genre_preferences,
    build_user_sequences,
    build_user_text_profiles,
    build_feature_snapshot,
)

from scripts.build_features import save_snapshot


@pytest.fixture
def sample_features():
    """构建用于特征工程测试的微型数据集。"""

    users = pd.DataFrame({
        "user_id": [1, 2, 3],
        "gender": ["M", "F", "M"],
        "age": [25, 35, 18],
        "occupation": [1, 2, 3],
    })

    movies = pd.DataFrame({
        "movie_id": [1, 2, 3, 4],
        "title": [
            "Alpha (1995)",
            "Beta (1996)",
            "Gamma (1997)",
            "Unknown Title",
        ],
        "genres": [
            "Action|Comedy",
            "Drama",
            "Action|Drama",
            "Sci-Fi",
        ],
    })

    history = pd.DataFrame({
        "user_id": [1, 1, 1, 2],
        "movie_id": [1, 2, 3, 1],
        "rating": [5, 2, 4, 4],
        "timestamp": [100, 200, 300, 150],
        "is_positive": [1, 0, 1, 1],
    })

    return history, movies, users


def test_build_user_features(sample_features):
    history, movies, users = sample_features

    result = build_user_features(
        history, users
    ).set_index("user_id")

    assert len(result) == 3
    assert result.loc[1, "user_interaction_count"] == 3
    assert result.loc[1, "user_positive_count"] == 2

    assert result.loc[1, "user_avg_rating"] == pytest.approx(
        11 / 3
    )

    assert result.loc[1, "user_positive_rate"] == pytest.approx(
        2 / 3
    )

    # 用户3没有历史交互
    assert result.loc[3, "user_is_cold"] == 1
    assert result.loc[3, "user_interaction_count"] == 0
    assert pd.isna(result.loc[3, "user_avg_rating"])


def test_build_movie_metadata(sample_features):
    _, movies, _ = sample_features

    result = build_movie_metadata(
        movies
    ).set_index("movie_id")

    assert result.loc[1, "release_year"] == 1995
    assert result.loc[1, "clean_title"] == "Alpha"
    assert result.loc[1, "genre_count"] == 2

    assert "Action" in result.loc[1, "item_text"]
    assert "Comedy" in result.loc[1, "item_text"]

    assert pd.isna(result.loc[4, "release_year"])


def test_build_movie_features(sample_features):
    history, movies, _ = sample_features

    result = build_movie_features(
        history, movies
    ).set_index("movie_id")

    assert len(result) == 4
    assert result.loc[1, "movie_interaction_count"] == 2
    assert result.loc[1, "movie_unique_users"] == 2
    assert result.loc[1, "movie_avg_rating"] == 4.5
    assert result.loc[1, "movie_positive_rate"] == 1.0

    # 电影4没有历史交互
    assert result.loc[4, "movie_is_cold"] == 1
    assert result.loc[4, "movie_interaction_count"] == 0
    assert pd.isna(result.loc[4, "movie_avg_rating"])


def test_build_user_genre_preferences(sample_features):
    history, movies, _ = sample_features

    result = build_user_genre_preferences(
        history, movies
    )

    user1 = result[
        result["user_id"] == 1
    ].set_index("genre")

    assert user1.loc["Action", "genre_positive_count"] == 2
    assert user1.loc["Action", "genre_preference"] == 1.0
    assert user1.loc["Comedy", "genre_preference"] == 0.5
    assert user1.loc["Drama", "genre_preference"] == 0.5


def test_build_user_sequences(sample_features):
    history, _, _ = sample_features

    # 打乱原始数据顺序
    history = history.sample(
        frac=1,
        random_state=42,
    )

    sequences = build_user_sequences(
        history,
        max_length=2,
        positive_only=False,
    )

    assert sequences[1] == [2, 3]
    assert sequences[2] == [1]
    assert 3 not in sequences

    positive_sequences = build_user_sequences(
        history,
        max_length=2,
        positive_only=True,
    )

    assert positive_sequences[1] == [1, 3]


def test_invalid_sequence_length(sample_features):
    history, _, _ = sample_features

    with pytest.raises(ValueError):
        build_user_sequences(
            history,
            max_length=0,
        )


def test_build_user_text_profiles(sample_features):
    history, movies, users = sample_features

    user_features = build_user_features(
        history, users
    )

    preferences = build_user_genre_preferences(
        history, movies
    )

    sequences = build_user_sequences(history)

    profiles = build_user_text_profiles(
        user_features,
        preferences,
        sequences,
        movies,
    )

    assert "Action" in profiles[1]
    assert "Alpha" in profiles[1]
    assert "Gamma" in profiles[1]
    assert "Beta" not in profiles[1]

    assert "暂无历史评分" in profiles[3]


def test_snapshot_data_leakage(sample_features):
    history, movies, users = sample_features

    with pytest.raises(
        ValueError,
        match="Data leakage",
    ):
        build_feature_snapshot(
            history,
            movies,
            users,
            cutoff_timestamp=300,
        )


def test_build_feature_snapshot(sample_features):
    history, movies, users = sample_features

    snapshot = build_feature_snapshot(
        history,
        movies,
        users,
        cutoff_timestamp=301,
    )

    assert len(snapshot["user_features"]) == 3
    assert len(snapshot["movie_features"]) == 4
    assert snapshot["positive_sequences"][1] == [1, 3]
    assert snapshot["all_sequences"][1] == [1, 2, 3]
    assert len(snapshot["text_profiles"]) == 3


def test_save_and_load_snapshot(
    sample_features,
    tmp_path,
):
    history, movies, users = sample_features

    snapshot = build_feature_snapshot(
        history,
        movies,
        users,
        cutoff_timestamp=301,
    )

    save_snapshot(
        snapshot=snapshot,
        output_dir=tmp_path / "val",
        cutoff_timestamp=301,
        history_size=len(history),
        max_sequence_length=50,
    )

    loaded = load_feature_snapshot(
        stage="val",
        data_dir=tmp_path,
    )

    assert len(loaded["user_features"]) == 3
    assert len(loaded["movie_features"]) == 4

    assert loaded["positive_sequences"][1] == [1, 3]
    assert 1 in loaded["text_profiles"]
    assert "1" not in loaded["text_profiles"]
