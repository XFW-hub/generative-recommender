
import numpy as np
import pandas as pd
import pytest

from scipy import sparse

from genrec.recall.usercf import (
    UserCFRecall,
    build_user_similarity,
)


def make_history(rows):
    """构造测试用历史交互数据。"""

    history = pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "movie_id",
            "rating",
        ],
    )

    history["is_positive"] = (
        history["rating"] >= 4
    ).astype(int)

    history["timestamp"] = 1000000

    return history


@pytest.fixture
def history():
    """五用户、五电影的基础测试数据。"""

    return make_history([
        (1, 101, 5),
        (1, 102, 5),
        (2, 101, 5),
        (2, 102, 5),
        (2, 103, 5),
        (3, 101, 5),
        (3, 104, 5),
        (4, 102, 5),
        (4, 105, 5),
        (5, 101, 5),
    ])


@pytest.fixture
def interaction_matrix():

    return sparse.csr_matrix([
        [1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 0, 0, 1, 0],
        [0, 1, 0, 0, 1],
        [1, 0, 0, 0, 0],
    ], dtype=np.float64)


# =========================
# 1. 相似度计算测试
# =========================

def test_cosine_similarity(interaction_matrix):

    S = build_user_similarity(
        interaction_matrix,
        similarity_top_k=10,
        use_iif=False,
    )

    assert S[0, 1] == pytest.approx(
        2 / np.sqrt(6)
    )

    assert S[0, 2] == pytest.approx(0.5)

    assert S[0, 3] == pytest.approx(0.5)

    assert S[0, 4] == pytest.approx(
        1 / np.sqrt(2)
    )

    assert S[2, 3] == 0


def test_iif_similarity(interaction_matrix):

    S = build_user_similarity(
        interaction_matrix,
        similarity_top_k=10,
        use_iif=True,
    )

    weight_a = 1 / np.log1p(4)
    weight_b = 1 / np.log1p(3)

    expected = (
        weight_a + weight_b
    ) / np.sqrt(6)

    assert S[0, 1] == pytest.approx(
        expected
    )

    assert S[0, 2] == pytest.approx(
        weight_a / 2
    )

    assert S[0, 3] == pytest.approx(
        weight_b / 2
    )

    assert S[0, 3] > S[0, 2]


@pytest.mark.parametrize(
    "use_iif",
    [False, True],
)
def test_similarity_matches_dense_reference(
    interaction_matrix,
    use_iif,
):
    """使用独立的稠密矩阵公式验证稀疏计算。"""

    R = interaction_matrix.toarray()

    user_counts = R.sum(axis=1)

    item_counts = R.sum(axis=0)

    weights = np.ones(R.shape[1])

    if use_iif:

        active = item_counts > 0

        weights[active] = (
            1 / np.log1p(item_counts[active])
        )

        weights[~active] = 0

    cooccurrence = (
        R * weights[None, :]
    ) @ R.T

    denominator = np.sqrt(
        np.outer(
            user_counts,
            user_counts,
        )
    )

    expected = np.divide(
        cooccurrence,
        denominator,
        out=np.zeros_like(cooccurrence),
        where=denominator > 0,
    )

    np.fill_diagonal(expected, 0)

    actual = build_user_similarity(
        interaction_matrix,
        similarity_top_k=10,
        use_iif=use_iif,
        block_size=2,
    )

    np.testing.assert_allclose(
        actual.toarray(),
        expected,
    )


def test_similarity_matrix_shape():

    R = sparse.csr_matrix([
        [1, 1, 0, 0, 1],
        [1, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
    ])

    S = build_user_similarity(R)

    assert sparse.isspmatrix_csr(S)

    assert S.shape == (3, 3)


def test_no_self_similarity(interaction_matrix):

    S = build_user_similarity(
        interaction_matrix
    )

    assert np.all(S.diagonal() == 0)


def test_top_k_truncation(interaction_matrix):

    S = build_user_similarity(
        interaction_matrix,
        similarity_top_k=2,
    )

    row_counts = np.diff(S.indptr)

    assert np.all(row_counts <= 2)


@pytest.mark.parametrize(
    "use_iif",
    [False, True],
)
def test_block_size_equivalence(
    interaction_matrix,
    use_iif,
):

    expected = build_user_similarity(
        interaction_matrix,
        similarity_top_k=3,
        use_iif=use_iif,
        block_size=256,
    )

    for block_size in [1, 2, 3]:

        actual = build_user_similarity(
            interaction_matrix,
            similarity_top_k=3,
            use_iif=use_iif,
            block_size=block_size,
        )

        np.testing.assert_allclose(
            actual.toarray(),
            expected.toarray(),
        )


def test_zero_activity_user():

    R = sparse.csr_matrix([
        [1, 0, 1],
        [1, 1, 0],
        [0, 0, 0],
    ])

    S = build_user_similarity(
        R,
        use_iif=True,
    )

    assert S.getrow(2).nnz == 0

    assert S.getcol(2).nnz == 0

    assert np.isfinite(S.data).all()


# =========================
# 2. 模型训练和推荐测试
# =========================

def test_fit_returns_self(history):

    model = UserCFRecall(
        use_hot_fallback=False,
    )

    assert model.fit(history) is model

    assert model.fitted is True


def test_get_similar_users(history):

    model = UserCFRecall(
        similarity_top_k=4,
        use_hot_fallback=False,
    ).fit(history)

    similar_users = model.get_similar_users(
        1,
        k=4,
    )

    assert [
        user_id
        for user_id, _ in similar_users
    ] == [2, 5, 3, 4]


def test_top_k_tie_breaking(history):

    model = UserCFRecall(
        similarity_top_k=3,
        use_hot_fallback=False,
    ).fit(history)

    users = model.get_similar_users(
        1,
        k=10,
    )

    assert [
        user_id
        for user_id, _ in users
    ] == [2, 5, 3]


def test_recommendation_order(history):

    model = UserCFRecall(
        similarity_top_k=4,
        use_hot_fallback=False,
    ).fit(history)

    assert model.recommend(
        1,
        k=5,
    ) == [103, 104, 105]


def test_iif_changes_recommendation_order(history):

    model = UserCFRecall(
        similarity_top_k=4,
        use_iif=True,
        use_hot_fallback=False,
    ).fit(history)

    assert model.recommend(
        1,
        k=5,
    ) == [103, 105, 104]


def test_score_aggregation(history):

    extra = make_history([
        (3, 103, 5),
    ])

    data = pd.concat(
        [history, extra],
        ignore_index=True,
    )

    model = UserCFRecall(
        similarity_top_k=10,
        use_hot_fallback=False,
    ).fit(data)

    user_idx = model.user_to_idx[1]

    movie_idx = model.movie_to_idx[103]

    scores = (
        model.similarity_matrix.getrow(user_idx)
        @ model.interaction_matrix
    )

    expected = (
        2 / np.sqrt(6)
        + 1 / np.sqrt(6)
    )

    assert scores[0, movie_idx] == pytest.approx(
        expected
    )


def test_filter_previously_seen_items(history):

    extra = make_history([
        (1, 104, 2),
    ])

    data = pd.concat(
        [history, extra],
        ignore_index=True,
    )

    model = UserCFRecall(
        use_hot_fallback=False,
    ).fit(data)

    result = model.recommend(1, k=10)

    assert 101 not in result

    assert 102 not in result

    assert 104 not in result

    assert result == [103, 105]


def test_duplicate_interactions(history):

    duplicated = pd.concat(
        [history, history.iloc[[0]]],
        ignore_index=True,
    )

    original = UserCFRecall(
        use_hot_fallback=False,
    ).fit(history)

    actual = UserCFRecall(
        use_hot_fallback=False,
    ).fit(duplicated)

    np.testing.assert_array_equal(
        actual.interaction_matrix.toarray(),
        original.interaction_matrix.toarray(),
    )

    assert actual.recommend(1) == (
        original.recommend(1)
    )


def test_non_contiguous_user_ids(history):

    data = history.copy()

    data["user_id"] *= 10

    model = UserCFRecall(
        use_hot_fallback=False,
    ).fit(data)

    users = model.get_similar_users(10)

    assert users[0][0] == 20

    assert model.recommend(
        10,
        k=5,
    ) == [103, 104, 105]


# =========================
# 3. 冷启动和热门兜底测试
# =========================

def test_unknown_user_without_fallback(history):

    model = UserCFRecall(
        use_hot_fallback=False,
    ).fit(history)

    assert model.recommend(999) == []

    assert model.get_similar_users(999) == []


def test_unknown_user_with_fallback(history):

    model = UserCFRecall(
        use_hot_fallback=True,
    ).fit(history)

    assert model.hot_model.strategy == "time_decay"

    assert model.recommend(
        999,
        k=3,
    ) == model.hot_model.recommend(
        999,
        k=3,
    )


def test_user_without_positive_feedback(history):

    extra = make_history([
        (6, 101, 2),
        (6, 102, 3),
    ])

    data = pd.concat(
        [history, extra],
        ignore_index=True,
    )

    model = UserCFRecall(
        use_hot_fallback=True,
    ).fit(data)

    assert model.get_similar_users(6) == []

    result = model.recommend(6, k=3)

    assert result == [103, 104, 105]


def test_all_negative_history():

    data = make_history([
        (1, 101, 2),
        (2, 102, 3),
    ])

    model = UserCFRecall(
        use_hot_fallback=False,
    ).fit(data)

    assert model.interaction_matrix.nnz == 0

    assert model.similarity_matrix.nnz == 0

    assert model.recommend(1) == []


def test_hot_fallback_fills_candidates(history):

    extra = make_history([
        (6, 106, 5),
    ])

    data = pd.concat(
        [history, extra],
        ignore_index=True,
    )

    model = UserCFRecall(
        use_hot_fallback=True,
    ).fit(data)

    result = model.recommend(1, k=4)

    assert result == [
        103, 104, 105, 106,
    ]

    assert len(result) == len(set(result))

    assert not (
        set(result) & model.seen_items[1]
    )


# =========================
# 4. 批量推荐和异常处理
# =========================

def test_recommend_batch(history):

    model = UserCFRecall().fit(history)

    user_ids = [1, 2, 3, 999]

    result = model.recommend_batch(
        user_ids,
        k=3,
    )

    assert result == {
        user_id: model.recommend(user_id, k=3)
        for user_id in user_ids
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"similarity_top_k": 0},
        {"block_size": 0},
        {"half_life_days": 0},
        {"half_life_days": float("nan")},
        {"half_life_days": float("inf")},
    ],
)
def test_invalid_model_parameters(kwargs):

    with pytest.raises(ValueError):

        UserCFRecall(**kwargs)


def test_empty_history():

    model = UserCFRecall()

    with pytest.raises(ValueError):

        model.fit(pd.DataFrame())


def test_missing_columns(history):

    model = UserCFRecall(
        use_hot_fallback=False,
    )

    with pytest.raises(ValueError):

        model.fit(
            history.drop(
                columns=["is_positive"]
            )
        )


def test_unfitted_model():

    model = UserCFRecall()

    with pytest.raises(RuntimeError):

        model.recommend(1)

    with pytest.raises(RuntimeError):

        model.get_similar_users(1)

    with pytest.raises(RuntimeError):

        model.recommend_batch([1, 2])


def test_invalid_k(history):

    model = UserCFRecall().fit(history)

    with pytest.raises(ValueError):

        model.recommend(1, k=0)

    with pytest.raises(ValueError):

        model.get_similar_users(1, k=0)

    with pytest.raises(ValueError):

        model.recommend_batch([], k=0)


def test_refit_model(history):

    model = UserCFRecall().fit(history)

    new_history = make_history([
        (100, 201, 5),
        (200, 201, 5),
        (200, 202, 5),
    ])

    model.fit(new_history)

    assert 1 not in model.user_to_idx

    assert 101 not in model.movie_to_idx

    assert model.get_similar_users(1) == []

    assert model.recommend(100) == [202]
