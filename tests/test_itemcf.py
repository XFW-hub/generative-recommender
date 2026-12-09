import numpy as np
import pandas as pd
import pytest

from genrec.recall.itemcf import (
    ItemCFRecall,
    build_item_similarity,
)

from genrec.evaluation import (
    build_evaluation_data,
    evaluate_at_k,
)


@pytest.fixture
def sample_history():
    """构建 ItemCF 微型测试数据集。"""

    history = pd.DataFrame({
        "user_id": [
            1, 1, 1,
            2, 2, 2,
            3, 3,
            4, 4,
            5,
            6,
        ],
        "movie_id": [
            10, 20, 30,
            10, 20, 30,
            10, 30,
            20, 40,
            40,
            50,
        ],
        "rating": [
            5, 5, 2,
            5, 5, 5,
            5, 5,
            5, 5,
            5,
            2,
        ],
        "timestamp": [
            100, 200, 300,
            400, 500, 600,
            700, 800,
            900, 1000,
            1100,
            1200,
        ],
    })

    history["is_positive"] = (
        history["rating"] >= 4
    ).astype("int8")

    return history


def test_history_catalog(sample_history):
    """测试用户和电影 ID 映射。"""

    model = ItemCFRecall().fit(sample_history)

    assert model.idx_to_movie == [
        10, 20, 30, 40, 50
    ]

    assert model.movie_to_idx[10] == 0
    assert model.movie_to_idx[50] == 4

    assert model.user_to_idx[1] == 0
    assert model.user_to_idx[6] == 5

    assert model.interaction_matrix.shape == (6, 5)


def test_interaction_matrix(sample_history):
    """测试正反馈交互矩阵。"""

    model = ItemCFRecall().fit(sample_history)

    expected = np.array([
        [1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 0, 1, 0, 0],
        [0, 1, 0, 1, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0],
    ])

    np.testing.assert_array_equal(
        model.interaction_matrix.toarray(),
        expected,
    )

    assert model.seen_items[1] == {
        10, 20, 30
    }

    assert model.positive_items[1] == {
        10, 20
    }


def test_duplicate_interactions(sample_history):
    """重复正反馈不能破坏二值矩阵。"""

    history = pd.concat(
        [
            sample_history,
            sample_history.iloc[[0]],
        ],
        ignore_index=True,
    )

    model = ItemCFRecall().fit(history)

    assert model.interaction_matrix[0, 0] == 1

    assert model.interaction_matrix.nnz == 10


def test_cosine_similarity(sample_history):
    """验证普通余弦相似度。"""

    model = ItemCFRecall(
        use_iuf=False,
        similarity_top_k=10,
        use_hot_fallback=False,
    ).fit(sample_history)

    S = model.similarity_matrix

    a = model.movie_to_idx[10]
    b = model.movie_to_idx[20]
    c = model.movie_to_idx[30]

    assert S[a, b] == pytest.approx(
        2 / np.sqrt(3 * 3)
    )

    assert S[a, c] == pytest.approx(
        2 / np.sqrt(3 * 2)
    )

    assert S[b, c] == pytest.approx(
        1 / np.sqrt(3 * 2)
    )


def test_iuf_similarity(sample_history):
    """验证 IUF 活跃用户惩罚。"""

    model = ItemCFRecall(
        use_iuf=True,
        use_hot_fallback=False,
    ).fit(sample_history)

    a = model.movie_to_idx[10]
    b = model.movie_to_idx[20]

    expected = (
        1 / np.log(3)
        + 1 / np.log(4)
    ) / np.sqrt(3 * 3)

    assert model.similarity_matrix[a, b] == (
        pytest.approx(expected)
    )


def test_zero_diagonal(sample_history):
    """自身相似度必须清零。"""

    model = ItemCFRecall().fit(sample_history)

    diagonal = (
        model.similarity_matrix.diagonal()
    )

    assert np.all(diagonal == 0)


def test_similarity_top_k(sample_history):
    """每部电影最多保留 K 个相似邻居。"""

    model = ItemCFRecall(
        similarity_top_k=1,
        use_hot_fallback=False,
    ).fit(sample_history)

    row_counts = np.diff(
        model.similarity_matrix.indptr
    )

    assert np.all(row_counts <= 1)

    similar = model.get_similar_items(
        movie_id=10,
        k=10,
    )

    assert len(similar) == 1
    assert similar[0][0] == 30


def test_block_size_equivalence(sample_history):
    """分块计算不能改变相似度结果。"""

    model = ItemCFRecall().fit(sample_history)

    R = model.interaction_matrix

    S1 = build_item_similarity(
        R,
        similarity_top_k=10,
        use_iuf=True,
        block_size=1,
    )

    S2 = build_item_similarity(
        R,
        similarity_top_k=10,
        use_iuf=True,
        block_size=256,
    )

    np.testing.assert_allclose(
        S1.toarray(),
        S2.toarray(),
    )


def test_get_similar_items(sample_history):
    """验证相似电影查询接口。"""

    model = ItemCFRecall(
        use_iuf=False,
    ).fit(sample_history)

    result = model.get_similar_items(
        movie_id=10,
        k=2,
    )

    assert [
        movie_id
        for movie_id, score in result
    ] == [30, 20]

    assert result[0][1] > result[1][1]

    assert model.get_similar_items(999) == []

    # 电影50没有正反馈
    assert model.get_similar_items(50) == []


def test_personalized_score(sample_history):
    """验证用户兴趣分数累加。"""

    model = ItemCFRecall(
        use_iuf=False,
        use_hot_fallback=False,
    ).fit(sample_history)

    user_idx = model.user_to_idx[3]
    movie_idx = model.movie_to_idx[20]

    user_vector = (
        model.interaction_matrix.getrow(
            user_idx
        )
    )

    scores = (
        user_vector
        @ model.similarity_matrix
    )

    expected = (
        2 / np.sqrt(3 * 3)
        + 1 / np.sqrt(3 * 2)
    )

    assert scores[0, movie_idx] == (
        pytest.approx(expected)
    )

    assert model.recommend(
        user_id=3,
        k=1,
    ) == [20]


def test_seen_items_filter(sample_history):
    """过滤正反馈和负反馈电影。"""

    model = ItemCFRecall(
        use_hot_fallback=False,
    ).fit(sample_history)

    result = model.recommend(
        user_id=1,
        k=10,
    )

    assert result == [40]

    assert 10 not in result
    assert 20 not in result
    assert 30 not in result

    assert not (
        set(result)
        & model.seen_items[1]
    )


def test_cold_start_user(sample_history):
    """未知用户使用热门召回兜底。"""

    model = ItemCFRecall().fit(sample_history)

    assert model.recommend(
        user_id=999,
        k=3,
    ) == model.hot_model.recommend(
        user_id=999,
        k=3,
    )


def test_user_without_positive_feedback(
    sample_history,
):
    """有历史交互但没有正反馈的用户。"""

    model = ItemCFRecall().fit(sample_history)

    result = model.recommend(
        user_id=6,
        k=3,
    )

    assert len(result) == 3

    assert 50 not in result

    assert result == model.hot_model.recommend(
        user_id=6,
        k=3,
    )


def test_hot_fallback(sample_history):
    """验证候选不足时热门召回补齐。"""

    model = ItemCFRecall(
        use_hot_fallback=True,
    ).fit(sample_history)

    result = model.recommend(
        user_id=3,
        k=10,
    )

    # 20由ItemCF召回
    # 40和50由热门召回补充
    assert result == [20, 40, 50]

    assert len(result) == len(set(result))

    assert not (
        set(result)
        & model.seen_items[3]
    )

    assert set(result).issubset(
        model.movie_to_idx
    )


def test_disable_hot_fallback(sample_history):
    """关闭热门召回兜底。"""

    model = ItemCFRecall(
        use_hot_fallback=False,
    ).fit(sample_history)

    assert model.recommend(
        user_id=999,
        k=10,
    ) == []

    assert model.recommend(
        user_id=6,
        k=10,
    ) == []

    assert model.recommend(
        user_id=3,
        k=10,
    ) == [20]


def test_batch_recommendation(sample_history):
    """验证批量召回接口。"""

    model = ItemCFRecall().fit(sample_history)

    result = model.recommend_batch(
        user_ids=[1, 3, 6, 999],
        k=2,
    )

    assert set(result) == {
        1, 3, 6, 999
    }

    for user_id, items in result.items():

        assert items == model.recommend(
            user_id=user_id,
            k=2,
        )


def test_no_positive_interactions(sample_history):
    """整个历史数据集不存在正反馈。"""

    history = sample_history.copy()

    history["rating"] = 2
    history["is_positive"] = 0

    model = ItemCFRecall(
        use_iuf=True,
        use_hot_fallback=False,
    ).fit(history)

    assert model.interaction_matrix.nnz == 0

    assert model.similarity_matrix.nnz == 0

    assert model.recommend(
        user_id=1,
        k=10,
    ) == []


def test_invalid_parameters():
    """非法模型初始化参数。"""

    with pytest.raises(ValueError):
        ItemCFRecall(similarity_top_k=0)

    with pytest.raises(ValueError):
        ItemCFRecall(block_size=0)

    with pytest.raises(ValueError):
        ItemCFRecall(half_life_days=0)


def test_invalid_model_state(sample_history):
    """模型训练状态及 K 值检查。"""

    model = ItemCFRecall()

    with pytest.raises(RuntimeError):
        model.recommend(user_id=1)

    model.fit(sample_history)

    with pytest.raises(ValueError):
        model.recommend(
            user_id=1,
            k=0,
        )

    with pytest.raises(ValueError):
        model.get_similar_items(
            movie_id=10,
            k=0,
        )


def test_invalid_history(sample_history):
    """历史数据完整性检查。"""

    with pytest.raises(
        ValueError,
        match="History cannot be empty",
    ):
        ItemCFRecall().fit(
            sample_history.iloc[:0]
        )

    with pytest.raises(
        ValueError,
        match="Missing columns",
    ):
        ItemCFRecall().fit(
            sample_history.drop(
                columns=["movie_id"]
            )
        )


def test_evaluation_integration(sample_history):
    """验证与统一离线评估框架集成。"""

    target = pd.DataFrame({
        "user_id": [3, 999],
        "movie_id": [20, 99],
        "timestamp": [2000, 2001],
        "is_positive": [1, 1],
    })

    truth, seen, catalog = (
        build_evaluation_data(
            sample_history,
            target,
        )
    )

    model = ItemCFRecall().fit(
        sample_history
    )

    predictions = model.recommend_batch(
        user_ids=list(truth),
        k=2,
    )

    result = evaluate_at_k(
        recommendations=predictions,
        ground_truth=truth,
        seen_items=seen,
        catalog_items=catalog,
        k=2,
    )

    assert result["recall"] == pytest.approx(
        0.5
    )

    assert result["precision"] == pytest.approx(
        0.25
    )

    assert result["hit_rate"] == pytest.approx(
        0.5
    )

    assert result["num_cold_users"] == 1

    assert result["target_catalog_coverage"] == (
        pytest.approx(0.5)
    )