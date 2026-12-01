
import math

import pytest

from genrec.metrics import (
    precision_at_k,
    recall_at_k,
    hit_rate_at_k,
    dcg_at_k,
    ndcg_at_k,
    reciprocal_rank_at_k,
    coverage_at_k,
)


def test_precision_recall_hit():

    pred = [1, 4, 3, 5, 6]
    truth = {1, 2, 3}

    assert precision_at_k(pred, truth, 5) == 0.4

    assert recall_at_k(
        pred, truth, 5
    ) == pytest.approx(2 / 3)

    assert hit_rate_at_k(pred, truth, 5) == 1.0


def test_dcg_ndcg():

    pred = [1, 4, 3, 5, 6]
    truth = {1, 2, 3}

    expected_idcg = (
        1 + 1 / math.log2(3) + 1 / math.log2(4)
    )

    assert dcg_at_k(
        pred, truth, 5
    ) == pytest.approx(1.5)

    assert ndcg_at_k(
        pred, truth, 5
    ) == pytest.approx(1.5 / expected_idcg)


def test_ndcg_perfect_and_order():

    truth = {1, 2, 3}

    perfect = [1, 2, 3, 4, 5]
    early = [1, 2, 4, 5, 6]
    late = [4, 5, 6, 1, 2]

    assert ndcg_at_k(
        perfect, truth, 5
    ) == pytest.approx(1.0)

    assert ndcg_at_k(
        early, truth, 5
    ) > ndcg_at_k(late, truth, 5)

    # 真实相关物品数量超过 K
    assert ndcg_at_k(
        [1, 2], truth, 2
    ) == pytest.approx(1.0)


def test_reciprocal_rank():

    pred = [4, 5, 2, 1]
    truth = {1, 2}

    assert reciprocal_rank_at_k(
        pred, truth, 4
    ) == pytest.approx(1 / 3)

    # 第一个命中物品在 Top-2 之外
    assert reciprocal_rank_at_k(
        pred, truth, 2
    ) == 0.0


def test_empty_and_short_recommendations():

    functions = [
        precision_at_k,
        recall_at_k,
        hit_rate_at_k,
        ndcg_at_k,
        reciprocal_rank_at_k,
    ]

    for func in functions:

        assert func([], {1, 2}, 5) == 0.0

        assert func([1, 2], set(), 5) == 0.0

    # 推荐数量不足 K 时，分母仍为 K
    assert precision_at_k(
        [1, 2], {1, 2}, 5
    ) == 0.4

    assert recall_at_k(
        [1, 2], {1, 2}, 5
    ) == 1.0


def test_invalid_k():

    with pytest.raises(ValueError, match="k must be positive"):

        precision_at_k([1, 2], {1}, 0)


def test_duplicate_recommendations():

    with pytest.raises(ValueError, match="Duplicate"):

        recall_at_k([1, 1, 2], {1, 2}, 3)


def test_coverage():

    predictions = {
        1: [1, 2, 3],
        2: [2, 3, 4],
        3: [3, 4, 5],
    }

    catalog = set(range(1, 11))

    assert coverage_at_k(
        predictions, catalog, 3
    ) == 0.5

    assert coverage_at_k(
        predictions, catalog, 1
    ) == 0.3
