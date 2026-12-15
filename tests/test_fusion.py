import pytest

from genrec.recall.fusion import (
    build_rank_index,
    fuse_candidates,
)

from scripts.run_fusion import (
    union_diagnostics,
)


@pytest.fixture
def channels():

    return {
        "hot": [1, 2, 3, 4],
        "tfidf": [3, 5, 6, 2],
        "itemcf": [2, 7, 3, 8],
        "usercf": [7, 2, 9, 1],
    }


def test_rank_index(channels):

    ranks = build_rank_index(channels)

    assert len(ranks) == 9

    assert ranks[2] == {
        "hot": 2,
        "tfidf": 4,
        "itemcf": 1,
        "usercf": 2,
    }


def test_round_robin(channels):

    ids, provenance = fuse_candidates(
        channels,
        5,
        "round_robin",
    )

    assert ids == [1, 3, 2, 7, 5]

    assert provenance[2]["channel_ranks"] == (
        build_rank_index(channels)[2]
    )

    assert provenance[2]["final_rank"] == 3

    assert provenance[2]["rrf_score"] is None


def test_rrf(channels):

    ids, provenance = fuse_candidates(
        channels,
        5,
        "rrf",
    )

    assert ids == [2, 3, 7, 1, 5]

    assert provenance[0]["rrf_score"] == (
        pytest.approx(
            1 / 62
            + 1 / 64
            + 1 / 61
            + 1 / 62
        )
    )


@pytest.mark.parametrize(
    "method",
    [
        "round_robin",
        "rrf",
    ],
)
def test_empty_and_cold(method):

    assert fuse_candidates(
        {},
        10,
        method,
    ) == ([], [])

    ids, _ = fuse_candidates(
        {
            "hot": [3, 1, 2],
            "itemcf": [],
        },
        10,
        method,
    )

    assert ids == [3, 1, 2]


@pytest.mark.parametrize(
    "method",
    [
        "round_robin",
        "rrf",
    ],
)
def test_short_union_and_prefix(
    channels,
    method,
):

    full, _ = fuse_candidates(
        channels,
        20,
        method,
    )

    short, _ = fuse_candidates(
        channels,
        3,
        method,
    )

    # 候选不足时不强制生成虚假候选
    assert len(full) == 9

    # 不允许重复电影
    assert len(full) == len(set(full))

    # 小 K 的结果必须是大 K 的前缀
    assert short == full[:3]


def test_rrf_ties():

    a, _ = fuse_candidates(
        {
            "a": [9],
            "b": [2],
        },
        2,
    )

    b, _ = fuse_candidates(
        {
            "b": [2],
            "a": [9],
        },
        2,
    )

    assert a == b == [2, 9]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k": 0},

        {
            "k": 1,
            "method": "unknown",
        },

        {
            "k": 1,
            "rrf_constant": -1,
        },
    ],
)
def test_invalid_parameters(kwargs):

    with pytest.raises(ValueError):

        fuse_candidates(
            {"a": [1]},
            **kwargs,
        )


def test_duplicate_within_channel():

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):

        fuse_candidates(
            {"a": [1, 1]},
            2,
        )


def test_union_diagnostics():

    report = union_diagnostics(
        {
            1: {2, 3, 4},
            2: {2},
            3: set(),
        },

        {
            1: {2, 3},
            2: {4},
            3: set(),
        },

        {
            1: {1},
        },

        k=1,
    )

    assert report["warm"]["union_recall"] == 1.0

    assert report["warm"]["oracle_recall_at_k"] == 0.5

    assert report["cold"]["union_recall"] == 0.0

    assert report["overall"]["avg_union_size"] == 2.0