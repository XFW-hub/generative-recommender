import pytest

from genrec.evaluation import evaluate_at_k

from genrec.grouped_evaluation import (
    ACCURACY_METRICS,
    evaluate_groups_at_k,
)

from scripts.run_grouped_recall import get_configs


def test_groups_hand_calculation():

    truth = {
        1: {2, 9},
        2: {3},
        3: {2},
        4: set(),
    }

    seen = {
        1: {1},
        2: {1},
    }

    catalog = {1, 2, 3, 4}

    recs = {
        1: [2, 4],
        2: [],
        3: [3, 2],
        4: [1],
    }

    r = evaluate_groups_at_k(
        recs,
        truth,
        seen,
        catalog,
        2,
    )

    overall, warm, cold = (
        r[name]
        for name in (
            "overall",
            "warm",
            "cold",
        )
    )

    assert overall["num_evaluated_users"] == 3

    assert warm["num_evaluated_users"] == 2

    assert cold["num_evaluated_users"] == 1

    assert overall["num_skipped_users"] == 1

    assert warm["recall"] == pytest.approx(0.25)

    assert cold["recall"] == pytest.approx(1.0)

    assert overall["recall"] == pytest.approx(0.5)

    assert overall["precision"] == pytest.approx(1 / 3)

    assert overall["hit_rate"] == pytest.approx(2 / 3)

    assert overall["mrr"] == pytest.approx(0.5)

    assert overall["coverage"] == pytest.approx(0.75)

    assert warm["coverage"] == cold["coverage"] == 0.5

    assert overall["empty_recommendation_rate"] == (
        pytest.approx(1 / 3)
    )

    assert warm["empty_recommendation_rate"] == 0.5

    assert overall["target_catalog_coverage"] == 0.75

    # 检查与原有统一评估框架的兼容性
    old = evaluate_at_k(
        recs,
        truth,
        seen,
        catalog,
        2,
    )

    assert all(
        overall[key] == value
        for key, value in old.items()
    )

    # 检查宏平均加权关系
    for metric in ACCURACY_METRICS:

        assert overall[metric] == pytest.approx(
            (
                2 * warm[metric]
                + cold[metric]
            ) / 3
        )


@pytest.mark.parametrize(
    "seen",
    [
        {},
        {1: {1}},
    ],
)
def test_empty_group_is_not_zero(seen):

    report = evaluate_groups_at_k(
        {1: [2]},
        {1: {2}},
        seen,
        {1, 2},
        1,
    )

    empty = report[
        "cold" if seen else "warm"
    ]

    assert empty["num_evaluated_users"] == 0

    for name in (
        *ACCURACY_METRICS,
        "coverage",
        "empty_recommendation_rate",
        "short_recommendation_rate",
        "avg_recommendations",
        "target_catalog_coverage",
    ):

        assert empty[name] is None

    assert empty["num_catalog_items"] == 2


def test_no_valid_user():

    result = evaluate_groups_at_k(
        {},
        {
            1: set(),
            2: set(),
        },
        {
            1: {1},
        },
        {1},
        3,
    )

    assert result["overall"]["recall"] is None

    assert result["overall"]["num_skipped_users"] == 2

    assert result["warm"]["num_skipped_users"] == 1

    assert result["cold"]["num_skipped_users"] == 1


def test_missing_prediction_and_short_list():

    r = evaluate_groups_at_k(
        {1: [2]},
        {
            1: {2},
            2: {3},
        },
        {1: {1}},
        {1, 2, 3},
        2,
    )

    assert r["overall"]["precision"] == 0.25

    assert r["overall"]["empty_recommendation_rate"] == 0.5

    assert r["overall"]["short_recommendation_rate"] == 1.0

    assert r["overall"]["avg_recommendations"] == 0.5


@pytest.mark.parametrize(
    "recs, message",
    [
        (
            {1: [2, 2]},
            "Duplicate",
        ),
        (
            {1: [2, 1]},
            "Previously seen",
        ),
        (
            {1: [2, 99]},
            "outside catalog",
        ),
    ],
)
def test_invalid_items_even_beyond_k(
    recs,
    message,
):

    with pytest.raises(
        ValueError,
        match=message,
    ):

        evaluate_groups_at_k(
            recs,
            {1: {2}},
            {1: {1}},
            {1, 2},
            1,
        )


@pytest.mark.parametrize(
    "k, catalog",
    [
        (0, {1}),
        (1, set()),
    ],
)
def test_invalid_global_arguments(
    k,
    catalog,
):

    with pytest.raises(ValueError):

        evaluate_groups_at_k(
            {},
            {},
            {},
            catalog,
            k,
        )


def test_ablation_changes_only_fallback_and_sensitivity_one_parameter():

    configs = {
        name: params
        for name, _, params in get_configs(True)
    }

    assert len(configs) == 9

    for name in (
        "tfidf",
        "itemcf",
        "usercf",
    ):

        pure = configs[f"{name}_pure"]

        hot = configs[f"{name}_hot"]

        assert not pure["use_hot_fallback"]

        assert hot["use_hot_fallback"]

        assert {
            **pure,
            "use_hot_fallback": True,
        } == hot

    assert {
        **configs["itemcf_pure"],
        "similarity_top_k": 100,
    } == configs["itemcf_pure_top100"]

    assert {
        **configs["usercf_pure"],
        "similarity_top_k": 50,
    } == configs["usercf_pure_top50"]