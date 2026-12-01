from statistics import fmean

import pandas as pd

from genrec.metrics import (
    precision_at_k,
    recall_at_k,
    hit_rate_at_k,
    ndcg_at_k,
    reciprocal_rank_at_k,
    coverage_at_k,
)


def build_evaluation_data(
    history: pd.DataFrame,
    target: pd.DataFrame,
) -> tuple[
    dict[int, set[int]],
    dict[int, set[int]],
    set[int],
]:
    """构建离线推荐评估所需的数据。"""

    if history.empty or target.empty:
        raise ValueError("History and target cannot be empty")

    # 1. 检查时间隔离
    if (
        history["timestamp"].isna().any()
        or target["timestamp"].isna().any()
    ):
        raise ValueError("Missing timestamps")

    if history["timestamp"].max() >= target["timestamp"].min():
        raise ValueError("Data leakage: invalid time boundary")

    # 2. 初始化目标时间窗口中的所有用户
    ground_truth = {
        int(user_id): set()
        for user_id in target["user_id"].unique()
    }

    # 3. 构建未来真实正反馈
    positives = target[target["is_positive"] == 1]

    for user_id, group in positives.groupby("user_id"):
        ground_truth[int(user_id)] = {
            int(movie_id)
            for movie_id in group["movie_id"]
        }

    # 4. 构建用户完整的历史交互集合
    seen_items = {
        int(user_id): {
            int(movie_id)
            for movie_id in group["movie_id"]
        }
        for user_id, group in history.groupby("user_id")
    }

    # 5. 构建历史可推荐电影集合
    catalog_items = {
        int(movie_id)
        for movie_id in history["movie_id"].unique()
    }

    # 6. 检查历史与目标是否存在重复交互
    for user_id, relevant_items in ground_truth.items():

        if relevant_items & seen_items.get(user_id, set()):

            raise ValueError(
                "Ground truth contains previously seen items"
            )

    return ground_truth, seen_items, catalog_items


def evaluate_at_k(
    recommendations: dict[int, list[int]],
    ground_truth: dict[int, set[int]],
    seen_items: dict[int, set[int]],
    catalog_items: set[int],
    k: int = 10,
) -> dict[str, int | float]:
    """计算统一的多用户 Top-K 推荐评估指标。"""

    if k <= 0:
        raise ValueError("k must be positive")

    if not catalog_items:
        raise ValueError("Catalog cannot be empty")

    # 1. 初始化各指标容器
    scores = {
        "precision": [],
        "recall": [],
        "hit_rate": [],
        "ndcg": [],
        "mrr": [],
    }

    evaluated_recommendations = {}

    num_skipped_users = 0
    num_cold_users = 0
    num_empty_recommendations = 0

    total_positives = 0
    eligible_positives = 0

    # 2. 遍历目标时间窗口中的用户
    for user_id, relevant_items in ground_truth.items():

        # 没有真实正反馈的用户不参与宏平均
        if not relevant_items:
            num_skipped_users += 1
            continue

        # 获取推荐结果及历史交互
        predicted = recommendations.get(user_id, [])
        seen = seen_items.get(user_id, set())

        if not seen:
            num_cold_users += 1

        if not predicted:
            num_empty_recommendations += 1

        # 3. 推荐结果合法性校验
        predicted_set = set(predicted)

        if len(predicted) != len(predicted_set):
            raise ValueError(
                f"Duplicate recommendations for user {user_id}"
            )

        if predicted_set & seen:
            raise ValueError(
                f"Previously seen items for user {user_id}"
            )

        if not predicted_set.issubset(catalog_items):
            raise ValueError(
                f"Items outside catalog for user {user_id}"
            )

        if relevant_items & seen:
            raise ValueError(
                f"Ground truth overlaps history for user {user_id}"
            )

        # 4. 统计真实标签在候选库中的覆盖情况
        total_positives += len(relevant_items)

        eligible_positives += len(
            relevant_items & catalog_items
        )

        # 5. 计算每个用户的指标
        scores["precision"].append(
            precision_at_k(predicted, relevant_items, k)
        )

        scores["recall"].append(
            recall_at_k(predicted, relevant_items, k)
        )

        scores["hit_rate"].append(
            hit_rate_at_k(predicted, relevant_items, k)
        )

        scores["ndcg"].append(
            ndcg_at_k(predicted, relevant_items, k)
        )

        scores["mrr"].append(
            reciprocal_rank_at_k(predicted, relevant_items, k)
        )

        evaluated_recommendations[user_id] = predicted

    # 6. 检查是否存在有效评估用户
    num_users = len(scores["recall"])

    if num_users == 0:
        raise ValueError("No evaluable users")

    # 7. 对每个指标进行用户级宏平均
    result = {
        "k": k,
        **{
            name: fmean(values)
            for name, values in scores.items()
        },
    }

    # 8. 计算物品覆盖率
    result["coverage"] = coverage_at_k(
        evaluated_recommendations,
        catalog_items,
        k,
    )

    # 9. 添加评估诊断信息
    result.update({
        "num_evaluated_users": num_users,
        "num_skipped_users": num_skipped_users,
        "num_cold_users": num_cold_users,
        "num_empty_recommendations": num_empty_recommendations,
        "num_catalog_items": len(catalog_items),
        "num_ground_truth_items": total_positives,
        "num_eligible_ground_truth_items": eligible_positives,
        "target_catalog_coverage": (
            eligible_positives / total_positives
        ),
    })

    return result
