"""复用统一评估协议，按用户历史交互集合进行分组评估。"""

from math import isclose
from statistics import fmean

from genrec.evaluation import evaluate_at_k


ACCURACY_METRICS = (
    "precision",
    "recall",
    "hit_rate",
    "ndcg",
    "mrr",
)


def evaluate_groups_at_k(
    recommendations: dict[int, list[int]],
    ground_truth: dict[int, set[int]],
    seen_items: dict[int, set[int]],
    catalog_items: set[int],
    k: int = 10,
) -> dict[str, dict]:

    """返回 Overall、Warm、Cold 三组评估结果。"""

    # 1. 参数检查
    if k <= 0:
        raise ValueError("k must be positive")

    if not catalog_items:
        raise ValueError("Catalog cannot be empty")

    # 2. 划分用户分组
    groups = {
        "overall": ground_truth,

        "warm": {
            u: items
            for u, items in ground_truth.items()
            if seen_items.get(u)
        },

        "cold": {
            u: items
            for u, items in ground_truth.items()
            if not seen_items.get(u)
        },
    }

    # 3. 初始化评估结果
    results = {}

    item_unions = {}

    # 4. 遍历三个用户分组
    for name, truth in groups.items():

        # 获取有效评估用户
        valid = [
            u
            for u, items in truth.items()
            if items
        ]

        # 统计每个用户的实际推荐数量
        lengths = [
            len(recommendations.get(u, [])[:k])
            for u in valid
        ]

        # 统计当前分组推荐电影的去重集合
        item_unions[name] = {
            item
            for u in valid
            for item in recommendations.get(u, [])[:k]
        }

        # 5. 复用统一离线评估框架
        if valid:

            report = evaluate_at_k(
                recommendations,
                truth,
                seen_items,
                catalog_items,
                k,
            )

        else:

            # 没有有效评估用户时，指标不可计算
            report = {
                "k": k,

                **dict.fromkeys(
                    (*ACCURACY_METRICS, "coverage")
                ),

                "num_evaluated_users": 0,

                "num_skipped_users": len(truth),

                "num_cold_users": 0,

                "num_empty_recommendations": 0,

                "num_catalog_items": len(catalog_items),

                "num_ground_truth_items": 0,

                "num_eligible_ground_truth_items": 0,

                "target_catalog_coverage": None,
            }

        # 6. 添加诊断指标
        report.update({

            "num_recommended_items": len(
                item_unions[name]
            ),

            "empty_recommendation_rate": (
                report["num_empty_recommendations"]
                / len(valid)
                if valid
                else None
            ),

            "short_recommendation_rate": (
                sum(length < k for length in lengths)
                / len(valid)
                if valid
                else None
            ),

            "avg_recommendations": (
                fmean(lengths)
                if valid
                else None
            ),
        })

        results[name] = report

    # 7. 获取三个分组的结果
    overall, warm, cold = (
        results[name]
        for name in groups
    )

    n = overall["num_evaluated_users"]

    # 8. 检查数量类指标是否一致
    for key in (
        "num_evaluated_users",
        "num_skipped_users",
        "num_cold_users",
        "num_empty_recommendations",
        "num_ground_truth_items",
        "num_eligible_ground_truth_items",
    ):

        if overall[key] != warm[key] + cold[key]:

            raise AssertionError(
                f"Group count mismatch: {key}"
            )

    # 9. 检查准确性指标是否满足加权关系
    if n:

        for metric in ACCURACY_METRICS:

            weighted = sum(
                group[metric]
                * group["num_evaluated_users"]

                for group in (warm, cold)

                if group["num_evaluated_users"]

            ) / n

            if not isclose(
                weighted,
                overall[metric],
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):

                raise AssertionError(
                    f"Weighted metric mismatch: {metric}"
                )

        # 10. 检查 Coverage 的集合并集关系
        union = (
            item_unions["warm"]
            | item_unions["cold"]
        )

        if (
            union != item_unions["overall"]

            or not isclose(
                len(union) / len(catalog_items),
                overall["coverage"],
            )
        ):

            raise AssertionError(
                "Coverage union mismatch"
            )

    return results