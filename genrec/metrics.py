
import math


def _top_k(
    recommendations: list[int],
    k: int,
) -> list[int]:
    """校验推荐列表，并截取前 K 个物品。"""

    if k <= 0:
        raise ValueError("k must be positive")

    if len(recommendations) != len(set(recommendations)):
        raise ValueError("Duplicate recommendations")

    return recommendations[:k]


def precision_at_k(
    recommendations: list[int],
    ground_truth: set[int],
    k: int,
) -> float:
    """计算 Precision@K。"""

    top_k = _top_k(recommendations, k)

    hits = len(set(top_k) & ground_truth)

    return hits / k


def recall_at_k(
    recommendations: list[int],
    ground_truth: set[int],
    k: int,
) -> float:
    """计算 Recall@K。"""

    top_k = _top_k(recommendations, k)

    if not ground_truth:
        return 0.0

    hits = len(set(top_k) & ground_truth)

    return hits / len(ground_truth)


def hit_rate_at_k(
    recommendations: list[int],
    ground_truth: set[int],
    k: int,
) -> float:
    """计算单个用户的 Hit@K。"""

    top_k = _top_k(recommendations, k)

    return float(bool(set(top_k) & ground_truth))


def dcg_at_k(
    recommendations: list[int],
    ground_truth: set[int],
    k: int,
) -> float:
    """计算二元相关性下的 DCG@K。"""

    top_k = _top_k(recommendations, k)

    dcg = 0.0

    for rank, movie_id in enumerate(top_k, start=1):

        if movie_id in ground_truth:

            dcg += 1 / math.log2(rank + 1)

    return dcg


def ndcg_at_k(
    recommendations: list[int],
    ground_truth: set[int],
    k: int,
) -> float:
    """计算二元相关性下的 NDCG@K。"""

    dcg = dcg_at_k(
        recommendations,
        ground_truth,
        k,
    )

    if not ground_truth:
        return 0.0

    ideal_hits = min(k, len(ground_truth))

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return dcg / idcg


def reciprocal_rank_at_k(
    recommendations: list[int],
    ground_truth: set[int],
    k: int,
) -> float:
    """计算单个用户的 RR@K。"""

    top_k = _top_k(recommendations, k)

    for rank, movie_id in enumerate(top_k, start=1):

        if movie_id in ground_truth:

            return 1 / rank

    return 0.0


def coverage_at_k(
    recommendations: dict[int, list[int]],
    catalog_items: set[int],
    k: int,
) -> float:
    """计算多用户推荐结果的物品覆盖率。"""

    if k <= 0:
        raise ValueError("k must be positive")

    if not catalog_items:
        raise ValueError("Catalog cannot be empty")

    recommended_items = set()

    for movie_ids in recommendations.values():

        top_k = _top_k(movie_ids, k)

        recommended_items.update(top_k) #将另一个可迭代对象中的元素全部加入当前集合

    if not recommended_items.issubset(catalog_items):
        raise ValueError("Items outside catalog")

    return len(recommended_items) / len(catalog_items)
