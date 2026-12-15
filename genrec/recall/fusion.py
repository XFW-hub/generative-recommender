"""Step 11：基于排名的多路召回去重与融合。"""

from math import fsum


def build_rank_index(
    channels: dict[str, list[int]],
) -> dict[int, dict[str, int]]:

    """记录每部电影来自哪些通道及其原始排名。"""

    ranks = {}

    for name, items in channels.items():

        for rank, movie_id in enumerate(
            items,
            start=1,
        ):

            sources = ranks.setdefault(
                movie_id,
                {},
            )

            if name in sources:

                raise ValueError(
                    f"Duplicate item in channel "
                    f"{name}: {movie_id}"
                )

            sources[name] = rank

    return ranks


def fuse_candidates(
    channels: dict[str, list[int]],
    k: int,
    method: str = "rrf",
    rrf_constant: int = 60,
) -> tuple[list[int], list[dict]]:

    """返回 Top-K 电影及对应的来源和排名。"""

    # 1. 参数校验
    if k <= 0:

        raise ValueError(
            "k must be positive"
        )

    if method not in (
        "round_robin",
        "rrf",
    ):

        raise ValueError(
            "Unknown fusion method"
        )

    if rrf_constant < 0:

        raise ValueError(
            "rrf_constant must be nonnegative"
        )

    # 2. 构建电影与召回通道之间的索引
    ranks = build_rank_index(channels)

    # 3. Round Robin 轮询融合
    if method == "round_robin":

        selected = []

        seen = set()

        max_depth = max(
            map(len, channels.values()),
            default=0,
        )

        for pos in range(max_depth):

            for items in channels.values():

                if pos >= len(items):

                    continue

                movie_id = items[pos]

                if movie_id in seen:

                    continue

                selected.append(movie_id)

                seen.add(movie_id)

                if len(selected) == k:

                    break

            if len(selected) == k:

                break

        scores = {}

    # 4. RRF 融合
    else:

        scores = {
            movie_id: fsum(
                1.0 / (rrf_constant + rank)

                for rank in sources.values()
            )

            for movie_id, sources in ranks.items()
        }

        selected = sorted(
            scores,

            key=lambda movie_id: (
                -scores[movie_id],
                movie_id,
            ),

        )[:k]

    # 5. 保存候选电影的来源信息
    provenance = [
        {
            "movie_id": movie_id,

            "channel_ranks": ranks[movie_id],

            "final_rank": final_rank,

            "rrf_score": scores.get(movie_id),
        }

        for final_rank, movie_id in enumerate(
            selected,
            start=1,
        )
    ]

    return selected, provenance