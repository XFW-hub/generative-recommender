
import math

import pandas as pd


class HotRecall:
    """支持多种热度策略的非个性化召回模型。"""

    STRATEGIES = {
        "interaction",
        "positive",
        "bayesian",
        "time_decay",
    }

    def __init__(
        self,
        strategy: str = "positive",
        bayesian_m: float = 20.0,
        half_life_days: float = 30.0,
    ):
        if strategy not in self.STRATEGIES:
            raise ValueError("Unknown popularity strategy")

        if not math.isfinite(bayesian_m) or bayesian_m < 0:
            raise ValueError("bayesian_m must be finite and non-negative")

        if not math.isfinite(half_life_days) or half_life_days <= 0:
            raise ValueError("half_life_days must be finite and positive")

        self.strategy = strategy
        self.bayesian_m = bayesian_m
        self.half_life_days = half_life_days

        self.item_scores: dict[int, float] = {}
        self.ranked_items: list[int] = []
        self.seen_items: dict[int, set[int]] = {}

        self._fitted = False

    def fit(self, history: pd.DataFrame) -> "HotRecall":
        """基于历史交互计算电影热度。"""

        if history.empty:
            raise ValueError("History cannot be empty")

        if history["timestamp"].isna().any():
            raise ValueError("Missing timestamps")

        # 1. 聚合电影历史交互
        stats = (
            history.groupby("movie_id")
            .agg(
                interaction_count=("user_id", "size"),
                positive_count=("is_positive", "sum"),
                avg_rating=("rating", "mean"),
            )
        )

        # 2. 根据不同策略计算热度
        if self.strategy == "interaction":

            scores = stats["interaction_count"]

        elif self.strategy == "positive":

            scores = stats["positive_count"]

        elif self.strategy == "bayesian":

            global_mean = history["rating"].mean()

            v = stats["interaction_count"]
            r = stats["avg_rating"]
            m = self.bayesian_m

            scores = (
                v * r + m * global_mean
            ) / (v + m)

        else:

            # 仅使用历史数据中的最大时间戳
            reference_time = history["timestamp"].max()

            age_days = (
                reference_time - history["timestamp"]
            ) / 86400

            weights = 2.0 ** (
                -age_days / self.half_life_days
            )

            weighted_positive = (
                weights * history["is_positive"]
            )

            scores = (
                weighted_positive
                .groupby(history["movie_id"])
                .sum()
            )

        # 3. 保存电影热度分数
        self.item_scores = {
            int(movie_id): float(score)
            for movie_id, score in scores.items()
        }

        # 4. 按热度降序、电影 ID 升序排列
        self.ranked_items = sorted(
            self.item_scores,
            key=lambda movie_id: (
                -self.item_scores[movie_id],
                movie_id,
            ),
        )

        # 5. 构建用户完整的历史已看电影集合
        self.seen_items = {
            int(user_id): {
                int(movie_id)
                for movie_id in group["movie_id"]
            }
            for user_id, group in history.groupby("user_id")
        }

        self._fitted = True

        return self

    def recommend(
        self,
        user_id: int,
        k: int = 100,
    ) -> list[int]:
        """为指定用户推荐尚未评分的热门电影。"""

        if not self._fitted:
            raise RuntimeError("Model must be fitted first")

        if k <= 0:
            raise ValueError("k must be positive")

        seen = self.seen_items.get(user_id, set())

        recommendations = []

        for movie_id in self.ranked_items:

            if movie_id in seen:
                continue

            recommendations.append(movie_id)

            if len(recommendations) == k:
                break

        return recommendations

    def recommend_batch(
        self,
        user_ids: list[int],
        k: int = 100,
    ) -> dict[int, list[int]]:
        """批量生成多个用户的推荐结果。"""

        if not self._fitted:
            raise RuntimeError("Model must be fitted first")

        if k <= 0:
            raise ValueError("k must be positive")

        return {
            int(user_id): self.recommend(
                int(user_id),
                k=k,
            )
            for user_id in user_ids
        }
