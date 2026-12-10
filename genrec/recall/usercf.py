
import math

import numpy as np
import pandas as pd

from scipy import sparse

from genrec.recall.hot import HotRecall
from genrec.recall.itemcf import build_item_similarity


def build_user_similarity(
    R: sparse.csr_matrix,
    similarity_top_k: int = 200,
    use_iif: bool = False,
    block_size: int = 256,
) -> sparse.csr_matrix:
    """计算用户相似度，并逐行保留 Top-K 相似用户。"""

    # 对用户-电影矩阵进行转置，
    # 复用已有的协同过滤相似度计算函数。
    return build_item_similarity(
        R.T.tocsr(),
        similarity_top_k=similarity_top_k,
        use_iuf=use_iif,
        block_size=block_size,
    )


class UserCFRecall:
    """基于用户协同过滤的个性化召回模型。"""

    def __init__(
        self,
        similarity_top_k: int = 200,
        use_iif: bool = False,
        use_hot_fallback: bool = True,
        half_life_days: float = 30.0,
        block_size: int = 256,
    ):
        if similarity_top_k <= 0:
            raise ValueError(
                "similarity_top_k must be positive"
            )

        if block_size <= 0:
            raise ValueError(
                "block_size must be positive"
            )

        if (
            not math.isfinite(half_life_days)
            or half_life_days <= 0
        ):
            raise ValueError(
                "half_life_days must be finite and positive"
            )

        self.similarity_top_k = similarity_top_k
        self.use_iif = use_iif
        self.use_hot_fallback = use_hot_fallback
        self.half_life_days = half_life_days
        self.block_size = block_size

        self.user_to_idx = {}
        self.movie_to_idx = {}

        self.idx_to_user = []
        self.idx_to_movie = []

        self.seen_items = {}

        self.interaction_matrix = None
        self.similarity_matrix = None

        self.hot_model = None
        self.fitted = False

    def fit(
        self,
        history: pd.DataFrame,
    ) -> "UserCFRecall":
        """仅使用历史交互训练 UserCF 模型。"""

        self.fitted = False
        self.hot_model = None

        if history.empty:
            raise ValueError(
                "History cannot be empty"
            )

        required_columns = {
            "user_id",
            "movie_id",
            "is_positive",
        }

        if self.use_hot_fallback:
            required_columns.update({
                "timestamp",
                "rating",
            })

        missing = required_columns - set(
            history.columns
        )

        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        # 1. 建立用户和电影索引
        user_ids = sorted(
            history["user_id"].unique()
        )

        movie_ids = sorted(
            history["movie_id"].unique()
        )

        self.user_to_idx = {
            int(user_id): idx
            for idx, user_id in enumerate(user_ids)
        }

        self.movie_to_idx = {
            int(movie_id): idx
            for idx, movie_id in enumerate(movie_ids)
        }

        self.idx_to_user = [
            int(user_id)
            for user_id in user_ids
        ]

        self.idx_to_movie = [
            int(movie_id)
            for movie_id in movie_ids
        ]

        # 2. 保存用户全部历史交互
        self.seen_items = {
            int(user_id): set(
                map(int, group["movie_id"])
            )
            for user_id, group
            in history.groupby("user_id")
        }

        # 3. 提取正反馈并去重
        positives = history.loc[
            history["is_positive"] == 1,
            ["user_id", "movie_id"],
        ].drop_duplicates()

        # 4. 将真实 ID 转换为矩阵索引
        rows = positives["user_id"].map(
            self.user_to_idx
        ).to_numpy(dtype=np.int64)

        cols = positives["movie_id"].map(
            self.movie_to_idx
        ).to_numpy(dtype=np.int64)

        values = np.ones(
            len(positives),
            dtype=np.float64,
        )

        # 5. 构建用户-电影正反馈矩阵
        self.interaction_matrix = sparse.csr_matrix(
            (values, (rows, cols)),
            shape=(
                len(user_ids),
                len(movie_ids),
            ),
        )

        # 6. 计算用户相似度矩阵
        self.similarity_matrix = (
            build_user_similarity(
                self.interaction_matrix,
                similarity_top_k=self.similarity_top_k,
                use_iif=self.use_iif,
                block_size=self.block_size,
            )
        )

        # 7. 训练热门召回兜底模型
        if self.use_hot_fallback:

            self.hot_model = HotRecall(
                strategy="time_decay",
                half_life_days=self.half_life_days,
            ).fit(history)

        self.fitted = True

        return self

    def _check_fitted(self):

        if not self.fitted:
            raise RuntimeError(
                "UserCFRecall must be fitted first"
            )

    def get_similar_users(
        self,
        user_id: int,
        k: int = 10,
    ) -> list[tuple[int, float]]:
        """查询指定用户的相似用户及相似度。"""

        self._check_fitted()

        if k <= 0:
            raise ValueError("k must be positive")

        if user_id not in self.user_to_idx:
            return []

        user_idx = self.user_to_idx[user_id]

        row = self.similarity_matrix.getrow(
            user_idx
        )

        users = [
            (
                self.idx_to_user[idx],
                float(score),
            )
            for idx, score
            in zip(row.indices, row.data)
        ]

        users.sort(
            key=lambda x: (-x[1], x[0])
        )

        return users[:k]

    def recommend(
        self,
        user_id: int,
        k: int = 100,
    ) -> list[int]:
        """为指定用户生成个性化召回结果。"""

        self._check_fitted()

        if k <= 0:
            raise ValueError("k must be positive")

        seen = self.seen_items.get(
            user_id,
            set(),
        )

        user_idx = self.user_to_idx.get(
            user_id
        )

        ranked = []

        # 1. 计算个性化候选电影分数
        if user_idx is not None:

            similar_users = (
                self.similarity_matrix.getrow(
                    user_idx
                )
            )

            score_vector = (
                similar_users
                @ self.interaction_matrix
            ).tocsr()

            # 2. 过滤已交互电影
            candidates = [
                (
                    self.idx_to_movie[idx],
                    float(score),
                )
                for idx, score
                in zip(
                    score_vector.indices,
                    score_vector.data,
                )
                if score > 0
                and self.idx_to_movie[idx] not in seen
            ]

            # 3. 分数降序、电影 ID 升序
            candidates.sort(
                key=lambda x: (-x[1], x[0])
            )

            ranked = [
                movie_id
                for movie_id, _
                in candidates[:k]
            ]

        # 4. 热门召回兜底
        if (
            len(ranked) < k
            and self.hot_model is not None
        ):

            selected = set(ranked)

            hot_items = self.hot_model.recommend(
                user_id=user_id,
                k=k,
            )

            for movie_id in hot_items:

                if movie_id in seen:
                    continue

                if movie_id in selected:
                    continue

                if movie_id not in self.movie_to_idx:
                    continue

                ranked.append(movie_id)

                selected.add(movie_id)

                if len(ranked) >= k:
                    break

        return ranked[:k]

    def recommend_batch(
        self,
        user_ids: list[int],
        k: int = 100,
    ) -> dict[int, list[int]]:
        """批量生成用户召回结果。"""

        self._check_fitted()

        if k <= 0:
            raise ValueError("k must be positive")

        return {
            int(user_id): self.recommend(
                int(user_id),
                k=k,
            )
            for user_id in user_ids
        }
