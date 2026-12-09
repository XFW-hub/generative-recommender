import numpy as np
import pandas as pd

from scipy import sparse

from genrec.recall.hot import HotRecall


def build_item_similarity(
    R: sparse.csr_matrix,
    similarity_top_k: int = 200,
    use_iuf: bool = False,
    block_size: int = 256,
) -> sparse.csr_matrix:
    """计算物品相似度，并逐行保留 Top-K 邻居。"""

    if similarity_top_k <= 0:
        raise ValueError(
            "similarity_top_k must be positive"
        )

    if block_size <= 0:
        raise ValueError(
            "block_size must be positive"
        )

    R = R.tocsr().astype(np.float64)

    n_users, n_items = R.shape

    # 统计每部电影的正反馈用户数量
    item_counts = np.asarray(
        R.sum(axis=0)
    ).ravel()

    # 统计每个用户的正反馈电影数量
    user_activity = np.asarray(
        R.sum(axis=1)
    ).ravel()

    # 初始化用户权重
    weights = np.ones(
        n_users,
        dtype=np.float64,
    )

    active = user_activity > 0

    weights[~active] = 0

    if use_iuf:
        weights[active] = (
            1.0 / np.log1p(user_activity[active])
        )

    # 用户维度加权
    weighted_R = R.multiply(
        weights[:, None]
    ).tocsr()

    transpose = R.T.tocsr()

    row_ids = []
    col_ids = []
    values = []

    # 分块计算共现矩阵
    for start in range(0, n_items, block_size):

        end = min(
            start + block_size,
            n_items,
        )

        block = (
            transpose[start:end] @ weighted_R
        ).tocsr()

        for local_row in range(end - start):

            item_idx = start + local_row

            left, right = block.indptr[
                local_row:local_row + 2
            ]

            cols = block.indices[left:right]
            vals = block.data[left:right]

            # 排除自身以及零分候选
            mask = (
                (cols != item_idx)
                & (vals > 0)
            )

            cols = cols[mask]
            vals = vals[mask]

            # 余弦归一化
            scores = vals / np.sqrt(
                item_counts[item_idx]
                * item_counts[cols]
            )

            # 相似度降序，索引升序
            order = np.lexsort(
                (cols, -scores)
            )[:similarity_top_k]

            row_ids.extend(
                [item_idx] * len(order)
            )

            col_ids.extend(cols[order])

            values.extend(scores[order])

    return sparse.csr_matrix(
        (values, (row_ids, col_ids)),
        shape=(n_items, n_items),
        dtype=np.float64,
    )


class ItemCFRecall:
    """基于物品协同过滤的个性化召回模型。"""

    def __init__(
        self,
        similarity_top_k: int = 200,
        use_iuf: bool = False,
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

        if half_life_days <= 0:
            raise ValueError(
                "half_life_days must be positive"
            )

        self.similarity_top_k = similarity_top_k
        self.use_iuf = use_iuf
        self.use_hot_fallback = use_hot_fallback
        self.half_life_days = half_life_days
        self.block_size = block_size

        self.user_to_idx = {}
        self.movie_to_idx = {}
        self.idx_to_movie = []

        self.seen_items = {}
        self.positive_items = {}

        self.interaction_matrix = None
        self.similarity_matrix = None

        self.hot_model = None
        self.fitted = False

    def fit(
        self,
        history: pd.DataFrame,
    ) -> "ItemCFRecall":
        """仅使用历史交互训练模型。"""
        if history.empty:
            raise ValueError("History cannot be empty")
        self.fitted = False
        self.hot_model = None

        required_columns = {
            "user_id",
            "movie_id",
            "is_positive",
        }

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

        self.idx_to_movie = [
            int(movie_id)
            for movie_id in movie_ids
        ]

        # 2. 保存全部历史交互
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

        self.positive_items = {
            int(user_id): set(
                map(int, group["movie_id"])
            )
            for user_id, group
            in positives.groupby("user_id")
        }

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

        # 5. 构建用户-物品稀疏矩阵
        self.interaction_matrix = sparse.csr_matrix(
            (values, (rows, cols)),
            shape=(
                len(user_ids),
                len(movie_ids),
            ),
        )

        # 6. 计算物品相似度矩阵
        self.similarity_matrix = (
            build_item_similarity(
                self.interaction_matrix,
                similarity_top_k=self.similarity_top_k,
                use_iuf=self.use_iuf,
                block_size=self.block_size,
            )
        )

        # 7. 复用已有热门召回模型
        if self.use_hot_fallback and not history.empty:

            self.hot_model = HotRecall(
                strategy="time_decay",
                half_life_days=self.half_life_days,
            ).fit(history)

        self.fitted = True

        return self

    def _check_fitted(self):
        if not self.fitted:
            raise RuntimeError(
                "ItemCFRecall must be fitted first"
            )

    def get_similar_items(
        self,
        movie_id: int,
        k: int = 10,
    ) -> list[tuple[int, float]]:
        """查询指定电影的相似电影及相似度。"""

        self._check_fitted()

        if k <= 0:
            raise ValueError("k must be positive")

        if movie_id not in self.movie_to_idx:
            return []

        item_idx = self.movie_to_idx[movie_id]

        row = self.similarity_matrix.getrow(
            item_idx
        )

        items = [
            (
                self.idx_to_movie[idx],
                float(score),
            )
            for idx, score
            in zip(row.indices, row.data)
        ]

        items.sort(
            key=lambda x: (-x[1], x[0])
        )

        return items[:k]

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

        # 1. 计算个性化候选分数
        if user_idx is not None:

            user_vector = (
                self.interaction_matrix.getrow(
                    user_idx
                )
            )

            score_vector = (
                user_vector
                @ self.similarity_matrix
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

            # 3. 根据分数进行排序
            candidates.sort(
                key=lambda x: (-x[1], x[0])
            )

            ranked = [
                movie_id
                for movie_id, _
                in candidates[:k]
            ]

        # 4. 热门兜底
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

        return {
            int(user_id): self.recommend(
                int(user_id),
                k=k,
            )
            for user_id in user_ids
        }