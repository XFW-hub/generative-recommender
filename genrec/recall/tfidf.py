
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
)

from sklearn.metrics.pairwise import cosine_similarity

from genrec.features import build_movie_metadata
from genrec.recall.hot import HotRecall


class TfidfRecall:
    """基于 TF-IDF 的个性化内容召回模型。"""

    TEXT_MODES = {
        "genres",
        "title_genres",
    }

    def __init__(
        self,
        text_mode: str = "title_genres",
        use_hot_fallback: bool = True,
        half_life_days: float = 30.0,
    ):
        if text_mode not in self.TEXT_MODES:
            raise ValueError("Unknown text mode")

        self.text_mode = text_mode
        self.use_hot_fallback = use_hot_fallback

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            norm="l2",
        )

        # 热门召回兜底
        self.hot_model = HotRecall(
            strategy="time_decay",
            half_life_days=half_life_days,
        )

        self.movie_ids = np.array([], dtype=np.int64)

        self.movie_to_row: dict[int, int] = {}

        self.positive_rows: dict[int, list[int]] = {}

        self.seen_items: dict[int, set[int]] = {}

        self.item_matrix = None

        self._fitted = False

    def fit(
        self,
        history: pd.DataFrame,
        movies: pd.DataFrame,
    ) -> "TfidfRecall":
        """构建电影向量矩阵及用户历史兴趣索引。"""

        self._fitted = False

        if history.empty:
            raise ValueError("History cannot be empty")

        # 1. 确定当前历史候选电影库
        catalog_ids = set(history["movie_id"])

        catalog = movies.loc[
            movies["movie_id"].isin(catalog_ids)
        ].copy()

        if catalog["movie_id"].duplicated().any():
            raise ValueError("Duplicate movie metadata")

        if set(catalog["movie_id"]) != catalog_ids:
            raise ValueError("Missing movie metadata")

        catalog = catalog.sort_values(
            "movie_id"
        ).reset_index(drop=True)

        # 2. 复用电影静态特征工程
        metadata = build_movie_metadata(catalog)

        genre_text = (
            metadata["genres"]
            .fillna("")
            .str.replace("|", " ", regex=False)
        )

        if self.text_mode == "genres":

            documents = genre_text

        else:

            documents = (
                metadata["clean_title"].fillna("")
                + " "
                + genre_text
            )

        # 3. 构建电影 TF-IDF 稀疏矩阵
        self.item_matrix = (
            self.vectorizer
            .fit_transform(documents)
            .tocsr()
        )

        # 4. 建立电影 ID 与矩阵行号的映射
        self.movie_ids = metadata[
            "movie_id"
        ].to_numpy(dtype=np.int64)

        self.movie_to_row = {
            int(movie_id): row
            for row, movie_id in enumerate(
                self.movie_ids
            )
        }

        # 5. 提取用户全部历史正反馈
        positives = history.loc[
            history["is_positive"] == 1
        ]

        self.positive_rows = {
            int(user_id): [
                self.movie_to_row[int(movie_id)]
                for movie_id in group["movie_id"]
            ]
            for user_id, group in positives.groupby(
                "user_id"
            )
        }

        # 6. 训练热门兜底模型
        self.hot_model.fit(history)

        # 复用完整的已看电影集合
        self.seen_items = self.hot_model.seen_items

        self._fitted = True

        return self

    def get_user_vector(
        self,
        user_id: int,
    ) -> csr_matrix | None:
        """计算用户历史正反馈电影的平均向量。"""

        if not self._fitted:
            raise RuntimeError("Model must be fitted first")

        rows = self.positive_rows.get(user_id, [])

        # 冷启动用户或没有正反馈的用户
        if not rows:
            return None

        # 提取历史电影向量并执行 Mean Pooling
        profile = csr_matrix(
            self.item_matrix[rows].mean(axis=0)
        )

        profile.eliminate_zeros()

        if profile.nnz == 0:
            return None

        return profile

    def recommend(
        self,
        user_id: int,
        k: int = 100,
    ) -> list[int]:
        """根据用户兴趣向量召回相似电影。"""

        if not self._fitted:
            raise RuntimeError("Model must be fitted first")

        if k <= 0:
            raise ValueError("k must be positive")

        seen = self.seen_items.get(user_id, set())

        recommendations = []

        # 1. 获取用户兴趣向量
        user_vector = self.get_user_vector(user_id)

        if user_vector is not None:

            # 2. 计算用户与所有候选电影的相似度
            scores = cosine_similarity(
                user_vector,
                self.item_matrix,
            ).ravel()

            # 3. 相似度降序、电影 ID 升序
            ranked_rows = np.lexsort(
                (self.movie_ids, -scores)
            )

            # 4. 过滤已看电影和零相似度电影
            for row in ranked_rows:

                if scores[row] <= 0:
                    break

                movie_id = int(self.movie_ids[row])

                if movie_id in seen:
                    continue

                recommendations.append(movie_id)

                if len(recommendations) == k:
                    break

        # 5. 热门电影兜底
        if (
            self.use_hot_fallback
            and len(recommendations) < k
        ):
            selected = set(recommendations)

            hot_items = self.hot_model.recommend(
                user_id=user_id,
                k=k,
            )

            for movie_id in hot_items:

                if movie_id in selected:
                    continue

                recommendations.append(movie_id)
                selected.add(movie_id)

                if len(recommendations) == k:
                    break

        return recommendations

    def recommend_batch(
        self,
        user_ids: list[int],
        k: int = 100,
    ) -> dict[int, list[int]]:
        """批量生成用户的个性化推荐结果。"""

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
