"""基于二值正反馈的隐式矩阵分解召回。"""

import math

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from genrec.evaluation import build_evaluation_data, evaluate_at_k
from genrec.recall.hot import HotRecall


def update_factors(R, fixed, alpha, reg):
    """固定一侧隐向量，通过最小二乘法更新另一侧。"""
    d = fixed.shape[1]
    gram = fixed.T @ fixed
    base = gram + reg * np.eye(d)
    result = np.zeros((R.shape[0], d), dtype=np.float64)

    for row in range(R.shape[0]):
        start, end = R.indptr[row:row + 2]
        indices = R.indices[start:end]
        if len(indices) == 0:
            continue

        selected = fixed[indices]
        A = base + alpha * (selected.T @ selected)
        b = (1.0 + alpha) * selected.sum(axis=0)

        result[row] = np.linalg.solve(A, b)

    return result


def implicit_loss(R, users, items, alpha, reg):
    """计算完整加权平方损失，不创建稠密用户-电影预测矩阵。"""
    loss = float(np.sum((users.T @ users) * (items.T @ items)))

    for u in range(R.shape[0]):
        start, end = R.indptr[u:u + 2]
        indices = R.indices[start:end]
        scores = items[indices] @ users[u]
        loss += float(np.sum(
            (1.0 + alpha) * (1.0 - scores) ** 2 - scores ** 2
        ))

    loss += reg * (np.sum(users ** 2) + np.sum(items ** 2))
    return float(loss)


class MatrixFactorizationRecall:
    """Implicit ALS，学习正反馈偏好而非预测原始评分。"""

    def __init__(
        self, factors=32, epochs=10, alpha=20.0, reg=0.1,
        random_state=42, use_hot_fallback=True, half_life_days=30.0,
        patience=10, min_delta=1e-4, monitor_k=100,
    ):
        if factors <= 0 or epochs <= 0:
            raise ValueError("factors and epochs must be positive")
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        if not math.isfinite(reg) or reg <= 0:
            raise ValueError("reg must be finite and positive")
        if not math.isfinite(half_life_days) or half_life_days <= 0:
            raise ValueError("half_life_days must be finite and positive")

        if patience is not None and patience <= 0:
            raise ValueError("patience must be positive or None")
        if not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("min_delta must be finite and nonnegative")
        if monitor_k <= 0:
            raise ValueError("monitor_k must be positive")

        self.patience = patience
        self.min_delta = min_delta
        self.monitor_k = monitor_k

        self.factors = factors
        self.epochs = epochs
        self.alpha = alpha
        self.reg = reg
        self.random_state = random_state
        self.use_hot_fallback = use_hot_fallback
        self.half_life_days = half_life_days
        self.fitted = False

    def fit(self, history, validation=None):
        self.fitted = False
        if history.empty:
            raise ValueError("History cannot be empty")

        warm_truth = None
        if validation is not None:
            truth, seen, catalog = build_evaluation_data(history, validation)
            warm_truth = {u: items for u, items in truth.items() if seen.get(u)}
            if not any(warm_truth.values()):
                raise ValueError("No evaluable warm validation users")

        self.idx_to_user = sorted(map(int, history["user_id"].unique()))
        self.idx_to_movie = sorted(map(int, history["movie_id"].unique()))
        self.user_to_idx = {u: i for i, u in enumerate(self.idx_to_user)}
        self.movie_to_idx = {m: i for i, m in enumerate(self.idx_to_movie)}

        self.seen_items = {
            int(u): set(map(int, group["movie_id"]))
            for u, group in history.groupby("user_id")
        }

        positives = history.loc[
            history["is_positive"] == 1, ["user_id", "movie_id"]
        ].drop_duplicates()

        rows = positives["user_id"].map(self.user_to_idx).to_numpy(dtype=np.int64)
        cols = positives["movie_id"].map(self.movie_to_idx).to_numpy(dtype=np.int64)
        R = sparse.csr_matrix(
            (np.ones(len(positives)), (rows, cols)),
            shape=(len(self.idx_to_user), len(self.idx_to_movie)),
        )
        self.interaction_matrix = R
        RT = R.T.tocsr()
        self.user_has_positive = np.diff(R.indptr) > 0
        self.item_has_positive = np.diff(RT.indptr) > 0

        rng = np.random.default_rng(self.random_state)
        self.item_factors = rng.normal(
            0.0, 0.01, size=(R.shape[1], self.factors)
        )
        self.user_factors = np.zeros((R.shape[0], self.factors))
        self.loss_history = []
        self.training_history = []
        self.best_epoch = None
        self.best_val_recall = None
        self.stop_reason = "max_epochs"

        best_user_factors = None
        best_item_factors = None
        improvement_reference = -math.inf
        patience_counter = 0

        # 小型线性方程的大量求解，限制 BLAS 线程以减少调度开销。
        with threadpool_limits(limits=1, user_api="blas"):
            for epoch in range(1, self.epochs + 1):
                self.user_factors = update_factors(
                    R, self.item_factors, self.alpha, self.reg
                )
                self.item_factors = update_factors(
                    RT, self.user_factors, self.alpha, self.reg
                )
                loss = implicit_loss(
                    R, self.user_factors, self.item_factors, self.alpha, self.reg
                )
                self.loss_history.append(loss)

                record = {"epoch": epoch, "train_loss": loss}
                if warm_truth is not None:
                    metrics = self._evaluate_validation(warm_truth, seen, catalog)
                    recall = metrics["recall"]

                    # 任何严格提升都保存，保证最终恢复实际最高 Recall。
                    if self.best_val_recall is None or recall > self.best_val_recall:
                        self.best_val_recall = recall
                        self.best_epoch = epoch
                        best_user_factors = self.user_factors.copy()
                        best_item_factors = self.item_factors.copy()

                    # 只有有效提升才重置耐心计数器。
                    if recall > improvement_reference + self.min_delta:
                        improvement_reference = recall
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    record.update({
                        "val_recall": recall,
                        "val_ndcg": metrics["ndcg"],
                        "patience_counter": patience_counter,
                    })

                self.training_history.append(record)

                if (
                    warm_truth is not None
                    and self.patience is not None
                    and patience_counter >= self.patience
                    and epoch < self.epochs
                ):
                    self.stop_reason = "early_stopping"
                    break

        self.epochs_trained = len(self.loss_history)
        if warm_truth is not None:
            self.user_factors = best_user_factors
            self.item_factors = best_item_factors
        else:
            self.best_epoch = self.epochs_trained

        self.hot_model = None
        if self.use_hot_fallback:
            self.hot_model = HotRecall(
                strategy="time_decay", half_life_days=self.half_life_days,
            ).fit(history)

        self.fitted = True
        return self

    def _check(self, k):
        if not self.fitted:
            raise RuntimeError("MatrixFactorizationRecall must be fitted first")
        if k <= 0:
            raise ValueError("k must be positive")

    def recommend_pure(self, user_id, k=100):
        self._check(k)
        return self._recommend_pure(user_id, k)

    def _evaluate_validation(self, truth, seen, catalog):
        predictions = {
            u: self._recommend_pure(u, self.monitor_k)
            for u, items in truth.items() if items
        }
        return evaluate_at_k(
            predictions, truth, seen, catalog, self.monitor_k
        )

    def _recommend_pure(self, user_id, k):
        u = self.user_to_idx.get(user_id)
        if u is None or not self.user_has_positive[u]:
            return []

        scores = self.item_factors @ self.user_factors[u]
        # 相同分数时，按电影 ID 升序（索引创建时已经排序）。
        ranking = np.argsort(-scores, kind="stable")
        seen = self.seen_items[user_id]
        result = []
        for i in ranking:
            if not self.item_has_positive[i]:
                continue
            movie_id = self.idx_to_movie[i]
            if movie_id not in seen:
                result.append(movie_id)
            if len(result) == k:
                break
        return result

    def recommend(self, user_id, k=100):
        result = self.recommend_pure(user_id, k)
        if self.hot_model is not None and len(result) < k:
            selected = set(result)
            for item in self.hot_model.recommend(user_id, k=k):
                if item not in selected:
                    result.append(item)
                    selected.add(item)
                if len(result) == k:
                    break
        return result

    def recommend_batch(self, user_ids, k=100):
        self._check(k)
        with threadpool_limits(limits=1, user_api="blas"):
            return {int(u): self.recommend(int(u), k) for u in user_ids}
