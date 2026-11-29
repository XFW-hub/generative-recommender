
import pandas as pd


def clean_ratings(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    users: pd.DataFrame,
    positive_threshold: int = 4,
) -> pd.DataFrame:
    """清洗评分数据并构建正反馈标签。"""

    if not 1 <= positive_threshold <= 5:
        raise ValueError("positive_threshold must be between 1 and 5")

    df = ratings.copy()

    columns = [
        "user_id",
        "movie_id",
        "rating",
        "timestamp",
    ]

    df = df[columns]

    # 1. 转换数值类型
    for col in columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    # 2. 删除缺失值
    df = df.dropna(subset=columns)

    # 3. 保留整数数值
    df = df[(df[columns] % 1 == 0).all(axis=1)]

    # 4. 删除无效评分、ID和时间戳
    df = df[df["rating"].between(1, 5)]
    df = df[df["user_id"] > 0]
    df = df[df["movie_id"] > 0]
    df = df[df["timestamp"] > 0]

    # 5. 删除无法关联维度表的记录
    df = df[df["user_id"].isin(users["user_id"])]
    df = df[df["movie_id"].isin(movies["movie_id"])]

    # 6. 删除完全重复的记录
    df = df.drop_duplicates()

    # 7. 检查用户-电影组合是否唯一
    if df.duplicated(["user_id", "movie_id"]).any():
        raise ValueError("Conflicting user-movie interactions found")

    # 8. 统一数据类型
    df = df.astype({
        "user_id": "int64",
        "movie_id": "int64",
        "rating": "int8",
        "timestamp": "int64",
    })

    # 9. 构建正反馈标签
    df["is_positive"] = (
        df["rating"] >= positive_threshold
    ).astype("int8")

    # 10. 按时间排序
    df = df.sort_values(
        ["timestamp", "user_id", "movie_id"]
    ).reset_index(drop=True)

    return df


def global_time_split(
    ratings: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按照全局时间划分训练集、验证集和测试集。"""

    if not (
        0 < train_ratio < 1
        and 0 < val_ratio < 1
        and train_ratio + val_ratio < 1
    ):
        raise ValueError("Invalid split ratios")

    if len(ratings) < 3:
        raise ValueError("At least 3 interactions are required")

    if ratings["timestamp"].isna().any():
        raise ValueError("Missing timestamps")

    # 1. 按时间排序
    df = ratings.sort_values(
        ["timestamp", "user_id", "movie_id"]
    ).reset_index(drop=True)

    n = len(df)

    # 2. 确定两个切分位置
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    # 3. 获取时间截点
    train_cutoff = df.iloc[train_end]["timestamp"]
    val_cutoff = df.iloc[val_end]["timestamp"]

    # 4. 根据时间戳划分
    train = df[
        df["timestamp"] < train_cutoff
    ].copy()

    val = df[
        (df["timestamp"] >= train_cutoff)
        & (df["timestamp"] < val_cutoff)
    ].copy()

    test = df[
        df["timestamp"] >= val_cutoff
    ].copy()

    # 5. 检查是否存在空数据集
    if any(part.empty for part in (train, val, test)):
        raise ValueError(
            "Empty split: adjust ratios or timestamp cutoffs"
        )

    # 6. 重置索引
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def validate_splits(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    total_size: int,
) -> None:
    """检查数据集划分是否符合预期。"""

    if any(part.empty for part in (train, val, test)):
        raise ValueError("Empty dataset found")

    # 1. 检查总数据量
    if len(train) + len(val) + len(test) != total_size:
        raise ValueError("Data size mismatch")

    # 2. 检查时间顺序
    if train["timestamp"].max() >= val["timestamp"].min():
        raise ValueError("Train-validation time leakage")

    if val["timestamp"].max() >= test["timestamp"].min():
        raise ValueError("Validation-test time leakage")

    # 3. 检查是否存在重复交互
    combined = pd.concat(
        [train, val, test],
        ignore_index=True,
    )

    if combined.duplicated(
        ["user_id", "movie_id"]
    ).any():
        raise ValueError("Duplicate interactions found")


def cold_start_stats(
    history: pd.DataFrame,
    target: pd.DataFrame,
) -> dict[str, int]:
    """统计相对于历史数据的冷启动情况。"""

    known_users = set(history["user_id"])
    known_movies = set(history["movie_id"])

    new_user_mask = ~target["user_id"].isin(known_users)
    new_movie_mask = ~target["movie_id"].isin(known_movies)

    positive_mask = target["is_positive"] == 1

    warm_mask = ~new_user_mask & ~new_movie_mask

    return {
        "new_users": int(
            target.loc[new_user_mask, "user_id"].nunique()
        ),
        "new_movies": int(
            target.loc[new_movie_mask, "movie_id"].nunique()
        ),
        "cold_user_interactions": int(new_user_mask.sum()),
        "cold_movie_interactions": int(new_movie_mask.sum()),
        "cold_interactions": int(
            (new_user_mask | new_movie_mask).sum()
        ),
        "warm_interactions": int(warm_mask.sum()),
        "positive_interactions": int(positive_mask.sum()),
        "warm_positive_interactions": int(
            (warm_mask & positive_mask).sum()
        ),
    }
