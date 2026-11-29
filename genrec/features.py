import pandas as pd


def build_user_features(
    history: pd.DataFrame,
    users: pd.DataFrame,
) -> pd.DataFrame:
    """基于历史交互构建用户特征。"""

    # 1. 聚合用户历史行为
    user_stats = (
        history.groupby("user_id")
        .agg(
            user_interaction_count=("movie_id", "size"),
            user_avg_rating=("rating", "mean"),
            user_rating_std=("rating", "std"),
            user_max_rating=("rating", "max"),
            user_min_rating=("rating", "min"),
            user_positive_count=("is_positive", "sum"),
            user_positive_rate=("is_positive", "mean"),
            user_first_timestamp=("timestamp", "min"),
            user_last_timestamp=("timestamp", "max"),
        )
        .reset_index()
    )

    # 2. 关联用户静态属性
    result = users[
        ["user_id", "gender", "age", "occupation"]
    ].merge(
        user_stats,
        on="user_id",
        how="left",
        validate="one_to_one",
    )

    # 3. 处理无历史交互的用户
    count_columns = [
        "user_interaction_count",
        "user_positive_count",
    ]

    result[count_columns] = (
        result[count_columns]
        .fillna(0)
        .astype("int64")
    )

    # 4. 标记冷启动用户
    result["user_is_cold"] = (
        result["user_interaction_count"] == 0
    ).astype("int8")

    return result.sort_values(
        "user_id"
    ).reset_index(drop=True)


def build_movie_metadata(
    movies: pd.DataFrame,
) -> pd.DataFrame:
    """提取电影静态属性和文本特征。"""

    result = movies.copy()

    # 1. 提取上映年份
    year_pattern = r"\s*\((\d{4})\)\s*$"

    result["release_year"] = pd.to_numeric(
        result["title"].str.extract(
            year_pattern,
            expand=False,
        ),
        errors="coerce",
    ).astype("Int64")

    # 2. 删除电影名称末尾的年份
    result["clean_title"] = (
        result["title"]
        .str.replace(
            year_pattern,
            "",
            regex=True,
        )
        .str.strip()
    )

    # 3. 拆分电影类型
    genre_lists = (
        result["genres"]
        .fillna("")
        .str.split("|", regex=False)
        .apply(
            lambda genres: [
                genre.strip()
                for genre in genres
                if genre.strip()
            ]
        )
    )

    result["genre_count"] = genre_lists.str.len()

    # 4. 构建电影文本
    result["item_text"] = (
        result["title"].fillna("")
        + ". Genres: "
        + genre_lists.str.join(", ")
    )

    return result


def build_movie_features(
    history: pd.DataFrame,
    movies: pd.DataFrame,
) -> pd.DataFrame:
    """构建电影静态特征和历史行为特征。"""

    # 1. 构建静态属性
    metadata = build_movie_metadata(movies)

    # 2. 聚合历史交互
    movie_stats = (
        history.groupby("movie_id")
        .agg(
            movie_interaction_count=("user_id", "size"),
            movie_unique_users=("user_id", "nunique"),
            movie_avg_rating=("rating", "mean"),
            movie_rating_std=("rating", "std"),
            movie_positive_count=("is_positive", "sum"),
            movie_positive_rate=("is_positive", "mean"),
        )
        .reset_index()
    )

    # 3. 合并静态与动态特征
    result = metadata.merge(
        movie_stats,
        on="movie_id",
        how="left",
        validate="one_to_one",
    )

    # 4. 处理没有历史评分的电影
    count_columns = [
        "movie_interaction_count",
        "movie_unique_users",
        "movie_positive_count",
    ]

    result[count_columns] = (
        result[count_columns]
        .fillna(0)
        .astype("int64")
    )

    result["movie_is_cold"] = (
        result["movie_interaction_count"] == 0
    ).astype("int8")

    return result.sort_values(
        "movie_id"
    ).reset_index(drop=True)



def build_user_genre_preferences(
    history: pd.DataFrame,
    movies: pd.DataFrame,
) -> pd.DataFrame:
    """基于正反馈行为构建用户电影类型偏好。"""

    # 1. 仅保留正反馈
    positives = history.loc[
        history["is_positive"] == 1,
        ["user_id", "movie_id"],
    ].copy()

    # 2. 统计每个用户的正反馈总数
    user_totals = (
        positives.groupby("user_id")
        .size()
        .rename("total_positive_count")
        .reset_index()
    )

    # 3. 关联电影类型
    df = positives.merge(
        movies[["movie_id", "genres"]],
        on="movie_id",
        how="left",
        validate="many_to_one",
    )

    # 4. 将电影类型拆分为列表
    df["genre"] = (
        df["genres"]
        .fillna("")
        .str.split("|", regex=False)
    )

    # 5. 将列表展开为多行
    df = df.explode("genre")

    df["genre"] = df["genre"].str.strip()
    df = df[df["genre"] != ""]

    # 防止同一部电影的同一类型重复计数
    df = df.drop_duplicates(
        ["user_id", "movie_id", "genre"]
    )

    # 6. 按用户和电影类型聚合
    result = (
        df.groupby(["user_id", "genre"])
        .size()
        .reset_index(name="genre_positive_count")
    )

    # 7. 关联正反馈总数
    result = result.merge(
        user_totals,
        on="user_id",
        how="left",
        validate="many_to_one",
    )

    # 8. 计算类型偏好
    result["genre_preference"] = (
        result["genre_positive_count"]
        / result["total_positive_count"]
    )

    return result.sort_values(
        ["user_id", "genre_preference", "genre"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def build_user_sequences(
    history: pd.DataFrame,
    max_length: int = 50,
    positive_only: bool = True,
) -> dict[int, list[int]]:
    """构建每个用户按时间排列的历史电影序列。"""

    if max_length <= 0:
        raise ValueError("max_length must be positive")

    df = history.copy()

    # 1. 根据需要筛选正反馈
    if positive_only:
        df = df[df["is_positive"] == 1]

    # 2. 按用户及时间进行排序
    df = df.sort_values(
        ["user_id", "timestamp", "movie_id"]
    )

    # 3. 保留每个用户最近 max_length 条行为
    df = df.groupby(
        "user_id",
        sort=False,
    ).tail(max_length)

    # 4. 将电影 ID 聚合成列表
    sequences = (
        df.groupby("user_id")["movie_id"]
        .apply(list)
        .to_dict()
    )

    # 5. 统一为 Python 原生整数
    return {
        int(user_id): [
            int(movie_id) for movie_id in movie_ids
        ]
        for user_id, movie_ids in sequences.items()
    }



def build_user_text_profiles(
    user_features: pd.DataFrame,
    genre_preferences: pd.DataFrame,
    positive_sequences: dict[int, list[int]],
    movies: pd.DataFrame,
    top_genres: int = 3,
    recent_movies: int = 10,
) -> dict[int, str]:
    """将结构化用户特征转换为自然语言。"""

    if top_genres <= 0 or recent_movies <= 0:
        raise ValueError(
            "top_genres and recent_movies must be positive"
        )

    # 1. 构建电影 ID 到名称的映射
    movie_title_map = (
        movies.set_index("movie_id")["title"]
        .to_dict()
    )

    # 2. 提取每个用户最喜欢的电影类型
    top_genre_map = (
        genre_preferences.sort_values(
            ["user_id", "genre_preference", "genre"],
            ascending=[True, False, True],
        )
        .groupby("user_id")
        .head(top_genres)
        .groupby("user_id")["genre"]
        .apply(list)
        .to_dict()
    )

    profiles = {}

    # 3. 为每个用户构建文本画像
    for row in user_features.itertuples(index=False):
        user_id = int(row.user_id)

        # 没有历史交互的用户
        if row.user_is_cold == 1:
            profiles[user_id] = (
                "该用户暂无历史评分，兴趣偏好未知。"
            )
            continue

        # 有交互，但没有正反馈的用户
        if row.user_positive_count == 0:
            profiles[user_id] = (
                f"该用户历史上有"
                f"{row.user_interaction_count}次评分，"
                "但暂无4分及以上的正反馈电影。"
            )
            continue

        genres = top_genre_map.get(user_id, [])

        recent_ids = positive_sequences.get(
            user_id, []
        )[-recent_movies:]

        titles = [
            str(movie_title_map[movie_id])
            for movie_id in recent_ids
            if movie_id in movie_title_map
        ]

        genre_text = (
            ", ".join(genres) if genres else "未知"
        )

        movie_text = (
            "; ".join(titles) if titles else "暂无"
        )

        # 4. 拼接自然语言描述
        profile = (
            f"该用户历史上有"
            f"{row.user_interaction_count}次评分，"
            f"其中有{row.user_positive_count}部"
            f"正反馈电影。"
            f"平均评分为{row.user_avg_rating:.2f}分，"
            f"正反馈比例为"
            f"{row.user_positive_rate:.1%}。"
            f"主要偏好的电影类型为：{genre_text}。"
            f"最近喜欢的电影（从早到晚）为："
            f"{movie_text}。"
        )

        profiles[user_id] = profile

    return profiles


def build_feature_snapshot(
    history: pd.DataFrame,
    movies: pd.DataFrame,
    users: pd.DataFrame,
    cutoff_timestamp: int,
    max_sequence_length: int = 50,
) -> dict:
    """构建指定时间截点的推荐系统特征快照。"""

    # 1. 防止使用未来行为构建特征
    if history["timestamp"].isna().any():
        raise ValueError("Missing timestamps in history")

    if (history["timestamp"] >= cutoff_timestamp).any():
        raise ValueError(
            "Data leakage: history contains future interactions"
        )

    # 2. 用户特征
    user_features = build_user_features(
        history,
        users,
    )

    # 3. 电影特征
    movie_features = build_movie_features(
        history,
        movies,
    )

    # 4. 用户类型偏好
    genre_preferences = build_user_genre_preferences(
        history,
        movies,
    )

    # 5. 全部反馈行为序列
    all_sequences = build_user_sequences(
        history,
        max_length=max_sequence_length,
        positive_only=False,
    )

    # 6. 正反馈行为序列
    positive_sequences = build_user_sequences(
        history,
        max_length=max_sequence_length,
        positive_only=True,
    )

    # 7. 文本化用户画像
    text_profiles = build_user_text_profiles(
        user_features,
        genre_preferences,
        positive_sequences,
        movies,
    )

    return {
        "user_features": user_features,
        "movie_features": movie_features,
        "genre_preferences": genre_preferences,
        "all_sequences": all_sequences,
        "positive_sequences": positive_sequences,
        "text_profiles": text_profiles,
    }

