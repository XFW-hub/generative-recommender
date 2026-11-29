
import json
from pathlib import Path

import pandas as pd

from genrec.data import (
    PROJECT_ROOT,
    load_movies,
    load_users,
    load_processed_data,
)

from genrec.features import build_feature_snapshot


def save_snapshot(
    snapshot: dict,
    output_dir: Path,
    cutoff_timestamp: int,
    history_size: int,
    max_sequence_length: int,
) -> None:
    """保存特征快照。"""

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 保存 DataFrame 特征
    for name in [
        "user_features",
        "movie_features",
        "genre_preferences",
    ]:
        snapshot[name].to_csv(
            output_dir / f"{name}.csv",
            index=False,
        )

    # 保存字典类型特征
    for name in [
        "all_sequences",
        "positive_sequences",
        "text_profiles",
    ]:
        with open(
            output_dir / f"{name}.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                snapshot[name],
                f,
                ensure_ascii=False,
                indent=2,
            )

    # 保存特征快照元信息
    metadata = {
        "cutoff_timestamp": cutoff_timestamp,
        "history_size": history_size,
        "max_sequence_length": max_sequence_length,
        "user_count": len(snapshot["user_features"]),
        "movie_count": len(snapshot["movie_features"]),
    }

    with open(
        output_dir / "metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, indent=2)


def main():
    # 1. 加载数据
    train, val, _ = load_processed_data()

    movies = load_movies()
    users = load_users()

    processed_dir = (
        PROJECT_ROOT / "data" / "processed"
    )

    # 2. 读取 Step 3 保存的时间截点
    with open(
        processed_dir / "metadata.json",
        encoding="utf-8",
    ) as f:
        split_metadata = json.load(f)

    # 3. 构建不同评估阶段的历史数据
    train_val = pd.concat(
        [train, val],
        ignore_index=True,
    )

    stages = {
        "val": (
            train,
            split_metadata["val_start_timestamp"],
        ),
        "test": (
            train_val,
            split_metadata["test_start_timestamp"],
        ),
    }

    max_sequence_length = 50

    # 4. 分别构建两套特征快照
    for stage, (history, cutoff) in stages.items():

        snapshot = build_feature_snapshot(
            history=history,
            movies=movies,
            users=users,
            cutoff_timestamp=cutoff,
            max_sequence_length=max_sequence_length,
        )

        output_dir = (
            processed_dir / "features" / stage
        )

        save_snapshot(
            snapshot,
            output_dir,
            cutoff_timestamp=cutoff,
            history_size=len(history),
            max_sequence_length=max_sequence_length,
        )

        print(f"\n========== {stage} ==========")
        print(f"历史交互数: {len(history)}")
        print(f"用户特征数: {len(snapshot['user_features'])}")
        print(f"电影特征数: {len(snapshot['movie_features'])}")
        print(f"正反馈序列数: {len(snapshot['positive_sequences'])}")

        print(
            "冷启动用户数:",
            snapshot["user_features"]["user_is_cold"].sum(),
        )

        print(
            "冷启动电影数:",
            snapshot["movie_features"]["movie_is_cold"].sum(),
        )

        print(f"保存路径: {output_dir}")

        # 展示一名有正反馈的用户画像
        if snapshot["positive_sequences"]:
            example_id = next(
                iter(snapshot["positive_sequences"])
            )

            print(f"\n用户 {example_id} 画像:")
            print(snapshot["text_profiles"][example_id])


if __name__ == "__main__":
    main()
