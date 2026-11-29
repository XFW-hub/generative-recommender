
import json

import pandas as pd

from genrec.data import load_movielens, PROJECT_ROOT

from genrec.preprocessing import (
    clean_ratings,
    global_time_split,
    validate_splits,
    cold_start_stats,
)


def main():
    # 1. 加载原始数据
    ratings, movies, users = load_movielens()

    print("========== 原始数据 ==========")
    print(f"评分记录数量: {len(ratings)}")

    # 2. 数据清洗
    clean_df = clean_ratings(
        ratings,
        movies,
        users,
        positive_threshold=4,
    )

    print("\n========== 数据清洗 ==========")
    print(f"清洗后数量: {len(clean_df)}")
    print(f"删除记录数: {len(ratings) - len(clean_df)}")
    print(f"正反馈数量: {clean_df['is_positive'].sum()}")
    print(f"正反馈占比: {clean_df['is_positive'].mean():.2%}")

    # 3. 全局时间切分
    train, val, test = global_time_split(
        clean_df,
        train_ratio=0.8,
        val_ratio=0.1,
    )

    # 4. 数据质量校验
    validate_splits(
        train,
        val,
        test,
        total_size=len(clean_df),
    )

    print("\n数据质量校验通过")

    # 5. 输出各数据集统计信息
    print("\n========== 数据集划分 ==========")

    for name, df in [
        ("train", train),
        ("val", val),
        ("test", test),
    ]:
        start = pd.to_datetime(
            df["timestamp"].min(),
            unit="s",
            utc=True,
        )

        end = pd.to_datetime(
            df["timestamp"].max(),
            unit="s",
            utc=True,
        )

        print(f"\n{name}:")
        print(f"  记录数量: {len(df)}")
        print(f"  数据占比: {len(df) / len(clean_df):.2%}")
        print(f"  用户数量: {df['user_id'].nunique()}")
        print(f"  电影数量: {df['movie_id'].nunique()}")
        print(f"  正反馈数: {df['is_positive'].sum()}")
        print(f"  时间范围: {start} ~ {end}")

    # 6. 冷启动统计
    val_stats = cold_start_stats(train, val)

    train_val = pd.concat(
        [train, val],
        ignore_index=True,
    )

    test_stats = cold_start_stats(train_val, test)

    print("\n========== 冷启动统计 ==========")
    print("验证集:", val_stats)
    print("测试集:", test_stats)

    # 7. 数据持久化
    output_dir = PROJECT_ROOT / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    train.to_csv(output_dir / "train.csv", index=False)
    val.to_csv(output_dir / "val.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)

    # 8. 保存实验元信息
    metadata = {
        "dataset": "MovieLens 1M",
        "split_strategy": "global_temporal",
        "positive_threshold": 4,
        "target_train_ratio": 0.8,
        "target_val_ratio": 0.1,
        "raw_size": len(ratings),
        "clean_size": len(clean_df),
        "train_size": len(train),
        "val_size": len(val),
        "test_size": len(test),
        "val_start_timestamp": int(val["timestamp"].min()),
        "test_start_timestamp": int(test["timestamp"].min()),
        "val_cold_start": val_stats,
        "test_cold_start": test_stats,
    }

    with open(
        output_dir / "metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=4,
        )

    print(f"\n处理结果已保存至: {output_dir}")


if __name__ == "__main__":
    main()
