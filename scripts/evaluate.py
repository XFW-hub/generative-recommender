
import argparse
import json
from pathlib import Path

import pandas as pd

from genrec.data import load_processed_data

from genrec.evaluation import (
    build_evaluation_data,
    evaluate_at_k,
)


def main():
    # 1. 定义命令行参数
    parser = argparse.ArgumentParser(
        description="Evaluate recommendation results"
    )

    parser.add_argument(
        "--stage",
        choices=["val", "test"],
        default="val",
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[10, 50, 100],
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    # 2. 加载数据
    train, val, test = load_processed_data()

    # 3. 选择历史数据和目标数据
    if args.stage == "val":

        history = train
        target = val

    else:

        history = pd.concat(
            [train, val],
            ignore_index=True,
        )

        target = test

    # 4. 构建评估数据
    ground_truth, seen_items, catalog_items = (
        build_evaluation_data(
            history,
            target,
        )
    )

    # 5. 加载推荐结果
    with open(
        args.predictions,
        encoding="utf-8",
    ) as f:

        raw_predictions = json.load(f)

    # JSON 的键是字符串，需要转回整数
    recommendations = {
        int(user_id): movie_ids
        for user_id, movie_ids in raw_predictions.items()
    }

    # 6. 计算不同 K 值下的指标
    results = {}

    for k in sorted(set(args.ks)):

        result = evaluate_at_k(
            recommendations=recommendations,
            ground_truth=ground_truth,
            seen_items=seen_items,
            catalog_items=catalog_items,
            k=k,
        )

        results[f"@{k}"] = result

    # 7. 输出评估结果
    report = {
        "stage": args.stage,
        "predictions": str(args.predictions),
        "catalog_policy": "history_observed",
        "aggregation": "macro",
        "results": results,
    }

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        )
    )

    # 8. 根据需要保存评估报告
    if args.output is not None:

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(
            args.output,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                report,
                f,
                ensure_ascii=False,
                indent=2,
            )


if __name__ == "__main__":
    main()
