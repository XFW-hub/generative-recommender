
import argparse
import json
from pathlib import Path

from genrec.data import (
    PROJECT_ROOT,
    load_processed_data,
)

from genrec.recall.hot import HotRecall

from genrec.evaluation import (
    build_evaluation_data,
    evaluate_at_k,
)


def main():

    # 1. 定义命令行参数
    parser = argparse.ArgumentParser(
        description="Run popularity recall experiments"
    )

    parser.add_argument(
        "--strategy",
        choices=["all"] + sorted(HotRecall.STRATEGIES),
        default="all",
    )

    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[10, 50, 100, 200],
    )

    parser.add_argument(
        "--bayesian-m",
        type=float,
        default=20.0,
    )

    parser.add_argument(
        "--half-life-days",
        type=float,
        default=30.0,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "hot",
    )

    args = parser.parse_args()

    ks = sorted(set(args.ks))

    if any(k <= 0 for k in ks):
        parser.error("All K values must be positive")

    # 2. 加载数据
    train, val, _ = load_processed_data()

    history = train
    target = val

    # 3. 构建统一评估数据
    ground_truth, seen_items, catalog_items = (
        build_evaluation_data(
            history,
            target,
        )
    )

    # 离线评估的目标用户集合
    user_ids = [
        int(user_id)
        for user_id in target["user_id"].unique()
    ]

    # 4. 确定需要运行的实验
    if args.strategy == "all":

        strategies = [
            "interaction",
            "positive",
            "bayesian",
            "time_decay",
        ]

    else:

        strategies = [args.strategy]

    all_results = {}

    # 5. 分别运行每种热度策略
    for strategy in strategies:

        print(f"\n========== {strategy} ==========")

        model = HotRecall(
            strategy=strategy,
            bayesian_m=args.bayesian_m,
            half_life_days=args.half_life_days,
        )

        model.fit(history)

        # 一次生成最大 K 的推荐列表
        predictions = model.recommend_batch(
            user_ids,
            k=max(ks),
        )

        # 6. 计算不同 K 下的评估指标
        results = {}

        for k in ks:

            result = evaluate_at_k(
                recommendations=predictions,
                ground_truth=ground_truth,
                seen_items=seen_items,
                catalog_items=catalog_items,
                k=k,
            )

            results[f"@{k}"] = result

            print(
                f"K={k:<3} "
                f"Precision={result['precision']:.4f} "
                f"Recall={result['recall']:.4f} "
                f"NDCG={result['ndcg']:.4f} "
                f"HitRate={result['hit_rate']:.4f} "
                f"MRR={result['mrr']:.4f} "
                f"Coverage={result['coverage']:.4f}"
            )

        # 7. 创建当前策略的输出目录
        output_dir = args.output_dir / strategy

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # 8. 保存模型推荐结果
        with open(
            output_dir / "val_predictions.json",
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                predictions,
                f,
                ensure_ascii=False,
            )

        # 9. 保存全局热度排行榜
        with open(
            output_dir / "item_scores.json",
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                [
                    {
                        "movie_id": movie_id,
                        "score": model.item_scores[movie_id],
                    }
                    for movie_id in model.ranked_items
                ],
                f,
                indent=2,
            )

        # 10. 保存实验报告
        report = {
            "model": "HotRecall",
            "strategy": strategy,
            "stage": "val",
            "parameters": {
                "bayesian_m": args.bayesian_m,
                "half_life_days": args.half_life_days,
            },
            "history_size": len(history),
            "history_end_timestamp": int(
                history["timestamp"].max()
            ),
            "target_start_timestamp": int(
                target["timestamp"].min()
            ),
            "catalog_policy": "history_observed",
            "aggregation": "macro",
            "results": results,
        }

        with open(
            output_dir / "val_metrics.json",
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                report,
                f,
                ensure_ascii=False,
                indent=2,
            )

        all_results[strategy] = report

    # 11. 保存所有实验结果
    summary_path = (
        args.output_dir
        / f"val_{args.strategy}_metrics.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            all_results,
            f,
            ensure_ascii=False,
            indent=2,
        )

    # 12. 输出实验对比表
    print("\n========== 实验对比 ==========")

    for k in ks:

        print(f"\nTop-{k}")

        comparison = []

        for strategy, report in all_results.items():

            metrics = report["results"][f"@{k}"]

            comparison.append({
                "strategy": strategy,
                "recall": metrics["recall"],
                "ndcg": metrics["ndcg"],
                "mrr": metrics["mrr"],
                "coverage": metrics["coverage"],
            })

        comparison.sort(
            key=lambda row: row["recall"],
            reverse=True,
        )

        for row in comparison:

            print(
                f"{row['strategy']:<12} "
                f"Recall={row['recall']:.4f} "
                f"NDCG={row['ndcg']:.4f} "
                f"MRR={row['mrr']:.4f} "
                f"Coverage={row['coverage']:.4f}"
            )

    print(f"\n实验报告已保存至: {summary_path}")


if __name__ == "__main__":
    main()
