
import argparse
import json
from pathlib import Path

from genrec.data import (
    PROJECT_ROOT,
    load_processed_data,
    load_movies,
)

from genrec.recall.tfidf import TfidfRecall

from genrec.evaluation import (
    build_evaluation_data,
    evaluate_at_k,
)


def main():

    # 1. 命令行参数
    parser = argparse.ArgumentParser(
        description="Run TF-IDF recall experiments"
    )

    parser.add_argument(
        "--text-mode",
        choices=[
            "all",
            "genres",
            "title_genres",
        ],
        default="all",
    )

    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[10, 50, 100, 200],
    )

    parser.add_argument(
        "--no-hot-fallback",
        action="store_true",
    )

    parser.add_argument(
        "--half-life-days",
        type=float,
        default=30.0,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "tfidf",
    )

    args = parser.parse_args()

    ks = sorted(set(args.ks))

    if any(k <= 0 for k in ks):
        parser.error("All K values must be positive")

    # 2. 加载数据
    train, val, _ = load_processed_data()

    movies = load_movies()

    history = train
    target = val

    # 3. 构建统一评估数据
    ground_truth, seen_items, catalog_items = (
        build_evaluation_data(
            history,
            target,
        )
    )

    user_ids = sorted(
        int(user_id)
        for user_id in target["user_id"].unique()
    )

    # 4. 确定实验模式
    if args.text_mode == "all":

        text_modes = [
            "genres",
            "title_genres",
        ]

    else:

        text_modes = [args.text_mode]

    use_hot_fallback = not args.no_hot_fallback

    fallback_name = (
        "hot" if use_hot_fallback else "pure"
    )

    all_results = {}

    # 5. 逐个运行实验
    for text_mode in text_modes:

        experiment_name = (
            f"{text_mode}_{fallback_name}"
        )

        print(
            f"\n========== {experiment_name} =========="
        )

        model = TfidfRecall(
            text_mode=text_mode,
            use_hot_fallback=use_hot_fallback,
            half_life_days=args.half_life_days,
        ).fit(history, movies)

        # 6. 打印电影向量矩阵信息
        n_rows, n_cols = model.item_matrix.shape

        density = (
            model.item_matrix.nnz
            / (n_rows * n_cols)
        )

        print(f"电影数量: {n_rows}")
        print(f"词汇数量: {n_cols}")
        print(f"矩阵稀疏度: {1 - density:.4%}")

        # 7. 批量召回
        predictions = model.recommend_batch(
            user_ids=user_ids,
            k=max(ks),
        )

        # 8. 统一离线评估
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

        # 9. 保存实验产物
        output_dir = (
            args.output_dir / experiment_name
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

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

        # 10. 构建实验报告
        report = {
            "model": "TfidfRecall",
            "stage": "val",
            "text_mode": text_mode,
            "use_hot_fallback": use_hot_fallback,
            "hot_strategy": "time_decay",
            "half_life_days": args.half_life_days,
            "history_size": len(history),
            "history_end_timestamp": int(
                history["timestamp"].max()
            ),
            "target_start_timestamp": int(
                target["timestamp"].min()
            ),
            "catalog_policy": "history_observed",
            "aggregation": "macro",
            "num_movies": n_rows,
            "vocabulary_size": n_cols,
            "matrix_nnz": int(model.item_matrix.nnz),
            "matrix_sparsity": float(1 - density),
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

        all_results[experiment_name] = report

    # 11. 保存实验汇总结果
    summary_path = (
        args.output_dir
        / f"val_{args.text_mode}_{fallback_name}_metrics.json"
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

    print(f"\n实验报告已保存至: {summary_path}")


if __name__ == "__main__":
    main()
