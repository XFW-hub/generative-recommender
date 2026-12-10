
import argparse
import json
from pathlib import Path
from time import perf_counter

from genrec.data import (
    PROJECT_ROOT,
    load_processed_data,
)

from genrec.recall.usercf import UserCFRecall

from genrec.evaluation import (
    build_evaluation_data,
    evaluate_at_k,
)


def parse_args():

    parser = argparse.ArgumentParser(
        description="UserCF Recall Offline Evaluation"
    )

    parser.add_argument(
        "--similarity-top-k",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--use-iif",
        action="store_true",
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
        "--block-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[10, 50, 100, 200],
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/usercf/val_usercf_metrics.json"
        ),
    )

    args = parser.parse_args()

    if any(k <= 0 for k in args.ks):

        parser.error("All K values must be positive")

    return args


def main():

    args = parse_args()

    ks = sorted(set(args.ks))

    max_k = max(ks)

    config = {
        "similarity_top_k": args.similarity_top_k,
        "use_iif": args.use_iif,
        "use_hot_fallback": not args.no_hot_fallback,
        "half_life_days": args.half_life_days,
        "block_size": args.block_size,
    }

    print("Loading processed data...")

    # 1. 加载全局时间切分后的数据
    train, val, _ = load_processed_data()

    print(f"Train interactions: {len(train):,}")
    print(f"Val interactions: {len(val):,}")

    # 2. 构建验证集评估数据
    (
        ground_truth,
        seen_items,
        catalog_items,
    ) = build_evaluation_data(
        history=train,
        target=val,
    )

    user_ids = sorted(ground_truth)

    print(f"Target users: {len(user_ids):,}")
    print(f"Catalog items: {len(catalog_items):,}")

    # 3. 初始化模型
    print("\nUserCF configuration:")

    print(
        json.dumps(
            config,
            indent=4,
        )
    )

    model = UserCFRecall(**config)

    # 4. 模型训练
    print("\nFitting UserCF model...")

    start = perf_counter()

    model.fit(train)

    fit_seconds = perf_counter() - start

    print(
        f"Fit time: {fit_seconds:.2f}s"
    )

    print(
        "Interaction matrix shape:",
        model.interaction_matrix.shape,
    )

    print(
        "Interaction matrix nnz:",
        model.interaction_matrix.nnz,
    )

    print(
        "Similarity matrix shape:",
        model.similarity_matrix.shape,
    )

    print(
        "Similarity matrix nnz:",
        model.similarity_matrix.nnz,
    )

    # 5. 一次性生成最大 K 的推荐结果
    print(
        f"\nGenerating Top-{max_k} recommendations..."
    )

    start = perf_counter()

    recommendations = model.recommend_batch(
        user_ids,
        k=max_k,
    )

    recall_seconds = perf_counter() - start

    print(
        f"Recall time: {recall_seconds:.2f}s"
    )

    # 6. 计算多个 K 下的评估指标
    results = []

    print("\nOffline evaluation results:")

    print(
        f"{'K':>5}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'HitRate':>12}"
        f"{'NDCG':>12}"
        f"{'MRR':>12}"
        f"{'Coverage':>12}"
    )

    for k in ks:

        metrics = evaluate_at_k(
            recommendations=recommendations,
            ground_truth=ground_truth,
            seen_items=seen_items,
            catalog_items=catalog_items,
            k=k,
        )

        results.append(metrics)

        print(
            f"{k:>5}"
            f"{metrics['precision']:>12.4f}"
            f"{metrics['recall']:>12.4f}"
            f"{metrics['hit_rate']:>12.4f}"
            f"{metrics['ndcg']:>12.4f}"
            f"{metrics['mrr']:>12.4f}"
            f"{metrics['coverage']:>12.4f}"
        )

    # 7. 输出评估诊断信息
    print("\nEvaluation diagnostics:")

    diagnostic = results[-1]

    diagnostic_keys = [
        "num_evaluated_users",
        "num_skipped_users",
        "num_cold_users",
        "num_empty_recommendations",
        "num_catalog_items",
        "num_ground_truth_items",
        "num_eligible_ground_truth_items",
        "target_catalog_coverage",
    ]

    for key in diagnostic_keys:

        print(
            f"{key}: {diagnostic[key]}"
        )

    # 8. 统计平均推荐电影数量
    avg_recommendations = (
        sum(
            len(items)
            for items in recommendations.values()
        ) / len(user_ids)
    )

    print(
        "\nAverage recommendations per target user:",
        round(avg_recommendations, 2),
    )

    # 9. 构建完整实验报告
    report = {
        "model": "UserCF",
        "split": "val",
        "config": config,
        "runtime": {
            "fit_seconds": fit_seconds,
            "recall_seconds": recall_seconds,
        },
        "matrix": {
            "interaction_shape": list(
                model.interaction_matrix.shape
            ),
            "interaction_nnz": int(
                model.interaction_matrix.nnz
            ),
            "similarity_shape": list(
                model.similarity_matrix.shape
            ),
            "similarity_nnz": int(
                model.similarity_matrix.nnz
            ),
        },
        "avg_recommendations": (
            avg_recommendations
        ),
        "metrics": results,
    }

    # 10. 保存实验结果
    output_path = args.output

    if not output_path.is_absolute():

        output_path = (
            Path(PROJECT_ROOT) / output_path
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=4,
            ensure_ascii=False,
        )

    print(
        f"\nResults saved to: {output_path}"
    )


if __name__ == "__main__":

    main()
