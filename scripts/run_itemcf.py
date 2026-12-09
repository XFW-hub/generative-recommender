import argparse
import json

from pathlib import Path
from time import perf_counter

import numpy as np

from genrec.data import (
    PROJECT_ROOT,
    load_processed_data,
)

from genrec.recall.itemcf import ItemCFRecall

from genrec.evaluation import (
    build_evaluation_data,
    evaluate_at_k,
)


def main():

    # 1. 命令行参数
    parser = argparse.ArgumentParser(
        description="Run ItemCF recall experiments"
    )

    parser.add_argument(
        "--similarity",
        choices=[
            "all",
            "cosine",
            "iuf",
        ],
        default="all",
    )

    parser.add_argument(
        "--similarity-top-ks",
        type=int,
        nargs="+",
        default=[200],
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
        "--block-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "itemcf",
    )

    args = parser.parse_args()

    ks = sorted(set(args.ks))

    similarity_top_ks = sorted(
        set(args.similarity_top_ks)
    )

    if any(k <= 0 for k in ks):
        parser.error(
            "All K values must be positive"
        )

    if any(k <= 0 for k in similarity_top_ks):
        parser.error(
            "All similarity K values must be positive"
        )

    if args.block_size <= 0:
        parser.error(
            "Block size must be positive"
        )

    if args.half_life_days <= 0:
        parser.error(
            "Half life must be positive"
        )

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

    user_ids = sorted(
        int(user_id)
        for user_id in target["user_id"].unique()
    )

    # 4. 确定相似度计算方式
    if args.similarity == "all":

        similarity_modes = [
            "cosine",
            "iuf",
        ]

    else:

        similarity_modes = [
            args.similarity
        ]

    use_hot_fallback = (
        not args.no_hot_fallback
    )

    fallback_name = (
        "hot"
        if use_hot_fallback
        else "pure"
    )

    all_results = {}

    # 5. 遍历不同实验配置
    for similarity_mode in similarity_modes:

        for similarity_top_k in similarity_top_ks:

            use_iuf = (
                similarity_mode == "iuf"
            )

            experiment_name = (
                f"{similarity_mode}_"
                f"{fallback_name}_"
                f"top{similarity_top_k}"
            )

            print(
                f"\n========== "
                f"{experiment_name} "
                f"=========="
            )

            # 6. 模型训练
            fit_start = perf_counter()

            model = ItemCFRecall(
                similarity_top_k=similarity_top_k,
                use_iuf=use_iuf,
                use_hot_fallback=use_hot_fallback,
                half_life_days=args.half_life_days,
                block_size=args.block_size,
            ).fit(history)

            fit_seconds = (
                perf_counter() - fit_start
            )

            # 7. 统计交互矩阵信息
            R = model.interaction_matrix

            n_users, n_items = R.shape

            interaction_density = (
                R.nnz / (n_users * n_items)
            )

            # 8. 统计相似度矩阵信息
            S = model.similarity_matrix

            similarity_density = (
                S.nnz / (n_items * n_items)
            )

            neighbor_counts = np.diff(
                S.indptr
            )

            avg_neighbors = float(
                neighbor_counts.mean()
            )

            max_neighbors = int(
                neighbor_counts.max()
            )

            num_isolated_items = int(
                (neighbor_counts == 0).sum()
            )

            similarity_memory_bytes = (
                S.data.nbytes
                + S.indices.nbytes
                + S.indptr.nbytes
            )

            similarity_memory_mb = (
                similarity_memory_bytes
                / 1024 ** 2
            )

            print(f"用户数量: {n_users}")
            print(f"电影数量: {n_items}")
            print(f"正反馈数量: {R.nnz}")

            print(
                f"交互矩阵稀疏度: "
                f"{1 - interaction_density:.4%}"
            )

            print(
                f"相似度矩阵稀疏度: "
                f"{1 - similarity_density:.4%}"
            )

            print(
                f"平均相似邻居数量: "
                f"{avg_neighbors:.2f}"
            )

            print(
                f"最大相似邻居数量: "
                f"{max_neighbors}"
            )

            print(
                f"无相似邻居电影数量: "
                f"{num_isolated_items}"
            )

            print(
                f"相似度矩阵内存: "
                f"{similarity_memory_mb:.2f} MiB"
            )

            print(
                f"模型训练耗时: "
                f"{fit_seconds:.4f}s"
            )

            # 9. 批量召回
            recall_start = perf_counter()

            predictions = model.recommend_batch(
                user_ids=user_ids,
                k=max(ks),
            )

            recall_seconds = (
                perf_counter() - recall_start
            )

            avg_recall_ms = (
                recall_seconds
                / len(user_ids)
                * 1000
                if user_ids
                else 0.0
            )

            print(
                f"批量召回耗时: "
                f"{recall_seconds:.4f}s"
            )

            print(
                f"平均单用户召回耗时: "
                f"{avg_recall_ms:.4f}ms"
            )

            # 10. 统一离线评估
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

            # 11. 创建实验输出目录
            output_dir = (
                args.output_dir
                / experiment_name
            )

            output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            # 12. 保存召回结果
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

            # 13. 构建实验报告
            report = {
                "model": "ItemCFRecall",
                "stage": "val",
                "similarity": similarity_mode,
                "use_iuf": use_iuf,
                "similarity_top_k": similarity_top_k,
                "use_hot_fallback": use_hot_fallback,
                "hot_strategy": "time_decay",
                "half_life_days": args.half_life_days,
                "block_size": args.block_size,

                "history_size": len(history),

                "history_end_timestamp": int(
                    history["timestamp"].max()
                ),

                "target_start_timestamp": int(
                    target["timestamp"].min()
                ),

                "catalog_policy": "history_observed",
                "aggregation": "macro",

                "num_users": n_users,
                "num_movies": n_items,

                "interaction_matrix_nnz": int(
                    R.nnz
                ),

                "interaction_matrix_sparsity": float(
                    1 - interaction_density
                ),

                "similarity_matrix_nnz": int(
                    S.nnz
                ),

                "similarity_matrix_sparsity": float(
                    1 - similarity_density
                ),

                "avg_neighbors": avg_neighbors,

                "max_neighbors": max_neighbors,

                "num_isolated_items": (
                    num_isolated_items
                ),

                "similarity_memory_mb": float(
                    similarity_memory_mb
                ),

                "fit_seconds": float(
                    fit_seconds
                ),

                "recall_seconds": float(
                    recall_seconds
                ),

                "avg_recall_ms": float(
                    avg_recall_ms
                ),

                "results": results,
            }

            # 14. 保存实验指标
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

    # 15. 保存实验汇总
    top_k_name = "_".join(
        map(str, similarity_top_ks)
    )

    summary_path = (
        args.output_dir
        / (
            f"val_{args.similarity}_"
            f"{fallback_name}_"
            f"top{top_k_name}_metrics.json"
        )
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

    print(
        f"\n实验报告已保存至: "
        f"{summary_path}"
    )


if __name__ == "__main__":
    main()