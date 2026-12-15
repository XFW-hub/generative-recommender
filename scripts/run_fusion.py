"""Step 11：固定候选预算下比较单路召回与多路融合。"""

import argparse
import csv
import json

from pathlib import Path
from statistics import fmean
from time import perf_counter

from genrec.data import (
    PROJECT_ROOT,
    load_movies,
    load_processed_data,
)

from genrec.evaluation import (
    build_evaluation_data,
)

from genrec.grouped_evaluation import (
    evaluate_groups_at_k,
)

from genrec.recall.fusion import (
    build_rank_index,
    fuse_candidates,
)

from genrec.recall.tfidf import TfidfRecall

from scripts.run_grouped_recall import (
    get_configs,
    git_info,
    sha256,
)


# 固定参与融合的四条召回通道
CHANNELS = (
    "hot",
    "tfidf_pure",
    "itemcf_pure",
    "usercf_pure",
)


def union_diagnostics(
    unions,
    truth,
    seen,
    k,
):

    """统计候选并集召回率与固定预算下的理论 Recall 上限。"""

    result = {}

    for group in (
        "overall",
        "warm",
        "cold",
    ):

        users = [
            u
            for u, items in truth.items()

            if items

            and (
                group == "overall"

                or bool(seen.get(u))
                == (group == "warm")
            )
        ]

        hits = {
            u: len(unions[u] & truth[u])

            for u in users
        }

        result[group] = {

            "num_evaluated_users": len(users),

            "avg_union_size": (
                fmean(
                    len(unions[u])
                    for u in users
                )
                if users
                else None
            ),

            "union_recall": (
                fmean(
                    hits[u] / len(truth[u])
                    for u in users
                )
                if users
                else None
            ),

            "oracle_recall_at_k": (
                fmean(
                    min(k, hits[u])
                    / len(truth[u])

                    for u in users
                )
                if users
                else None
            ),
        }

    return result


def main():

    # 1. 命令行参数
    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    parser.add_argument(
        "--ks",
        nargs="+",
        type=int,
        default=[10, 50, 100, 200],
    )

    parser.add_argument(
        "--channel-depth",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--rrf-constant",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    # 2. 参数校验
    if (
        any(k <= 0 for k in args.ks)
        or args.channel_depth < max(args.ks)
    ):

        parser.error(
            "Require 0 < K <= channel-depth"
        )

    if args.rrf_constant < 0:

        parser.error(
            "rrf-constant must be nonnegative"
        )

    ks = sorted(set(args.ks))

    output = PROJECT_ROOT / args.output_dir

    if output.exists():

        parser.error(
            "Output directory already exists; "
            "choose a new path"
        )

    output.mkdir(parents=True)

    # 3. 加载数据，复用原有评估协议
    train, val, _ = load_processed_data()

    movies = load_movies()

    truth, seen, catalog = build_evaluation_data(
        train,
        val,
    )

    users = sorted(truth)

    # 4. 初始化实验结果容器
    predictions = {}

    configs = {}

    timings = {}

    # 5. 复用 Step 10 的七组核心实验配置
    for name, cls, config in get_configs(False):

        print(
            f"Fitting {name}...",
            flush=True,
        )

        model = cls(**config)

        start = perf_counter()

        if cls is TfidfRecall:

            model.fit(train, movies)

        else:

            model.fit(train)

        fit_seconds = (
            perf_counter() - start
        )

        # 6. 每个模型召回 channel_depth 个候选
        start = perf_counter()

        predictions[name] = model.recommend_batch(
            users,
            k=args.channel_depth,
        )

        timings[name] = {

            "fit_seconds": fit_seconds,

            "recall_seconds": (
                perf_counter() - start
            ),
        }

        configs[name] = config

        del model

    # 7. 将召回结果转换为用户级多通道候选
    per_user = {
        u: {
            name: predictions[name][u]

            for name in CHANNELS
        }

        for u in users
    }

    # 8. 构建去重后的完整候选并集
    unions = {
        u: set(
            build_rank_index(lists)
        )

        for u, lists in per_user.items()
    }

    # 9. 计算候选并集召回率及理论上限
    union_stats = {
        str(k): union_diagnostics(
            unions,
            truth,
            seen,
            k,
        )

        for k in ks
    }

    # 10. 分别运行 Round Robin 和 RRF
    for method in (
        "round_robin",
        "rrf",
    ):

        start = perf_counter()

        recs = {}

        provenance = {}

        for u, lists in per_user.items():

            recs[u], provenance[u] = fuse_candidates(
                lists,
                max(ks),
                method,
                args.rrf_constant,
            )

        timings[method] = {
            "fusion_seconds": (
                perf_counter() - start
            ),
        }

        predictions[method] = recs

        # 保存融合候选的来源信息
        (
            output / f"{method}_provenance.json"
        ).write_text(
            json.dumps(provenance),
            encoding="utf-8",
        )

    # 11. 统一离线分组评估
    rows = []

    results = {}

    for name, recs in predictions.items():

        results[name] = {}

        for k in ks:

            groups = evaluate_groups_at_k(
                recs,
                truth,
                seen,
                catalog,
                k,
            )

            results[name][str(k)] = groups

            for group, metrics in groups.items():

                rows.append({
                    "model": name,
                    "group": group,
                    **metrics,
                })

        # 保存每个实验的推荐结果
        (
            output / f"{name}_predictions.json"
        ).write_text(
            json.dumps(recs),
            encoding="utf-8",
        )

    # 12. 保存 CSV 结果
    with (
        output / "metrics.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:

        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()

        writer.writerows(rows)

    # 13. 保存完整实验报告
    report = {

        "stage": "val",

        "history": "train",

        "ks": ks,

        "channel_depth": args.channel_depth,

        "rrf_constant": args.rrf_constant,

        "channels": list(CHANNELS),

        "configs": configs,

        "git_commit": git_info(
            "rev-parse",
            "HEAD",
        ),

        "git_status": git_info(
            "status",
            "--short",
        ),

        "sha256": {
            name: sha256(PROJECT_ROOT / name)

            for name in (
                "data/processed/train.csv",
                "data/processed/val.csv",
                "data/raw/ml-1m/movies.dat",
                "genrec/recall/fusion.py",
                "scripts/run_fusion.py",
            )
        },

        "timings": timings,

        "union_diagnostics": union_stats,

        "results": results,
    }

    (
        output / "report.json"
    ).write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(
        f"Saved results to {output}",
        flush=True,
    )


if __name__ == "__main__":

    main()