"""Step 10：Warm/Cold 分组评估与热门兜底消融实验。"""

import argparse
import csv
import hashlib
import json
import platform
import subprocess

from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from genrec.data import (
    PROJECT_ROOT,
    load_movies,
    load_processed_data,
)

from genrec.evaluation import build_evaluation_data
from genrec.grouped_evaluation import evaluate_groups_at_k

from genrec.recall.hot import HotRecall
from genrec.recall.tfidf import TfidfRecall
from genrec.recall.itemcf import ItemCFRecall
from genrec.recall.usercf import UserCFRecall


def get_configs(
    sensitivity: bool = False,
) -> list[tuple]:

    """构建全部实验配置。"""

    # 1. 热门召回基线
    configs = [
        (
            "hot",
            HotRecall,
            {
                "strategy": "time_decay",
                "half_life_days": 30,
            },
        )
    ]

    # 2. 三种个性化召回算法的基础参数
    for name, cls, params in (

        (
            "tfidf",
            TfidfRecall,
            {
                "text_mode": "title_genres",
            },
        ),

        (
            "itemcf",
            ItemCFRecall,
            {
                "similarity_top_k": 50,
                "use_iuf": True,
                "block_size": 256,
            },
        ),

        (
            "usercf",
            UserCFRecall,
            {
                "similarity_top_k": 100,
                "use_iif": True,
                "block_size": 256,
            },
        ),
    ):

        # 分别生成关闭和开启热门兜底的配置
        for fallback in (False, True):

            configs.append((
                f"{name}_{'hot' if fallback else 'pure'}",

                cls,

                {
                    **params,
                    "half_life_days": 30,
                    "use_hot_fallback": fallback,
                },
            ))

    # 3. 可选的邻居数敏感度实验
    if sensitivity:

        configs.extend([

            (
                "itemcf_pure_top100",
                ItemCFRecall,
                {
                    "similarity_top_k": 100,
                    "use_iuf": True,
                    "block_size": 256,
                    "half_life_days": 30,
                    "use_hot_fallback": False,
                },
            ),

            (
                "usercf_pure_top50",
                UserCFRecall,
                {
                    "similarity_top_k": 50,
                    "use_iif": True,
                    "block_size": 256,
                    "half_life_days": 30,
                    "use_hot_fallback": False,
                },
            ),
        ])

    return configs


def git_info(*args):

    """获取当前 Git 仓库信息。"""

    try:

        return subprocess.check_output(
            ["git", *args],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    except (
        OSError,
        subprocess.CalledProcessError,
    ):

        return None


def sha256(path):

    """计算文件 SHA256 哈希值。"""

    with path.open("rb") as stream:

        return hashlib.file_digest(
            stream,
            "sha256",
        ).hexdigest()


def main():

    # 4. 命令行参数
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
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--sensitivity",
        action="store_true",
    )

    args = parser.parse_args()

    # 5. 参数校验
    if any(k <= 0 for k in args.ks):

        parser.error(
            "All K values must be positive"
        )

    ks = sorted(set(args.ks))

    output = PROJECT_ROOT / args.output_dir

    if output.exists():

        parser.error(
            "Output directory already exists; "
            "choose a new path"
        )

    output.mkdir(parents=True)

    # 6. 加载数据
    train, val, _ = load_processed_data()

    movies = load_movies()

    # 7. 构建统一评估数据
    truth, seen, catalog = build_evaluation_data(
        train,
        val,
    )

    users = sorted(truth)

    valid = [
        u
        for u in users
        if truth[u]
    ]

    # 8. 统计有历史交互但无正反馈的用户
    positives = set(
        train.loc[
            train["is_positive"] == 1,
            "user_id",
        ]
    )

    warm_no_positive = [
        u
        for u in valid
        if seen.get(u)
        and u not in positives
    ]

    # 9. 保存实验环境及数据版本
    metadata = {
        "stage": "val",

        "history": "train",

        "ks": ks,

        "python": platform.python_version(),

        "platform": platform.platform(),

        "machine": platform.machine(),

        "processor": platform.processor(),

        "dependencies": {
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
            )
        },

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
                "genrec/grouped_evaluation.py",
                "scripts/run_grouped_recall.py",
            )
        },

        "train_rows": len(train),

        "val_rows": len(val),

        "history_max_timestamp": int(
            train.timestamp.max()
        ),

        "target_min_timestamp": int(
            val.timestamp.min()
        ),

        "candidate_rule": (
            "movies with any historical interaction"
        ),

        "valid_users": len(valid),

        "warm_no_positive_users": len(
            warm_no_positive
        ),

        "random_seed": None,
    }

    # 10. 初始化结果容器
    reports = {}

    rows = []

    predictions = {}

    # 11. 遍历全部实验配置
    for name, cls, config in get_configs(
        args.sensitivity
    ):

        print(
            f"Fitting {name}...",
            flush=True,
        )

        model = cls(**config)

        # 12. 模型训练
        start = perf_counter()

        if cls is TfidfRecall:

            model.fit(train, movies)

        else:

            model.fit(train)

        fit_seconds = (
            perf_counter() - start
        )

        # 13. 批量召回
        start = perf_counter()

        recs = model.recommend_batch(
            users,
            k=max(ks),
        )

        recall_seconds = (
            perf_counter() - start
        )

        predictions[name] = recs

        groups_by_k = {}

        # 14. 分别计算不同 K 下的分组指标
        for k in ks:

            groups = evaluate_groups_at_k(
                recs,
                truth,
                seen,
                catalog,
                k,
            )

            groups_by_k[str(k)] = groups

            for group, metrics in groups.items():

                rows.append({
                    "model": name,
                    "group": group,
                    **metrics,
                })

        # 15. 保存当前模型实验信息
        reports[name] = {
            "config": config,

            "fit_seconds": fit_seconds,

            "recall_seconds": recall_seconds,

            "results": groups_by_k,
        }

        # 保存实际推荐结果
        (
            output / f"{name}_predictions.json"
        ).write_text(
            json.dumps(recs),
            encoding="utf-8",
        )

        del model

    # 16. 热门兜底消融分析
    ablation = {}

    for name in (
        "tfidf",
        "itemcf",
        "usercf",
    ):

        pure = predictions[f"{name}_pure"]

        filled = predictions[f"{name}_hot"]

        details = {}

        for k in ks:

            # 验证热门兜底没有改变原有推荐顺序
            for u in users:

                prefix = pure[u][:k]

                if filled[u][:len(prefix)] != prefix:

                    raise AssertionError(
                        f"{name}: fallback altered "
                        f"pure prefix for user {u}"
                    )

            # 对不同用户分组进行新增命中分析
            for group in (
                "overall",
                "warm",
                "cold",
            ):

                cohort = [
                    u
                    for u in valid

                    if group == "overall"

                    or (
                        bool(seen.get(u))
                        == (group == "warm")
                    )
                ]

                # 热门兜底新增的推荐电影
                added = {
                    u: filled[u][:k][
                        len(pure[u][:k]):
                    ]

                    for u in cohort
                }

                # 新增推荐中命中真实正反馈的电影
                hits = {
                    u: sorted(
                        set(items) & truth[u]
                    )

                    for u, items in added.items()
                }

                details[f"{k}/{group}"] = {

                    "users_with_added_items": sum(
                        bool(items)
                        for items in added.values()
                    ),

                    "users_with_added_hits": sum(
                        bool(items)
                        for items in hits.values()
                    ),

                    "added_hits": sum(
                        map(len, hits.values())
                    ),

                    "examples": [
                        {
                            "user_id": u,

                            "pure_count": len(
                                pure[u][:k]
                            ),

                            "added_hits": hits[u],
                        }

                        for u in cohort
                        if hits[u]

                    ][:3],
                }

        ablation[name] = details

    # 17. 保存 CSV 实验结果
    with (
        output / "metrics.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()

        writer.writerows(rows)

    # 18. 保存 JSON 完整实验报告
    report = {
        "metadata": metadata,
        "models": reports,
        "ablation": ablation,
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