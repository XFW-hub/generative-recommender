"""Step 12: Implicit ALS 离线召回实验。"""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from threadpoolctl import threadpool_limits

from genrec.data import PROJECT_ROOT, load_processed_data
from genrec.evaluation import build_evaluation_data
from genrec.grouped_evaluation import evaluate_groups_at_k
from genrec.recall.hot import HotRecall
from genrec.recall.mf import MatrixFactorizationRecall
from scripts.run_grouped_recall import git_info, sha256


def plot_training_curves(training, output, monitor_k):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for d, info in training.items():
        records = info["training_history"]
        epochs = [r["epoch"] for r in records]
        axes[0].plot(epochs, [r["train_loss"] for r in records], label=f"d={d}")
        if "val_recall" in records[0]:
            for ax, metric in zip(axes[1:], ("val_recall", "val_ndcg")):
                ax.plot(epochs, [r[metric] for r in records], label=f"d={d}")
                best = records[info["best_epoch"] - 1]
                ax.scatter(best["epoch"], best[metric], zorder=3)
    for ax, title in zip(axes, ("Train loss", f"Warm Recall@{monitor_k}",
                                f"Warm NDCG@{monitor_k}")):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        if ax.lines:
            ax.legend()
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", nargs="+", type=int, default=[16, 32, 64])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--monitor-k", type=int, default=100)
    parser.add_argument("--fixed-epochs", action="store_true",
                        help="不使用验证集选轮，保留原固定轮数实验")
    parser.add_argument("--alpha", type=float, default=20.0)
    parser.add_argument("--reg", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ks", nargs="+", type=int, default=[10, 50, 100, 200])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if min(args.factors) <= 0 or min(args.ks) <= 0 or args.monitor_k <= 0:
        parser.error("factors, ks and monitor-k must be positive")
    factors = sorted(set(args.factors))
    ks = sorted(set(args.ks))
    output = PROJECT_ROOT / args.output_dir
    if output.exists():
        parser.error("Choose a new output directory")
    output.mkdir(parents=True)

    train, val, _ = load_processed_data()
    truth, seen, catalog = build_evaluation_data(train, val)
    users = sorted(truth)
    predictions = {}
    training = {}

    hot = HotRecall(strategy="time_decay", half_life_days=30).fit(train)
    predictions["hot"] = hot.recommend_batch(users, k=max(ks))

    for d in factors:
        print(f"Training MF: factors={d}", flush=True)
        config = {
            "factors": d, "epochs": args.epochs, "alpha": args.alpha,
            "reg": args.reg, "random_state": args.seed,
            "use_hot_fallback": True, "half_life_days": 30.0,
            "patience": args.patience, "min_delta": args.min_delta,
            "monitor_k": args.monitor_k,
        }
        start = perf_counter()
        model = MatrixFactorizationRecall(**config).fit(
            train, validation=None if args.fixed_epochs else val
        )
        training[str(d)] = {
            "config": config,
            "fit_seconds": perf_counter() - start,
            "loss_history": model.loss_history,
            "training_history": model.training_history,
            "best_epoch": model.best_epoch,
            "best_val_recall": model.best_val_recall,
            "epochs_trained": model.epochs_trained,
            "stop_reason": model.stop_reason,
            "user_factors_shape": list(model.user_factors.shape),
            "item_factors_shape": list(model.item_factors.shape),
        }
        for record in model.training_history:
            message = f"Epoch={record['epoch']:02d} TrainLoss={record['train_loss']:.2f}"
            if "val_recall" in record:
                message += (
                    f" ValRecall={record['val_recall']:.4f}"
                    f" ValNDCG={record['val_ndcg']:.4f}"
                    f" patience_count={record['patience_counter']}"
                )
            print(message, flush=True)
        print(f"best_epoch={model.best_epoch}, "
              f"epochs_trained={model.epochs_trained}, "
              f"stop_reason={model.stop_reason}", flush=True)

        with threadpool_limits(limits=1, user_api="blas"):
            start = perf_counter()
            pure = {u: model.recommend_pure(u, max(ks)) for u in users}
            training[str(d)]["pure_recall_seconds"] = perf_counter() - start
            start = perf_counter()
            filled = model.recommend_batch(users, k=max(ks))
            training[str(d)]["hot_recall_seconds"] = perf_counter() - start

        for u in users:
            assert filled[u][:len(pure[u])] == pure[u]

        predictions[f"mf_{d}_pure"] = pure
        predictions[f"mf_{d}_hot"] = filled
        del model

    rows = []
    for name, recs in predictions.items():
        for k in ks:
            groups = evaluate_groups_at_k(recs, truth, seen, catalog, k)
            for group, metrics in groups.items():
                rows.append({"model": name, "group": group, **metrics})
                if k == 100 and group == "overall":
                    print(
                        f"{name:16s} Recall={metrics['recall']:.4f} "
                        f"NDCG={metrics['ndcg']:.4f} MRR={metrics['mrr']:.4f} "
                        f"Coverage={metrics['coverage']:.4f}"
                    )
        (output / f"{name}_predictions.json").write_text(
            json.dumps(recs), encoding="utf-8"
        )

    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    history_rows = [
        {"factors": int(d), **record}
        for d, info in training.items()
        for record in info["training_history"]
    ]
    with (output / "training_history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history_rows[0]))
        writer.writeheader()
        writer.writerows(history_rows)

    plot_training_curves(training, output, args.monitor_k)

    report = {
        "stage": "val", "history": "train", "ks": ks, "training": training,
        "selection": "fixed_epochs" if args.fixed_epochs else "warm_pure_recall",
        "monitor_k": args.monitor_k,
        "git_commit": git_info("rev-parse", "HEAD"),
        "git_status": git_info("status", "--short"),
        "sha256": {
            name: sha256(PROJECT_ROOT / name)
            for name in ("data/processed/train.csv", "data/processed/val.csv",
                         "genrec/recall/mf.py", "scripts/run_mf.py")
        },
        "results": rows,
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
