"""Запуск: python solve.py "/путь/к/данным" --output-dir result"""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
import polars as pl

from features import SEARCH, make_features

KEYS = [SEARCH, "item_id"]


def read_data(folder, name):
    frame = pl.read_csv(
        folder / f"{name}.csv.gz",
        schema_overrides={"search_id": pl.String, "item_id": pl.String, "price": pl.Float64},
        infer_schema_length=10_000,
    )
    # При равных score проверяющая система выбирает меньший item_id.
    return frame.sort(KEYS)


def discounted_gain(order_by):
    position = pl.col(order_by).rank("ordinal", descending=True).over(SEARCH)
    return pl.when(position <= 10).then(pl.col("target") / (position + 1).log(2)).otherwise(0)


def with_labels(frame):
    # Контакт уже весит 3. Формула 2**target - 1 дала бы ему лишние четыре балла.
    ideal = frame.with_columns(discounted_gain("target").alias("best_gain"))
    ideal = ideal.with_columns(pl.col("best_gain").sum().over(SEARCH).alias("idcg"))
    return ideal.filter(pl.col("idcg") > 0).with_columns(
        (pl.col("target") / pl.col("idcg")).alias("label")
    ).drop("best_gain")


def ndcg(frame, scores):
    ranked = frame.with_columns(pl.Series("score", scores))
    gains = ranked.with_columns(discounted_gain("score").alias("gain"))
    return gains.group_by(SEARCH).agg(
        (pl.col("gain").sum() / pl.col("idcg").first()).alias("ndcg")
    )["ndcg"].mean()


def query_softmax(sizes, labels):
    """Градиент и диагональ гессиана для кросс-энтропии внутри выдачи."""
    starts = np.r_[0, sizes.cumsum()[:-1]]
    total = np.repeat(np.add.reduceat(labels, starts), sizes)

    def objective(scores, _dataset):
        # У каждой выдачи свой знаменатель. Один softmax на весь батч здесь всё испортит.
        best = np.maximum.reduceat(scores, starts)
        exp = np.exp(scores - np.repeat(best, sizes))
        prob = exp / np.repeat(np.add.reduceat(exp, starts), sizes)
        return total * prob - labels, total * prob * (1 - prob)

    return objective


def predict(train, candidates, features, threads):
    sizes = train.group_by(SEARCH, maintain_order=True).len()["len"].to_numpy().astype(int)
    labels = train["label"].to_numpy()
    data = lgb.Dataset(
        train.select(features).to_numpy(), label=labels,
        feature_name=features, categorical_feature=["category"],
    )
    params = {
        "objective": query_softmax(sizes, labels),
        "learning_rate": 0.07,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.82,
        "lambda_l2": 2.0,
        "max_bin": 127,
        "num_threads": threads,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    matrix = candidates.select(features).to_numpy()
    scores = []
    # У более глубоких деревьев качество на отложенных днях раньше выходит на плато.
    for leaves, rounds, seed in [(10, 180, 42), (15, 140, 13), (23, 100, 91)]:
        model = lgb.train(dict(params, num_leaves=leaves, seed=seed), data, rounds)
        scores.append(model.predict(matrix, num_threads=threads))
    return np.mean(scores, axis=0)


def validate(train, features, day, threads):
    earlier = train.filter(pl.col("day") < day)
    valid = train.filter(pl.col("day") >= day)
    if earlier.is_empty() or valid.is_empty():
        raise ValueError("Для проверки нужны выдачи с действиями по обе стороны границы.")
    scores = predict(earlier, valid, features, threads)
    print(f"NDCG@10 по pctr: {ndcg(valid, valid['pctr'].to_numpy()):.8f}")
    print(f"NDCG@10 модели: {ndcg(valid, scores):.8f}")
    for current in sorted(valid["day"].unique()):
        mask = valid["day"] == current
        value = ndcg(valid.filter(mask), scores[mask.to_numpy()])
        print(f"День {current}: {value:.8f}")


def save_predictions(data_dir, output_dir, test, scores):
    template = pl.read_csv(
        data_dir / "sample_submission.csv", columns=KEYS, schema_overrides=dict.fromkeys(KEYS, pl.String)
    )
    predictions = test.select(KEYS).with_columns(pl.Series("score", scores))
    result = template.join(predictions, on=KEYS, how="left", validate="1:1", maintain_order="left")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Упаковщик открывает файл в режиме «x». Для повторного запуска нужен новый путь.
    with TemporaryDirectory(dir=output_dir) as tmp:
        csv = Path(tmp) / "submission.csv"
        packed = Path(tmp) / "submission-top10.txt"
        result.write_csv(csv)
        subprocess.run([
            sys.executable, str(data_dir / "pack_submission.py"), str(csv),
            "--candidates", str(data_dir / "test.csv.gz"), "--output", str(packed),
        ], check=True)
        csv.replace(output_dir / csv.name)
        packed.replace(output_dir / packed.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("result"))
    parser.add_argument("--validation-from-day", type=int, default=3)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    raw = with_labels(read_data(args.data_dir, "train"))
    print(f"В обучении {raw[SEARCH].n_unique()} выдач с действиями.")
    features = make_features(raw)
    names = features.columns
    train = raw.select(SEARCH, "day", "target", "idcg", "label").hstack(features)
    del raw, features
    validate(train, names, args.validation_from_day, args.threads)

    test = read_data(args.data_dir, "test")
    print(f"Прогноз для {len(test)} пар.")
    scores = predict(train, make_features(test), names, args.threads)
    save_predictions(args.data_dir, args.output_dir, test, scores)


if __name__ == "__main__":
    main()
