"""Признаки одного показа и его соседей в выдаче."""

import math
import re
from collections import Counter
from functools import lru_cache
from itertools import chain, groupby

import polars as pl
from rapidfuzz import fuzz
from snowballstemmer import stemmer

STEMMER = stemmer("russian")
TOKEN = re.compile(r"[а-яa-z]+|\d+")
SEARCH = "search_id"


@lru_cache(maxsize=100_000)
def stem(word):
    return STEMMER.stemWord(word) if "а" <= word[0] <= "я" else word


def words(text):
    # У «RTX3090» и «rtx 3090» должен получиться один набор слов.
    return [stem(w) for w in TOKEN.findall((text or "").casefold().replace("ё", "е"))]


def trigrams(text):
    text = f" {text} "
    return set(zip(text, text[1:], text[2:]))


def compare_titles(query, titles):
    query_words = words(query)
    terms = set(query_words)
    digits = {w for w in terms if w.isdigit()}
    query_text = " ".join(query_words)
    query_grams = trigrams(query_text)
    length = sum(map(len, terms))

    tokens = [words(title) for title in titles]
    word_sets = [set(row) for row in tokens]
    counts = Counter(chain.from_iterable(word_sets))
    n = len(titles)
    # В выдаче по «iphone 13 mini» слово mini может быть куда полезнее, чем iphone.
    idf = {w: math.log((n + 1) / (counts[w] + 0.5)) for w in terms}
    total_idf = math.fsum(idf.values()) or 1

    for title, row, unique in zip(titles, tokens, word_sets):
        text = " ".join(row)
        grams = trigrams(text)
        common = terms & unique
        extra = unique - terms
        closest = [max((fuzz.ratio(w, u) for u in unique), default=0) for w in terms]
        yield {
            "query_words": len(query_words),
            "title_words": len(row),
            "title_chars": len(title or ""),
            "coverage": len(common) / max(len(terms), 1),
            "precision": len(common) / max(len(unique), 1),
            "length_coverage": sum(map(len, common)) / max(length, 1),
            "digits": len(common & digits) / len(digits) if digits else None,
            "idf_match": math.fsum(idf[w] for w in common) / total_idf,
            "partial": fuzz.partial_ratio(query_text, text),
            "token_sort": fuzz.token_sort_ratio(query_text, text),
            "closest": math.fsum(closest) / max(len(terms), 1),
            "trigram": len(query_grams & grams) / math.sqrt(max(len(grams) * len(query_grams), 1)),
            "typical": sum(counts[w] for w in unique) / (n * math.sqrt(max(len(unique), 1))),
            "extra_freq": sum(counts[w] for w in extra) / (n * max(len(extra), 1)),
        }


def text_features(frame):
    rows = frame.select(SEARCH, "query", "title").iter_rows()
    for _, group in groupby(rows, key=lambda row: row[0]):
        items = list(group)
        yield from compare_titles(items[0][1], [row[2] for row in items])


def make_features(frame):
    """На входе полные выдачи, отсортированные по search_id и item_id."""
    text = pl.DataFrame(text_features(frame), schema_overrides={"digits": pl.Float64})
    pctr = pl.col("pctr")
    views = pl.col("user_logcat_views_7d")
    hours = pl.col("user_logcat_hours_since_view")
    size = pl.len().over(SEARCH)
    frame = frame.hstack(text).with_columns(
        pl.col("price").log1p().alias("log_price"),
        pl.col("item_age_days").log1p().alias("log_age"),
        pl.col("price_vs_user_logcat_median_7d").abs().alias("budget_gap"),
        pl.col("title").str.to_lowercase().str.strip_chars().alias("title_key"),
    )
    price = pl.col("log_price")
    median = price.median().over(SEARCH)
    features = [
        pl.col("pctr", "price", "item_age_days", "category"),
        pl.col("user_views_7d", "user_item_views_7d", "user_item_hours_since_view"),
        views,
        hours,
        pl.col("user_logcat_view_share_7d", "user_logcat_median_view_price_7d"),
        pl.col("price_vs_user_logcat_median_7d", "budget_gap"),
        pl.col(text.columns),
        size.alias("size"),
        (pl.len().over(SEARCH, "title_key") / size).alias("title_share"),
        pl.len().over(SEARCH, "price").alias("same_price"),
        pl.len().over(SEARCH, views).alias("same_view_count"),
        (hours - hours.min().over(SEARCH)).alias("hours_from_latest"),
        median.alias("median_price"),
        (price - median).alias("price_gap"),
        (price - median).abs().alias("abs_price_gap"),
        pl.col("item_age_days").rank("min").over(SEARCH).alias("freshness"),
        pctr.mean().over(SEARCH).alias("mean_pctr"),
        pctr.std().over(SEARCH).alias("std_pctr"),
        (pctr / pctr.max().over(SEARCH).clip(1e-6)).alias("pctr_to_best"),
        (pctr / pctr.mean().over(SEARCH).clip(1e-6)).alias("relative_pctr"),
        pctr.rank("min", descending=True).over(SEARCH).alias("pctr_position"),
        (pctr / pctr.mean().over(SEARCH, views).clip(1e-6)).alias("pctr_by_views"),
        pctr.rank("min", descending=True).over(SEARCH, views).alias("position_by_views"),
        (pctr / pctr.mean().over(SEARCH, "coverage").clip(1e-6)).alias("pctr_by_match"),
    ]
    for name in [
        "pctr", "price", "item_age_days", "budget_gap", "user_logcat_views_7d",
        "coverage", "precision", "length_coverage", "digits", "title_chars",
        "partial", "token_sort", "typical", "trigram", "closest", "idf_match",
    ]:
        rank = pl.col(name).rank("average").over(SEARCH)
        features.append((rank / size).alias(f"rank_{name}"))

    for name in ["log_price", "log_age", "pctr", "budget_gap"]:
        col = pl.col(name)
        diff = col - col.mean().over(SEARCH)
        features.append(diff.alias(f"diff_{name}"))
        if name != "budget_gap":
            features.append((diff / col.std().over(SEARCH).clip(1e-4)).alias(f"z_{name}"))

    # У аксессуаров и самих телефонов разные цены. Берём ещё одну медиану
    # среди кандидатов, которые сильнее всего похожи на запрос.
    for name in ["trigram", "pctr"]:
        col = pl.col(name)
        reference = price.filter(col >= col.quantile(0.8)).median().over(SEARCH)
        features.append((price - reference).alias(f"price_vs_{name}"))
        features.append((price - reference).abs().alias(f"abs_gap_{name}"))

    return frame.select(features).cast(pl.Float32)
