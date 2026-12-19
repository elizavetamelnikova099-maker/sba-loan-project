from io import BytesIO

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from botocore.exceptions import ClientError

from cleaning import clean_sba_data
from common import get_bucket, get_logger, get_s3_client
from task_1 import load_parquet, save_parquet

logger = get_logger("task_3")

SOURCE_KEY = "task_2/enriched.parquet"
BUCKET_SOURCES = [
    ("Term", "term_bucket"),
    ("NoEmp", "emp_bucket"),
    ("DisbursementGross_num", "disbursement_bucket"),
    ("GrAppv_num", "approved_amount_bucket"),
]
CATEGORICAL_COLS = ["RevLineCr", "LowDoc", "UrbanRural", "NewExist", "State"]


def save_png(fig: plt.Figure, key: str) -> None:
    """Функция сохранения графика в MinIO"""
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    get_s3_client().put_object(
        Bucket=get_bucket(), Key=key, Body=buffer.getvalue(), ContentType="image/png"
    )
    logger.info("Saved %s to MinIO", key)


def add_default_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Таргет и производные флаги из MIS_Status"""
    df = df.copy()
    n_no_status = int(df["MIS_Status"].isna().sum())
    if n_no_status:
        logger.info("Удалено строк без MIS_Status: %d", n_no_status)
        df = df.dropna(subset=["MIS_Status"])

    df["is_default"] = (df["MIS_Status"] == "CHGOFF").astype("int8")
    logger.info("Добавлен доп признак is_default")
    df["is_charged_off"] = (df["MIS_Status"] == "CHGOFF").astype("int8")
    logger.info("Добавлен доп признак is_charged_off")
    df["is_paid_off"] = (df["MIS_Status"] == "P I F").astype("int8")
    logger.info("Добавлен доп признак is_paid_off")
    df["is_active"] = ((df["MIS_Status"] != "P I F") & (df["MIS_Status"] != "CHGOFF")).astype("int8")
    logger.info("Добавлен доп признак is_active")
    return df


def add_buckets(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Квантильные бакеты по числовым признакам"""
    bucket_cols = []
    for source_col, bucket_col in BUCKET_SOURCES:
        quantiles = df[source_col].quantile([0, 0.2, 0.4, 0.6, 0.8, 1]).tolist()
        df[bucket_col] = pd.qcut(df[source_col], q=5, labels=False, duplicates="drop").astype("int8")
        bucket_cols.append(bucket_col)
        logger.info("Бакеты %s (квантили %s): %s", bucket_col, quantiles, df[bucket_col].value_counts().sort_index().to_dict())
    return df, bucket_cols


def analyze_default_rates(df: pd.DataFrame, bucket_cols: list[str]) -> pd.DataFrame:
    """Доля дефолта по бакетам и категориальным признакам"""
    default_rates = []
    for col in bucket_cols + CATEGORICAL_COLS:
        rates = (
            df.groupby(col)["is_default"]
            .agg(default_rate="mean", count="count")
            .reset_index()
            .rename(columns={col: "group"})
            .assign(feature=col)
        )
        # group смешивает коды бакетов (int) и строковые категории — в строку
        rates["group"] = rates["group"].astype(str)
        logger.info("Доля дефолта по %s:\n%s", col, rates.to_string(index=False))
        default_rates.append(rates)
    return pd.concat(default_rates, ignore_index=True)


def plot_bucket_default_rates(df: pd.DataFrame, bucket_cols: list[str]) -> None:
    """Heatmap (barplot) доли дефолта по бакетам"""
    fig, axes = plt.subplots(1, len(bucket_cols), figsize=(5 * len(bucket_cols), 4))
    for ax, bucket_col in zip(np.atleast_1d(axes), bucket_cols):
        rates = (
            df.groupby(bucket_col)["is_default"]
            .mean()
            .reindex(range(int(df[bucket_col].max()) + 1))
        )
        sns.barplot(x=rates.index, y=rates.values, ax=ax, color="steelblue")
        ax.set_title(f"Доля дефолта по {bucket_col}")
        ax.set_xlabel("bucket")
        ax.set_ylabel("default rate")
        ax.axhline(df["is_default"].mean(), color="red", linestyle="--", linewidth=1)
    fig.tight_layout()
    save_png(fig, "task_3/default_rates_by_buckets.png")


def analyze_correlations(df: pd.DataFrame, bucket_cols: list[str]) -> pd.DataFrame:
    """Корреляции числовых признаков, бакеты исключаем (см. долю дефолта по ним)"""
    corr = df.corr(numeric_only=True).drop(index=bucket_cols, columns=bucket_cols)
    logger.info("Корреляция с is_default:\n%s",
                corr["is_default"].drop("is_default").sort_values(ascending=False).to_string())
    mask = np.abs(corr) < 0.5
    strong = corr.mask(np.triu(np.ones_like(corr, dtype=bool)) | mask).stack()
    logger.info("Сильные пары:\n%s", strong.sort_values(key=abs, ascending=False).to_string())
    return corr


def plot_correlations_heatmap(corr: pd.DataFrame) -> None:
    """Heatmap корреляций с маской слабых связей (паттерн из лекции)"""
    heatmap_mask = np.triu(np.ones_like(corr, dtype=bool)) | (np.abs(corr) < 0.5)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr,
        mask=heatmap_mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        ax=ax,
    )
    ax.set_title("Сильные корреляции (|r| >= 0.5)")
    save_png(fig, "task_3/correlations_heatmap.png")


def run() -> None:
    s3 = get_s3_client()
    try:
        s3.head_object(Bucket=get_bucket(), Key=SOURCE_KEY)
    except ClientError as e:
        raise FileNotFoundError(
            f"{SOURCE_KEY} не найден в MinIO — сначала выполните task_2"
        ) from e

    df = load_parquet(SOURCE_KEY)
    logger.info("Loaded %s: %d rows, %d columns", SOURCE_KEY, *df.shape)

    df = add_default_flags(df)
    df, bucket_cols = add_buckets(df)

    logger.info(
        "Доля дефолта: %.4f, доля погашенных: %.4f",
        df["is_default"].mean(),
        df["is_paid_off"].mean(),
    )
    logger.info("Пропуски по колонкам:\n%s", df.isnull().sum().to_string())

    trends_year = (
        df.groupby("ApprovalFY_num")["is_default"]
        .agg(["mean", "count"]).reset_index()
    )
    trends_sector = (
        df.groupby("NAICS")["is_default"]
        .agg(["mean", "count"]).reset_index()
    )
    logger.info("Дефолт тренд по годам:\n%s", trends_year.to_string())
    logger.info("Дефолт тренд по секторам:\n%s", trends_sector.to_string())
    save_parquet(trends_year, "task_3/trends_year.parquet")
    save_parquet(trends_sector, "task_3/trends_sector.parquet")

    default_rates_df = analyze_default_rates(df, bucket_cols)
    save_parquet(default_rates_df, "task_3/default_rates.parquet")
    logger.info("Saved task_3/default_rates.parquet to MinIO")
    plot_bucket_default_rates(df, bucket_cols)

    corr = analyze_correlations(df, bucket_cols)
    corr_out = corr.reset_index().rename(columns={"index": "feature"})
    save_parquet(corr_out, "task_3/correlations.parquet")
    logger.info("Saved task_3/correlations.parquet to MinIO")
    plot_correlations_heatmap(corr)

    clean_df = clean_sba_data(df)
    save_parquet(clean_df, "task_3/clean.parquet")
    logger.info("Saved task_3/clean.parquet to MinIO")


if __name__ == "__main__":
    run()
