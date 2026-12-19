import argparse
import json
import logging
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger("model")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "sba_task3_clean.parquet"
DEFAULT_RAW = PROJECT_ROOT / "data" / "SBAnational.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "model_outputs"

RAW_NUMERIC = [
    "Term",
    "NoEmp",
    "NewExist",
    "CreateJob",
    "RetainedJob",
    "UrbanRural",
    "DisbursementGross",
    "GrAppv",
    "SBA_Appv",
]
RAW_CATEGORICAL = ["State", "RevLineCr", "LowDoc"]
RAW_MONEY_COLS = ["DisbursementGross", "GrAppv", "SBA_Appv"]

BASE_NUMERIC = [
    "Term",
    "NoEmp",
    "NewExist",
    "CreateJob",
    "RetainedJob",
    "UrbanRural",
    "DisbursementGross_num",
    "GrAppv_num",
    "SBA_Appv_num",
]
BASE_CATEGORICAL = ["State", "RevLineCr", "LowDoc"]

STAGE1_NUMERIC_EXTRA = [
    "is_franchise",
    "FY_has_suffix",
    "approval_quarter",
    "approval_month",
    "disburse_lag_days",
    "log_GrAppv",
    "log_NoEmp",
    "log_CreateJob",
    "log_RetainedJob",
    "sba_guarantee_share",
]
STAGE1_CATEGORICAL_EXTRA = [
    "naics_sector",
    "term_bucket",
    "emp_bucket",
    "loan_size_bucket",
    "BankState",
]

ENRICHMENT_NUMERIC = [
    "state_unemployment_pct",
    "state_pcpi_usd",
    "fed_funds_pct",
    "unemployment_is_estimated",
    "income_is_estimated",
    "unemployment_change_12m",
    "fed_rate_change_12m",
    "income_growth_pct",
    "unemployment_vs_us",
    "income_vs_us",
]
ENRICHMENT_CATEGORICAL = [
    "unemployment_bucket",
    "income_bucket",
    "fed_rate_bucket",
]
ENRICHMENT_COLUMNS = ENRICHMENT_NUMERIC + ENRICHMENT_CATEGORICAL
ENRICHMENT_REQUIRED = [
    "state_unemployment_pct",
    "state_pcpi_usd",
    "fed_funds_pct",
]


def available(df: pd.DataFrame, columns: list[str]) -> list[str]:
    return [c for c in columns if c in df.columns]


def prepare_features(
    df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]
) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for col in numeric_cols:
        X[col] = pd.to_numeric(df[col], errors="coerce")
    for col in categorical_cols:
        X[col] = df[col].astype("object").where(df[col].notna(), "Unknown").astype(str)
    return X


def build_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    model_type: str = "catboost",
    seed: int = 42,
) -> Pipeline:
    if model_type == "catboost":
        # паттерн из конспекта: CatBoost ест категориальные признаки нативно,
        # one-hot и скейлинг не нужны
        preprocess = ColumnTransformer([
            ("num", "passthrough", numeric_cols),
            ("cat", "passthrough", categorical_cols),
        ])
        cat_indices = list(range(len(numeric_cols), len(numeric_cols) + len(categorical_cols)))
        clf = CatBoostClassifier(
            iterations=500,
            eval_metric="AUC",
            random_seed=seed,
            verbose=0,
            cat_features=cat_indices,
        )
    else:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical_pipe = Pipeline([
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
        ])
        preprocess = ColumnTransformer([
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ])
        clf = LogisticRegression(max_iter=1000)
    return Pipeline([
        ("preprocess", preprocess),
        ("clf", clf),
    ])


def load_raw_aligned(raw_path: Path, clean_df: pd.DataFrame) -> pd.DataFrame:
    cols = ["LoanNr_ChkDgt"] + RAW_NUMERIC + RAW_CATEGORICAL
    raw = pd.read_csv(raw_path, usecols=cols, encoding="utf-8-sig", low_memory=False)
    for col in RAW_MONEY_COLS:
        raw[col] = pd.to_numeric(
            raw[col].astype(str).str.replace(r"[\$,]", "", regex=True).str.strip(),
            errors="coerce",
        )
    aligned = clean_df[["LoanNr_ChkDgt"]].merge(
        raw, on="LoanNr_ChkDgt", how="left", validate="one_to_one", sort=False
    )
    aligned.index = clean_df.index
    return aligned


def merge_enrichment(df: pd.DataFrame, enriched_path: Path) -> pd.DataFrame:
    enriched = pd.read_parquet(enriched_path)
    cols = ["LoanNr_ChkDgt"] + available(enriched, ENRICHMENT_COLUMNS)
    if len(cols) == 1:
        raise ValueError(f"В файле обогащения {enriched_path} нет колонок {ENRICHMENT_COLUMNS}")
    extra = df.merge(
        enriched[cols],
        on="LoanNr_ChkDgt",
        how="left",
        validate="one_to_one",
        suffixes=("", "_enriched"),
    )
    for col in ENRICHMENT_COLUMNS:
        extra_col = f"{col}_enriched"
        if extra_col in extra.columns:
            extra[col] = extra[extra_col]
            extra = extra.drop(columns=[extra_col])
    return extra


def save_shap_outputs(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    scenario: str,
    output_dir: Path,
    shap_sample: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    n_bg = min(100, len(X_train))
    n_explain = min(shap_sample, len(X_test))
    bg_idx = rng.choice(X_train.index, size=n_bg, replace=False)
    explain_idx = rng.choice(X_test.index, size=n_explain, replace=False)

    preprocess = pipeline.named_steps["preprocess"]
    clf = pipeline.named_steps["clf"]
    X_bg = preprocess.transform(X_train.loc[bg_idx])
    X_explain = preprocess.transform(X_test.loc[explain_idx])
    if hasattr(X_bg, "toarray"):
        X_bg = X_bg.toarray()
        X_explain = X_explain.toarray()

    if isinstance(clf, CatBoostClassifier):
        explainer = shap.TreeExplainer(clf)
    else:
        explainer = shap.LinearExplainer(clf, X_bg)
    shap_values = explainer.shap_values(X_explain)
    feature_names = preprocess.get_feature_names_out().tolist()

    importance = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        "mean_shap": shap_values.mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(output_dir / f"shap_importance_{scenario}.csv", index=False)

    top = importance.head(20).iloc[::-1]
    plt.figure(figsize=(10, 7))
    plt.barh(top["feature"], top["mean_abs_shap"])
    plt.title(f"SHAP: топ-20 признаков ({scenario})")
    plt.xlabel("mean(|SHAP|)")
    plt.tight_layout()
    plt.savefig(output_dir / f"shap_top20_{scenario}.png", dpi=150)
    plt.close()

    logger.info(
        "SHAP %s: топ-5 признаков - %s",
        scenario,
        ", ".join(importance.head(5)["feature"].tolist()),
    )


def run_experiment(
    df: pd.DataFrame,
    raw_df: pd.DataFrame | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    test_start_year: int = 2010,
    target_col: str = "target",
    shap_sample: int = 2000,
    seed: int = 42,
    model_type: str = "catboost",
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = df.dropna(subset=[target_col, "approval_year"]).copy()
    df[target_col] = df[target_col].astype(int)
    years = df["approval_year"].astype(int)

    train_mask = years < test_start_year
    test_mask = years >= test_start_year
    if train_mask.sum() == 0 or test_mask.sum() == 0:
        raise ValueError("Пустая обучающая или тестовая выборка - проверьте test_start_year")

    y_train = df.loc[train_mask, target_col]
    y_test = df.loc[test_mask, target_col]
    train_df = df.loc[train_mask]
    test_df = df.loc[test_mask]
    logger.info(
        "Train: %d строк (%d–%d, дефолт %.4f) | Test: %d строк (%d–%d, дефолт %.4f)",
        len(y_train), int(years.loc[train_mask].min()), int(years.loc[train_mask].max()),
        y_train.mean(),
        len(y_test), int(years.loc[test_mask].min()), int(years.loc[test_mask].max()),
        y_test.mean(),
    )

    scenarios = []
    if raw_df is not None:
        scenarios.append((
            "raw_before_cleaning",
            raw_df,
            available(raw_df, RAW_NUMERIC),
            available(raw_df, RAW_CATEGORICAL),
        ))
    scenarios.extend([
        (
            "base_features_after_cleaning",
            df,
            available(df, BASE_NUMERIC),
            available(df, BASE_CATEGORICAL),
        ),
        (
            "stage1_clean_features",
            df,
            available(df, BASE_NUMERIC + STAGE1_NUMERIC_EXTRA),
            available(df, BASE_CATEGORICAL + STAGE1_CATEGORICAL_EXTRA),
        ),
    ])
    if all(c in df.columns for c in ENRICHMENT_REQUIRED):
        scenarios.append((
            "stage2_enriched",
            df,
            available(df, BASE_NUMERIC + STAGE1_NUMERIC_EXTRA + ENRICHMENT_NUMERIC),
            available(df, BASE_CATEGORICAL + STAGE1_CATEGORICAL_EXTRA + ENRICHMENT_CATEGORICAL),
        ))
    else:
        logger.warning("Колонки обогащения %s отсутствуют - сценарий stage2_enriched пропущен", ENRICHMENT_REQUIRED)

    logger.info("Модель: %s", model_type)
    results = []
    roc_curves = {}
    pr_curves = {}
    last_pipeline = None

    for name, source_df, num_cols, cat_cols in scenarios:
        logger.info("Сценарий %s: числовых %d, категориальных %d", name, len(num_cols), len(cat_cols))
        X_train = prepare_features(source_df.loc[train_mask], num_cols, cat_cols)
        X_test = prepare_features(source_df.loc[test_mask], num_cols, cat_cols)
        pipeline = build_pipeline(num_cols, cat_cols, model_type=model_type, seed=seed)
        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_test)[:, 1]

        results.append({
            "scenario": name,
            "roc_auc": roc_auc_score(y_test, proba),
            "pr_auc": average_precision_score(y_test, proba),
            "n_train": len(y_train),
            "n_test": len(y_test),
            "test_default_rate": float(y_test.mean()),
        })
        roc_curves[name] = roc_curve(y_test, proba)
        pr_curves[name] = precision_recall_curve(y_test, proba)
        last_pipeline = pipeline

        save_shap_outputs(
            pipeline, X_train, X_test,
            name, output_dir, shap_sample, seed,
        )

    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(output_dir / "metrics_comparison.csv", index=False)
    (output_dir / "metrics_comparison.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if last_pipeline is not None:
        joblib.dump(last_pipeline, output_dir / "last_model_pipeline.joblib")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, (fpr, tpr, _) in roc_curves.items():
        auc_val = metrics_df.loc[metrics_df["scenario"] == name, "roc_auc"].iloc[0]
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("ROC-кривые")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].legend(fontsize=8)

    for name, (prec, rec, _) in pr_curves.items():
        ap_val = metrics_df.loc[metrics_df["scenario"] == name, "pr_auc"].iloc[0]
        axes[1].plot(rec, prec, label=f"{name} (AP={ap_val:.3f})")
    axes[1].axhline(y_test.mean(), color="k", linestyle="--", alpha=0.4)
    axes[1].set_title("Precision–Recall кривые")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_curves.png", dpi=150)
    plt.close()

    logger.info("Итоговое сравнение:\n%s", metrics_df.to_string(index=False))
    return metrics_df


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Сравнение модели дефолта на стадиях данных")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW,
                        help="Сырой SBAnational.csv для прогона до очистки")
    parser.add_argument("--enriched", type=Path, default=None,
                        help="Опционально: Parquet с колонками обогащения и LoanNr_ChkDgt")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-start-year", type=int, default=2010)
    parser.add_argument("--shap-sample", type=int, default=2000)
    parser.add_argument("--model", choices=["catboost", "logreg"], default="catboost",
                        help="Модель из коробки без подбора параметров")
    args = parser.parse_args()

    logger.info("Загружаем данные из %s", args.input)
    df = pd.read_parquet(args.input)
    if args.enriched is not None:
        logger.info("Подмешиваем обогащение из %s", args.enriched)
        df = merge_enrichment(df, args.enriched)
    raw_df = None
    if args.raw.is_file():
        logger.info("Читаем сырые признаки до очистки из %s", args.raw)
        raw_df = load_raw_aligned(args.raw, df)
    else:
        logger.warning("Сырой файл %s не найден - сценарий raw_before_cleaning пропущен", args.raw)

    run_experiment(
        df,
        raw_df=raw_df,
        output_dir=args.output_dir,
        test_start_year=args.test_start_year,
        shap_sample=args.shap_sample,
        model_type=args.model,
    )


if __name__ == "__main__":
    main()
