from io import BytesIO

import pandas as pd

import numpy as np

from common import get_bucket, get_logger, get_s3_client

from typing import Any

logger = get_logger("task_1")
min_date = pd.Timestamp('1970-01-01')
max_date = pd.Timestamp('2026-12-31')

def save_parquet(df: pd.DataFrame, key: str) -> None:
    """Функция сохранения файла"""
    buffer = BytesIO()
    df.to_parquet(buffer, engine="pyarrow", index=False)
    buffer.seek(0)
    get_s3_client().put_object(Bucket=get_bucket(), Key=key, Body=buffer.getvalue())


def load_parquet(key: str) -> pd.DataFrame:
    """Функция загрузки файла"""
    obj = get_s3_client().get_object(Bucket=get_bucket(), Key=key)
    return pd.read_parquet(BytesIO(obj["Body"].read()), engine="pyarrow")

def delete_by_mask(mask: Any, df: pd.DataFrame) -> pd.DataFrame:
    """Функция чистит некорректные значения по маске"""
    n_bad = int(mask.sum())
    if n_bad == 0:
        logger.info("Значений вне допустимого диапазона нет")

    elif n_bad < 10000:
        logger.warning(
            "Найдено %d значений вне допустимого диапазона",
            n_bad
        )
        df = df.loc[~mask].copy()
        logger.info("После удаления осталось строк: %d", len(df))
    else:
        logger.error(
            "%d значений вне диапазона слишком много",
            n_bad
        )
    return df

def run() -> None:
    raw_path = "/opt/airflow/data/SBAnational.csv"
    logger.info("Прочитаем данные из %s", raw_path)
    # в ApprovalFY есть метки вроде 1976A, без строкового типа pyarrow падает
    df = pd.read_csv(
        raw_path,
        encoding="utf-8-sig",
        low_memory=False,
    )
    start_value_counts = len(df)
    logger.info("Данные загружены: %s rows, %s columns", *df.shape)
    logger.info("Заполним пропуски там где можно")
    df = df.fillna(value={'Name': 'Unknown'})

    logger.info("Восстановим штаты по городам и банкам")
    city_to_state = (
        df.dropna(subset=['City', 'State'])
        .groupby('City')['State']
        .agg(lambda s: s.mode().iloc[0])
    )
    mask_city = df['State'].isna() & df['City'].notna()
    logger.info(f"Строк State подлежит восстановлению:{int(mask_city.sum())}")
    df.loc[mask_city, 'State'] = df.loc[mask_city, 'City'].map(city_to_state)

    bank_to_state = (
        df.dropna(subset=['Bank', 'BankState'])
        .groupby('Bank')['BankState']
        .agg(lambda s: s.mode().iloc[0])
    )

    mask_bank = df['BankState'].isna() & df['Bank'].notna()
    logger.info(f"Строк BankState подлежит восстановлению:{int(mask_bank.sum())}")
    df.loc[mask_bank, 'BankState'] = df.loc[mask_bank, 'Bank'].map(bank_to_state)

    logger.info("Очистим пропуски там где можно")
    logger.info(f"Пропуски в Bank: {df['Bank'].isnull().sum()}")
    logger.info(f"Пропуски в BankState: {df['BankState'].isnull().sum()}")
    logger.info(f"Пропуски в City: {df['City'].isnull().sum()}")
    logger.info(f"Пропуски в State: {df['State'].isnull().sum()}")
    df = df.dropna(subset=['Bank','City','BankState','City', 'RevLineCr'])
    logger.info(f"Пропуски удалены")

    logger.info("Приведем столбцы к коректному виду")

    df['DisbursementGross_num'] = (
        df['DisbursementGross']
        .astype(str)
        .str.replace(r'[\$,]', '', regex=True)
        .str.strip()
        .pipe(pd.to_numeric, errors='raise')
    )

    df['ApprovalDate_dt'] = pd.to_datetime(
        df['ApprovalDate'],
        format='%d-%b-%y',
        errors='raise'
    )

    # Попадаются даты с маркерами, оригинал тоже оставим
    df['ApprovalFY_num'] = (
        df['ApprovalFY'].astype(str)
        .str.extract(r'(\d{4})')[0]
        .pipe(pd.to_numeric, errors='raise')
    )

    df['DisbursementDate_dt'] = pd.to_datetime(
        df['DisbursementDate'],
        format='%d-%b-%y',
        errors='raise'
    )

    df['BalanceGross_num'] = (
        df['BalanceGross']
        .astype(str)
        .str.replace(r'[\$,]', '', regex=True)
        .str.strip()
        .pipe(pd.to_numeric, errors='raise')
    )

    df['ChgOffPrinGr_num'] = (
        df['ChgOffPrinGr']
        .astype(str)
        .str.replace(r'[\$,]', '', regex=True)
        .str.strip()
        .pipe(pd.to_numeric, errors='raise')
    )

    df['GrAppv_num'] = (
        df['GrAppv']
        .astype(str)
        .str.replace(r'[\$,]', '', regex=True)
        .str.strip()
        .pipe(pd.to_numeric, errors='raise')
    )

    df['SBA_Appv_num'] = (
        df['SBA_Appv']
        .astype(str)
        .str.replace(r'[\$,]', '', regex=True)
        .str.strip()
        .pipe(pd.to_numeric, errors='raise')
    )
    logger.info("Столбцы обновлены: %s rows, %s columns", *df.shape)

    logger.info("Добавим доп признаки")
    df["is_default"] = (df["MIS_Status"] == "CHGOFF").astype("int8")
    logger.info("Добавлен доп признак is_default")
    df["is_charged_off"] = (df["MIS_Status"] == "CHGOFF").astype("int8")
    logger.info("Добавлен доп признак is_charged_off")
    df["is_paid_off"] = (df["MIS_Status"] == "P I F").astype("int8")
    logger.info("Добавлен доп признак is_paid_off")
    df["is_active"] = ((df["MIS_Status"] != "P I F") & (df["MIS_Status"] != "CHGOFF")).astype("int8")
    logger.info("Добавлен доп признак is_active")

    logger.info("Очистим ненужные столбцы")

    df = df.drop(columns=['DisbursementGross', 'ApprovalDate', 'DisbursementDate', 'BalanceGross', 'ChgOffPrinGr','GrAppv', 'SBA_Appv', 'MIS_Status'])
    logger.info("Столбцы очищены: %s rows, %s columns", *df.shape)

    logger.info("Уберем некорректные значения там где можно")
    bad_approvalDate_mask = (df['ApprovalDate_dt'] > max_date) | (df['ApprovalDate_dt'] < min_date)
    logger.info("Колонка ApprovalDate_dt")
    df = delete_by_mask(bad_approvalDate_mask, df)

    bad_ApprovalFY_mask = (df['ApprovalFY_num'] > 2026) | (df['ApprovalFY_num'] < 1970)
    logger.info("Колонка ApprovalFY_num")
    df = delete_by_mask(bad_ApprovalFY_mask, df)

    bad_DisbursementDate_mask = (df['DisbursementDate_dt'] > max_date) | (df['DisbursementDate_dt'] < min_date)
    logger.info("Колонка DisbursementDate_dt")
    df = delete_by_mask(bad_DisbursementDate_mask, df)

    bad_BalanceGross_mask = (df['BalanceGross_num'] < 0)
    logger.info("Колонка BalanceGross_num")
    df = delete_by_mask(bad_BalanceGross_mask, df)

    bad_ChgOffPrinGr_mask = (df['ChgOffPrinGr_num'] < 0)
    logger.info("Колонка ChgOffPrinGr_num")
    df = delete_by_mask(bad_ChgOffPrinGr_mask, df)

    bad_GrAppv_mask = (df['GrAppv_num'] < 0)
    logger.info("Колонка GrAppv_num")
    df = delete_by_mask(bad_GrAppv_mask, df)

    bad_SBA_Appv_mask = (df['SBA_Appv_num'] < 0)
    logger.info("Колонка SBA_Appv_num")
    df = delete_by_mask(bad_SBA_Appv_mask, df)

    bad_CreateJob_mask = (df['CreateJob'] < 0)
    logger.info("Колонка CreateJob")
    df = delete_by_mask(bad_CreateJob_mask, df)

    bad_RetainedJob_mask = (df['RetainedJob'] < 0)
    logger.info("Колонка RetainedJob")
    df = delete_by_mask(bad_RetainedJob_mask, df)

    bad_NewExist_mask = (df['NewExist'] != 2) & (df['NewExist'] != 1)
    logger.info("Колонка NewExist")
    df = delete_by_mask(bad_NewExist_mask, df)

    bad_Term_mask = (df['Term'] <= 0) | (df['Term'] > 360)
    logger.info("Колонка Term")
    df = delete_by_mask(bad_Term_mask, df)

    bad_NoEmp_mask = df['NoEmp'] == 9999
    logger.info("Колонка NoEmp")
    df = delete_by_mask(bad_NoEmp_mask, df)

    bad_UrbanRural_mask = (df['UrbanRural'] < 0) | (df['UrbanRural'] > 2)
    logger.info("Колонка UrbanRural")
    df = delete_by_mask(bad_UrbanRural_mask, df)

    bad_RevLineCr_mask = (df['RevLineCr'] != 'Y') & (df['RevLineCr'] != 'N')
    logger.info("Колонка RevLineCr")
    df = delete_by_mask(bad_RevLineCr_mask, df)

    bad_LowDoc_mask = (df['LowDoc'] != 'Y') & (df['LowDoc'] != 'N')
    logger.info("Колонка LowDoc")
    df = delete_by_mask(bad_LowDoc_mask, df)

    logger.info(f"Данные почищены:\nБыло значений:{start_value_counts}\n Стало:{len(df)}\n Удалено: {(start_value_counts-len(df))/start_value_counts*100}%")

    for source_col, bucket_col in [
        ("Term", "term_bucket"),
        ("NoEmp", "emp_bucket"),
        ("DisbursementGross_num", "disbursement_bucket"),
        ("GrAppv_num", "approved_amount_bucket"),
    ]:
        quantiles = df[source_col].quantile([0, 0.2, 0.4, 0.6, 0.8, 1]).tolist()
        df[bucket_col] = pd.qcut(df[source_col], q=5, labels=False, duplicates="drop").astype("int8")
        logger.info("Бакеты %s (квантили %s): %s", bucket_col, quantiles, df[bucket_col].value_counts().sort_index().to_dict())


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

    corr = df.corr(numeric_only=True)
    logger.info("Корреляция с is_default:\n%s",
                corr["is_default"].drop("is_default").sort_values(ascending=False).to_string())
    mask = np.abs(corr) < 0.5
    strong = corr.mask(np.triu(np.ones_like(corr, dtype=bool)) | mask).stack()
    logger.info("Сильные пары:\n%s", strong.sort_values(key=abs, ascending=False).to_string())
    save_parquet(df, "task_1/raw.parquet")
    logger.info("Saved task_1/raw.parquet to MinIO")



if __name__ == "__main__":
    run()

