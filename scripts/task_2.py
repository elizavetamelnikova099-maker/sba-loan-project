from common import get_logger
from enrichment import (
    add_economic_buckets,
    add_fed_rate_features,
    add_income_features,
    add_unemployment_features,
    load_fed_rate,
    load_income,
    load_unemployment,
    load_us_unemployment,
    merge_fed_rate,
    merge_income,
    merge_unemployment,
)
from task_1 import load_parquet, save_parquet

logger = get_logger("task_2")
SEPARATOR = "-----------------------------------------------------------"


def log_dataset(name, df):
    logger.info(SEPARATOR)
    logger.info("%s | %d строк, %d столбцов", name, *df.shape)
    logger.info("df.head(5)\n%s", df.head(5).to_string(index=False, line_width=120))
    logger.info("df.describe()\n%s", df.describe().to_string(line_width=120))
    logger.info("df.isnull().sum()\n%s", df.isnull().sum().to_string())
    logger.info(SEPARATOR)


def fill_missing_indicators(df, us_rates, us_income):
    """Заполняет пропуски в показателях штата данными по США за тот же период.

    Флаг *_is_estimated равен 1 только там, где подставлено значение по стране.
    Если для нужного периода нет данных и по США, оставляем пропуск.
    """
    df = df.copy()
    missing_unemployment = df["state_unemployment_pct"].isna()
    missing_income = df["state_pcpi_usd"].isna()

    # Если штат неизвестен или месяц раньше января 1976 года, берём безработицу по США.
    if missing_unemployment.any():
        rates = us_rates.set_index("month")
        months = df.loc[missing_unemployment, "ApprovalDate_dt"].dt.to_period("M") - 2
        months = months.astype(str)
        values = months.map(rates["us_unemployment_pct"])
        df.loc[missing_unemployment, "state_unemployment_pct"] = values
        df.loc[missing_unemployment, "unemployment_change_12m"] = months.map(rates["unemployment_change_12m"])

    if missing_income.any():
        income_by_year = us_income.set_index("year")
        years = df.loc[missing_income, "ApprovalDate_dt"].dt.year - 2
        values = years.map(income_by_year["us_pcpi_usd"])
        df.loc[missing_income, "state_pcpi_usd"] = values
        df.loc[missing_income, "income_growth_pct"] = years.map(income_by_year["income_growth_pct"])

    logger.info("Заполнение пропусков общенациональными показателями")
    for column, missing, flag in [
        ("state_unemployment_pct", missing_unemployment, "unemployment_is_estimated"),
        ("state_pcpi_usd", missing_income, "income_is_estimated"),
    ]:
        filled = missing & df[column].notna()
        if flag in df:
            # При повторном вызове сохраняем отметки о прошлых подстановках.
            filled_before = df[flag].eq(1) & ~missing
            df[flag] = (filled_before | filled).astype("int8")
        else:
            df[flag] = filled.astype("int8")
        logger.info("%s | пропусков было %d, заполнено по США %d, осталось %d",
                    column, missing.sum(), filled.sum(), df[column].isna().sum())

    # При подстановке сравниваем показатель США с ним же. Флаги помогают
    # отличить эти 0 п.п. и 1 от реальных совпадений штата со страной.
    df.loc[df["unemployment_is_estimated"].eq(1), "unemployment_vs_us"] = 0.0
    df.loc[df["income_is_estimated"].eq(1), "income_vs_us"] = 1.0
    return df


def run() -> None:
    df = load_parquet("task_1/raw.parquet")
    log_dataset("SBA — кредиты", df)

    unemployment = load_unemployment()
    log_dataset("BLS — безработица по штатам, %", unemployment)

    income = load_income()
    log_dataset("BEA — доход на душу населения по штатам, USD", income)

    fed_rate = load_fed_rate()
    log_dataset("ФРС — эффективная ставка по федеральным фондам, %", fed_rate)

    us_rates = load_us_unemployment()
    log_dataset("BLS — безработица по США, %", us_rates)
    us_income = load_income(national=True)
    log_dataset("BEA — доход на душу населения США, USD", us_income)

    unemployment = unemployment.dropna(subset=["state_unemployment_pct"])
    income = income.dropna(subset=["state_pcpi_usd"])

    # Считаем годовые изменения до объединения. В кредитах один месяц
    # встречается много раз, а в статистике штата ему соответствует одна строка.
    unemployment, us_rates = add_unemployment_features(unemployment, us_rates)
    income, us_income = add_income_features(income, us_income)
    fed_rate = add_fed_rate_features(fed_rate)

    df = merge_unemployment(df, unemployment)
    df = merge_income(df, income)
    df = merge_fed_rate(df, fed_rate)

    # Считаем совпадения до подстановок, чтобы видеть реальное покрытие по штатам.
    for column in ["state_unemployment_pct", "state_pcpi_usd", "fed_funds_pct"]:
        matches = df[column].notna().sum()
        if not matches:
            raise ValueError(f"Нет совпадений для {column}")
        logger.info("%s: %d из %d (%.3f%%)", column, matches, len(df), 100 * matches / len(df))

    df = fill_missing_indicators(df, us_rates, us_income)
    features = [
        "unemployment_change_12m", "fed_rate_change_12m", "income_growth_pct",
        "unemployment_vs_us", "income_vs_us",
    ]
    log_dataset("Новые экономические признаки", df[features])
    no_history = (
        df["unemployment_change_12m"].isna()
        & df["state_unemployment_pct"].notna()
        & df["unemployment_is_estimated"].eq(0)
    )
    logger.info("Нет годовой истории безработицы по штату: %d кредитов", no_history.sum())
    logger.info("Бакеты по квантилям от низких значений к высоким, нумерация с 0")
    df = add_economic_buckets(df)
    logger.info(SEPARATOR)

    for source, keys, column in [
        (unemployment, ["month", "State"], "state_unemployment_pct"),
        (income, ["State", "year"], "state_pcpi_usd"),
        (fed_rate, ["month"], "fed_funds_pct"),
    ]:
        save_parquet(source[keys + [column]], f"task_2/sources/{column}.parquet")
    save_parquet(df, "task_2/enriched.parquet")
    logger.info("Сохранён task_2/enriched.parquet: %d строк, %d столбцов", *df.shape)


if __name__ == "__main__":
    run()
