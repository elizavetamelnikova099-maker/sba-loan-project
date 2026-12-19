import logging
import time
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd

logger = logging.getLogger(__name__)
CACHE = Path(__file__).resolve().parents[1] / "data" / "external"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
BEA = "https://apps.bea.gov/regional/zip/SAINC.zip"

# Первые две цифры FIPS переводим в код штата из SBA
FIPS = {
    "01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO",
    "09": "CT", "10": "DE", "11": "DC", "12": "FL", "13": "GA", "15": "HI",
    "16": "ID", "17": "IL", "18": "IN", "19": "IA", "20": "KS", "21": "KY",
    "22": "LA", "23": "ME", "24": "MD", "25": "MA", "26": "MI", "27": "MN",
    "28": "MS", "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH",
    "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND", "39": "OH",
    "40": "OK", "41": "OR", "42": "PA", "44": "RI", "45": "SC", "46": "SD",
    "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA",
    "54": "WV", "55": "WI", "56": "WY",
}


def _read_source(filename, url, refresh, attempts=4):
    """Чтение локальной копии/скачивание датасета"""
    path = CACHE / filename
    if path.is_file() and not refresh:
        logger.info("Используем локальную копию %s", path)
        return path

    logger.info("Загрузка %s", url)
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            request = Request(url, headers={"User-Agent": "SBA-loan-project/1.0"})
            with urlopen(request, timeout=90) as response:
                return BytesIO(response.read())
        except Exception as e:
            last_error = e
            logger.warning("Попытка %d/%d: %s: %s", attempt, attempts, type(e).__name__, e)
            if attempt < attempts:
                time.sleep(30 * attempt)
    raise last_error


def _cache_download(filename, source):
    """В кэш попадают только успешно прочитанные файлы"""
    if isinstance(source, BytesIO):
        CACHE.mkdir(parents=True, exist_ok=True)
        path = CACHE / filename
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(source.getvalue())
        tmp.replace(path)


def _read_fred(filename, series, refresh):
    source = _read_source(filename, FRED + ",".join(series), refresh)
    df = pd.read_csv(source, na_values=["."])
    if df.empty or set(df.columns) != {"observation_date", *series}:
        raise ValueError(f"Неполный набор рядов FRED в {filename}")

    df["month"] = pd.to_datetime(df.pop("observation_date")).dt.strftime("%Y-%m")
    df[series] = df[series].apply(pd.to_numeric)
    if df["month"].isna().any() or df["month"].duplicated().any() or df[series].isna().all().any():
        raise ValueError(f"Некорректный месяц или пустой ряд в {filename}")
    _cache_download(filename, source)
    return df


def load_unemployment(refresh=False):
    """BLS - ежемесячная безработица по штатам"""
    states = list(FIPS.values())
    groups = []
    for i in range(0, len(states), 12):
        batch = states[i:i + 12]
        codes = [state + "UR" for state in batch]
        data = _read_fred(f"bls-{batch[0]}.csv", codes, refresh)

        table = data.melt(id_vars="month", var_name="State", value_name="state_unemployment_pct")
        table["State"] = table["State"].str[:-2]
        groups.append(table)

    df = pd.concat(groups).sort_values("month", kind="stable", ignore_index=True)
    if not df["state_unemployment_pct"].dropna().between(0, 100).all():
        raise ValueError("Уровень безработицы за пределами 0–100%")
    return df


def load_income(refresh=False, *, national=False):
    """BEA - годовой доход на душу населения по штатам или по США."""
    source = _read_source("SAINC.zip", BEA, refresh)
    with ZipFile(source) as archive:
        name, = [s for s in archive.namelist() if s.startswith("SAINC1__ALL_AREAS_")
                 and s.endswith(".csv")]
        with archive.open(name) as file:
            data = pd.read_csv(file, dtype=str, skipinitialspace=True, encoding="latin1", na_values=["(NA)"])

    # доход по всей стране с учётом численности населения штатов.
    areas = {"00000": "US"} if national else {code + "000": state for code, state in FIPS.items()}
    data["State"] = data["GeoFIPS"].map(areas)
    rows = data.loc[(data["LineCode"] == "3") & (data["Unit"] == "Dollars") & data["State"].notna()]
    if len(rows) != len(areas) or set(rows["State"]) != set(areas.values()):
        raise ValueError("В SAINC1 ожидается один ряд дохода на каждую выбранную территорию")

    years = [col for col in rows.columns if col.isdigit() and len(col) == 4]
    df = rows.melt(id_vars=["GeoFIPS", "State"], value_vars=years, var_name="year", value_name="state_pcpi_usd")
    df["year"] = df["year"].astype(int)
    df["state_pcpi_usd"] = pd.to_numeric(df["state_pcpi_usd"])
    if df["state_pcpi_usd"].isna().all() or (df["state_pcpi_usd"] <= 0).any():
        raise ValueError("Некорректные значения дохода BEA")
    _cache_download("SAINC.zip", source)
    df = df.sort_values(["GeoFIPS", "year"], ignore_index=True).drop(columns="GeoFIPS")
    if national:
        return df[["year", "state_pcpi_usd"]].rename(columns={"state_pcpi_usd": "us_pcpi_usd"})
    return df


def load_us_unemployment(refresh=False):
    """Уровень безработицы по США за месяц, %."""
    df = _read_fred("unrate.csv", ["UNRATE"], refresh)
    return df.rename(columns={"UNRATE": "us_unemployment_pct"})


def load_fed_rate(refresh=False):
    """ФРС - среднемесячная эффективная ставка по федеральным фондам, %."""
    df = _read_fred("fedfunds.csv", ["FEDFUNDS"], refresh)
    return df[["month", "FEDFUNDS"]].rename(columns={"FEDFUNDS": "fed_funds_pct"})


def _year_ago(df, period, column):
    """Сдвиг даты для сравнения ежегодных показателей"""
    keys = ["State", period] if "State" in df else [period]
    previous = df[keys + [column]].copy()
    if period == "month":
        previous[period] = (pd.PeriodIndex(previous[period], freq="M") + 12).astype(str)
    else:
        previous[period] += 1
    matched = pd.merge(df[keys], previous, on=keys, how="left", validate="one_to_one")
    return matched[column].to_numpy()


def add_unemployment_features(unemployment, us_rates):
    """Изменение за год и отклонение от уровня США"""
    for table, column in [(unemployment, "state_unemployment_pct"), (us_rates, "us_unemployment_pct")]:
        last_year = _year_ago(table, "month", column)
        table["unemployment_change_12m"] = (table[column] - last_year).round(4)

    national = unemployment["month"].map(us_rates.set_index("month")["us_unemployment_pct"])
    unemployment["unemployment_vs_us"] = (unemployment["state_unemployment_pct"] - national).round(4)
    return unemployment, us_rates


def add_income_features(income, us_income):
    """Рост номинального дохода за год в процентах и отношение к доходу по США"""
    for table, column in [(income, "state_pcpi_usd"), (us_income, "us_pcpi_usd")]:
        last_year = _year_ago(table, "year", column)
        table["income_growth_pct"] = (table[column] / last_year - 1) * 100

    national = income["year"].map(us_income.set_index("year")["us_pcpi_usd"])
    income["income_vs_us"] = income["state_pcpi_usd"] / national
    return income, us_income


def add_fed_rate_features(fed_rate):
    """Изменение ставки ФРС за 12 месяцев"""
    last_year = _year_ago(fed_rate, "month", "fed_funds_pct")
    fed_rate["fed_rate_change_12m"] = (fed_rate["fed_funds_pct"] - last_year).round(4)
    return fed_rate


def add_economic_buckets(df):
    """Разделение на бакеты (5 групп по размеру кредита)"""
    for column, bucket in [
        ("state_unemployment_pct", "unemployment_bucket"),
        ("income_vs_us", "income_bucket"),
        ("fed_funds_pct", "fed_rate_bucket"),
    ]:

        groups, edges = pd.qcut(df[column], q=5, labels=False, retbins=True, duplicates="drop")
        if len(edges) == 1:
            groups.loc[df[column].notna()] = 0
        df[bucket] = groups.astype("Int8")
        counts = df[bucket].value_counts(dropna=False).sort_index()
        counts = counts[counts > 0]
        summary = pd.DataFrame({"кредитов": counts, "доля, %": (counts / len(df) * 100).round(2)})
        logger.info("%s по %s | границы %s\n%s", bucket, column, edges.round(6).tolist(), summary.to_string())
    return df


def merge_unemployment(df, unemployment):
    """Безработица в штате за два месяца до одобрения"""
    keys = pd.DataFrame({
        "State": df["State"].str.strip().str.upper(),
        "month": (df["ApprovalDate_dt"].dt.to_period("M") - 2).astype(str),
    })

    merged = pd.merge(keys, unemployment, on=["State", "month"], how="left", validate="many_to_one")

    for column in ["state_unemployment_pct", "unemployment_change_12m", "unemployment_vs_us"]:
        df[column] = merged[column].to_numpy()
    return df


def merge_income(df, income):
    """Доход в штате за два года до одобрения"""
    keys = pd.DataFrame({
        "State": df["State"].str.strip().str.upper(),
        "year": df["ApprovalDate_dt"].dt.year - 2,
    })
    merged = pd.merge(keys, income, on=["State", "year"], how="left", validate="many_to_one")
    for column in ["state_pcpi_usd", "income_growth_pct", "income_vs_us"]:
        df[column] = merged[column].to_numpy()
    return df


def merge_fed_rate(df, fed_rate):
    """Единая для всех штатов ставка за предыдущий месяц"""
    month = df["ApprovalDate_dt"].dt.to_period("M") - 1
    keys = pd.DataFrame({"month": month.astype(str)})
    merged = pd.merge(keys, fed_rate, on="month", how="left", validate="many_to_one")
    df["fed_funds_pct"] = merged["fed_funds_pct"].to_numpy()
    df["fed_rate_change_12m"] = merged["fed_rate_change_12m"].to_numpy()
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    load_unemployment(refresh=True)
    load_us_unemployment(refresh=True)
    load_income(refresh=True)
    load_fed_rate(refresh=True)
