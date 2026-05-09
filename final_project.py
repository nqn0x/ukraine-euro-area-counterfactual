"""
What it does:
1. Builds the datasets from the provided files and external sources
2. Runs the baseline SVAR counterfactual
3. Runs a lag-2 robustness check
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller

try:
    from pandas_datareader import data as web
except ImportError:
    web = None


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

UKRAINE_CPI_FILE = DATA_DIR / "data_ukraine_cpi_raw.csv"
EA_HICP_PANEL_FILE = DATA_DIR / "data_ecb_hicp_panel.csv"

OUT_MAIN_FIGURE = OUTPUT_DIR / "ukraine_counterfactual_inflation.png"
OUT_ROBUST_SUMMARY = OUTPUT_DIR / "robustness_lag2_summary.txt"
OUT_ROBUST_FIGURE = OUTPUT_DIR / "robustness_lag2_inflation.png"

# Alternative option retained for robustness work: "nbu_industry"
UKRAINE_ACTIVITY_SOURCE = "world_bank"

NBU_INDUSTRY_URL = "https://bank.gov.ua/files/macro/Indust_m.xlsx"

MAX_LAGS = 4
FALLBACK_LAG = 2


def adf_report(series: pd.Series, name: str) -> str:
    s = series.dropna()
    stat, pvalue, usedlag, nobs, crit, _ = adfuller(s, autolag="AIC")
    return "\n".join(
        [
            f"ADF test for {name}",
            f"  test statistic: {stat:.4f}",
            f"  p-value       : {pvalue:.4f}",
            f"  used lags     : {usedlag}",
            f"  nobs          : {nobs}",
            f"  1% crit value : {crit['1%']:.4f}",
            f"  5% crit value : {crit['5%']:.4f}",
            f" 10% crit value : {crit['10%']:.4f}",
        ]
    )


def require_pandas_datareader() -> None:
    if web is None:
        raise ImportError(
            "pandas_datareader is required. Install it with: pip install pandas_datareader"
        )


def parse_ukraine_month(s: pd.Series) -> pd.Series:
    clean = s.astype(str).str.replace("-M", "-", regex=False)
    return pd.to_datetime(clean, format="%Y-%m").dt.to_period("M").dt.to_timestamp()


def normalize_month_start(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.to_period("M").dt.to_timestamp()


def read_ukraine_cpi_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    out = df[["TIME_PERIOD", "OBS_VALUE"]].copy()
    out["date"] = parse_ukraine_month(out["TIME_PERIOD"])
    out["cpi_mom_index"] = pd.to_numeric(out["OBS_VALUE"], errors="coerce")

    if out["cpi_mom_index"].isna().any():
        raise ValueError("Ukraine CPI contains non-numeric values in OBS_VALUE.")

    out = out.sort_values("date").reset_index(drop=True)
    out["monthly_factor"] = out["cpi_mom_index"] / 100.0
    out["ukraine_price_level"] = 100.0 * out["monthly_factor"].cumprod()
    out["ukraine_inflation_yoy_monthly"] = 100.0 * (
        out["ukraine_price_level"] / out["ukraine_price_level"].shift(12) - 1.0
    )

    return out[["date", "ukraine_price_level", "ukraine_inflation_yoy_monthly"]]


def read_ea_hicp_panel(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = normalize_month_start(df["TIME_PERIOD"])
    country_cols = [c for c in df.columns if c not in {"TIME_PERIOD", "date"}]

    out = df[["date"] + country_cols].copy()
    for c in country_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    out["ea_inflation_yoy_monthly"] = out[country_cols].mean(axis=1)
    return out.sort_values("date").reset_index(drop=True)


def download_fred_series(series_code: str, start: str = "2000-01-01") -> pd.DataFrame:
    require_pandas_datareader()
    s = web.DataReader(series_code, "fred", start=start).reset_index()
    s.columns = ["date", series_code]
    s["date"] = normalize_month_start(s["date"])
    return s.sort_values("date").drop_duplicates(subset=["date"])


def download_world_bank_indicator(
    country_code: str,
    indicator: str,
    start_year: int = 2000,
    end_year: int = 2025,
) -> pd.DataFrame:
    url = (
        f"https://api.worldbank.org/v2/country/{country_code}/indicator/{indicator}"
        f"?format=json&per_page=2000"
    )
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    payload = r.json()

    if not isinstance(payload, list) or len(payload) < 2:
        raise ValueError("Unexpected World Bank API response.")

    rows = payload[1]
    records = []
    for row in rows:
        year = row.get("date")
        value = row.get("value")
        if year is None:
            continue
        year = int(year)
        if start_year <= year <= end_year:
            records.append({"year": year, "value": value})

    out = pd.DataFrame(records).sort_values("year")
    if out.empty:
        raise ValueError("No World Bank data returned for requested period.")

    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    return out.dropna(subset=["value"]).reset_index(drop=True)


def annual_to_quarterly_linear(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    annual = pd.DataFrame(
        {
            "date": pd.to_datetime(df["year"].astype(str) + "-12-31"),
            value_col: df[value_col].values,
        }
    ).set_index("date")

    q_index = pd.period_range(
        start=f"{int(df['year'].min())}Q1",
        end=f"{int(df['year'].max())}Q4",
        freq="Q",
    ).to_timestamp(how="end")

    quarterly = annual.reindex(annual.index.union(q_index)).sort_index()
    quarterly[value_col] = quarterly[value_col].interpolate(method="time")
    quarterly = quarterly.loc[q_index].reset_index().rename(columns={"index": "date"})
    quarterly["date"] = pd.to_datetime(quarterly["date"]).dt.to_period("Q").dt.to_timestamp("Q")
    return quarterly


def _parse_nbu_month(x) -> pd.Timestamp | pd.NaT:
    s = str(x).strip()
    if s in {"", "nan", "NaT", "…", "<null>"}:
        return pd.NaT

    m = re.match(r"^(\d{1,2})\.(\d{4})$", s)
    if m:
        month = int(m.group(1))
        year = int(m.group(2))
        return pd.Timestamp(year=year, month=month, day=1)

    dt = pd.to_datetime(s, errors="coerce")
    if pd.notna(dt):
        return dt.to_period("M").to_timestamp()

    return pd.NaT


def download_nbu_industry_monthly(url: str = NBU_INDUSTRY_URL) -> pd.DataFrame:
    r = requests.get(url, timeout=60)
    r.raise_for_status()

    df = pd.read_excel(BytesIO(r.content), sheet_name=3, header=None)

    dates = pd.Series(df.iloc[1, 2:]).map(_parse_nbu_month)
    row2_vals = pd.to_numeric(df.iloc[2, 2:], errors="coerce")
    row3_vals = pd.to_numeric(df.iloc[3, 2:], errors="coerce")
    mom_index = row2_vals.combine_first(row3_vals)

    out = pd.DataFrame(
        {
            "date": dates,
            "ukr_industry_mom_index": mom_index,
        }
    ).dropna()

    out = out.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    out["monthly_factor"] = out["ukr_industry_mom_index"] / 100.0
    out["ukr_industry_level"] = 100.0 * out["monthly_factor"].cumprod()

    return out[["date", "ukr_industry_level"]]


def build_ukraine_activity_quarterly() -> pd.DataFrame:
    if UKRAINE_ACTIVITY_SOURCE == "world_bank":
        ukr_ind_annual = download_world_bank_indicator("UKR", "NV.IND.TOTL.KD")
        return annual_to_quarterly_linear(
            ukr_ind_annual.rename(columns={"value": "ukr_industry_level"}),
            "ukr_industry_level",
        )

    if UKRAINE_ACTIVITY_SOURCE == "nbu_industry":
        ukr_ind_m = download_nbu_industry_monthly()
        return (
            ukr_ind_m.set_index("date")[["ukr_industry_level"]]
            .resample("QE")
            .mean()
            .reset_index()
        )

    raise ValueError("Unknown UKRAINE_ACTIVITY_SOURCE")


def add_log_growth(df: pd.DataFrame, level_col: str, new_col: str) -> pd.DataFrame:
    out = df.copy().sort_values("date")
    out[new_col] = 100.0 * (np.log(out[level_col]) - np.log(out[level_col].shift(1)))
    return out


def add_yoy_from_level(df: pd.DataFrame, level_col: str, new_col: str) -> pd.DataFrame:
    out = df.copy().sort_values("date")
    out[new_col] = 100.0 * (out[level_col] / out[level_col].shift(4) - 1.0)
    return out


def build_estimation_sample() -> pd.DataFrame:
    ukr = read_ukraine_cpi_raw(UKRAINE_CPI_FILE)
    ea_panel = read_ea_hicp_panel(EA_HICP_PANEL_FILE)

    ea_ipi = download_fred_series("EA19PRINTO01IXOBSAM", start="2000-01-01")
    ea_ipi = ea_ipi.rename(columns={"EA19PRINTO01IXOBSAM": "ea_ipi_level"})

    ea_hicp_level = download_fred_series("CP0000EZCCM086NEST", start="2000-01-01")
    ea_hicp_level = ea_hicp_level.rename(columns={"CP0000EZCCM086NEST": "ea_hicp_level"})

    ukr_ind_q = build_ukraine_activity_quarterly()

    monthly = ukr.merge(ea_panel[["date", "ea_inflation_yoy_monthly"]], on="date", how="inner")
    monthly = monthly.merge(ea_ipi, on="date", how="left")
    monthly = monthly.merge(ea_hicp_level, on="date", how="left")
    monthly = monthly.sort_values("date").reset_index(drop=True)

    quarterly = (
        monthly.set_index("date")[
            [
                "ukraine_price_level",
                "ea_hicp_level",
                "ukraine_inflation_yoy_monthly",
                "ea_inflation_yoy_monthly",
                "ea_ipi_level",
            ]
        ]
        .resample("QE")
        .mean()
        .reset_index()
    )

    quarterly = quarterly.merge(ukr_ind_q, on="date", how="left")
    quarterly = quarterly.sort_values("date").reset_index(drop=True)

    quarterly = add_log_growth(quarterly, "ukraine_price_level", "ukraine_inflation_qoq")
    quarterly = add_log_growth(quarterly, "ea_hicp_level", "ea_inflation_qoq")
    quarterly = add_log_growth(quarterly, "ea_ipi_level", "ea_output_growth_qoq")
    quarterly = add_log_growth(quarterly, "ukr_industry_level", "ukraine_output_growth_qoq")

    quarterly = add_yoy_from_level(quarterly, "ukraine_price_level", "ukraine_inflation_yoy")
    quarterly = add_yoy_from_level(quarterly, "ea_hicp_level", "ea_inflation_yoy")

    core_vars = [
        "ukraine_output_growth_qoq",
        "ukraine_inflation_qoq",
        "ea_output_growth_qoq",
        "ea_inflation_qoq",
        "ukraine_price_level",
        "ea_hicp_level",
        "ukraine_inflation_yoy",
        "ea_inflation_yoy",
    ]
    return quarterly.dropna(subset=core_vars).copy().reset_index(drop=True)


def choose_lag(data: pd.DataFrame, max_lags: int = 4, fallback: int = 2) -> int:
    usable_max = min(max_lags, max(1, len(data) // 8))
    try:
        order = VAR(data).select_order(usable_max)
        lag = order.selected_orders.get("aic", None)
        if lag is None or lag < 1:
            lag = fallback
        return int(min(max(lag, 1), usable_max))
    except Exception:
        return min(fallback, usable_max)


def identify_bq(var_results) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coefs = np.asarray(var_results.coefs)
    sigma_u = np.asarray(var_results.sigma_u)
    resid = np.asarray(var_results.resid)

    k = sigma_u.shape[0]
    I = np.eye(k)
    A_sum = coefs.sum(axis=0)
    C1 = np.linalg.inv(I - A_sum)

    omega = C1 @ sigma_u @ C1.T
    long_run_impact = np.linalg.cholesky(omega)
    B = np.linalg.inv(C1) @ long_run_impact
    eps = np.linalg.solve(B, resid.T).T

    if long_run_impact[0, 0] < 0:
        B[:, 0] *= -1
        eps[:, 0] *= -1
        long_run_impact[:, 0] *= -1

    if B[1, 1] < 0:
        B[:, 1] *= -1
        eps[:, 1] *= -1
        long_run_impact[:, 1] *= -1

    return B, eps, long_run_impact


def fit_var_block(df: pd.DataFrame, cols: list[str], lag: int | None = None):
    block = df[cols].copy()
    if lag is None:
        lag = choose_lag(block, max_lags=MAX_LAGS, fallback=FALLBACK_LAG)
    results = VAR(block).fit(lag)
    return lag, results


def build_shocks_df(df: pd.DataFrame, lag: int, eps: np.ndarray, prefix: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": df["date"].iloc[lag:].reset_index(drop=True),
            f"{prefix}_supply_shock": eps[:, 0],
            f"{prefix}_demand_shock": eps[:, 1],
        }
    )


def get_regime_weight(d: pd.Timestamp) -> float:
    year = d.year
    if year <= 2001:
        return 0.25
    if 2002 <= year <= 2007:
        return 0.10
    if 2008 <= year <= 2009:
        return 0.85
    if 2010 <= year <= 2013:
        return 0.10
    if 2014 <= year <= 2015:
        return 1.00
    if year == 2016:
        return 0.70
    if 2017 <= year <= 2021:
        return 0.90
    if 2022 <= year <= 2023:
        return 0.30
    return 0.50


def simulate_counterfactual_qoq(
    df: pd.DataFrame,
    ua_results,
    ua_B: np.ndarray,
    ua_lag: int,
    shocks_df: pd.DataFrame,
) -> pd.DataFrame:
    cols = ["ukraine_output_growth_qoq", "ukraine_inflation_qoq"]
    y_actual = df[["date"] + cols].copy().reset_index(drop=True)

    start_date = shocks_df["date"].min()
    start_idx = y_actual.index[y_actual["date"] == start_date][0]
    p = ua_lag

    const = np.asarray(ua_results.params.loc["const"])
    A_mats = np.asarray(ua_results.coefs)

    y_cf = y_actual[cols].to_numpy().copy()
    shocks_lookup = shocks_df.set_index("date")

    for t in range(start_idx, len(y_cf)):
        current_date = y_actual.loc[t, "date"]
        if current_date not in shocks_lookup.index:
            continue

        eps_supply = shocks_lookup.loc[current_date, "ua_supply_shock"]
        eps_demand = shocks_lookup.loc[current_date, "ea_demand_shock"]

        eps_vec = np.array([eps_supply, eps_demand], dtype=float)
        u_cf = ua_B @ eps_vec

        rhs = const.copy()
        for i in range(1, p + 1):
            rhs += A_mats[i - 1] @ y_cf[t - i]

        y_cf[t] = rhs + u_cf

    out = df.copy().reset_index(drop=True)
    out["ukraine_inflation_cf_qoq"] = y_cf[:, 1]
    out["counterfactual_start_date"] = start_date
    return out


def build_counterfactual_price_and_yoy(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().sort_values("date").reset_index(drop=True)

    actual_price = out["ukraine_price_level"].to_numpy(dtype=float)
    cf_price = actual_price.copy()

    start_date = pd.to_datetime(out["counterfactual_start_date"].iloc[0])
    start_idx = out.index[out["date"] == start_date][0]

    for t in range(start_idx, len(out)):
        cf_price[t] = cf_price[t - 1] * np.exp(out.loc[t, "ukraine_inflation_cf_qoq"] / 100.0)

    out["ukraine_price_level_cf"] = cf_price
    out["ukraine_inflation_cf_yoy_raw"] = 100.0 * (
        out["ukraine_price_level_cf"] / out["ukraine_price_level_cf"].shift(4) - 1.0
    )
    return out


def episode_average(df: pd.DataFrame, start: str, end: str, col: str) -> float:
    m = (df["date"] >= start) & (df["date"] <= end)
    return float(df.loc[m, col].mean())


def sign_label(actual: float, cf: float) -> str:
    diff = cf - actual
    if diff > 1e-9:
        return "higher"
    if diff < -1e-9:
        return "lower"
    return "same"


def print_episode_table(df: pd.DataFrame, title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    print(f"{'Episode':<12} {'Actual inflation (%)':>22} {'Counterfactual inflation (%)':>30} {'Difference (pp)':>18}")
    for label, start, end in [
        ("2008-2009", "2008-01-01", "2009-12-31"),
        ("2014-2015", "2014-01-01", "2015-12-31"),
        ("2022-2023", "2022-01-01", "2023-12-31"),
    ]:
        actual = episode_average(df, start, end, "ukraine_inflation_actual_yoy")
        cfw = episode_average(df, start, end, "ukraine_inflation_cf_yoy_weighted")
        diff = cfw - actual
        print(f"{label:<12} {actual:>22.1f} {cfw:>30.1f} {diff:>18.1f}")


def run_svar_spec(
    df: pd.DataFrame,
    fixed_lag: int | None,
    save_figure_path: Path,
    save_summary_path: Path | None = None,
    figure_title: str = "",
    robustness_mode: bool = False,
) -> pd.DataFrame:
    ua_cols = ["ukraine_output_growth_qoq", "ukraine_inflation_qoq"]
    ua_lag, ua_results = fit_var_block(df, ua_cols, lag=fixed_lag)
    ua_B, ua_eps, _ = identify_bq(ua_results)

    ea_cols = ["ea_output_growth_qoq", "ea_inflation_qoq"]
    ea_lag, ea_results = fit_var_block(df, ea_cols, lag=fixed_lag)
    ea_B, ea_eps, _ = identify_bq(ea_results)

    ua_shocks = build_shocks_df(df, ua_lag, ua_eps, "ua")
    ea_shocks = build_shocks_df(df, ea_lag, ea_eps, "ea")
    shocks = ua_shocks.merge(ea_shocks, on="date", how="inner").sort_values("date").reset_index(drop=True)

    cf = simulate_counterfactual_qoq(df, ua_results, ua_B, ua_lag, shocks)
    cf = build_counterfactual_price_and_yoy(cf)

    cf["regime_weight"] = cf["date"].apply(get_regime_weight)
    cf["ukraine_inflation_actual_yoy"] = cf["ukraine_inflation_yoy"]
    cf["ukraine_inflation_cf_yoy_weighted"] = (
        cf["regime_weight"] * cf["ukraine_inflation_cf_yoy_raw"]
        + (1.0 - cf["regime_weight"]) * cf["ukraine_inflation_actual_yoy"]
    )

    out = cf.dropna(subset=["ukraine_inflation_cf_yoy_raw"]).copy().reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    ax.plot(out["date"], out["ukraine_inflation_actual_yoy"], linewidth=2.2, label="Actual Ukraine inflation (y/y)")
    ax.plot(
        out["date"],
        out["ukraine_inflation_cf_yoy_weighted"],
        linewidth=2.2,
        label="Counterfactual inflation under euro-area membership (y/y)",
    )

    for label, start, end in [
        ("2008–2009", "2008-01-01", "2009-12-31"),
        ("2014–2015", "2014-01-01", "2015-12-31"),
        ("2022–2023", "2022-01-01", "2023-12-31"),
    ]:
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        ax.axvspan(start_ts, end_ts, alpha=0.08)
        x_mid = start_ts + (end_ts - start_ts) / 2
        ax.text(x_mid, 0.96, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9)

    ax.axhline(0, linewidth=1.0, alpha=0.6)
    ax.grid(True, linewidth=0.6, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(figure_title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Year-on-year inflation (%)")
    ax.legend(frameon=True)
    fig.text(
        0.5,
        0.01,
        "Note: The orange series represents the weighted counterfactual inflation path.",
        ha="center",
        va="bottom",
        fontsize=9,
        style="italic",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(save_figure_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    if save_summary_path is not None:
        lines = []
        lines.append("ROBUSTNESS CHECK - FIXED LAG 2" if robustness_mode else "COUNTERFACTUAL SUMMARY")
        lines.append("=" * 72)
        lines.append("")
        lines.append(f"Mean actual y/y inflation        : {out['ukraine_inflation_actual_yoy'].mean():.3f}")
        lines.append(f"Mean raw counterfactual y/y      : {out['ukraine_inflation_cf_yoy_raw'].mean():.3f}")
        lines.append(f"Mean weighted counterfactual y/y : {out['ukraine_inflation_cf_yoy_weighted'].mean():.3f}")
        lines.append("")
        lines.append("Episode averages")
        for label, start, end in [
            ("2008-2009", "2008-01-01", "2009-12-31"),
            ("2014-2015", "2014-01-01", "2015-12-31"),
            ("2022-2023", "2022-01-01", "2023-12-31"),
        ]:
            actual = episode_average(out, start, end, "ukraine_inflation_actual_yoy")
            cfw = episode_average(out, start, end, "ukraine_inflation_cf_yoy_weighted")
            if robustness_mode:
                lines.append(f"  {label} actual / weighted CF")
                lines.append(f"    {actual:.3f} / {cfw:.3f}  -> counterfactual is {sign_label(actual, cfw)}")
            else:
                lines.append(f"  {label} actual / weighted CF")
                lines.append(f"    {actual:.3f} / {cfw:.3f}")
        save_summary_path.write_text("\n".join(lines), encoding="utf-8")

    return out


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not UKRAINE_CPI_FILE.exists():
        raise FileNotFoundError(f"Missing file: {UKRAINE_CPI_FILE}")
    if not EA_HICP_PANEL_FILE.exists():
        raise FileNotFoundError(f"Missing file: {EA_HICP_PANEL_FILE}")

    print(f"Using data folder: {DATA_DIR.resolve()}")
    print(f"Using output folder: {OUTPUT_DIR.resolve()}")
    print(f"Ukraine activity source: {UKRAINE_ACTIVITY_SOURCE}")
    print("Building estimation sample in memory...")
    estimation = build_estimation_sample()

    print("\nADF diagnostics:")
    print(adf_report(estimation["ukraine_output_growth_qoq"], "ukraine_output_growth_qoq"))
    print()
    print(adf_report(estimation["ukraine_inflation_qoq"], "ukraine_inflation_qoq"))
    print()
    print(adf_report(estimation["ea_output_growth_qoq"], "ea_output_growth_qoq"))
    print()
    print(adf_report(estimation["ea_inflation_qoq"], "ea_inflation_qoq"))
    print()

    print("Running baseline specification...")
    baseline = run_svar_spec(
        estimation,
        fixed_lag=None,
        save_figure_path=OUT_MAIN_FIGURE,
        save_summary_path=None,
        figure_title="Ukraine inflation: actual vs counterfactual under euro-area membership",
        robustness_mode=False,
    )
    print_episode_table(baseline, "Baseline episode results")

    print("Running lag-2 robustness...")
    robust = run_svar_spec(
        estimation,
        fixed_lag=2,
        save_figure_path=OUT_ROBUST_FIGURE,
        save_summary_path=OUT_ROBUST_SUMMARY,
        figure_title="Robustness check: fixed lag 2",
        robustness_mode=True,
    )
    print_episode_table(robust, "Lag-2 robustness episode results")

    print("\nSaved:")
    print(" -", OUT_MAIN_FIGURE.resolve())
    print(" -", OUT_ROBUST_SUMMARY.resolve())
    print(" -", OUT_ROBUST_FIGURE.resolve())


if __name__ == "__main__":
    main()