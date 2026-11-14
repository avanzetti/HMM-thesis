import logging
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model
from hmmlearn import hmm
from scipy.optimize import linprog
from sklearn.preprocessing import StandardScaler


logging.getLogger("hmmlearn").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"hmmlearn.*")


DATA_DIR = Path(__file__).resolve().parent / "data"
SPY_PATH = DATA_DIR / "SPY_week_25Y.csv"
SPY_DAILY_PATH = DATA_DIR / "SPY_day_25Y.csv"
GLD_PATH = DATA_DIR / "GLD_week_25Y.csv"
TLT_PATH = DATA_DIR / "TLT_week_25Y.csv"

RANDOM_SEED = 3

DAILY_WINDOW = 500
GARCH_SIMULATIONS = 5000

N_STATES = 2
N_MIX = 2
COVARIANCE_TYPE = "diag"
WINDOW_SIZE = 104
HMM_ITER = 100

MODEL_FEATURES = ["volume", "Forecasted_Vol", "Return"]
COMPARISON_START_DATE = pd.Timestamp("2005-11-25")

BETA = 0.95
EMERGENCY_EFFECTIVE_N = 3.0
TRANSACTION_COST_BPS = 10.0

OPT_ASSET_COLS = ["Return", "Gold_Return", "TLT_Return"]
OPT_ASSET_NAMES = ["SPY", "GLD", "TLT"]
SAFE_PORTFOLIO_WEIGHTS = {"SPY": 1.0, "GLD": 0.0, "TLT": 0.0}
FALLBACK_CRASH_WEIGHTS = {"SPY": 0.0, "GLD": 0.0, "TLT": 1.0}


np.random.seed(RANDOM_SEED)


def log_to_simple(log_r):
    return np.expm1(log_r)


def simple_to_log(simple_r):
    simple_r = np.asarray(simple_r)
    if np.any(1.0 + simple_r <= 0):
        raise ValueError("Simple return <= -100% cannot be converted to log return.")
    return np.log1p(simple_r)


def normalize_scenario_weights(weights, eps=1e-12):
    p = np.asarray(weights, dtype=float)
    p = np.where(np.isfinite(p) & (p > 0), p, 0.0)
    total = p.sum()
    if total <= eps:
        raise ValueError("Scenario weights sum to zero or are invalid.")
    return p / total


def effective_sample_size(weights):

    p = normalize_scenario_weights(weights)
    return 1.0 / np.sum(p ** 2)


def optimize_weighted_ru_cvar_linprog_multi(asset_log_returns, scenario_weights,
                                            beta=0.95, asset_names=None):


    if hasattr(asset_log_returns, "to_numpy"):
        R_log = asset_log_returns.to_numpy(dtype=float)
        if asset_names is None:
            asset_names = list(asset_log_returns.columns)
    else:
        R_log = np.asarray(asset_log_returns, dtype=float)

    n_scenarios, n_assets = R_log.shape
    p = normalize_scenario_weights(scenario_weights)
    if len(p) != n_scenarios:
        raise ValueError("scenario_weights length must match number of scenarios.")
    if asset_names is None:
        asset_names = [f"Asset_{j + 1}" for j in range(n_assets)]

    R_simple = np.expm1(R_log)


    alpha_idx = n_assets
    u_start = n_assets + 1
    n_vars = n_assets + 1 + n_scenarios

    c = np.zeros(n_vars)
    c[alpha_idx] = 1.0
    c[u_start:] = p / (1.0 - beta)


    A_ub = np.zeros((n_scenarios, n_vars))
    A_ub[:, :n_assets] = -R_simple
    A_ub[:, alpha_idx] = -1.0
    A_ub[:, u_start:] = -np.eye(n_scenarios)
    b_ub = np.zeros(n_scenarios)

    A_eq = np.zeros((1, n_vars))
    A_eq[0, :n_assets] = 1.0
    b_eq = np.array([1.0])

    bounds = [(0.0, 1.0)] * n_assets + [(None, None)] + [(0.0, None)] * n_scenarios

    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Weighted RU-CVaR optimization failed: {res.message}")

    weights = res.x[:n_assets]
    return {"weights": {asset_names[j]: float(weights[j]) for j in range(n_assets)},
            "alpha": float(res.x[alpha_idx]),
            "cvar": float(res.fun),
            "effective_n": effective_sample_size(p)}


def make_constant_weight_frame(index, weights):
    return pd.DataFrame({k: float(v) for k, v in weights.items()},
                        index=pd.Index(index))


def compute_portfolio_trade_stats(weights, asset_returns,
                                  transaction_cost_bps=0.0, is_log_returns=True):


    weights = pd.DataFrame(weights).copy()
    asset_returns = pd.DataFrame(asset_returns).copy()
    asset_names = list(weights.columns)
    asset_returns = asset_returns[asset_names]

    common_index = weights.index.intersection(asset_returns.index)
    weights = weights.reindex(common_index).apply(pd.to_numeric, errors="coerce")
    asset_returns = asset_returns.reindex(common_index).apply(pd.to_numeric,
                                                              errors="coerce")
    if is_log_returns:
        asset_returns = np.expm1(asset_returns)

    valid = weights.notna().all(axis=1) & asset_returns.notna().all(axis=1)
    weights = weights.loc[valid].copy()
    asset_returns = asset_returns.loc[valid].copy()
    weights = weights.div(weights.sum(axis=1), axis=0)

    gross_simple = (weights * asset_returns).sum(axis=1)
    turnover = pd.Series(0.0, index=weights.index, dtype=float)

    prev_target = None
    prev_asset_return = None
    for idx in weights.index:
        target = weights.loc[idx]
        if prev_target is not None:
            grown = prev_target * (1.0 + prev_asset_return)
            total = grown.sum()
            pre_trade = grown / total if np.isfinite(total) and total > 0 else prev_target
            turnover.loc[idx] = 0.5 * np.abs(target - pre_trade).sum()
        prev_target = target
        prev_asset_return = asset_returns.loc[idx]

    cost = turnover * (float(transaction_cost_bps) / 10000.0)
    net_simple = (1.0 + gross_simple) * (1.0 - cost) - 1.0
    return pd.DataFrame({"Gross_Return_Simple": gross_simple,
                         "Portfolio_Turnover": turnover,
                         "Transaction_Cost": cost,
                         "Net_Return_Simple": net_simple})


def compute_stats(returns, benchmark_returns=None, rf_returns=None, freq="W",
                  is_log_returns=True, weights=None, asset_returns=None,
                  transaction_cost=False, transaction_cost_bps=10.0):


    returns = pd.Series(returns).dropna().astype(float)
    if is_log_returns:
        returns = np.expm1(returns)
        if benchmark_returns is not None:
            benchmark_returns = np.expm1(pd.Series(benchmark_returns).dropna().astype(float))
        if rf_returns is not None:
            rf_returns = np.expm1(pd.Series(rf_returns).dropna().astype(float))
    else:
        if benchmark_returns is not None:
            benchmark_returns = pd.Series(benchmark_returns).dropna().astype(float)
        if rf_returns is not None:
            rf_returns = pd.Series(rf_returns).dropna().astype(float)

    periods_per_year = {"D": 252, "W": 52, "M": 12}[freq]

    turnover_series = None
    transaction_cost_series = None
    gross_returns = returns.copy()

    if weights is not None or asset_returns is not None:
        if weights is None or asset_returns is None:
            raise ValueError("weights and asset_returns must be provided together.")
        trade_stats = compute_portfolio_trade_stats(
            weights=weights, asset_returns=asset_returns,
            transaction_cost_bps=transaction_cost_bps if transaction_cost else 0.0,
            is_log_returns=is_log_returns)
        aligned = pd.concat([returns.rename("Gross_Return_Input"), trade_stats],
                            axis=1).dropna()
        gross_returns = aligned["Gross_Return_Input"]
        turnover_series = aligned["Portfolio_Turnover"]
        transaction_cost_series = aligned["Transaction_Cost"]
        returns = aligned["Net_Return_Simple"] if transaction_cost else gross_returns
        if benchmark_returns is not None:
            benchmark_returns = benchmark_returns.reindex(returns.index)
        if rf_returns is not None:
            rf_returns = rf_returns.reindex(returns.index)

    if rf_returns is None:
        rf_returns = pd.Series((np.log(1 + 0.02) / 52), index=returns.index)
    else:
        rf_returns = rf_returns.reindex(returns.index).fillna(0.0)

    cumulative_return = (1.0 + returns).prod()
    years = len(returns) / periods_per_year
    cagr = cumulative_return ** (1.0 / years) - 1.0 if years > 0 else np.nan

    wealth = (1.0 + returns).cumprod()
    peak = wealth.cummax()
    drawdown = (wealth - peak) / peak
    max_drawdown = drawdown.min()
    avg_drawdown = drawdown[drawdown < 0].mean()
    is_dd = drawdown < 0
    max_dd_duration = is_dd.groupby((~is_dd).cumsum()).cumsum().max()

    ann_ret = returns.mean() * periods_per_year
    ann_rf = rf_returns.mean() * periods_per_year
    volatility = returns.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe_ratio = (ann_ret - ann_rf) / volatility if volatility != 0 else np.nan

    beta = treynor = alpha = info_ratio = m2 = np.nan
    if benchmark_returns is not None:
        benchmark_returns = benchmark_returns.reindex(returns.index)
        aligned = pd.concat([returns, benchmark_returns, rf_returns], axis=1).dropna()
        aligned.columns = ["ret", "bench", "rf"]
        if len(aligned) > 1:
            ann_ret = aligned["ret"].mean() * periods_per_year
            ann_bench = aligned["bench"].mean() * periods_per_year
            ann_rf = aligned["rf"].mean() * periods_per_year
            bench_vol = aligned["bench"].std(ddof=1) * np.sqrt(periods_per_year)

            cov = np.cov(aligned["ret"], aligned["bench"])
            beta = cov[0, 1] / cov[1, 1] if cov[1, 1] != 0 else np.nan
            if beta != 0 and not np.isnan(beta):
                treynor = (ann_ret - ann_rf) / beta
            alpha = ann_ret - (ann_rf + beta * (ann_bench - ann_rf))

            active = aligned["ret"] - aligned["bench"]
            tracking_error = active.std(ddof=1) * np.sqrt(periods_per_year)
            info_ratio = ((ann_ret - ann_bench) / tracking_error
                          if tracking_error != 0 else np.nan)

            strat_vol = aligned["ret"].std(ddof=1) * np.sqrt(periods_per_year)
            m2 = ((bench_vol / strat_vol) * ann_ret
                  + ((strat_vol - bench_vol) / strat_vol) * ann_rf
                  ) if strat_vol != 0 else np.nan

    stats = {"CAGR": cagr, "Max Drawdown": max_drawdown,
             "Max DD Duration (Weeks)": max_dd_duration,
             "Average Drawdown": avg_drawdown, "Volatility": volatility,
             "Sharpe Ratio": sharpe_ratio, "Beta": beta,
             "Treynor Ratio": treynor, "Jensen Alpha": alpha,
             "Information Ratio": info_ratio,
             "M2 Measure volatility targeting": m2}

    if turnover_series is not None:
        stats["Average Turnover"] = turnover_series.mean()
        stats["Annualized Turnover"] = turnover_series.mean() * periods_per_year
        if transaction_cost_series is not None and transaction_cost:
            gross_wealth = (1.0 + gross_returns).cumprod()
            net_wealth = (1.0 + returns).cumprod()
            stats["Cumulative Cost Drag"] = (
                1.0 - net_wealth.iloc[-1] / gross_wealth.iloc[-1]
                if len(gross_wealth) else np.nan)
    return stats


def load_and_merge_weekly() -> pd.DataFrame:
    spy_raw = pd.read_csv(SPY_PATH)
    gld_raw = pd.read_csv(GLD_PATH)
    tlt_raw = pd.read_csv(TLT_PATH)
    spy_raw["volume"] = np.sqrt(spy_raw["volume"])

    for df in [spy_raw, gld_raw, tlt_raw]:
        if "Adj Close" in df.columns:
            df.rename(columns={"Adj Close": "close"}, inplace=True)
        elif "Close" in df.columns:
            df.rename(columns={"Close": "close"}, inplace=True)
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.tz_localize(None)

    cleaned = []
    for df in [spy_raw, gld_raw, tlt_raw]:
        df["close"] = (df["close"].astype(str).str.strip()
                       .str.replace(",", "", regex=False))
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df.dropna(subset=["Date", "close"], inplace=True)

        df.set_index("Date", inplace=True)
        cleaned.append(df.resample("W-FRI").last().dropna())

    merged = pd.concat([cleaned[0][["close", "volume"]],
                        cleaned[1]["close"].rename("Gold_close"),
                        cleaned[2]["close"].rename("TLT_close")],
                       axis=1, join="inner").reset_index()

    merged["Return"] = np.log(merged["close"] / merged["close"].shift(1))
    merged["Gold_Return"] = np.log(merged["Gold_close"] / merged["Gold_close"].shift(1))
    merged["TLT_Return"] = np.log(merged["TLT_close"] / merged["TLT_close"].shift(1))
    merged["Cash_Return"] = np.log1p(0.02 / 52)
    merged["Volatility"] = merged["Return"].rolling(window=2).std().shift(1)

    merged = merged.dropna().reset_index(drop=True)
    merged["Index"] = merged.index
    return merged


def load_daily_spy() -> pd.DataFrame:
    df = pd.read_csv(SPY_DAILY_PATH)
    df.columns = [c.strip() for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["Date", "close"]).sort_values("Date").reset_index(drop=True)
    df["Return_Daily"] = np.log(df["close"] / df["close"].shift(1))
    return df.dropna(subset=["Return_Daily"]).set_index("Date")


def ewma_one_step_var(returns_dec, lam=0.94):
    x = np.asarray(returns_dec, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return np.nan
    var = np.var(x, ddof=1)
    for r in x:
        var = lam * var + (1 - lam) * (r ** 2)
    return var


def fit_arch_and_forecast_week_variance(returns_dec, horizon_days, model_name,
                                        simulations=GARCH_SIMULATIONS):
    x = np.asarray(returns_dec, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 250:
        return np.nan
    x_pct = 100.0 * x

    if model_name == "GARCH":
        am = arch_model(x_pct, mean="Zero", vol="GARCH", p=1, o=0, q=1,
                        dist="t", rescale=True)
    elif model_name == "GJR":
        am = arch_model(x_pct, mean="Zero", vol="GARCH", p=1, o=1, q=1,
                        dist="t", rescale=True)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    try:
        res = am.fit(disp="off")
        if model_name == "GARCH":
            fcst = res.forecast(horizon=horizon_days, method="analytic",
                                reindex=False)
        else:
            fcst = res.forecast(horizon=horizon_days, method="simulation",
                                simulations=simulations, reindex=False)
        daily_var_pct2 = np.asarray(fcst.variance.values[-1, :horizon_days],
                                    dtype=float)
        daily_var_dec2 = daily_var_pct2 / (100.0 ** 2)
        if np.any(~np.isfinite(daily_var_dec2)) or np.any(daily_var_dec2 <= 0):
            return np.nan
        return float(np.sum(daily_var_dec2))
    except Exception:
        return np.nan


def build_volatility_forecasts(spy_data: pd.DataFrame,
                               spy_daily: pd.DataFrame) -> pd.DataFrame:
    for col in ["FVar_EWMA", "FVar_GARCH", "FVar_GJR", "RVar_Weekly"]:
        spy_data[col] = np.nan

    weekly_dates = spy_data["Date"].tolist()
    for k in range(1, len(weekly_dates)):
        prev_week_end = weekly_dates[k - 1]
        curr_week_end = weekly_dates[k]

        next_week_daily = spy_daily.loc[(spy_daily.index > prev_week_end)
                                        & (spy_daily.index <= curr_week_end)]
        horizon_days = len(next_week_daily)
        if horizon_days <= 0:
            continue

        hist_daily = (spy_daily.loc[spy_daily.index <= prev_week_end,
                                    "Return_Daily"].dropna().tail(DAILY_WINDOW))

        realized_week_rets = next_week_daily["Return_Daily"].dropna().values
        spy_data.loc[spy_data["Date"] == curr_week_end, "RVar_Weekly"] = \
            float(np.sum(realized_week_rets ** 2))

        ewma_day_var = ewma_one_step_var(hist_daily.values)
        if np.isfinite(ewma_day_var):
            spy_data.loc[spy_data["Date"] == curr_week_end, "FVar_EWMA"] = \
                horizon_days * ewma_day_var

        for model_name in ["GARCH", "GJR"]:
            fvar = fit_arch_and_forecast_week_variance(
                returns_dec=hist_daily.values, horizon_days=horizon_days,
                model_name=model_name)
            spy_data.loc[spy_data["Date"] == curr_week_end,
                         f"FVar_{model_name}"] = fvar

    for name in ["EWMA", "GARCH", "GJR"]:
        spy_data[f"FVol_{name}"] = np.sqrt(spy_data[f"FVar_{name}"])
    return spy_data


def qlike(rv, fv):
    rv = np.asarray(rv, dtype=float)
    fv = np.asarray(fv, dtype=float)
    mask = np.isfinite(rv) & np.isfinite(fv) & (rv > 0) & (fv > 0)
    return np.mean(np.log(fv[mask]) + rv[mask] / fv[mask])


def run_flagship_backtest(spy_data: pd.DataFrame) -> pd.DataFrame:
    results = []
    exception_count_hmm = 0
    emergency_fallbacks = 0

    loop_dates = pd.to_datetime(spy_data["Date"], errors="coerce")
    start_idx = max(WINDOW_SIZE, int(loop_dates.searchsorted(COMPARISON_START_DATE)))

    for i in range(start_idx, len(spy_data)):
        train_data = spy_data.iloc[i - WINDOW_SIZE:i].copy()
        test_row = spy_data.iloc[i]

        prob_crash = np.nan
        crash_eff_n = np.nan
        used_crash = {k: np.nan for k in OPT_ASSET_NAMES}

        try:

            x_train = train_data[MODEL_FEATURES].values
            x_train_scaled = StandardScaler().fit_transform(x_train)

            model = hmm.GMMHMM(n_components=N_STATES, n_mix=N_MIX,
                               covariance_type=COVARIANCE_TYPE,
                               n_iter=HMM_ITER, random_state=0)
            model.fit(x_train_scaled)

            posteriors = model.predict_proba(x_train_scaled)
            pi_next = posteriors[-1] @ model.transmat_

            states = model.predict(x_train_scaled)
            train_data["State"] = states
            state_metrics = train_data.groupby("State").agg(
                {"Return": "mean", "Forecasted_Vol": "mean"})
            high_risk_state = int(state_metrics["Forecasted_Vol"].idxmax())

            prob_crash = float(pi_next[high_risk_state])
            prob_safe = 1.0 - prob_crash


            scenario_weights = normalize_scenario_weights(
                posteriors[:, high_risk_state])
            crash_eff_n = effective_sample_size(scenario_weights)

            if crash_eff_n <= EMERGENCY_EFFECTIVE_N:
                emergency_fallbacks += 1
                used_crash = dict(FALLBACK_CRASH_WEIGHTS)
            else:
                opt_res = optimize_weighted_ru_cvar_linprog_multi(
                    train_data[OPT_ASSET_COLS],
                    scenario_weights=scenario_weights,
                    beta=BETA, asset_names=OPT_ASSET_NAMES)
                used_crash = opt_res["weights"]


            weight = {a: prob_safe * SAFE_PORTFOLIO_WEIGHTS[a]
                         + prob_crash * used_crash[a]
                      for a in OPT_ASSET_NAMES}

            weight_sum = sum(weight.values())
            if not np.isfinite(weight_sum) or abs(weight_sum - 1.0) > 1e-10:
                raise RuntimeError(f"Weights do not sum to 1. Sum={weight_sum}")
        except Exception:
            weight = dict(SAFE_PORTFOLIO_WEIGHTS)
            prob_crash = np.nan
            crash_eff_n = np.nan
            exception_count_hmm += 1

        r = {"SPY": float(test_row["Return"]),
             "GLD": float(test_row["Gold_Return"]),
             "TLT": float(test_row["TLT_Return"])}
        strategy_simple = sum(weight[a] * log_to_simple(r[a])
                              for a in OPT_ASSET_NAMES)
        results.append({
            "Date": test_row["Date"],
            "Strategy_Return": float(np.log1p(strategy_simple)),
            "SPY_Return": r["SPY"], "GLD_Return": r["GLD"],
            "TLT_Return": r["TLT"],
            "Weight_SPY": weight["SPY"], "Weight_GLD": weight["GLD"],
            "Weight_TLT": weight["TLT"],
            "Prob_Crash": prob_crash, "Crash_Effective_N": crash_eff_n})

    print(f"\nHMM estimation failures (fallback to safe portfolio): "
          f"{exception_count_hmm}")
    print(f"Emergency 100%-TLT fallbacks (N_eff <= {EMERGENCY_EFFECTIVE_N}): "
          f"{emergency_fallbacks}")
    return pd.DataFrame(results)


def main() -> None:
    print("Loading and merging weekly SPY/GLD/TLT data ...")
    spy_data = load_and_merge_weekly()
    spy_daily = load_daily_spy()
    print(f"Merged weekly sample: {len(spy_data)} weeks "
          f"({spy_data['Date'].iloc[0]:%Y-%m-%d} to "
          f"{spy_data['Date'].iloc[-1]:%Y-%m-%d})")

    print("Building volatility forecasts (one GARCH fit and one simulated "
          "GJR fit per week; this is the slow step) ...")
    spy_data = build_volatility_forecasts(spy_data, spy_daily)

    report = {name: qlike(spy_data["RVar_Weekly"], spy_data[f"FVar_{name}"])
              for name in ["EWMA", "GARCH", "GJR"]}
    report["Naive (last week's RV)"] = qlike(spy_data["RVar_Weekly"],
                                     spy_data["RVar_Weekly"].shift(1))
    print("\n=== QLIKE FORECAST COMPARISON (lower is better) ===")
    print(pd.DataFrame.from_dict(report, orient="index",
                                 columns=["SPY_QLIKE"]).sort_values("SPY_QLIKE").round(4))

    spy_data["Forecasted_Vol"] = spy_data["FVol_GJR"].fillna(spy_data["Volatility"])
    spy_data = spy_data.dropna(subset=["Forecasted_Vol", "Return", "volume"]).copy()

    print("\nRunning rolling HMM + soft-weighted RU-CVaR backtest ...")
    final_results_df = run_flagship_backtest(spy_data)
    print(f"Out-of-sample weeks: {len(final_results_df)} "
          f"({final_results_df['Date'].iloc[0]:%Y-%m-%d} to "
          f"{final_results_df['Date'].iloc[-1]:%Y-%m-%d})")

    ess = final_results_df["Crash_Effective_N"]
    print(f"Kish effective sample size: mean {ess.mean():.1f}, "
          f"median {ess.median():.1f}, min {ess.min():.4f}")


    hmm_series = final_results_df.set_index("Date")["Strategy_Return"].sort_index()
    hmm_weights = (final_results_df.set_index("Date")
                   [["Weight_SPY", "Weight_GLD", "Weight_TLT"]]
                   .rename(columns={"Weight_SPY": "SPY", "Weight_GLD": "GLD",
                                    "Weight_TLT": "TLT"}).sort_index())
    asset_returns = (final_results_df.set_index("Date")
                     [["SPY_Return", "GLD_Return", "TLT_Return"]]
                     .rename(columns={"SPY_Return": "SPY", "GLD_Return": "GLD",
                                      "TLT_Return": "TLT"}).sort_index())
    spy_bh_series = asset_returns["SPY"]


    mean_weights = {a: float(hmm_weights[a].mean()) for a in OPT_ASSET_NAMES}
    print("\nHMM average exposures (static benchmark weights): "
          + ", ".join(f"{a} {100 * w:.1f}%" for a, w in mean_weights.items()))
    static_simple = sum(mean_weights[a] * np.expm1(asset_returns[a])
                        for a in OPT_ASSET_NAMES)
    static_log = pd.Series(np.log1p(static_simple), index=asset_returns.index)

    perf = {}
    perf["HMM (gross)"] = compute_stats(
        hmm_series, benchmark_returns=spy_bh_series,
        weights=hmm_weights, asset_returns=asset_returns)
    perf["HMM (net 10 bps)"] = compute_stats(
        hmm_series, benchmark_returns=spy_bh_series,
        weights=hmm_weights, asset_returns=asset_returns,
        transaction_cost=True, transaction_cost_bps=TRANSACTION_COST_BPS)
    perf["Static mean-weight"] = compute_stats(
        static_log, benchmark_returns=spy_bh_series,
        weights=make_constant_weight_frame(asset_returns.index, mean_weights),
        asset_returns=asset_returns)


    perf["SPY Buy & Hold"] = compute_stats(
        spy_bh_series, benchmark_returns=spy_bh_series,
        weights=make_constant_weight_frame(asset_returns.index,
                                           {"SPY": 1.0, "GLD": 0.0, "TLT": 0.0}),
        asset_returns=asset_returns)

    print("\n=== PERFORMANCE TABLE (Table 3.5) ===")
    print(pd.DataFrame(perf).round(4).to_string())


if __name__ == "__main__":
    main()
