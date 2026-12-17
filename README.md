# Is Timing the Market Possible?

**A Hidden Markov Model Approach to Regime-Switching in Asset Allocation**
*A GMM-HMM framework with soft-weighted CVaR optimization*

Bachelor's thesis in Business and Economics, Department of Finance, University of Zurich
Alessandro Vanzetti · Supervisor: Prof. Dr. Marc Paolella · Submitted 21 July 2026 · Grade 6.0/6

**[Read the full thesis (PDF, 72 pages)](Thesis.pdf)**

## Abstract

This thesis asks whether market regime inference improves asset allocation. A two-state Gaussian-mixture hidden Markov model, re-estimated every week on a rolling two-year window from a GJR-GARCH volatility forecast, weekly returns and trading volume, gives a one-week-ahead probability of the high-volatility crash regime. Out of sample, the signal identifies tail risk rather than direction: its ROC-AUC is 0.71 for worst-decile weeks against 0.54 for negative weeks. It therefore drives a posterior-weighted CVaR allocation across the S&P 500, gold and long-term Treasuries. From December 2006 to March 2026 the strategy earns 11.7% a year after costs, with a Sharpe ratio of 0.76 and a maximum drawdown of 25%. A static portfolio holding its own average weights earns 8.3%, with a Sharpe ratio of 0.49 and a 43% drawdown: the value lies in the timing, not the asset mix. The advantage survives higher costs, other hyperparameters and a block bootstrap that re-estimates the pipeline on 100 reordered histories (it beats the static portfolio on 97). Its limit is 2022, when bonds fell together with equities.

## Main result

Out-of-sample performance of the multi-asset model (thesis Table 3.5). SPY/GLD/TLT, December 2006 – March 2026, weekly rebalancing.

|                     | HMM (gross) | HMM (net) | Static 77/8/15 | SPY buy & hold |
|---------------------|------------:|----------:|---------------:|---------------:|
| CAGR (%)            |       12.11 |     11.72 |           8.26 |           8.32 |
| Ann. volatility (%) |       13.17 |     13.16 |          14.35 |          18.22 |
| Sharpe ratio        |       0.784 |     0.758 |          0.488 |          0.422 |
| Max drawdown (%)    |      −24.92 |    −25.23 |         −42.97 |         −55.99 |

*HMM (net)* deducts 10 bps per unit of one-way turnover. The static benchmark holds the strategy's own average weights (77% SPY, 8% GLD, 15% TLT) at all times, so the gap between the two columns measures the value of the timing alone.

## How the model works

Every week, using only data available at that point:

1. **Volatility forecast.** A GJR-GARCH(1,1) with Student-t errors is fitted to the last 500 daily SPY returns and simulated (5,000 paths) to forecast next week's volatility. If the fit fails, last week's realized volatility is used instead.
2. **Regime signal.** A two-state Gaussian-mixture HMM (two mixture components per state) is fitted to the last 104 weeks of three standardized features: the volatility forecast, the square root of weekly volume and the weekly log return. The state with the higher average forecast volatility is labelled the crash state, and the last state probability is propagated through the transition matrix to give next week's crash probability *p*.
3. **Crash portfolio.** Long-only SPY/GLD/TLT weights that minimize CVaR at 95% (Rockafellar–Uryasev linear program), with each in-window week weighted by its crash-state probability. If this weighting leaves three or fewer effective scenarios, the crash portfolio is 100% TLT.
4. **Allocation.** The portfolio holds (1 − *p*) × 100% SPY + *p* × the crash portfolio.

## Repository

```
├── Thesis.pdf                        full thesis
├── multi_asset_GJR_HMM_RUCVaR.py     multi-asset model, reproduces Table 3.5
└── data/                             not included, see below
```

The code covers the multi-asset model. The single-asset strategy, the feature ablations, the block bootstrap and the stress-period analysis are reported in the thesis.

## Running the code

**Requirements.** Python 3.10–3.12 with the package versions used in the thesis:

```bash
pip install numpy==1.26.3 pandas==2.2.0 scipy==1.14.1 scikit-learn==1.5.1 hmmlearn==0.3.3 arch==8.0.0
```

**Data.** The thesis uses OHLCV data from Interactive Brokers, which is not included in this repository. To run the script, create a `data/` folder next to it with four CSV files:

| File               | Frequency | Required columns                                   |
|--------------------|-----------|----------------------------------------------------|
| `SPY_week_25Y.csv` | weekly    | `Date`, `Close` (or `Adj Close`), `volume`         |
| `GLD_week_25Y.csv` | weekly    | `Date`, `Close` (or `Adj Close`)                   |
| `TLT_week_25Y.csv` | weekly    | `Date`, `Close` (or `Adj Close`)                   |
| `SPY_day_25Y.csv`  | daily     | `Date`, `close`                                    |

`Adj Close` is used when present. Weekly series are aligned to Friday closes and merged by inner join, so the sample starts at GLD's inception (November 2004) and the out-of-sample period at December 2006, after the first two-year window.

**Run.**

```bash
python multi_asset_GJR_HMM_RUCVaR.py
```

The script prints a QLIKE comparison of the volatility forecasts (EWMA, GARCH, GJR-GARCH, last week's realized volatility), the number of fallbacks, the strategy's average weights and the performance table. The volatility step is the slow part: it fits one GARCH and one simulated GJR-GARCH model for each of roughly 1,100 weeks. Because the GJR-GARCH forecasts are simulated, results from other data or runs can differ slightly from Table 3.5.

## Citation

Vanzetti, A. (2026). *Is Timing the Market Possible? A Hidden Markov Model Approach to Regime-Switching in Asset Allocation.* Bachelor's thesis, Department of Finance, University of Zurich.
