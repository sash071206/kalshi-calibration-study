# Well-Informed but Biased: Calibration, Forecast Information and Tradability in Kalshi's Daily Temperature Markets

**Paper:** [Read the PDF](Kalshi_Calibration_Paper.pdf) · [SSRN Working Paper No. 7758258](https://ssrn.com/abstract=7758258)

[![SSRN](https://img.shields.io/badge/SSRN-7758258-blue)](https://ssrn.com/abstract=7758258)

When a Kalshi contract trades at 30 cents, does the event really happen 30% of the time? Does the market know more than a public weather forecast? And can anyone profit from its mistakes after paying spreads and fees?

This repository contains the code and figures for a study of **29,324 daily-high temperature contracts on 755 days in 7 US cities** (October 2024 – November 2026), priced 24 hours before close.

## Key findings

| # | Finding | Evidence |
|---|---|---|
| 1 | **Favourite–longshot bias.** Cheap contracts resolve YES less often than priced; 40–60¢ contracts more often. | Calibration slope b = 1.21, z = 9.1 (clustered by day); b > 1 in all 7 cities and 4 of 5 half-years |
| 2 | **The market beats a public weather forecast.** | Brier score 0.104 (market) vs 0.130 (best recalibrated forecast model), in every city and both halves |
| 3 | **The forecast adds only a sliver of information.** | Out-of-sample blend improves Brier by ~0.5% |
| 4 | **Nothing is tradable after costs.** | Betting against the bias: +0.3¢/contract, t < 1. Trading on the forecast model: −2.5 to −3.5¢/contract, t = −6 to −14 |
| 5 | **Two measurement traps** can create false mispricing. | Mixed price units across API endpoints flipped the conclusion (b = 0.51); wide-quote midpoints faked a 15–30 pt bias |

## Figures

| | |
|---|---|
| ![Calibration](figures/fig1_calibration.png) | ![Cheap contracts](figures/fig2_cheap_contracts.png) |
| **Fig 1.** Price 24h before close vs share resolved YES | **Fig 2.** Zoom on contracts under 30¢ |
| ![Slope by city](figures/fig3_slope_by_city.png) | ![One per day](figures/fig4_one_per_day.png) |
| **Fig 3.** Calibration slope by city (95% CI) | **Fig 4.** Robustness: one random contract per day |
| ![Market vs models](figures/fig5_market_vs_models.png) | ![Trading P&L](figures/fig6_model_trading_pnl.png) |
| **Fig 5.** Market vs forecast models | **Fig 6.** Cumulative P&L of model-based trading after fees |

## Method in brief

- **Prices:** hourly best bid/ask from Kalshi's public API; latest quote at or before 24h before close (≤ 2h old); midpoint price; spread ≤ 10¢; empty books removed. Archive prices (sent in dollars) converted to cents.
- **Calibration:** price buckets with 95% intervals from a block bootstrap that resamples whole days; logistic regression of outcome on logit(price) with standard errors clustered by day.
- **Forecast models:** day-ahead forecasts from Open-Meteo's Previous Runs API (`temperature_2m_previous_day1`), turned into range probabilities with (M1) a rolling normal error model and (M2) a rolling empirical error distribution, both optionally Platt-recalibrated monthly — all fitted only on past data.
- **Information test:** outcome ~ logit(market) + logit(model), clustered by day; blend fitted on the first half, scored on the second.
- **Backtest:** buy YES at the ask or NO at 100 − bid, Kalshi taker fee 0.07·p·(1−p) (rounded up and unrounded), edge thresholds 0/2/5/10¢; t-statistics on daily P&L; must work in both halves.

## How to run

The scripts are written for **Google Colab** and save everything to Google Drive (`MyDrive/kalshi_v4`).

1. Open a new Colab notebook, paste `src/01_collect_and_calibrate.py` into a cell and run it. Allow Drive access. It downloads Kalshi prices (a few hours with all weather contracts; set `WEATHER_ALL = False` for a ~1 hour run) and writes calibration tables and figures to `results/`. If the session disconnects, run it again — finished series are skipped.
2. Run `src/02_forecast_model.py` (~10–30 min): downloads contract ranges, settled values and day-ahead forecasts, builds model M1, writes `results_forecast/`.
3. Run `src/03_recalibrated_models.py` (~2–5 min): builds M2 and the recalibrated models, runs the comparison and backtests, writes `results_recalibrated/`.

To run locally instead, `pip install -r requirements.txt` and run the scripts with Python 3.10+; output is written next to the scripts.

Raw Kalshi data is **not** included in this repository; the scripts download it from the public API.

## Repository structure

```
kalshi-calibration-study/
├── README.md
├── requirements.txt
├── LICENSE
├── src/
│   ├── 01_collect_and_calibrate.py   # prices, cleaning, calibration, bias backtest
│   ├── 02_forecast_model.py          # contract ranges, forecasts, model M1, comparison
│   └── 03_recalibrated_models.py     # models M2 + recalibration, information test, backtests
└── figures/                          # figures used in the paper
```

## Limitations

The benchmark is one public forecast made about a day earlier; traders may use newer runs and live observations. The backtest assumes fills at the quoted price for one contract and ignores maker fees and depth. The sample covers about two years and seven cities. See Section 8 of the paper.

## Data sources

- [Kalshi public API](https://docs.kalshi.com) — market listings, settled values and hourly candlesticks
- [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) — day-ahead forecasts (CC BY 4.0)

## Paper

*Well-Informed but Biased: Calibration, Forecast Information and Tradability in Kalshi's Daily Temperature Markets.* SSRN Working Paper, December 2026. Available at https://ssrn.com/abstract=7758258
