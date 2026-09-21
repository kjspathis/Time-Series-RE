# Phase 4: Accuracy

## 1. Setup

- **Period:** delivery days 2025-03-01 to 2025-05-30, the last three months
  in which all four markets have data.
- **Schedule:** walk-forward backtest with a refit every 7 days (13 folds),
  an expanding window and hourly slots. Neural models stop early on the last
  42 training days.
- **Inputs:**
  - all four auction prices, following the availability matrix;
  - day-ahead RES and load forecasts, mandatory hydro, reserve requirement and
    the four transfer capacities for day D;
  - calendar and Greek holiday features.
- **Intraday targets** are modelled as the spread to the latest auction
  published for the same day (IDA1 to DAM, IDA2 to IDA1, IDA3 to IDA2).
- **Metrics** are in EUR/MWh on the slots every compared forecast covers.
  rMAE is relative to the reference. DM p-values are one-sided
  Diebold-Mariano tests: "vs reference" tests whether the model beats the
  reference, "best better" tests whether the winner beats that model.
- **References:** the similar-day naive for DAM, and the same-day price of the
  previous auction for IDA1-3, which is a much stronger benchmark than any
  historical naive.

Full tables with every model variant and benchmark are in
[results/](results/), produced by
`python main.py compare --run LABEL=runs/<backtest> ... --reference ...`.
The raw forecasts of every run are in `runs/<run>/forecasts.csv`.

## 2. Recommended model per market

| Market | Model | MAE | RMSE | rMAE | Improvement | Significance |
|---|---|---:|---:|---:|---|---|
| DAM | Ensemble of GBM, TimesFM 3.0 and LEAR, without intraday inputs | 18.22 | 26.09 | 0.742 | 25.8% better than the similar-day naive; 4.3% better than the best single model | p < 0.001 vs naive, p = 0.006 vs the best single model |
| IDA1 | GBM on the spread to DAM | 3.81 | 6.48 | 0.943 | 5.7% better than same-day DAM | p < 0.001 |
| IDA2 | Ensemble of LEAR, GBM and LSTM on the spread to IDA1 | 7.40 | 13.64 | 0.991 | 0.9% better than same-day IDA1 | p = 0.028 |
| IDA3 | LEAR on the spread to IDA2 | 7.06 | 10.89 | 0.991 | 0.9% better than same-day IDA2 | p = 0.028 |

For IDA3 the LEAR, GBM and LSTM ensemble has a slightly lower MAE (7.04), but
it is not significantly better than the reference (p = 0.061) or than LEAR
(p = 0.331). LEAR is recommended because it is significant, simpler and three
times faster to refit. On IDA2 the Informer reaches the lowest MAE (7.34) after
the scaling fix described in
[06_cross_dataset_study.md](06_cross_dataset_study.md), but it misses
significance against the benchmark (p = 0.054) where the ensemble reaches it
(p = 0.028), so the ensemble stays the recommendation.

The commands are listed in the [README](../README.md#evaluation).

### DAM, top of the ranking

| Rank | Model | MAE | rMAE |
|---:|---|---:|---:|
| 1 | Ensemble GBM + TimesFM 3.0 + LEAR, no intraday inputs | 18.22 | 0.742 |
| 2 | Ensemble GBM + TimesFM 3.0 + LEAR | 18.36 | 0.748 |
| 3 | GBM, no intraday inputs | 19.04 | 0.776 |
| 4 | Ensemble LEAR + GBM + LSTM | 19.07 | 0.777 |
| 5 | LEAR, no intraday inputs | 19.26 | 0.785 |
| 7 | GBM | 19.39 | 0.790 |
| 8 | LEAR | 19.62 | 0.799 |
| 10 | TimesFM 3.0, zero-shot | 20.50 | 0.835 |
| 11 | LSTM, no intraday inputs | 21.64 | 0.882 |
| 13 | Time Series Transformer | 23.44 | 0.955 |
| 14 | LSTM | 24.16 | 0.984 |
| 16 | Similar-day naive | 24.54 | 1.000 |
| 17-19 | Autoformer, Informer, daily transformer | 24.55-26.42 | 1.000-1.076 |

DAM errors are largest at 19:00-21:00, the evening ramp after solar
production ends (29-33 EUR/MWh MAE), and smallest overnight (9-12 EUR/MWh).

## 3. Findings

1. **Previous price level:** the latest same-day auction explains most of
   an intraday price. The same-day DAM price alone has an IDA1 MAE of 4.04,
   against 23.44 for the best historical naive. Any IDA model must be judged
   against it; the old pipeline had no way to use it.
2. **Spread modelling:** forecasting the spread improves every intraday
   model. LEAR goes from 4.26 to 3.91 on IDA1, from 7.72 to 7.43 on IDA2 and
   from 7.93 to 7.06 on IDA3.
3. **IDA2 and IDA3 are close to efficient** given the available inputs. What
   changes between auctions is mainly updated renewable and load forecasts,
   and the data only contains the day-ahead versions. Without intraday forecast
   updates, no model beats the previous auction by more than about 1%.
4. **Longer history beats intraday inputs for DAM.** Intraday prices only
   exist from June 2024. Dropping them as DAM inputs adds five months of
   training days and improves GBM (19.39 to 19.04), LEAR (19.62 to 19.26) and
   the ensemble (18.36 to 18.22).
5. **Ensembles of different model families help.** GBM, LEAR and a
   foundation model make different errors. Their average is significantly
   better than any member on DAM.
6. **TimesFM 3.0 is competitive with no training at all** (20.50 on DAM),
   helped by same-day covariates: TimesFM 2.5 with price history only reaches
   22.15. It adds diversity to the DAM ensemble but does not help the
   intraday spreads.
7. **Neural networks are limited by data size.** With 250-340 training days,
   LSTM and the transformers are at or below the naive benchmark on DAM, and
   only competitive on the intraday spreads. Dropping the intraday inputs,
   which adds five months of training days, improves the LSTM from 24.16 to
   21.64. The cross-dataset study shows the same models winning on a corpus
   with 13,000 training samples, so the limit is the data, not the
   architecture.
8. **Robustness matters as much as the model.** Clipping LEAR's transformed
   forecasts to the training range removed rare extrapolations (one of
   471 EUR/MWh) and improved DAM LEAR from 21.16 to 19.62.
9. **Hyperparameter tuning of GBM** (15 Optuna trials on February 2025)
   brought only a marginal gain (19.39 to 19.34).
10. **Hugging Face models were misconfigured** until the cross-dataset study:
    the pipeline scales the target and the models scaled it again. With their
    internal scaling switched off, the Informer improves from 10.24 to 7.34 on
    IDA2 and from 27.65 to 25.00 on DAM. All numbers here use the fix.
11. **Pretraining on UTSD** (300 health-domain series) and fine-tuning with a
    frozen encoder did not improve IDA1: MAE 4.00, against 3.87 for the same
    LSTM trained from scratch on the same train/validation/test split.
    Energy-domain UTSD series would be needed to test this properly.
12. **Other checks:**
    - At 15-minute resolution, DAM LEAR gives the same accuracy as hourly,
      as expected while the source prices are hourly.
    - On NYISO (Oct-Dec 2024), LEAR reaches 6.10 USD/MWh against 13.61 for
      the similar-day naive.

## 4. What would improve accuracy further

| Priority | Action | Expected effect |
|---|---|---|
| 1 | Add TTF gas and EUA carbon prices (settlements of D-1). | Main driver of the Greek DAM price level; typically the largest single improvement for thermal-marginal markets. |
| 2 | Add intraday updates of RES and load forecasts, published before each IDA gate. | The information that actually moves IDA2 and IDA3 prices. |
| 3 | Extend the history (IDA prices before June 2024 do not exist, but DAM and exogenous data do) and add data after August 2025. | More training days for GBM and the neural networks, and coverage of the 15-minute market period. |
| 4 | Confirm with the data provider the blank midday DAM cells after 2025-05-30. | Recovers 33 DAM days currently excluded. |
| 5 | Replace observed temperatures with weather forecasts. | Weather can then be used for day D (currently treated as known only after delivery). |
| 6 | Quantile forecasts (TimesFM quantiles, quantile GBM). | Needed for bidding strategies and risk limits. |
| 7 | Rolling calibration windows and daily refits for the production DAM model. | Common in the literature, and cheap for GBM and LEAR. |
