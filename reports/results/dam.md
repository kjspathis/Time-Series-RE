## DAM walk-forward backtest

2025-03-01 to 2025-05-30, 91 days, 2183 slots, reference naive_similar_day, best ensemble_gbm_timesfm_lear_no_intraday.

| Rank | Forecast | MAE | RMSE | sMAPE % | rMAE | DM p vs reference | DM p best better |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | ensemble_gbm_timesfm_lear_no_intraday | 18.22 | 26.09 | 37.78 | 0.742 | 0.000 |  |
| 2 | ensemble_gbm_timesfm_lear | 18.36 | 26.18 | 37.39 | 0.748 | 0.000 | 0.186 |
| 3 | gbm_no_intraday | 19.04 | 27.55 | 39.27 | 0.776 | 0.000 | 0.006 |
| 4 | ensemble_lear_gbm_lstm | 19.07 | 27.32 | 39.62 | 0.777 | 0.000 | 0.010 |
| 5 | lear_no_intraday | 19.26 | 27.42 | 40.21 | 0.785 | 0.000 | 0.001 |
| 6 | gbm_tuned | 19.34 | 27.70 | 38.81 | 0.788 | 0.000 | 0.002 |
| 7 | gbm | 19.39 | 27.68 | 38.89 | 0.790 | 0.000 | 0.001 |
| 8 | lear | 19.62 | 28.38 | 39.94 | 0.799 | 0.000 | 0.001 |
| 9 | lear_calibration_windows | 20.23 | 29.23 | 39.87 | 0.824 | 0.001 | 0.000 |
| 10 | timesfm_3.0 | 20.50 | 29.02 | 40.65 | 0.835 | 0.001 | 0.000 |
| 11 | lstm_no_intraday | 21.64 | 29.52 | 41.39 | 0.882 | 0.017 | 0.000 |
| 12 | timesfm_2.5 | 22.15 | 31.30 | 43.20 | 0.902 | 0.028 | 0.000 |
| 13 | time_series_transformer | 23.44 | 32.74 | 43.80 | 0.955 | 0.223 | 0.000 |
| 14 | lstm | 24.16 | 34.78 | 45.56 | 0.984 | 0.402 | 0.000 |
| 15 | naive_d1 | 24.22 | 35.87 | 45.63 | 0.987 | 0.400 | 0.000 |
| 16 | naive_similar_day | 24.54 | 36.64 | 46.29 | 1.000 |  | 0.000 |
| 17 | autoformer | 24.55 | 34.48 | 44.13 | 1.000 | 0.501 | 0.000 |
| 18 | informer | 25.00 | 34.71 | 46.06 | 1.019 | 0.624 | 0.000 |
| 19 | daily_transformer | 26.42 | 36.53 | 45.68 | 1.076 | 0.891 | 0.000 |

![model ranking](dam_figures/model_ranking.png)
![slot mae](dam_figures/slot_mae.png)
![rolling mae](dam_figures/rolling_mae.png)
![slot bias](dam_figures/slot_bias.png)
![weekday slot mae](dam_figures/weekday_slot_mae.png)
