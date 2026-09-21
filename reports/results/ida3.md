## IDA3 walk-forward backtest

2025-03-01 to 2025-05-30, 89 days, 1068 slots, reference naive_series:IDA2, best ensemble_lear_gbm_lstm.

| Rank | Forecast | MAE | RMSE | sMAPE % | rMAE | DM p vs reference | DM p best better |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | ensemble_lear_gbm_lstm | 7.04 | 10.85 | 20.47 | 0.989 | 0.061 |  |
| 2 | time_series_transformer | 7.05 | 10.82 | 19.88 | 0.990 | 0.296 | 0.481 |
| 3 | lear | 7.06 | 10.89 | 21.06 | 0.991 | 0.028 | 0.331 |
| 4 | lear_calibration_windows | 7.07 | 10.90 | 20.82 | 0.994 | 0.178 | 0.205 |
| 5 | autoformer | 7.11 | 10.93 | 21.93 | 0.998 | 0.445 | 0.121 |
| 6 | naive_series:IDA2 | 7.12 | 10.97 | 21.00 | 1.000 |  | 0.061 |
| 7 | gbm | 7.13 | 10.87 | 21.60 | 1.001 | 0.536 | 0.049 |
| 8 | lstm | 7.13 | 10.91 | 20.46 | 1.001 | 0.548 | 0.026 |
| 9 | daily_transformer | 7.14 | 10.99 | 21.46 | 1.003 | 0.670 | 0.012 |
| 10 | informer | 7.21 | 10.94 | 20.71 | 1.014 | 0.770 | 0.047 |
| 11 | timesfm_3.0 | 7.55 | 10.97 | 22.63 | 1.060 | 0.967 | 0.012 |
| 12 | naive_series:IDA1 | 7.62 | 12.25 | 20.62 | 1.071 | 0.846 | 0.117 |
| 13 | naive_series:DAM | 7.70 | 12.74 | 24.22 | 1.082 | 0.853 | 0.117 |
| 14 | lear_price_level | 7.93 | 11.41 | 22.22 | 1.114 | 0.998 | 0.001 |
| 15 | naive_d1 | 25.72 | 35.72 | 45.91 | 3.613 | 1.000 | 0.000 |
| 16 | naive_similar_day | 26.20 | 38.27 | 43.02 | 3.681 | 1.000 | 0.000 |

![model ranking](ida3_figures/model_ranking.png)
![slot mae](ida3_figures/slot_mae.png)
![rolling mae](ida3_figures/rolling_mae.png)
![slot bias](ida3_figures/slot_bias.png)
![weekday slot mae](ida3_figures/weekday_slot_mae.png)
