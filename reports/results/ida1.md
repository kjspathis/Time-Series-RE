## IDA1 walk-forward backtest

2025-03-01 to 2025-05-30, 90 days, 2159 slots, reference naive_series:DAM, best gbm.

| Rank | Forecast | MAE | RMSE | sMAPE % | rMAE | DM p vs reference | DM p best better |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | gbm | 3.81 | 6.48 | 13.78 | 0.943 | 0.000 |  |
| 2 | ensemble_lear_gbm_lstm | 3.82 | 6.52 | 14.31 | 0.944 | 0.000 | 0.449 |
| 3 | autoformer | 3.87 | 6.52 | 14.34 | 0.956 | 0.001 | 0.090 |
| 4 | lstm | 3.87 | 6.60 | 14.86 | 0.958 | 0.000 | 0.057 |
| 5 | time_series_transformer | 3.91 | 6.55 | 13.94 | 0.967 | 0.026 | 0.028 |
| 6 | lear | 3.91 | 6.56 | 15.53 | 0.968 | 0.002 | 0.006 |
| 7 | informer | 3.92 | 6.50 | 14.06 | 0.969 | 0.032 | 0.011 |
| 8 | daily_transformer | 3.97 | 6.67 | 16.84 | 0.982 | 0.040 | 0.001 |
| 9 | lear_calibration_windows | 3.98 | 6.61 | 15.74 | 0.984 | 0.099 | 0.000 |
| 10 | naive_series:DAM | 4.04 | 6.84 | 16.86 | 1.000 |  | 0.000 |
| 11 | timesfm_3.0 | 4.22 | 6.75 | 15.50 | 1.044 | 0.951 | 0.000 |
| 12 | lear_price_level | 4.26 | 6.81 | 15.09 | 1.055 | 0.936 | 0.000 |
| 13 | naive_similar_day | 23.44 | 35.42 | 40.70 | 5.798 | 1.000 | 0.000 |
| 14 | naive_d1 | 24.18 | 35.33 | 43.09 | 5.982 | 1.000 | 0.000 |

![model ranking](ida1_figures/model_ranking.png)
![slot mae](ida1_figures/slot_mae.png)
![rolling mae](ida1_figures/rolling_mae.png)
![slot bias](ida1_figures/slot_bias.png)
![weekday slot mae](ida1_figures/weekday_slot_mae.png)
