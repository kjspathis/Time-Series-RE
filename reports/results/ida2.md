## IDA2 walk-forward backtest

2025-03-01 to 2025-05-30, 89 days, 2135 slots, reference naive_series:IDA1, best informer.

| Rank | Forecast | MAE | RMSE | sMAPE % | rMAE | DM p vs reference | DM p best better |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | informer | 7.34 | 13.53 | 19.07 | 0.983 | 0.054 |  |
| 2 | ensemble_lear_gbm_lstm | 7.40 | 13.64 | 19.40 | 0.991 | 0.028 | 0.176 |
| 3 | lear | 7.43 | 13.67 | 20.55 | 0.995 | 0.211 | 0.069 |
| 4 | autoformer | 7.44 | 13.69 | 19.43 | 0.997 | 0.182 | 0.080 |
| 5 | daily_transformer | 7.45 | 13.71 | 20.15 | 0.997 | 0.311 | 0.057 |
| 6 | lstm | 7.45 | 13.70 | 19.12 | 0.997 | 0.286 | 0.046 |
| 7 | lear_calibration_windows | 7.45 | 13.68 | 20.18 | 0.998 | 0.332 | 0.055 |
| 8 | gbm | 7.46 | 13.60 | 19.07 | 0.999 | 0.447 | 0.069 |
| 9 | time_series_transformer | 7.46 | 13.66 | 19.51 | 0.999 | 0.464 | 0.016 |
| 10 | naive_series:IDA1 | 7.46 | 13.77 | 18.67 | 1.000 |  | 0.054 |
| 11 | timesfm_3.0 | 7.55 | 13.26 | 19.11 | 1.012 | 0.678 | 0.110 |
| 12 | lear_price_level | 7.72 | 12.91 | 20.43 | 1.034 | 0.891 | 0.028 |
| 13 | naive_series:DAM | 8.03 | 14.78 | 23.24 | 1.076 | 0.998 | 0.002 |
| 14 | naive_d1 | 22.62 | 33.13 | 42.64 | 3.031 | 1.000 | 0.000 |
| 15 | naive_similar_day | 22.79 | 33.86 | 40.96 | 3.053 | 1.000 | 0.000 |

![model ranking](ida2_figures/model_ranking.png)
![slot mae](ida2_figures/slot_mae.png)
![rolling mae](ida2_figures/rolling_mae.png)
![slot bias](ida2_figures/slot_bias.png)
![weekday slot mae](ida2_figures/weekday_slot_mae.png)
