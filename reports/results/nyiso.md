## NYISO day-ahead (N.Y.C. zone) walk-forward backtest

2024-10-01 to 2024-12-31, 92 days, 2208 slots, reference naive_similar_day, best lear.

| Rank | Forecast | MAE | RMSE | sMAPE % | rMAE | DM p vs reference | DM p best better |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | lear | 6.10 | 10.91 | 11.04 | 0.448 | 0.000 |  |
| 2 | ensemble_lear_gbm_lstm | 6.36 | 11.03 | 11.63 | 0.467 | 0.001 | 0.129 |
| 3 | ensemble_gbm_timesfm_lear | 6.40 | 11.72 | 11.03 | 0.470 | 0.000 | 0.188 |
| 4 | timesfm_3.0 | 7.14 | 13.81 | 11.76 | 0.524 | 0.001 | 0.037 |
| 5 | gbm | 7.52 | 13.48 | 13.10 | 0.553 | 0.002 | 0.007 |
| 6 | lstm | 7.83 | 12.82 | 15.03 | 0.575 | 0.006 | 0.000 |
| 7 | naive_d1 | 8.90 | 15.88 | 15.09 | 0.654 | 0.010 | 0.000 |
| 8 | time_series_transformer | 9.66 | 16.93 | 16.05 | 0.709 | 0.037 | 0.000 |
| 9 | informer | 11.64 | 21.82 | 17.72 | 0.855 | 0.197 | 0.000 |
| 10 | autoformer | 11.77 | 21.14 | 21.25 | 0.864 | 0.165 | 0.000 |
| 11 | daily_transformer | 12.09 | 20.61 | 21.80 | 0.888 | 0.206 | 0.000 |
| 12 | naive_similar_day | 13.61 | 28.80 | 20.28 | 1.000 |  | 0.000 |

![model ranking](nyiso_figures/model_ranking.png)
![slot mae](nyiso_figures/slot_mae.png)
![rolling mae](nyiso_figures/rolling_mae.png)
![slot bias](nyiso_figures/slot_bias.png)
![weekday slot mae](nyiso_figures/weekday_slot_mae.png)
