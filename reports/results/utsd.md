## UTSD energy series, held-out blocks

66 energy-domain series of UTSD-1G, last 10% of the blocks of every series, standardised units, reference naive_d1 (previous block).

| Rank | Forecast | MAE | RMSE | sMAPE % | rMAE | DM p vs reference |
|---:|---|---:|---:|---:|---:|---:|
| 1 | daily_transformer | 0.438 | 0.763 | 79.8 | 0.502 | 0.000 |
| 2 | timesfm | 0.442 | 0.795 | 79.5 | 0.507 | 0.000 |
| 3 | ensemble | 0.443 | 0.760 | 82.5 | 0.508 | 0.000 |
| 4 | lstm | 0.453 | 0.777 | 81.7 | 0.519 | 0.000 |
| 5 | gbm | 0.455 | 0.796 | 81.2 | 0.521 | 0.000 |
| 6 | time_series_transformer | 0.485 | 0.856 | 81.0 | 0.556 | 0.000 |
| 7 | lear | 0.486 | 0.777 | 92.6 | 0.557 | 0.000 |
| 8 | informer | 0.515 | 0.898 | 85.2 | 0.590 | 0.000 |
| 9 | autoformer | 0.523 | 0.832 | 96.3 | 0.600 | 0.000 |
| 10 | naive_d1 | 0.873 | 1.304 | 116.5 | 1.000 |  |
| 11 | naive_d7 | 0.971 | 1.432 | 124.7 | 1.112 | 1.000 |
