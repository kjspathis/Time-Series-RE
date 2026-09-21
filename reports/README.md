# Change reports

These reports describe the production refactoring of the forecasting
pipeline, carried out in the four phases agreed after the initial review.

| Report | Contents |
|---|---|
| [01_foundation.md](01_foundation.md) | Repository and security, removed code, components kept and made to work, package structure, configuration, errors and logging, style, dependencies. |
| [02_data_and_market_constraints.md](02_data_and_market_constraints.md) | Market catalog and availability matrix, leakage-proof samples, delivery-day grid, 15/60-minute resolution and DST, data sources and cleaning, data quality findings, missing data policy, splits and scaling. |
| [03_training_and_evaluation.md](03_training_and_evaluation.md) | Training loop fixes, forecasters, spread modelling, metrics and walk-forward backtests, run artifacts, production `predict`, tuning. |
| [04_accuracy_results.md](04_accuracy_results.md) | Walk-forward results for DAM, IDA1, IDA2 and IDA3 across all models, recommended model per market, open items. |
| [05_verification.md](05_verification.md) | Tests, lint and style checks, commands that were run end to end, and what could not be verified. |
| [06_cross_dataset_study.md](06_cross_dataset_study.md) | Every model on the Greek markets, NYISO and UTSD; the metrics and figures that matter for an energy market and what they show; transfer from UTSD pretraining; the configuration fault the study exposed. |
| [07_state_of_the_art.md](07_state_of_the_art.md) | Published state of the art in electricity price forecasting, how our results compare, and what the literature suggests doing next. |
| [results/](results/) | Per-dataset ranking tables, metrics as JSON and the figure sets, all regenerated with `python main.py compare`. |

## Decisions taken with the user

1. All four phases approved.
2. Hugging Face models, TimesFM, Informer/Autoformer, NYISO and UTSD kept
   and made to work instead of deleted.
3. The availability matrix in
   `assets/theoretical/Market_Data_Availability_Matrix.csv` is the production
   rule.
4. The output resolution is configurable (hourly or 15 minutes).
5. Dead code removed and folders restructured, with `main.py` kept as the
   entry point.
6. Google-style docstrings.
