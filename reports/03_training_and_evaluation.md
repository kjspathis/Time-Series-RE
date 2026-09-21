# Phase 3: Training and evaluation that can be trusted

## 1. Defects of the previous training loop

| Previous behaviour | Consequence | Now |
|---|---|---|
| `validate()` was commented out in `main.py`. | No checkpoint was ever saved, early stopping never ran, all 1000 epochs ran and the test used the last-epoch weights. | [tsre/training/trainer.py](../tsre/training/trainer.py) validates every epoch, keeps the best state in memory, restores it at the end and stops after `early_stopping.patience` epochs without improvement. |
| `MultiStepLR` hardcoded to milestones 7 and 15, gamma 0.1. | Learning rate of 1e-6 from epoch 15 of 1000. | Scheduler and parameters come from `train.scheduler` (`none`, `step`, `multistep`, `cosine`, `plateau`). `ReduceLROnPlateau` is stepped on the validation loss. |
| NaN loss only printed a message. | Training continued on corrupted weights. | Training stops with `ModelError` and a hint. |
| W&B logged the previous epoch's loss. | Misleading curves. | Every epoch logs its own training and validation loss and learning rate. |
| Development mode `break` came before `backward()`. | The last batch was never trained. | Removed. |
| Test MSE on MinMax scaled values. | Not interpretable in money, not comparable with anything. | Metrics in EUR/MWh after inverse scaling, see below. |
| `results` and `load_n_show` modes crashed (unknown arguments, hardcoded `/home/kjspa` paths, criterion passed as a string). | No way to reuse a trained model. | Every model is saved with its scalers and restored by `predict`. |

Other training details:

- Losses are averaged over observed target slots only
  ([tsre/training/losses.py](../tsre/training/losses.py)): MAE, MSE, Huber and
  sMAPE.
- Gradients are clipped (`train.grad_clip_norm`).
- Seeds cover Python, NumPy and PyTorch, and data loader shuffling uses a
  seeded generator.
- The device is chosen with `experiment.device` (`auto`, `cpu`, `cuda`,
  `cuda:N`, `mps`).

## 2. Forecasters

All forecasters implement one interface
([tsre/models/base.py](../tsre/models/base.py)): `fit(train, valid)`,
`predict(samples)` in EUR/MWh, `save_state` and `load_state`.

| Name | Module | Description |
|---|---|---|
| `naive_d1`, `naive_d7`, `naive_similar_day` | [naive.py](../tsre/models/naive.py) | Repeat yesterday, last week, or last week for Monday and weekends (Lago et al., 2021). |
| `naive_series:<series>` | [naive.py](../tsre/models/naive.py) | Same-day value of a published series, the natural benchmark for intraday auctions. |
| `lear` | [lear.py](../tsre/models/lear.py) | One LASSO per delivery slot on lagged daily profiles, same-day exogenous profiles and weekday dummies. Features are variance stabilised and standardised. Regularisation is chosen by AIC or time-series cross-validation, and slots are fitted in parallel. |
| `gbm` | [gbm.py](../tsre/models/gbm.py) | Histogram gradient boosting over (day, slot) rows with native handling of missing values. |
| `lstm` | [networks/lstm.py](../tsre/models/networks/lstm.py) | LSTM encoder over the lookback and a per-slot decoder over same-day inputs. |
| `daily_transformer` | [networks/daily_transformer.py](../tsre/models/networks/daily_transformer.py) | Transformer with one token per delivery day, generalised from the previous `epf_transformer.py`, which was fixed to 24 hours. |
| `informer`, `autoformer`, `time_series_transformer` | [networks/huggingface.py](../tsre/models/networks/huggingface.py) | Hugging Face `transformers` models trained on the likelihood; forecasts are the median of sampled paths. |
| `timesfm` | [timesfm.py](../tsre/models/timesfm.py) | Zero-shot TimesFM 3.0. Inputs known only up to earlier days are passed as past-only covariates, same-day inputs as past-and-future covariates. TimesFM 2.5 is also supported. |
| `ensemble` | [ensemble.py](../tsre/models/ensemble.py) | Mean, weighted mean or median of member forecasters. |

`model.residual_to` wraps any forecaster
([spread.py](../tsre/models/spread.py)) so that it forecasts the spread to a
series published for the same day and adds that series back. The target and
its history are both expressed as spreads; the level stays available through
the reference series.

Pretrained weights can initialise a neural forecaster (`model.init_from`).
Tensors with matching names and shapes are copied, and `model.freeze_modules`
keeps chosen submodules fixed. This connects UTSD pretraining with
fine-tuning on market data.

## 3. Evaluation

[tsre/evaluation/metrics.py](../tsre/evaluation/metrics.py) computes, on the
slots every compared forecast covers:

- MAE, RMSE, sMAPE and bias in EUR/MWh;
- relative MAE (rMAE) against a reference benchmark;
- a one-sided multivariate Diebold-Mariano test on daily mean absolute errors
  against the reference;
- MAE per delivery slot and per weekday.

Forecasts are clipped to the market price limits before evaluation.

`backtest` ([tsre/evaluation/backtest.py](../tsre/evaluation/backtest.py)):

- refits the model and every benchmark every `refit_every_days`, using all
  earlier days (or a rolling window);
- stops neural models early on the most recent `validation_days` of their
  training window;
- concatenates the fold forecasts over the whole test period.

This replaces a single 60-day test window with one realistic operating
schedule.

## 4. Run artifacts

Every command creates `runs/<UTC timestamp>_<experiment>-<model>-<command>/`:

| File | Content |
|---|---|
| `config.yaml` | Fully resolved configuration. |
| `environment.json` | Git revision (with a dirty flag), Python, platform and package versions. |
| `run.log` | Complete log of the run. |
| `data_report.json` / `backtest_report.json` | Source cleaning, grid, availability lags, kept and dropped days, per fold fit summaries and timings. |
| `metrics.json`, `metrics.md` | Metrics described above. |
| `forecasts.csv` | Delivery day, slot, local and UTC timestamps, actual value and every forecast. |
| `plots/` | MAE per slot, best, median and worst days, training curves. |
| `model/` | Forecaster manifest, weights or coefficients and scalers (`train` and `pretrain`). |

Reruns never overwrite earlier runs. The previous `date: "0"` identifier did.

## 5. Production forecast

`python main.py predict --run <train run> --date YYYY-MM-DD`:

1. reloads the configuration stored with the model and the current data;
2. builds the single sample of that delivery day in strict mode, so it fails
   with the list of missing inputs instead of forecasting from partial data;
3. restores the forecaster and its scalers, forecasts and clips to the price
   limits;
4. writes one row per real delivery interval, with local and UTC timestamps,
   market, model and issuance deadline;
5. warns if the issuance deadline has already passed (backfill).

## 6. Hyperparameter search

`python main.py tune` ([tsre/tuning.py](../tsre/tuning.py)) runs an Optuna TPE
search over any configuration key. Trials are scored in EUR/MWh on the
validation split and never touch test days. The command writes
`trials.csv`, `best.json` and a ready-to-use `best_config.yaml`.
