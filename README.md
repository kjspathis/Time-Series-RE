# Time-Series-RE

Day-ahead (DAM) and intraday auction (IDA1, IDA2, IDA3) electricity price
forecasting for the Greek market, with support for NYISO data, UTSD
pretraining, Hugging Face transformer models and Google TimesFM.

The pipeline is built around one rule: **a forecast may only use data that is
published before the issuance deadline of the market being forecast.** That
rule is encoded once in a market catalog, enforced when samples are built and
verified by tests.

## Contents

- [Quick start](#quick-start)
- [Commands](#commands)
- [Configuration](#configuration)
- [Market constraints](#market-constraints)
- [Data](#data)
- [Models](#models)
- [Evaluation](#evaluation)
- [Production forecasts](#production-forecasts)
- [Pretraining and fine-tuning](#pretraining-and-fine-tuning)
- [Development](#development)
- [Project layout](#project-layout)

## Quick start

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r setup_env/requirements.lock.txt
.venv/bin/pip install --no-deps -e .

.venv/bin/python main.py quality  --config configs/rener/dam.yaml
.venv/bin/python main.py backtest --config configs/rener/dam.yaml --config configs/models/lear.yaml
```

The spreadsheets are expected in `assets/datasets/` (not versioned). Every
command writes its artifacts to a new directory under `runs/`.

Docker:

```bash
docker build -f setup_env/Dockerfile -t tsre .
docker run --rm -v "$PWD/assets/datasets:/app/assets/datasets" -v "$PWD/runs:/app/runs" \
    tsre backtest --config configs/rener/ida1.yaml --config configs/models/lear.yaml
```

## Commands

| Command | Purpose |
|---|---|
| `quality --config ...` | Coverage, gaps, DST handling and outliers of every configured series. |
| `train --config ...` | Fit on a chronological train/validation split, evaluate on test days against benchmarks, save the model. |
| `backtest --config ...` | Walk-forward evaluation with periodic refits against benchmarks. |
| `predict --run RUN --date YYYY-MM-DD` | Issue a forecast of one delivery day with a trained model. Fails if an input is unavailable. |
| `tune --config ...` | Optuna hyperparameter search on the validation split. |
| `pretrain --config ...` | Fit any model on UTSD series, score held-out blocks and save neural weights for fine-tuning. |
| `compare --run A --run LABEL=B ...` | Rank several backtest runs of one target on their common slots. |

Trailing `key=value` arguments override any configuration value, for example
`data.resolution_minutes=15 backtest.refit_every_days=1`. Errors exit with
code 2 and a one line explanation.

## Configuration

Configurations are composed from several YAML files merged in order:

```bash
python main.py tune \
    --config configs/rener/ida2.yaml \
    --config configs/models/lstm.yaml \
    --config configs/tuning/lstm.yaml
```

The first file sets the market, data, split and benchmarks, the second the
model and training settings and the optional third the search space.

| Directory | Contents |
|---|---|
| `configs/markets/` | Market catalogs: time zone, issuance and publication times, delivery windows, price limits. |
| `configs/rener/` | Greek market tasks (`dam`, `ida1`, `ida2`, `ida3`) sharing `base.yaml`. |
| `configs/models/` | `lear`, `lear_windows`, `gbm`, `gbm_tuned_dam`, `lstm`, `daily_transformer`, `informer`, `autoformer`, `time_series_transformer`, `timesfm`, `ensemble`, `ensemble_gbm_timesfm_lear`. |
| `configs/tuning/` | Optuna search spaces. |
| `configs/nyiso/`, `configs/utsd/` | NYISO day-ahead task, UTSD pretraining and the UTSD energy benchmark. |

Every key is typed and validated before any data is read; unknown keys and
invalid combinations are rejected. The full schema with documentation is in
`tsre/config.py`.

The output resolution is chosen with `data.resolution_minutes` (60, 30 or 15).
Finer source data is averaged, coarser source data is repeated, so hourly
history and quarter-hourly delivery (SDAC since October 2025) can be mixed.

Secrets are never stored in configuration files. Weights & Biases reads
`WANDB_API_KEY` from the environment when `tracking.wandb.enabled: true`.

## Market constraints

`configs/markets/henex.yaml` defines, for every series, when its values for a
delivery day `D` are published and, for forecastable markets, when a forecast
of `D` must be issued (market time, Europe/Brussels):

| Market | Issuance | Publication | Delivery |
|---|---|---|---|
| DAM | D-1 11:00 | D-1 13:00 | 00:00-24:00 |
| IDA1 | D-1 14:00 | D-1 15:30 | 00:00-24:00 |
| IDA2 | D-1 21:00 | D-1 22:30 | 00:00-24:00 |
| IDA3 | D 09:00 | D 10:30 | 12:00-24:00 |

From these times the pipeline derives, for each target, how many days old the
newest usable value of every input is. The result must reproduce
`assets/theoretical/Market_Data_Availability_Matrix.csv`; the catalog refuses
to load otherwise:

| Target | DAM | IDA1 | IDA2 | IDA3 |
|---|---|---|---|---|
| DAM | D-1 | D-1 | D-1 | D-1 |
| IDA1 | **D** | D-1 | D-1 | D-1 |
| IDA2 | **D** | **D** | D-1 | D-1 |
| IDA3 | **D** | **D** | **D** | D-1 |

Values that are not published at issuance are set to missing inside the
sample arrays, so no model can use them. Series known for day `D` (for
example DAM prices when forecasting IDA1, or day-ahead RES and load forecasts)
are passed to models as a separate same-day block. Exogenous observations
such as temperatures or balancing prices are treated as known only after the
delivery day; change their publication time if forecast feeds are used.

## Data

`configs/rener/base.yaml` merges two files:

- `All_Markets_merged.xlsx`: hourly DAM (from 2024-01-01) and IDA1-3 prices
  (from 2024-06-15) until 2025-05-30.
- `DataForTrainingTest.xlsx`: 15-minute day-ahead forecasts of RES, load,
  mandatory hydro, reserve requirement, transfer capacities, balancing prices
  and temperatures, and DAM prices until 2025-08-24.

Loading drops rows without a valid timestamp (the summary rows at the end of
the spreadsheet), coerces non-numeric cells to missing and reports both.
Wall-clock timestamps are arranged into fixed delivery-day grids: repeated
autumn DST slots are averaged, skipped spring slots are interpolated, all
other gaps stay missing. Days with missing targets are never used for
training or evaluation; short input gaps are masked, long gaps drop the day
(`data.missing`).

## Models

| Name | Type | Notes |
|---|---|---|
| `naive_d1`, `naive_d7`, `naive_similar_day` | Benchmark | Similar day follows Lago et al. (2021). |
| `naive_series:<series>` | Benchmark | Same-day value of a published series, e.g. DAM for IDA1. |
| `lear` | LASSO | One model per slot on lagged daily profiles (Lago et al., 2021). |
| `gbm` | Gradient boosting | Histogram GBM over slot rows, native missing values. |
| `lstm` | Neural | LSTM encoder with a per-slot decoder over same-day inputs. |
| `daily_transformer` | Neural | Transformer over one token per delivery day. |
| `informer`, `autoformer`, `time_series_transformer` | Neural | Hugging Face `transformers` models trained on the likelihood. |
| `timesfm` | Foundation | Zero-shot TimesFM 3.0 with covariates, or TimesFM 2.5. |
| `ensemble` | Combination | Mean, weighted mean or median of any members. |

`model.residual_to: <series>` makes any model forecast the spread to a series
published for the same day and adds it back. The intraday tasks model the
spread to the previous auction (IDA1 to DAM, IDA2 to IDA1, IDA3 to IDA2).

Forecasts are clipped to the market price limits in the catalog.

## Evaluation

- `backtest` refits every `refit_every_days` on all days before each fold
  (expanding or rolling window) and forecasts the fold; neural models stop
  early on the last `validation_days` of their training window.
- Metrics are computed in EUR/MWh on the slots that every forecaster covers:
  MAE, RMSE, sMAPE, bias, relative MAE against the reference benchmark and a
  one-sided Diebold-Mariano test, plus MAE per slot and per weekday.
- Artifacts: `metrics.json`, `metrics.md`, `forecasts.csv` with local and UTC
  timestamps, `plots/`, `backtest_report.json`, `config.yaml` and
  `environment.json` (git revision and package versions).
- Beyond accuracy, every run reports bias per slot, error by weekday and slot,
  accuracy by price regime, spike and negative-price detection, a rolling
  weekly error and, for intraday targets, the value of choosing between two
  auctions with the forecast.
- `compare` merges the forecasts of several runs of the same target, ranks
  them on common slots with Diebold-Mariano tests against the reference and
  the best forecast, and with `--figures` writes the figure set (ranking,
  error per slot, rolling error, bias, weekday heatmap). The latest results
  are in [reports/](reports/README.md), including a cross-dataset study on
  the Greek markets, NYISO and UTSD.

Recommended models from the walk-forward comparison (March to May 2025):

| Market | Command |
|---|---|
| DAM | `--config configs/rener/dam_no_intraday.yaml --config configs/models/ensemble_gbm_timesfm_lear.yaml` |
| IDA1 | `--config configs/rener/ida1.yaml --config configs/models/gbm.yaml` |
| IDA2 | `--config configs/rener/ida2.yaml --config configs/models/ensemble.yaml` |
| IDA3 | `--config configs/rener/ida3.yaml --config configs/models/lear.yaml` |

## Production forecasts

```bash
python main.py train --config configs/rener/ida1.yaml --config configs/models/lear.yaml
python main.py predict --run runs/<timestamp>_ida1-lear-train --date 2025-05-30
```

`predict` rebuilds the inputs from the configured data, refuses to forecast if
any required input is missing, writes one row per delivery interval (23, 24 or
25 hours on DST days) with the issuance deadline, and warns when the deadline
has already passed.

## Pretraining and fine-tuning

```bash
python main.py pretrain --config configs/utsd/pretrain_lstm.yaml
python main.py train --config configs/rener/ida1_lstm_finetune.yaml \
    model.init_from=runs/<timestamp>_utsd-lstm-pretrain
```

Weights with matching names and shapes are copied, and `model.freeze_modules`
keeps selected submodules fixed.

## Development

```bash
.venv/bin/python -m pytest                          # unit and end-to-end tests
TSRE_NETWORK_TESTS=1 .venv/bin/python -m pytest -m network
.venv/bin/ruff format tsre tests main.py
.venv/bin/ruff check tsre tests main.py
```

Code follows PEP 8 (79 columns), Google style docstrings and no inline
comments; ruff enforces all three.

## Project layout

```text
main.py                 command line entry point
tsre/
  cli.py                argument parsing and exit codes
  config.py             typed configuration schema and validation
  markets.py            issuance/publication rules and availability lags
  timegrid.py           delivery day grids, resolution changes, DST
  pipeline.py           quality, train, backtest, predict, pretrain
  tuning.py             Optuna search
  data/                 sources, calendar, samples, splits, scaling, quality
  models/               benchmarks, LEAR, GBM, networks, TimesFM, registry
  training/             trainer, losses, tracking
  evaluation/           metrics, walk-forward backtest, reports
configs/                markets, tasks, models, tuning
tests/                  pytest suite
reports/                change and results reports
setup_env/              Dockerfile and pinned requirements
```
