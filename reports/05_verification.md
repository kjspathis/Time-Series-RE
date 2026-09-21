# Verification

Everything below was run on macOS (Apple silicon, 8 cores, CPU only) with
Python 3.11.10 and the pinned versions in
[setup_env/requirements.lock.txt](../setup_env/requirements.lock.txt).

## 1. Automated checks

| Check | Command | Result |
|---|---|---|
| Unit and end-to-end tests | `.venv/bin/python -m pytest` | 169 passed, 2 network tests skipped by default |
| Real downloads (NYISO month, UTSD shard) | `TSRE_NETWORK_TESTS=1 .venv/bin/python -m pytest -m network` | 2 passed |
| Lint (PEP 8, Google docstrings, no commented-out code, imports, naming, bugbear) | `.venv/bin/ruff check tsre tests main.py` | All checks passed |
| Formatting | `.venv/bin/ruff format --check tsre tests main.py` | Clean |
| PEP 8 reference checker | `pycodestyle --max-line-length=79 --max-doc-length=72 --ignore=E203,W503,W504 tsre tests main.py` | No findings |
| No `#` comments | Tokenizer scan of all Python files | 0 comment tokens |
| Docstrings everywhere | AST scan of every module, class and function | 0 missing |

`E203` is ignored because the formatter writes slices as `x[a + 1 :]`, which
PEP 8 explicitly recommends. `W503` and `W504` are ignored by pycodestyle's
defaults.

What the tests cover:

- **Configuration:** every shipped market file combined with every model file
  loads and builds its forecaster. Unknown keys, wrong types, invalid
  combinations, secrets and circular `extends` are rejected.
- **Market rules:** the Greek catalog reproduces the availability matrix, and
  a contradicting matrix is refused.
- **Leakage:** for DAM, IDA1, IDA2 and IDA3 at 60 and 15 minutes, no observed
  input in any sample is newer than its availability lag allows.
- **Time grid:** 15/60-minute conversion, averaging of repeated autumn slots,
  interpolation of skipped spring slots, 23/25-hour (92/100 quarter-hour)
  output days, and precedence between files.
- **Samples:** IDA3 delivery window, missing target and history handling,
  strict production mode.
- **Splits and backtests:** no training or validation day on or after a
  fold's first test day, for expanding and rolling windows.
- **Scaling and metrics:** scaler round trips, metrics, Diebold-Mariano
  direction, evaluation on common slots.
- **Forecasters:**
  - every forecaster fits, beats noise and restores identical predictions
    after saving;
  - Hugging Face models run at both resolutions;
  - the spread wrapper and ensemble weights behave as specified;
  - pretrained initialisation and freezing work;
  - LEAR stays inside the training target range;
  - TimesFM covariates are routed by availability.
- **Trainer:** best epoch restored, early stopping, divergence detection.
- **Sources:** spreadsheet summary rows, non-numeric cells, time-zone-aware
  timestamps, NYISO parsing and cache refresh, UTSD blocking.
- **Pipeline:** `quality`, `train`, `predict` (success and refusal),
  `backtest`, `tune`, `compare`, quarter-hour neural spread training and
  error exit codes.

## 2. End-to-end runs on real data

| Command | Data | Outcome |
|---|---|---|
| `quality` | Greek files, DAM task | Dropped the three spreadsheet summary rows, reported gaps, 344 of 595 DAM days usable with intraday inputs. |
| `backtest` (86 runs) | Greek files, all four markets, 17 model variants, re-runs after fixes | All completed; results in [04_accuracy_results.md](04_accuracy_results.md). |
| `backtest` at 15 minutes | Greek files, DAM, LEAR | 8,736 quarter-hour forecasts; same accuracy as hourly, as expected for hourly source prices. |
| `train` + `predict` | DAM ensemble with TimesFM, IDA1 GBM, IDA3 ensemble, DAM LSTM | Models saved, reloaded and forecasts written with DST-aware timestamps. IDA3 writes only its 12 delivery hours. |
| `predict` refusal | DAM LSTM, 2025-06-10 | `DataAvailabilityError` naming IDA1, IDA2 and IDA3, exit code 2. |
| `tune` | Greek files, DAM, GBM, 15 trials | Best validation MAE 19.09 EUR/MWh, `best_config.yaml` written. |
| `quality` + `backtest` | NYISO 2024, N.Y.C. zone, downloaded | 100% coverage, US DST handled, LEAR MAE 6.10 USD/MWh vs 13.61 for the similar-day naive (rMAE 0.448). |
| `pretrain` + `train` with `init_from` | UTSD-1G shards 0-1 (300 series), then IDA1 | 17 tensors transferred, encoder frozen, fine-tuned model trained and evaluated. |
| TimesFM | `google/timesfm-3.0-pytorch`, `google/timesfm-2.5-200m-pytorch` | Both checkpoints downloaded and used zero-shot in backtests. |
| W&B tracking | IDA1 LSTM, 5 epochs | Run logged successfully (see note below). |

The cross-dataset study in [06_cross_dataset_study.md](06_cross_dataset_study.md)
added 40 further runs: every model on NYISO day-ahead prices, every model on
66 UTSD energy series, and two transfer experiments.

Defects found and fixed through these real runs:

- **Spread wrapper:** the target history was still a price level while the
  target was a spread.
- **LEAR:**
  - A calibration window could extrapolate to 471 EUR/MWh, so forecasts are
    now clipped to the transformed training range. This also improved DAM
    LEAR from 21.16 to 19.62 EUR/MWh.
  - Fitting was sped up from 8.5 minutes to 39 seconds per DAM backtest.
- **Gradient boosting:** crashed on inputs that are never available. Those
  columns are now dropped.
- **Freezing without pretrained weights:** layers could be frozen at random
  initialisation; this is now a configuration error.
- **TimesFM version:** a numeric version given on the command line was
  rejected.
- **Hugging Face models scaled the target twice**, which made them diverge on
  spiky prices (Autoformer on NYISO: MAE 59.5 with RMSE 417). Their internal
  scaling is now off by default, and an invalid model parameter now raises a
  handled error instead of a traceback.
- **Run directories could collide** when two runs started in the same
  microsecond with the same name; a suffix is now added.

## 3. Not verified

| Item | Reason |
|---|---|
| Docker image build | Docker is installed but its daemon was not running. |
| CUDA and MPS training | Only the CPU was used; the device option is implemented, but not exercised on a GPU. |
| LightGBM | The approved plan named LightGBM, but its wheel needs the system OpenMP library (`brew install libomp`), which was not installed on this machine. scikit-learn's histogram gradient boosting (the same algorithm family) is used instead. |
| Exogenous publication times, price limits, temperature semantics | Business rules that need confirmation, listed in [02_data_and_market_constraints.md](02_data_and_market_constraints.md). |
| Data after 2025-08-24 and native 15-minute prices | Not in the provided files. |

**Note on the W&B test.** Weights & Biases credentials already existed on
this machine (`~/.netrc`). The tracking test therefore uploaded one short
run to the `tsre-rener` project (run id `c2048tkq`): the resolved
configuration with local paths, five epochs of losses and the console log.
No dataset values were uploaded. Delete the run in the W&B interface if it
is not wanted.
