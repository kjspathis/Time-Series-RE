# Phase 1: Clean foundation

## 1. Repository

- Work is on the branch `refactor/production-pipeline`, created from `dev`.
  Nothing has been committed or pushed. All changes are in the working tree,
  ready for review with `git status` and `git diff`.
- The existing git history is used for recovery. The `backups/` folder was
  removed because git already provides that.
- **Security.** The Weights & Biases API key that was stored in
  `utils/config_ts.yaml` was committed in `0fa5d17` and is present on
  `origin/main` and `origin/dev` (GitHub). Removing the file does not remove
  the key from history. **The key must be revoked in Weights & Biases.**
  Credentials are now read only from the `WANDB_API_KEY` environment
  variable, and the configuration schema has no field for them.
- `.gitignore` now excludes datasets, caches, run outputs, virtual
  environments, bytecode and `.DS_Store`. Generated artifacts that were
  tracked (`logs/`, `plots/`, `__pycache__`, `.DS_Store`) are untracked but
  kept on disk.

## 2. Removed code

| Removed | Reason | Replacement |
|---|---|---|
| `main.py` (416 lines of branches) | Only one of about a dozen option combinations ran; the others raised `NameError`/`TypeError` or exited with status 0 on errors. | `main.py` calls [tsre/cli.py](../tsre/cli.py) with six sub-commands. |
| `dataloaders/load_dam_price_data.py`, `timeseries_dataloader.py`, `load_emf_data.py` | Three copies of windowing logic. `abs()` turned negative prices positive, IDA2/IDA3 targets read IDA1, and `dropna()` joined non-consecutive days. | [tsre/data/](../tsre/data/) |
| `dataloaders/load_nyiso.py`, `load_utsd.py`, `download_utsd.py` | Depended on an uninstalled package, hardcoded paths and a `sys.exit(0)` inside the loading loop. | Working sources in [tsre/data/sources/](../tsre/data/sources/) |
| `models/informer.py`, `models/autoformer.py` | Imported `layers.*` from a library that is not in the repository. | [tsre/models/networks/huggingface.py](../tsre/models/networks/huggingface.py) (maintained `transformers` implementations) |
| `models/lstm.py`, `lstm_unwrapped.py`, `epf_transformer.py` | Fixed to 24 hours, not connected to the pipeline, no availability handling. | [tsre/models/networks/](../tsre/models/networks/) |
| `trainers/train_ts.py`, `results_onthefly.py` | Defects listed in the phase 3 report. | [tsre/training/](../tsre/training/), [tsre/evaluation/](../tsre/evaluation/), [tsre/pipeline.py](../tsre/pipeline.py) |
| `utils/config_ts.yaml`, `load_config_ts.py`, `utils.py` | Plain-text API key, untyped configuration, age-group and confusion matrix helpers from a classification project. | [tsre/config.py](../tsre/config.py), [configs/](../configs/) |
| `tests/*.py` | Scripts with hardcoded paths, not tests. | [tests/](../tests/) pytest suite |
| `full_exp/IDA1_IDA2_IDA3.ipynb` | Two copies of a 745-line experiment without outputs. | Its ideas (issuance guard, same-day features, tuning, retraining) are in the package. |
| `backups/0120/` | Duplicate of old code. | git history |
| `setup_env/commands.txt`, `run_a_demo.txt` | Machine specific notes. | [README.md](../README.md) |

## 3. Components kept and made to work

| Component | Before | Now | Verified |
|---|---|---|---|
| Hugging Face | `Trainer`, `TrainingArguments` and `AutoModelForTimeSeriesForecasting` were never imported, and there was a dataset path bug. | Informer, Autoformer and TimeSeriesTransformer from `transformers` 5.17, trained by the common trainer; `datasets` loads UTSD. | Unit tests at 60 and 15 minutes plus real backtests on the Greek data (phase 4 report). |
| TimesFM | Wrong `backend` type, and not an `nn.Module` usable by the trainer. | Zero-shot TimesFM 3.0 with availability-aware covariates, and TimesFM 2.5. | Checkpoints downloaded from the Hugging Face Hub and real backtests (phase 4 report). |
| NYISO | Depended on `nyisotoolkit`; commented out in `main.py`. | Direct download of the public monthly archives with caching: zonal DAM, real-time price, ISO load forecast. | Network test downloads and parses a month. |
| UTSD | Loop exited the process on the first series. | Shard download, filtering, per-series standardisation, pretraining and fine-tuning via `model.init_from`. | Network test downloads a shard. |

## 4. Package structure

```text
tsre/
  cli.py, pipeline.py, tuning.py      commands
  config.py                            typed schema, validation, composition
  markets.py                           issuance/publication rules
  timegrid.py                          delivery day grid, resolution, DST
  errors.py                            exception hierarchy
  data/     sources/{files,rener,nyiso,utsd}.py, calendar.py, samples.py,
            splits.py, scaling.py, loading.py, quality.py
  models/   base.py, registry.py, naive.py, lear.py, gbm.py, neural.py,
            spread.py, ensemble.py, timesfm.py,
            networks/{base,lstm,daily_transformer,huggingface}.py
  training/ trainer.py, losses.py, tracking.py
  evaluation/ metrics.py, backtest.py, reporting.py
  utils/    log_setup.py, runtime.py
```

## 5. Configuration

- **Typed and strict:** YAML files are converted into dataclasses. Unknown
  keys, wrong types and inconsistent settings (split dates out of order,
  unsupported resolution, a reference benchmark that is not a benchmark, and
  so on) fail before any data is read, with the full key path in the message.
- **Composition:** several files can be merged
  (`--config market.yaml --config model.yaml`), files can `extends` others,
  and trailing `key=value` arguments override anything.
- **Portable paths:** relative paths are resolved against the project root,
  not the current directory. The Docker-only absolute paths
  (`/timeseries_forecasting/...`) are gone.
- **Forecaster parameters** are validated against each forecaster's signature
  or declared defaults.

## 6. Errors, logging and reproducibility

- **Errors:** exceptions `ConfigError`, `DataError`, `DataAvailabilityError`,
  `ModelError` and `DependencyError` replace `print` + `sys.exit()`, which
  returned status 0 on failure. The CLI logs a one-line explanation and exits
  with code 2 (130 on interrupt).
- **Logging:** the `logging` module writes to the console and to `run.log`
  in every run directory.
- **Reproducibility:** seeds cover Python, NumPy, PyTorch and data loader
  shuffling. Each run stores the resolved configuration, git revision (with a
  dirty flag) and package versions.

## 7. Style

- **PEP 8** with 79-column code lines and 72-column docstring lines.
- **Google-style docstrings** on every module, class, function and method,
  including private helpers and tests.
- **No `#` comments** anywhere in the code.
- **Enforcement:** ruff rules `E, W, F, I, N, D, B, UP, ERA, C4, SIM` in
  [pyproject.toml](../pyproject.toml), where `ERA` rejects commented-out code;
  `pycodestyle` is used as a second check.

Results are listed in [05_verification.md](05_verification.md).

## 8. Dependencies and container

- **Packaging:** [pyproject.toml](../pyproject.toml) defines the package, with
  extras `hf`, `timesfm`, `tuning`, `tracking` and `dev`.
- **Pinned versions:**
  [setup_env/requirements.lock.txt](../setup_env/requirements.lock.txt) pins
  the tested versions (Python 3.11, torch 2.14, pandas 3.0, scikit-learn
  1.9, transformers 5.17, timesfm 3.0.2).
- **Removed dependencies:** TensorFlow, `tf-keras`, JAX, Jupyter, seaborn and
  statsmodels; nothing in the pipeline uses them.
- **Container:** [setup_env/Dockerfile](../setup_env/Dockerfile) uses Python
  3.11 slim, the pinned requirements and a non-root user, with the CLI as
  entry point instead of a Jupyter server.
