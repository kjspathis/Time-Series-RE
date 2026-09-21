# Cross-dataset model study

This report compares every forecaster in the package on three datasets,
with the metrics and figures that matter for an energy trading desk. It
also records which combinations had been exercised before the study and
which had not.

## 1. What was and was not exercised before

| Dataset | Before this study | In this study |
|---|---|---|
| Greek market files (`All_Markets_merged.xlsx` and `DataForTrainingTest.xlsx`) | All models on DAM, IDA1, IDA2, IDA3 | Hugging Face models re-run after a configuration fix |
| NYISO (downloaded public archive) | Data quality report and one LEAR backtest | Every model on the day-ahead price of the N.Y.C. zone |
| UTSD (Hugging Face Hub) | One LSTM pretraining plus one fine-tuning attempt | Every model on the 66 energy-domain series, and pretraining transferred to both markets |

## 2. Study design

| | Greek markets | NYISO | UTSD energy |
|---|---|---|---|
| Target | DAM, IDA1, IDA2, IDA3 | Day-ahead price, N.Y.C. zone | 66 energy-domain series |
| Inputs | All four auction prices plus day-ahead forecasts of renewables, load, hydro, reserves and transfer capacities, calendar and holidays | Day-ahead and real-time prices, ISO load forecast, calendar and holidays | Series history only |
| Evaluation | Walk-forward, refit every 7 days, 2025-03-01 to 2025-05-30 | Walk-forward, refit every 14 days, 2024-10-01 to 2024-12-31 | Last 10% of blocks of every series |
| Unit | EUR/MWh | USD/MWh | Standardised units |
| Reference | Similar-day naive (DAM) or the same-day price of the previous auction (IDA1-3) | Similar-day naive | Previous block |

Every model sees exactly the same samples, built under the same
availability rules, and all models of a dataset are scored on the slots
that every model covers.

## 3. Metrics and figures, and what they show

### Metrics

| Metric | What it answers | Why it matters in a power market |
|---|---|---|
| MAE in price units | How large is the typical error? | Directly comparable with trading margins and the standard headline metric in the literature. Robust to spikes. |
| rMAE (MAE divided by the benchmark's MAE) | Does the model beat the obvious alternative? | Scale-free, so Greek EUR/MWh, NYISO USD/MWh and standardised UTSD units become comparable. Below 1 means the model adds value. |
| RMSE | How bad are the worst misses? | Dominated by spike hours, which is where positions lose money. A good MAE with a poor RMSE means the model is fine on calm days only. |
| sMAPE | Percentage error | Reported for completeness, but unreliable when prices cross zero, which happens in solar hours. |
| Diebold-Mariano p-value | Is the difference real? | With about 90 test days a 1% MAE difference is usually noise. The test decides whether to switch models. |
| MAE per delivery slot | When is the model weak? | Errors concentrate in the evening ramp; this tells you which hours to trade on the model and which to hedge. |
| Bias per delivery slot | Is there a systematic offset? | A persistent sign is exploitable and correctable, and it signals a missing input. |
| MAE by weekday and slot | Are weekends or specific hours weak? | Weekly patterns expose missing calendar or demand information. |
| Rolling weekly MAE | Is the model drifting? | Sets the refit frequency and warns about regime changes. |
| Accuracy by price regime | Does it work in expensive hours? | The high bucket is where the money is. |
| Spike and negative-price detection | Are extreme hours called? | Precision and recall of the hours that dominate risk. |
| Same-day auction decision value | What is a forecast worth? | The realised gain in price units per unit of energy from choosing between two auctions, plus the share of correctly signed spreads. |

### Figures

| Figure | What it shows |
|---|---|
| Model ranking | One bar per forecaster, benchmarks greyed out, so the ordering and the size of the gaps are immediate. |
| MAE per delivery slot | Where in the day each model wins or loses, benchmark in grey. |
| Bias per delivery slot | Diverging bars around zero, so systematic over- and under-forecasting is visible at a glance. |
| Weekday and slot heatmap | The joint pattern, revealing weekday-specific weaknesses. |
| Rolling weekly MAE | Stability over the evaluation period. |
| Best, median and worst day | What a good and a bad day actually look like against the settled price. |
| Actual versus forecast | Bias and compression of the forecast range. |
| Relative error across datasets | One panel per dataset on a scale-free axis, the only fair cross-market view. |

All figures follow one visual system: magnitude in a single blue ramp,
signed values in a blue-to-red diverging pair, at most four directly
labelled line series, benchmarks in grey and recessive chrome.

The figures for each dataset are in [results/](results/), and are
reproducible with:

```bash
python main.py compare --run LABEL=runs/<backtest> ... \
    --reference naive_similar_day --output reports/results/<name>.md \
    --figures reports/results/<name>_figures
```

## 4. A configuration fault found by the study

Running the Hugging Face models on NYISO exposed a defect in how the
pipeline configured them. The pipeline already scales the target
(robust features, inverse hyperbolic sine target), and the models were
additionally told to scale their own inputs. On spiky prices the double
scaling made them diverge:

| Model and dataset | Before | After |
|---|---:|---:|
| Autoformer, NYISO | 59.53 MAE, 417 RMSE | 11.77 MAE, 21.1 RMSE |
| TimeSeriesTransformer, NYISO | 22.06 | 9.66 |
| Informer, Greek IDA2 | 10.24 MAE, 56.9 RMSE | 7.34 MAE, 13.5 RMSE |
| Informer, Greek DAM | 27.65 | 25.00 |

Their internal scaling is now off by default and every Hugging Face
result in this report and in
[04_accuracy_results.md](04_accuracy_results.md) was re-run with the
fix. On Greek IDA2 the Informer went from clearly unusable to the best
single model.

## 5. Results

Full tables for every dataset are in [results/](results/).

![relative error across datasets](results/cross_dataset_rmae.png)

### Greek day-ahead market (DAM), 91 days, EUR/MWh

| Rank | Model | MAE | RMSE | rMAE |
|---:|---|---:|---:|---:|
| 1 | Ensemble GBM + TimesFM 3.0 + LEAR, no intraday inputs | 18.22 | 26.09 | 0.742 |
| 3 | GBM, no intraday inputs | 19.04 | 27.55 | 0.776 |
| 8 | LEAR | 19.62 | 28.38 | 0.799 |
| 10 | TimesFM 3.0 zero-shot | 20.50 | 29.02 | 0.835 |
| 11 | LSTM, no intraday inputs | 21.64 | 29.52 | 0.882 |
| 13 | TimeSeriesTransformer | 23.44 | 32.74 | 0.955 |
| 16 | Similar-day naive | 24.54 | 36.64 | 1.000 |
| 17-19 | Autoformer, Informer, daily transformer | 24.55-26.42 | 34.48-36.53 | 1.000-1.076 |

### Greek intraday auctions, EUR/MWh

| Market | Best model | MAE | rMAE | Benchmark (same-day previous auction) |
|---|---|---:|---:|---:|
| IDA1 | GBM on the spread to DAM | 3.81 | 0.943 | 4.04 |
| IDA2 | Informer on the spread to IDA1 | 7.34 | 0.983 | 7.46 |
| IDA3 | Ensemble LEAR + GBM + LSTM on the spread to IDA2 | 7.04 | 0.989 | 7.12 |

On IDA2 and IDA3 the gap to the benchmark stays around 1% and only some
models reach significance, so the recommended production choice remains
the one with a significant test result rather than the lowest MAE, see
[04_accuracy_results.md](04_accuracy_results.md).

### NYISO day-ahead, N.Y.C. zone, 92 days, USD/MWh

| Rank | Model | MAE | RMSE | rMAE |
|---:|---|---:|---:|---:|
| 1 | LEAR | 6.10 | 10.91 | 0.448 |
| 2 | Ensemble LEAR + GBM + LSTM | 6.36 | 11.03 | 0.467 |
| 3 | Ensemble GBM + TimesFM + LEAR | 6.40 | 11.72 | 0.470 |
| 4 | TimesFM 3.0 zero-shot | 7.14 | 13.81 | 0.524 |
| 5 | GBM | 7.52 | 13.48 | 0.553 |
| 6 | LSTM | 7.83 | 12.82 | 0.575 |
| 8-11 | TimeSeriesTransformer, Informer, Autoformer, daily transformer | 9.66-12.09 | 16.9-21.8 | 0.709-0.888 |
| 12 | Similar-day naive | 13.61 | 28.80 | 1.000 |

### UTSD energy series, held-out blocks, standardised units

| Rank | Model | MAE | RMSE | rMAE |
|---:|---|---:|---:|---:|
| 1 | Daily transformer | 0.438 | 0.763 | 0.502 |
| 2 | TimesFM 3.0 zero-shot | 0.442 | 0.795 | 0.507 |
| 3 | Ensemble LEAR + GBM + LSTM | 0.443 | 0.760 | 0.508 |
| 4 | LSTM | 0.453 | 0.777 | 0.519 |
| 5 | GBM | 0.455 | 0.796 | 0.521 |
| 6 | TimeSeriesTransformer | 0.485 | 0.856 | 0.556 |
| 7 | LEAR | 0.486 | 0.777 | 0.557 |
| 8-9 | Informer, Autoformer | 0.515-0.523 | 0.832-0.898 | 0.590-0.600 |
| 10 | Previous block | 0.873 | 1.304 | 1.000 |

### Transfer from UTSD to the markets

The LSTM pretrained on the 66 UTSD energy series was fine-tuned on both
markets with the same settings as the corresponding from-scratch run.
Weights are copied where names and shapes match, which covers the
encoder and the output head; the input projection is rebuilt because
the market models have more input channels.

| Task | From scratch | Pretrained on UTSD energy |
|---|---:|---:|
| Greek DAM without intraday inputs, walk-forward MAE | 21.64 | 24.60 |
| NYISO day-ahead, walk-forward MAE | 7.83 | 8.95 |

Pretraining hurt in both cases.

## 6. What the study shows

1. **The best model depends on the amount of training data, not on the
   architecture's sophistication.** With 250 to 340 training days the
   ranking is LEAR, gradient boosting and ensembles first and the
   neural networks last. With about 13,000 training samples on UTSD the
   order reverses and the daily transformer wins. Neural models are not
   weak here; the Greek and NYISO training sets are simply small.
2. **Ensembles are the most reliable choice across datasets.** They are
   first or second on three of the four tasks and never far behind,
   because the member errors are only partly correlated.
3. **TimesFM 3.0 is competitive everywhere without any training**: 4th
   on NYISO, 2nd on UTSD, 10th of 19 on the Greek DAM, and it improves
   every ensemble it joins. It is the best option when there is not
   enough history to fit a model.
4. **The benchmark decides how impressive a number looks.** Cutting the
   error in half against the similar-day naive on NYISO is a weaker
   result than a 6% gain on IDA1, because the intraday benchmark is the
   same-day auction price, which already contains nearly all the
   information.
5. **Configuration defects dominate architecture differences.** Double
   scaling made the Hugging Face models look unusable on NYISO (MAE 59)
   when they are in fact competitive (MAE 11.8); LEAR extrapolation
   produced a 471 EUR/MWh forecast until the transformed forecasts were
   clipped. Both were only visible because the models were run on
   several datasets and inspected per hour and per day.
6. **Generic pretraining did not transfer.** UTSD energy series are
   standardised load, generation and consumption traces whose dynamics
   differ from auction prices, and only the encoder and head carry
   over. Useful transfer would need price series from other bidding
   zones, or a shared input layout.
7. **Per-hour views are where the actionable information is.** On the
   Greek DAM the models beat the naive benchmark by a wide margin in the
   morning but not in the 19:00-20:00 ramp, which is exactly where
   position risk is largest.

## 7. Suggested next steps

| Priority | Step |
|---|---|
| 1 | Add gas (TTF) and carbon (EUA) prices, then repeat this study; expected to help the Greek DAM most. |
| 2 | Add intraday updates of renewable and load forecasts, the only way to move IDA2 and IDA3 beyond the previous auction. |
| 3 | Re-run the neural models once two or more years of history are available; the UTSD result suggests they would then be competitive. |
| 4 | Tune the Hugging Face models (context length, lags, distribution) now that they are correctly configured. |
| 5 | Add quantile forecasts and evaluate them with pinball loss and coverage, for bidding and risk limits. |
