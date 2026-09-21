# State of the art and where our results sit

Literature review carried out on 2026-09-21. Every number below is as
reported by the cited source; the papers use different markets, periods
and naive benchmarks, so the comparison is indicative, not a ranking.

## 1. Best published day-ahead accuracy

| Study | Market and test period | Best model | MAE | rMAE |
|---|---|---|---:|---:|
| [Bridging Linear Models, Neural Networks and Online Learning (2026)](https://arxiv.org/abs/2601.02856) | Germany-Luxembourg, 730 days (2023-01 to 2025-01) | MLP with partial online learning, Bernstein Online Aggregation ensemble | 11.66 EUR/MWh | 0.32 |
| same | Spain, same period | MLP + reduced linear, BOA ensemble | 10.80 EUR/MWh | 0.35 |
| same, benchmark | Germany-Luxembourg | DNN (Lago benchmark) | 13.99 EUR/MWh | 0.38 |
| [Lipiecki and Weron (2026)](https://arxiv.org/abs/2609.00089) | Germany, 2021-2025 | TabPFN-3 (tabular foundation model) | 12.59 EUR/MWh | not given |
| same, benchmark | Germany | DDNN-JSU (distributional DNN) | 14.58 EUR/MWh | not given |
| [Greek day-ahead forecaster, open source (2026)](https://github.com/georgekrav/gr-day-ahead-price-forecaster) | Greek bidding zone, 12 months, walk-forward with monthly refits | LightGBM with renewable, weather and residual-load features | 16.28 EUR/MWh | 0.72 against the previous-day naive (22.53) |
| **This project** | **Greek DAM, 91 days (2025-03 to 2025-05), walk-forward with weekly refits** | **Ensemble of GBM, TimesFM 3.0 and LEAR** | **18.22 EUR/MWh** | **0.74 similar-day, 0.75 previous-day** |
| **This project** | **NYISO N.Y.C., 92 days (2024-10 to 2024-12)** | **LEAR** | **6.10 USD/MWh** | **0.45** |

The rMAE definition in the 2026 study is the same one we use: MAE
divided by the MAE of the naive that takes the previous day for
Tuesday to Friday and the same day last week for Monday and weekends.

## 2. What is state of the art, by method

1. **Linear and shallow models with online learning and ensembling are
   the current leaders for point forecasts.** The best published
   numbers come from LASSO-type linear models and small MLPs that are
   re-estimated online and combined with Bernstein Online Aggregation,
   beating the Lago DNN benchmark by 14-17% MAE while running in
   minutes instead of hours.
2. **LEAR and DNN from the
   [open-access benchmark](https://doi.org/10.1016/j.apenergy.2021.116983)
   remain the reference points** that every new method is measured
   against. Any claim of state of the art that does not report them is
   not comparable.
3. **Ensembling is not optional.** Every leading result is an ensemble,
   over calibration windows, seeds or model families.
4. **Foundation models are promising but not a replacement.** A
   [benchmark of six pre-trained time series models](https://arxiv.org/abs/2506.08113)
   on five European markets found none of them statistically better
   than a simple biseasonal MSTL model. Lipiecki and Weron reach the
   same conclusion for time series foundation models, with one
   exception: the *tabular* foundation model TabPFN beat market
   specific benchmarks on all three markets they tested.
5. **Transformers have not established an accuracy advantage for
   day-ahead prices.** The
   [2026 review of deep learning in EPF](https://arxiv.org/abs/2602.10071)
   documents their rising adoption but reports no quantitative evidence
   that they beat simpler architectures.
6. **Spatial, multi-market models are the new research direction.**
   [PriceFM (2025)](https://arxiv.org/abs/2508.04875) trains one
   graph-based model over 38 European bidding zones and reports large
   gains over deep learning baselines such as TimesNet (36% MAE).
7. **Intraday remains close to unforecastable at hourly granularity.**
   Narajewski and Ziel showed penalised regressions do not beat the
   naive last-price benchmark for hourly intraday products, with gains
   only in less liquid quarter-hourly products; recent work has moved
   to probabilistic paths, order books and naive-corrected kernels
   ([review](https://arxiv.org/abs/2602.10071),
   [generative intraday forecasting](https://arxiv.org/abs/2506.00044)).

## 3. How our results compare

- **Greek DAM.** Our 0.74-0.75 rMAE is close to the only comparable
  public Greek result (0.72 with LightGBM plus weather and
  residual-load features over twelve months). Our absolute MAE is
  higher (18.22 against 16.28), which is expected: our test window is
  the March-May solar season, our training history is 250-340 days,
  and we have no fuel prices or weather forecasts.
- **Against Germany and Spain (rMAE 0.32-0.35), we are far behind in
  relative terms.** Part of that gap is real headroom, and part is the
  benchmark: the German naive has an MAE around 36 EUR/MWh against 24
  in our Greek window, so the same relative improvement is easier to
  achieve there. rMAE is only quasi-comparable across markets.
- **NYISO at 0.45 rMAE** is in the range published for well-behaved
  markets, from a plain LEAR.
- **Intraday.** Our 1% gains on IDA2 and IDA3 over the previous
  auction, and 5.7% on IDA1, match the published picture: the last
  traded or cleared price is very hard to beat.
- **Model ranking.** Our finding that LEAR, gradient boosting and
  ensembles beat deep networks on 250-340 training days, and that the
  ranking reverses on a corpus with 13,000 samples, is consistent with
  the literature.
- **Foundation models.** Zero-shot TimesFM 3.0 was 10th of 19 on our
  Greek DAM, 4th on NYISO and 2nd on UTSD, and improved our best
  ensemble. That matches the published finding that time series
  foundation models are competitive but not dominant.

## 4. What the literature suggests we do next

| Priority | Action | Evidence |
|---|---|---|
| 1 | Add gas, carbon and weather-forecast inputs. | Every leading Greek and European result uses fuel or weather driven features; the open-source Greek model attributes about 17 EUR/MWh mean SHAP to residual load alone. |
| 2 | Add online or rolling re-estimation with ensemble aggregation (BOA or simple averaging over calibration windows and seeds). | The best 2026 results come from exactly this, at minutes of compute. |
| 3 | Test TabPFN on our samples. | The only foundation family that beat market-specific benchmarks in a controlled comparison. |
| 4 | Move to probabilistic forecasts (quantiles, CRPS, pinball loss). | The whole recent literature, including PriceFM and the intraday work, is probabilistic; battery and bidding decisions need distributions. |
| 5 | Keep transformers, but do not expect accuracy gains from them at this data size. | The 2026 review finds no quantitative evidence of an advantage. |
| 6 | For the intraday auctions, obtain intraday renewable forecast revisions and order-book data. | The only inputs that have been shown to add information beyond the previous auction price. |

## 5. Caveats

- Numbers come from abstracts, HTML versions and repository documentation.
  Two PDF result tables (the Lago benchmark and the short-training-window
  study) could not be parsed in this environment, so their values are not
  quoted here.
- No study uses our exact market, period and input set, so none of the
  external numbers can be read as a target our pipeline should hit.
- Several sources are recent preprints and have not necessarily been peer
  reviewed.
