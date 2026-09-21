# Phase 2: Data correctness and market constraints

This phase makes every sample correspond to a real forecasting situation:
one market, one delivery day, and only the information that is public when
that market's forecast has to be issued.

## 1. Market catalog

The rules live in one file, [configs/markets/henex.yaml](../configs/markets/henex.yaml).
Each series declares when its values for delivery day `D` are published.
Each forecastable market also declares when its forecast for `D` is issued.
All times are market time (Europe/Brussels, the SDAC/SIDC clock).

| Market | Issuance (gate closure minus 1 h) | Publication | Delivery window | Price limits (EUR/MWh) |
|---|---|---|---|---|
| DAM | D-1 11:00 | D-1 13:00 | 00:00-24:00 | -500 / 4000 |
| IDA1 | D-1 14:00 | D-1 15:30 | 00:00-24:00 | -9999 / 9999 |
| IDA2 | D-1 21:00 | D-1 22:30 | 00:00-24:00 | -9999 / 9999 |
| IDA3 | D 09:00 | D 10:30 | 12:00-24:00 | -9999 / 9999 |

The availability lag of an input for a target is derived from those
times ([tsre/markets.py](../tsre/markets.py)). The derived lags must equal
[Market_Data_Availability_Matrix.csv](../assets/theoretical/Market_Data_Availability_Matrix.csv).
The catalog refuses to load otherwise, and a unit test checks the shipped files.

| Target | DAM | IDA1 | IDA2 | IDA3 |
|---|---|---|---|---|
| DAM | D-1 | D-1 | D-1 | D-1 |
| IDA1 | D | D-1 | D-1 | D-1 |
| IDA2 | D | D | D-1 | D-1 |
| IDA3 | D | D | D | D-1 |

Exogenous series use the same mechanism:

| Series | Publication | Lag for DAM | Reasoning |
|---|---|---|---|
| RES forecast, load forecast, mandatory hydro, reserve requirement, transfer capacities | D-1 10:00 | 0 | Day-ahead products published before the DAM gate. |
| Scheduled cross-border exchanges | D-1 13:00 | 1 | Results of the DAM itself. |
| mFRR balancing price | D+1 01:00 | 2 | Settled after delivery. |
| Temperatures (5 cities) | D+1 01:00 | 2 | The file holds observations. Change to `D-1 06:00` when a weather forecast feed is used. |

**To confirm:**
- the exogenous publication times;
- the price limits (SDAC harmonised limits for DAM, SIDC limits for the IDAs);
- whether the temperatures in `DataForTrainingTest.xlsx` are observations or forecasts.

## 2. Samples that cannot leak

[tsre/data/samples.py](../tsre/data/samples.py) builds one sample per target
and delivery day:

- `past`: every input over the lookback days before `D`.
- `future`: the inputs already published for `D` at issuance, such as
  DAM(D) for IDA1, or DAM(D), IDA1(D) and IDA2(D) for IDA3, plus calendar
  features.
- `target`: the target on `D`, restricted to its delivery window.

Values that are unpublished, missing or outside a delivery window are stored as
`NaN` inside the arrays. They are not just flagged by a mask, so no model can
read them whatever it does internally.
[tests/test_samples.py](../tests/test_samples.py) builds grids whose values
equal their delivery day index. It then asserts, for all four targets at 60
and 15 minutes, that no observed input is newer than its availability lag
allows.

This replaces the previous windowing, which:

- split raw rows at arbitrary hours: validation started at 14:00 and test at 09:00, so every test "day" mixed two delivery days;
- gave the model hours of the day being forecast that are not public at gate closure;
- could not express same-day information for the intraday auctions.

## 3. Delivery day grid and resolution

[tsre/timegrid.py](../tsre/timegrid.py) turns every source into an array of
shape `(days, slots, series)`.

- **Resolution:** `data.resolution_minutes` selects 60, 30 or 15-minute slots.
  Finer data is averaged and coarser data is repeated. Hourly history can
  therefore feed quarter-hour forecasts, which matters because SDAC delivers
  15-minute products since October 2025.
- **Daylight saving time:** the spreadsheets use the CET wall clock.
  `DataForTrainingTest.xlsx` repeats 02:00-02:45 on 2024-10-27 and skips
  02:00-02:45 on 2024-03-31 and 2025-03-30. Repeated slots are averaged and
  skipped slots are linearly interpolated and flagged. All other gaps stay
  missing.
- **Output timestamps:** forecasts are mapped back to real time-zone-aware
  timestamps, so a delivery day has 23, 24 or 25 hours (92, 96 or 100 quarter
  hours).

## 4. Sources and cleaning

| Source | Module | Notes |
|---|---|---|
| Greek files | [tsre/data/sources/files.py](../tsre/data/sources/files.py), [rener.py](../tsre/data/sources/rener.py) | Several files merged by precedence. Rows without a valid timestamp are dropped and reported, non-numeric cells are counted, time-zone-aware timestamps are converted, parsed files are cached by content fingerprint. |
| NYISO | [tsre/data/sources/nyiso.py](../tsre/data/sources/nyiso.py) | Monthly public archives with retries and caching. Zonal DAM and real-time prices, plus the ISO load forecast issued a configurable number of days earlier. |
| UTSD | [tsre/data/sources/utsd.py](../tsre/data/sources/utsd.py) | Hugging Face Hub shards. Series are filtered, standardised on their training part and cut into day-like blocks. |

The Greek configuration ([configs/rener/base.yaml](../configs/rener/base.yaml))
merges `All_Markets_merged.xlsx` (hourly DAM from 2024-01-01 and IDA1-3 from
mid June 2024, until 2025-05-30) with `DataForTrainingTest.xlsx` (15-minute
exogenous data and DAM until 2025-08-24). The two files agree on DAM to within
0.01 EUR/MWh.

## 5. Data quality findings

From `python main.py quality --config configs/rener/dam.yaml`:

| Finding | Handling |
|---|---|
| `DataForTrainingTest.xlsx` ends with three summary rows (`Μέτρηση των κενών`, `Μέγιστο`, `Ελάχιστο`) and an empty column. | Dropped and reported. They would otherwise have become corrupted data points. |
| IDA1 and IDA2 have 6 missing delivery days each, and IDA3 has 4. | Days with a missing target are not samples. Missing input days are masked if they stay within the threshold. |
| IDA3 only exists for 12:00-24:00. | Modelled as the IDA3 delivery window, not as missing data. |
| After 2025-05-30, 33 DAM days in `DataForTrainingTest.xlsx` have blank cells around midday, mostly weekends in the solar peak (likely low or negative prices lost in the export). | Those days are excluded as DAM targets instead of being guessed. The export should be checked at the source. |
| Scheduled exchange columns are mostly empty. | Kept in the catalog but not used as inputs. |
| Prices range from -58.69 to 3000 EUR/MWh. | No value breaches the market limits; forecasts are clipped to them. |

The previous `dropna()` removed 144 hours and joined non-consecutive days
inside windows. Adding IDA3 as an input would have removed 52% of all rows.

## 6. Missing data policy

`data.missing` sets three explicit thresholds:

| Threshold | Default | Meaning |
|---|---|---|
| `max_missing_target_fraction` | 0.0 | A day is used as a target only if its delivery window is complete. |
| `max_missing_past_fraction` | 0.3 | Largest share of missing values of any single input inside the lookback window. |
| `max_missing_future_fraction` | 0.0 | Same-day inputs must be complete. |

Every build reports how many days were kept and why the others were dropped.
The `predict` command runs in strict mode: it raises
`DataAvailabilityError`, naming the missing inputs, instead of forecasting
from incomplete data.

## 7. Splits and scaling

- **Splits** ([tsre/data/splits.py](../tsre/data/splits.py)) work on whole
  delivery days, by dates or by fractions of days. A sample's lookback may
  reach into the previous split because that history is public.
- **Walk-forward folds** train only on days before the fold, with an
  expanding or rolling window, and hold out the most recent days for early
  stopping.
- **Scaling** ([tsre/data/scaling.py](../tsre/data/scaling.py)) is fitted per
  series on training samples only. The methods are `standard`, `minmax`,
  `robust` and `asinh` (median/MAD plus inverse hyperbolic sine, robust to
  spikes and negative prices). Parameters are stored as JSON with the model.
  The previous `transform_type: none` crash and the unimplemented `robust`
  option are resolved.
