# Forecasting — experiment log

Daily revenue forecasting on the **provisional** series (`gold/sales_daily_provisional`,
2017-01-05 – 2018-08-19, 592 days). Evaluation: 3 walk-forward folds × 56 days (expanding
window), test windows 2018-03-05 – 04-29, 04-30 – 06-24, 06-25 – 08-19.
Numbers are means over the folds (per-fold values in brackets). With only three folds,
differences below ~1 sMAPE point are within noise.

## Where the error comes from

| Check | Result | Meaning |
|---|---|---|
| Oracle that knows the true centred 7-day level × weekday profile | ~12% daily sMAPE | rough floor set by day-to-day noise |
| Error by forecast week (1 … 8) | no upward trend | recursive error accumulation is not the main problem |
| Worst week | the same one for every model | one-off shocks (e.g. the truckers' strike in late May 2018) |
| Variability (2018) | revenue CV 0.27, orders CV 0.25, basket CV 0.12 | splitting revenue into orders × basket would not help |

## Results

| Variant | Daily sMAPE | Weekly sMAPE | Kept |
|---|---|---|---|
| Seasonal naive (baseline) | 23.96 | 18.5 | yes |
| ETS (Holt–Winters, AIC-selected) | 22.88 | 18.1 | yes |
| LightGBM, first version | 20.33 [15.6 23.3 22.1] | 12.8 | — |
| LightGBM + retail-event calendar | 20.13 [15.1 22.6 22.6] | 13.0 | yes (`lightgbm`) |
| LightGBM, level-relative features and target + log level | 19.24 [14.8 23.2 19.8] | 13.3 | yes (`lightgbm_rel`) |
| **Mean of the two LightGBM variants** | **18.87** [13.6 22.4 20.6] | **12.4** | yes (`lgb_ensemble`) |
| LSTM, global scaling | 61.2 | — | no — recursive forecast collapsed to the training mean |
| LSTM, window-level normalisation | 21.07 [14.5 25.5 23.3] | 15.3 | yes (`lstm`) |
| Spark MLlib GBT (same features as `lightgbm`) | 20.89 | 13.7 | yes (`spark_gbt`), ~70× slower |
| Direct multi-horizon, one model for 74 category series | 20.97 [15.4 21.4 26.2] | 16.3 | yes (`direct_global`) |
| Direct multi-horizon, single series | 21.08 | 13.8 | no |
| Direct, 27 state series | 22.50 | 17.1 | no |
| LightGBM tuned with Optuna (inner walk-forward on train) | 20.72 | 15.3 | no — best parameters differ a lot between folds (overfits short inner folds) |
| LightGBM relative, strike period (2018-05-21 – 06-03) removed from training | 23.60 | 20.6 | no |
| LightGBM relative without the log-level feature | 25.47 | 22.5 | no |
| Recursive global model (categories / states) | 24 – 55 | — | no — biased; feedback between small intermittent series diverged |
| Other ensembles (with LSTM / direct_global / ETS) | 19.0 – 20.4 | 13.1 – 15.2 | no — not better than `lgb_ensemble` |

## Lessons

1. **Level invariance matters.** The series grows ~3× over 2017. Models that see absolute values
   (LSTM with a global scaler, tree models) are pulled towards levels seen in training. Expressing inputs
   and target relative to the recent level fixed the LSTM and improved LightGBM.
2. **Recursion is fine for one series, dangerous for many small ones.** The direct multi-horizon
   formulation has no feedback loop and was the only way to make the multi-series model work.
3. **More series ≠ better total.** The per-category model learns from 400k+ rows but is not more accurate
   on the total: category series are noisy and the total is already smooth.
4. **Tuning on ~1.5 years of data overfits.** Defaults with mild regularisation were more robust.
5. **Daily accuracy is capped by noise (~12% oracle).** Weekly totals (12–13% for the best models) are
   the more meaningful target for planning; decision D3 should consider weekly granularity.

## Not tried / next steps

- Pretrained time-series foundation models (Chronos, TimesFM) as a zero-shot comparison.
- Exogenous variables from other sources (Google Trends, Olist marketing-funnel dataset).
- Rerun on the final `gold/sales_daily` (T5.11) once the sales definition is settled.
