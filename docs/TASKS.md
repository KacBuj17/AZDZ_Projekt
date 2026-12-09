# Project plan and tasks

Based on [opracowanie_teoretyczne.pdf](opracowanie_teoretyczne.pdf). Each task = one branch + PR.
Owners are to be assigned. Data processing uses **PySpark**; Pandas only on aggregated results.

Legend: `[x]` done, `[ ]` to do. **DoD** = definition of done.

---

## Dependencies and parallel work

The only hard link between the data pipeline and forecasting is the **daily sales series**.
Its schema is fixed up front (contract below), so both streams can start now and meet at `gold/sales_daily`.

```
Stream A — pipeline:     T1 bronze ──► T2 silver ──► T3 gold ──┐
                                          │                    ├──► T5.11 rerun on final gold
                                          └──► T4 EDA ──► D3/D4 ┘
Stream B — forecasting:  T5.0 provisional series ──► T5.1–T5.10 (metrics, baseline, ETS, LSTM vs LightGBM, MLflow)
Anytime:                 T0.4–T0.6, T6.1, T6.2, T7.1
Later:                   T6.3–T6.5 (need A + B notebooks) ──► T7.2–T7.5 ──► T8
```

**Contract: `gold/sales_daily`** (one row per calendar day, no gaps, days without sales = 0)

| column | type | meaning |
|---|---|---|
| `date` | date | purchase date (UTC) |
| `revenue` | double | sum of `price` of items in counted orders |
| `orders` | long | number of distinct counted orders |
| `items` | long | number of order items |

Changing the contract requires agreement of both streams.

| Can start now (independent) | Depends on |
|---|---|
| **T5.0–T5.10 forecasting** — on the provisional series; split length and granularity are parameters, so D3/D4 do not block | nothing (only T5.11 waits for T3.1) |
| **T1 bronze** → T2 → T3 (sequential inside the stream) | nothing |
| **T4.1, T4.4, T4.5, T4.7 EDA** — single-table questions (statuses, delivery times, seasonality, payments) on bronze/raw | T1.1 (or raw CSVs) |
| T4.2, T4.3, T4.6 EDA — need joined data | T2.6 |
| T0.5 licence, T0.6 conventions, T6.1 Databricks workspace, T6.2 Volume upload, T7.1 AWS budgets | nothing |
| T6.3–T6.5 Databricks run | pipeline and forecast notebooks |
| T7.2–T7.5 AWS | T6.5 |
| T8 report | everything above |

Suggested split for two people: **stream A (pipeline + EDA)** and **stream B (forecasting, incl. LSTM on the local GPU)**.

---

## Phase 0 — Project setup

- [x] **T0.1 Project structure** (`sources/`, `resources/`, `notebooks/`, `docs/`), `.gitignore` for data, `requirements.txt`, README.
- [x] **T0.2 Data download notebook** `00_download_data.ipynb` — Kaggle → `resources/data/raw/olist/`.
- [x] **T0.3 Environment check notebook** `01_environment_check.ipynb` — Python, packages, Java, Hadoop, paths, Spark, row counts, Parquet write.
- [ ] **T0.4 Local environment for both team members** — `.venv`, `requirements.txt` + `requirements-torch.txt` (CUDA), Java 17/21, `HADOOP_HOME` on Windows (or WSL2/Colab).
  DoD: `01_environment_check` passes for everyone.
- [ ] **T0.5 Confirm dataset licence** (CC BY-NC-SA 4.0) on Kaggle and note the citation for the report.
- [ ] **T0.6 Repo conventions** — branch naming, PR review; notebooks are committed executed, with outputs.

## Phase 1 — Bronze layer (raw → Parquet/Delta)

- [ ] **T1.1 `02_bronze.ipynb`** — read 9 CSVs with Spark using **explicit schemas** (no `inferSchema`),
  correct CSV options (`multiLine`, `escape` for reviews), add `_ingested_at`, `_source_file`; write to `bronze/<table>` as Parquet (Delta on Databricks).
- [ ] **T1.2 Schemas in `sources/azdz/schemas.py`** — `StructType` per table.
- [ ] **T1.3 Data quality report (bronze)** — per table: row count, null ratio per column, duplicate keys.
  DoD: metrics table saved and described.

## Phase 2 — Silver layer (cleaning, deduplication, joins)

- [ ] **T2.1 Cleaning** — cast timestamps, trim/normalise strings, translate category names (PT → EN), fix product column typos (`lenght`).
- [ ] **T2.2 Deduplication** — `order_reviews` (duplicate `review_id`), `geolocation` (many points per zip prefix → one centroid per prefix).
- [ ] **T2.3 Customer identity** — use `customer_unique_id` as the real customer (`customer_id` changes per order).
- [ ] **T2.4 Joins without row inflation** — aggregate `order_items` and `order_payments` to order level *before* joining;
  log row counts before/after every join.
  DoD: revenue from the joined table equals the sum from `order_items`.
- [ ] **T2.5 Sales definition** — decide and document: purchase date vs delivery date, handling of `canceled` / `unavailable` / undelivered orders,
  revenue = `price` vs `price + freight_value`.
- [ ] **T2.6 `03_silver.ipynb`** — writes `silver/orders_enriched`, `silver/order_items_enriched`, `silver/customers`, `silver/products`, `silver/sellers`.

## Phase 3 — Gold layer (aggregates)

- [ ] **T3.1 Daily sales** — `gold/sales_daily`: date, revenue, order count, items, avg basket; **fill days without sales with 0** (full calendar).
- [ ] **T3.2 Weekly sales** — `gold/sales_weekly`.
- [ ] **T3.3 Dimension aggregates for EDA** — sales by category, state, seller, payment type, order status.
- [ ] **T3.4 Trim the series** — check sparse start (2016) and incomplete end (late 2018); define the usable range.
- [ ] **T3.5 `04_gold.ipynb`**.

## Phase 4 — Exploratory data analysis (`05_eda.ipynb`)

Computation in Spark, plotting with Matplotlib/Seaborn on aggregated results.

- [ ] **T4.1** Order status distribution.
- [ ] **T4.2** Product category distribution (top N by revenue and by count).
- [ ] **T4.3** Basket value distribution (items per order, order value).
- [ ] **T4.4** Delivery time: actual vs estimated, late delivery share, relation to review score.
- [ ] **T4.5** Seasonality: monthly trend, day of week, holidays / Black Friday (Nov 2017).
- [ ] **T4.6** Geography: sales by state/city (customer and seller).
- [ ] **T4.7** Payments: types, instalments.
- [ ] **T4.8** Conclusions for modelling: daily vs weekly granularity, test window length (default **last 8 weeks**), outliers.

## Phase 5 — Forecasting (`06a_sales_series.ipynb`, `06b_forecast.ipynb`)

Implemented in `sources/azdz/` (`series`, `features`, `metrics`, `validation`, `models/`), tested in `tests/`.
Walk-forward setup: 3 folds × 56 days, expanding window, last fold = hold-out of the final 8 weeks.

- [x] **T5.0 Provisional daily series** — build a series matching the `gold/sales_daily` contract directly from raw `orders` + `order_items` in Spark
  (purchase date, exclude `canceled`/`unavailable`, fill missing days with 0); write to `gold/sales_daily_provisional`.
  Unblocks all forecasting work until T3.1 is done. Loader in `sources/azdz/series.py` takes the path as a parameter.
  Provisional range **2017-01-05 – 2018-08-19** (592 days, no zero days): 2016 is nearly empty, sales collapse from 2018-08-20 (snapshot end).
- [x] **T5.1 Chronological split** — train = earlier period, test = last 8 weeks (confirm after EDA). No random split.
- [x] **T5.2 Metrics in `sources/azdz/metrics.py`** — MAE, RMSE, **sMAPE** (MAPE is undefined on zero-sales days).
- [x] **T5.3 Baseline** — seasonal naive (weekly season, `m=7` for daily data).
- [x] **T5.4 Holt–Winters (ETS)** — `statsmodels` `ExponentialSmoothing`; compare additive/multiplicative and damped trend.
- [x] **T5.5 Rolling-origin (walk-forward) validation** — several forecast origins, average metrics.
- [x] **T5.6 LSTM in PyTorch (GPU)** — sliding windows over the gold daily/weekly series (+ calendar features), scaling fitted on train only,
  early stopping on a validation block taken from the end of train; same split, metrics and walk-forward as other models.
  Note: ~2 years of data is short for an LSTM — compare honestly against ETS and the baseline. Code in `sources/azdz/models/lstm.py`.
  Inputs are normalised by each window's own mean level (a global scaler made the recursive forecast collapse to the training mean).
- [x] **T5.7 LightGBM** — gradient boosting on tabular features: lags 1/7/14/28, rolling means/std (7/28), day of week, month, holidays;
  features built in Spark from the series, model trained with `lightgbm`. Recursive multi-step forecast over the test window;
  same split, metrics and walk-forward as LSTM. Code in `sources/azdz/models/lightgbm_model.py`.
- [x] **T5.8 (optional) GBT in Spark MLlib** — same features as LightGBM, to show a fully distributed variant; same split and metrics.
- [x] **T5.9 Results table and plots** — all models vs baseline, with a dedicated **LSTM vs LightGBM** comparison
  (accuracy: MAE/RMSE/sMAPE per walk-forward fold, training time, sensitivity to the short history); note the limitation of ~2 yearly cycles.
- [x] **T5.10 Experiment tracking** — MLflow (local `mlruns/`, later Databricks).
- [x] **T5.10a Improvements** — retail-event calendar, level-relative LightGBM, LightGBM ensemble, direct multi-horizon
  model over ~70 category series (panel built in Spark), weekly sMAPE. Tried and rejected: Optuna tuning, removing the
  strike period, recursive multi-series model. Results and lessons: [FORECASTING.md](FORECASTING.md).
- [ ] **T5.11 Rerun on final gold** — switch from `sales_daily_provisional` to `gold/sales_daily` (T3.1) with decisions D1–D5 applied; report final metrics.

## Phase 6 — Databricks (Free Edition)

- [ ] **T6.1** Workspace setup, Git folder linked to this repo.
- [ ] **T6.2** Upload raw CSVs to a Unity Catalog Volume (notebook internet access is limited to trusted domains — Kaggle may be blocked).
- [ ] **T6.3** Run notebooks with `AZDZ_DATA_ROOT=/Volumes/...`; bronze/silver/gold as **Delta tables**.
- [ ] **T6.4** MLflow experiments in Databricks.
- [ ] **T6.5** Databricks Job running the pipeline end to end (bronze → gold → baseline/ETS/LightGBM forecast; LSTM stays local, see D7).
- [ ] **T6.6** Watch the daily usage limit of Free Edition.

## Phase 7 — AWS final run and costs

- [ ] **T7.1** Check AWS free tier; set **AWS Budgets with alerts before starting anything**.
- [ ] **T7.2** S3 bucket, upload raw data; IAM access for Databricks.
- [ ] **T7.3** Single, planned final run of the Job on AWS; **terminate clusters right after**.
- [ ] **T7.4** Measure: pipeline duration per stage, DBUs / hourly cluster cost, cost of a single run.
- [ ] **T7.5** Clean up resources (cluster, bucket if no longer needed).

## Phase 8 — Report

- [ ] **T8.1** Data quality metrics (completeness, duplicates, row counts per join).
- [ ] **T8.2** EDA findings with plots.
- [ ] **T8.3** Forecast results vs baseline, LSTM vs LightGBM comparison, limitations.
- [ ] **T8.4** Performance and cost evaluation (local vs Databricks vs AWS).
- [ ] **T8.5** Final architecture diagram and conclusions.

---

## Open decisions

| # | Question | Decide in |
|---|---|---|
| D1 | Sales by purchase date or delivery date | T2.5 |
| D2 | Which order statuses count as sales | T2.5 |
| D3 | Daily or weekly granularity for the forecast | T4.8 |
| D4 | Test window length (default 8 weeks) | T4.8 |
| D5 | Usable date range of the series | T3.4 |
| D6 | Parquet locally vs Delta (`delta-spark`) locally | T1.1 |
| D7 | ~~Where the LSTM is trained~~ **Decided:** locally on GPU. The cloud Job (T6.5) runs pipeline + baseline/ETS/LightGBM; LSTM results come from local runs (logged to MLflow). | — |
| D8 | ~~Java version~~ **Decided:** Java 25 works for now; switch to Java 21 if Spark issues appear. | — |
