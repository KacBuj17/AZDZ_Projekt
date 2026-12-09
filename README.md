# AZDZ Project — Olist E-Commerce: Spark pipeline, EDA and sales forecasting

Course project for *Analiza Dużych Zbiorów Danych* (Big Data Analysis), AGH.
Theoretical design: [docs/opracowanie_teoretyczne.pdf](docs/opracowanie_teoretyczne.pdf). Task plan: [docs/TASKS.md](docs/TASKS.md).

## Goal

Build a data processing pipeline in **Apache Spark (PySpark)** on the public
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(~100k orders, 2016–2018, 9 CSV tables), producing:

1. an integrated, cleaned dataset organised in **medallion layers** (bronze → silver → gold),
2. a full **exploratory data analysis** of sales,
3. a **time-series sales forecast** (seasonal naive baseline, Holt–Winters ETS, and a comparison of **LSTM** (PyTorch, GPU) vs **LightGBM**; optional Spark MLlib GBT),
4. a **performance and cost evaluation** of the cloud run, with the final run on **Databricks + AWS (S3)**.

## Spark first

All data processing and analysis is done with **PySpark / Spark SQL** — reading, cleaning, joins,
aggregations and feature engineering. Pandas is used only on small, already aggregated
results (plots, `statsmodels` models) and PyTorch only for the LSTM model trained on the gold-layer series. This keeps notebooks portable to Databricks without rewrites.

## Stages

| Stage | Where | Status |
|---|---|---|
| 1. Local development: notebooks, EDA, modelling on local Spark | local / Colab | in progress |
| 2. Port to Databricks Free Edition (Unity Catalog Volume, Delta, MLflow) | Databricks | planned |
| 3. Final run on AWS (S3 + Databricks), cost measurement | AWS | planned |

## Repository structure

```
├── sources/            # shared Python code imported by notebooks
│   └── azdz/
│       ├── config.py   # paths (data root, layers, table files); override with AZDZ_DATA_ROOT
│       ├── ingest.py   # Kaggle download into the raw layer, raw CSV reader
│       ├── spark.py    # SparkSession factory (local[*] or the existing Databricks session)
│       ├── series.py   # daily sales series (gold/sales_daily contract)
│       ├── features.py # lag/rolling/calendar features (Spark + pandas, kept identical)
│       ├── metrics.py  # MAE, RMSE, sMAPE
│       ├── validation.py # chronological split, walk-forward folds
│       ├── tracking.py # MLflow setup
│       └── models/     # seasonal naive, ETS, LightGBM (recursive + direct multi-series), Spark GBT, LSTM
├── resources/
│   ├── config/         # configuration files
│   └── data/           # NOT committed — created by notebooks
│       ├── raw/olist/  # 9 raw CSVs from Kaggle
│       ├── bronze/     # raw data as Parquet/Delta
│       ├── silver/     # cleaned, deduplicated, joined data
│       └── gold/       # daily/weekly sales aggregates
├── notebooks/          # numbered, run in order
│   ├── 00_download_data.ipynb
│   ├── 01_environment_check.ipynb
│   ├── 06a_sales_series.ipynb  # provisional daily sales series, total and per category (T5.0)
│   └── 06b_forecast.ipynb      # model comparison with walk-forward validation (T5.1-T5.10)
├── tests/              # pytest unit tests for sources/azdz
├── docs/               # theoretical design, task plan, forecasting experiment log
├── requirements.txt         # core stack (PySpark, pandas, statsmodels, MLflow, ...)
└── requirements-torch.txt   # PyTorch with CUDA
```

## Local setup

Requirements: **Python ≥ 3.10**, **Java 17 or 21** (Spark 4 does not officially support other versions),
an **NVIDIA GPU** with a driver supporting CUDA ≥ 13.0 for PyTorch (check with `nvidia-smi`).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pip install -r requirements-torch.txt    # PyTorch with CUDA (separate wheel index)
python -m ipykernel install --user --name azdz
```

Then, in order:

1. `notebooks/00_download_data.ipynb` — downloads the dataset into `resources/data/raw/olist/`
   (public dataset, no Kaggle credentials needed).
2. `notebooks/01_environment_check.ipynb` — **every check must pass** before further work
   (Python, packages, PyTorch + CUDA, Java, Hadoop binaries, paths, Spark session, row counts of all 9 tables, Parquet write).

Select the **Python (azdz)** kernel (or `.venv`) in Jupyter / VS Code.

### Windows: Hadoop binaries

On Windows Spark can read files without extra setup, but **writing** (Parquet/Delta) needs
`winutils.exe` and `hadoop.dll` matching Spark's Hadoop version (Spark 4.x → Hadoop 3.4.x):

1. Get `winutils.exe` and `hadoop.dll` for Hadoop 3.4.x into e.g. `C:\hadoop\bin`.
2. Set `HADOOP_HOME=C:\hadoop` and add `%HADOOP_HOME%\bin` to `PATH`.
3. Restart the IDE / Jupyter kernel and re-run `01_environment_check.ipynb`.

Alternatively use WSL2 or Google Colab, where no extra binaries are needed.

## Tests and experiment tracking

```bash
pytest                                                   # unit tests (metrics, folds, features, models)
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db # browse forecasting runs at http://127.0.0.1:5000
```

## Data location per environment

Paths are never hard-coded in notebooks — they come from `azdz.config`, controlled by `AZDZ_DATA_ROOT`:

| Environment | `AZDZ_DATA_ROOT` |
|---|---|
| local (default) | `<repo>/resources/data` |
| Databricks | `/Volumes/<catalog>/<schema>/<volume>` |
| AWS | `s3://<bucket>/azdz` |

## Conventions

- All code, comments and notebook text are in **English**.
- Notebooks are numbered by pipeline order; reusable logic goes to `sources/azdz/`.
- Commit notebooks **executed, with outputs** (results, tables, plots); never commit data.
- Train/test split for forecasting is **chronological** (no random split).

## Dataset licence

Olist dataset — CC BY-NC-SA 4.0 (to be confirmed on the Kaggle page and cited in the report).

## Authors

Konrad Sadowski, Kacper Bujak.

Course instructor: dr hab. inż. Maciej Malawski.
