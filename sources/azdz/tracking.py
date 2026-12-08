"""MLflow setup shared by notebooks.

Locally runs go to a SQLite store in <repo>/mlruns (view with
``mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db``). On Databricks the
workspace tracking server is used; pass an experiment path such as
``/Users/<user>/azdz-forecasting`` there.
"""

import os

from azdz import config


def setup_mlflow(experiment_name: str = "azdz-forecasting"):
    import mlflow

    if "DATABRICKS_RUNTIME_VERSION" not in os.environ:
        config.MLFLOW_DIR.mkdir(exist_ok=True)
        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        if mlflow.get_experiment_by_name(experiment_name) is None:
            mlflow.create_experiment(
                experiment_name, artifact_location=f"{config.MLFLOW_ARTIFACT_LOCATION}/{experiment_name}"
            )
    mlflow.set_experiment(experiment_name)
    return mlflow
