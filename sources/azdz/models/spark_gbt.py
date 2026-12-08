"""Gradient-boosted trees from Spark MLlib (distributed counterpart of LightGBM)."""

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from azdz.features import FEATURE_COLS, TARGET
from azdz.models.recursive import recursive_forecast


class SparkGBTForecaster:
    def __init__(self, spark: SparkSession, max_iter: int = 150, max_depth: int = 4, step_size: float = 0.05, seed: int = 42):
        self.spark = spark
        self.gbt = GBTRegressor(
            featuresCol="features", labelCol=TARGET, maxIter=max_iter, maxDepth=max_depth,
            stepSize=step_size, subsamplingRate=0.8, seed=seed,
        )

    def fit(self, features: DataFrame) -> "SparkGBTForecaster":
        """Train on a Spark feature frame from ``make_features_spark`` limited to training dates."""
        data = features.dropna(subset=FEATURE_COLS + [TARGET])
        data = data.select(*[F.col(c).cast("double") for c in FEATURE_COLS], F.col(TARGET))
        assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="features")
        self.model_ = Pipeline(stages=[assembler, self.gbt]).fit(data)
        return self

    def _predict_one(self, x: pd.DataFrame) -> float:
        row = self.spark.createDataFrame(x[FEATURE_COLS].astype(float))
        return self.model_.transform(row).select("prediction").first()[0]

    def forecast(self, history: pd.Series, horizon: int) -> pd.Series:
        return recursive_forecast(history, horizon, self._predict_one)
