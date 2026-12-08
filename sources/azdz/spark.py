"""SparkSession factory shared by all notebooks.

On Databricks a session already exists and is returned as-is; locally a
``local[*]`` session is created (requires Java 17 or 21 and ``pip install pyspark``).
"""

from pyspark.sql import SparkSession


def get_spark(app_name: str = "azdz", driver_memory: str = "4g") -> SparkSession:
    active = SparkSession.getActiveSession()
    if active is not None:  # Databricks / already started
        return active
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "8")  # small data, avoid 200 tiny tasks
        .getOrCreate()
    )
