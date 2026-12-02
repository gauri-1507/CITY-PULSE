
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, lit, to_timestamp, regexp_replace,
    unix_timestamp, timestamp_seconds,
    lag, count, desc
)
from pyspark.sql.window import Window
import os

spark = (
    SparkSession.builder
    .appName("TouristBehaviour_MovementAnalysis")
    .master("local[*]")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

NYC_FILE = "/home/gauri/dataset_TSMC2014_NYC.csv"
TKY_FILE = "/home/gauri/dataset_TSMC2014_TKY.csv"
OUTPUT = "/home/gauri/bda_project/movement_outputs"

os.makedirs(OUTPUT, exist_ok=True)

def load_city(path, city):
    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "false")
        .csv(path)
    )

    df = df.select(
        col("userId").alias("user_id"),
        col("venueId").alias("venue_id"),
        col("venueCategory").alias("category"),
        col("timezoneOffset").cast("int").alias("timezone_offset"),
        to_timestamp(
            regexp_replace(
                col("utcTimestamp"),
                r"^[A-Za-z]{3} ",
                ""
            ),
            "MMM dd HH:mm:ss Z yyyy"
        ).alias("utc_timestamp")
    )

    df = df.withColumn(
        "local_timestamp",
        timestamp_seconds(
            unix_timestamp("utc_timestamp")
            + col("timezone_offset") * 60
        )
    )

    return (
        df.withColumn("city", lit(city))
        .filter(
            col("user_id").isNotNull()
            & col("category").isNotNull()
            & col("utc_timestamp").isNotNull()
        )
    )

print("Loading NYC and Tokyo check-ins...")

nyc = load_city(NYC_FILE, "NYC")
tokyo = load_city(TKY_FILE, "Tokyo")

data = nyc.unionByName(tokyo)

print("Valid movement records:", data.count())

# Order each user's check-ins chronologically
window_spec = (
    Window
    .partitionBy("city", "user_id")
    .orderBy("utc_timestamp", "venue_id")
)

# Previous category for each user
movement = (
    data.withColumn(
        "previous_category",
        lag("category").over(window_spec)
    )
    .filter(
        col("previous_category").isNotNull()
        & (col("previous_category") != col("category"))
    )
)

# Count category-to-category transitions
transitions = (
    movement.groupBy(
        "city",
        "previous_category",
        col("category").alias("next_category")
    )
    .agg(count("*").alias("transition_count"))
    .orderBy("city", desc("transition_count"))
)

transitions.write.mode("overwrite").option(
    "header", "true"
).csv(f"{OUTPUT}/category_transitions")

# Save top transitions separately for each city
for city in ["NYC", "Tokyo"]:
    top = (
        transitions.filter(col("city") == city)
        .orderBy(desc("transition_count"))
        .limit(20)
    )

    top.write.mode("overwrite").option(
        "header", "true"
    ).csv(f"{OUTPUT}/top_transitions_{city.lower()}")

print("\nTop NYC category transitions:")
transitions.filter(
    col("city") == "NYC"
).orderBy(
    desc("transition_count")
).show(20, truncate=False)

print("\nTop Tokyo category transitions:")
transitions.filter(
    col("city") == "Tokyo"
).orderBy(
    desc("transition_count")
).show(20, truncate=False)

print("\nMovement analysis completed.")
print("Output directory:", OUTPUT)

spark.stop()
