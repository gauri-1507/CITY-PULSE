from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, lit, to_timestamp, unix_timestamp, timestamp_seconds,
    regexp_replace, hour, dayofweek, date_format, month, year,
    count, when
)

spark = (
    SparkSession.builder
    .appName("TouristBehaviour_TemporalAnalysis")
    .master("local[*]")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

NYC_FILE = "/home/gauri/dataset_TSMC2014_NYC.csv"
TKY_FILE = "/home/gauri/dataset_TSMC2014_TKY.csv"
OUTPUT = "/home/gauri/bda_project/temporal_outputs"


def load_city(path, city):
    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "false")
        .csv(path)
    )
    df = df.select(
        col("venueCategory").alias("category"),
        col("timezoneOffset").cast("int").alias("timezone_offset"),
        to_timestamp(
            regexp_replace(col("utcTimestamp"), r"^[A-Za-z]{3} ", ""),
            "MMM dd HH:mm:ss Z yyyy"
        ).alias("utc_timestamp")
    )
    df = df.withColumn(
        "local_timestamp",
        timestamp_seconds(
            unix_timestamp("utc_timestamp") + col("timezone_offset") * 60
        )
    )
    return df.withColumn("city", lit(city))


print("Loading NYC and Tokyo datasets...")
nyc = load_city(NYC_FILE, "NYC")
tokyo = load_city(TKY_FILE, "Tokyo")
data = nyc.unionByName(tokyo)
data = data.filter(
    col("utc_timestamp").isNotNull()
    & col("timezone_offset").isNotNull()
    & col("local_timestamp").isNotNull()
)

data = (
    data.withColumn("weekday_number", dayofweek("local_timestamp"))
    .withColumn("weekday", date_format("local_timestamp", "EEEE"))
    .withColumn(
        "day_type",
        when(col("weekday_number").isin([1, 7]), "Weekend").otherwise("Weekday")
    )
)
print("Total valid records:", data.count())

hourly = (
    data.groupBy("city", hour("local_timestamp").alias("hour"))
    .agg(count("*").alias("checkins"))
    .orderBy("city", "hour")
)
weekday = (
    data.groupBy("city", "weekday_number", "weekday")
    .agg(count("*").alias("checkins"))
    .orderBy("city", "weekday_number")
)
monthly = (
    data.groupBy(
        "city", year("local_timestamp").alias("year"),
        month("local_timestamp").alias("month")
    )
    .agg(count("*").alias("checkins"))
    .orderBy("city", "year", "month")
)
category_hour = (
    data.groupBy("city", hour("local_timestamp").alias("hour"), "category")
    .agg(count("*").alias("checkins"))
    .orderBy("city", "hour", col("checkins").desc())
)
weekday_weekend = (
    data.groupBy("city", "day_type")
    .agg(count("*").alias("checkins"))
    .orderBy("city", "day_type")
)

# New: compare hourly activity on weekdays and weekends.
weekend_hour = (
    data.groupBy(
        "city", "day_type", hour("local_timestamp").alias("hour")
    )
    .agg(count("*").alias("checkins"))
    .orderBy("city", "day_type", "hour")
)

# New: category mix for each month, retaining year.
category_month = (
    data.groupBy(
        "city", year("local_timestamp").alias("year"),
        month("local_timestamp").alias("month"), "category"
    )
    .agg(count("*").alias("checkins"))
    .orderBy("city", "year", "month", col("checkins").desc())
)

# New: compare category mix between weekdays and weekends.
category_day_type = (
    data.groupBy("city", "day_type", "category")
    .agg(count("*").alias("checkins"))
    .orderBy("city", "day_type", col("checkins").desc())
)

outputs = {
    "hourly": hourly,
    "weekday": weekday,
    "monthly": monthly,
    "category_by_hour": category_hour,
    "weekday_vs_weekend": weekday_weekend,
    "weekend_by_hour": weekend_hour,
    "category_by_month": category_month,
    "category_by_day_type": category_day_type,
}
print("Saving temporal analysis outputs...")
for folder, frame in outputs.items():
    frame.write.mode("overwrite").option("header", "true").csv(
        f"{OUTPUT}/{folder}"
    )
    print(f"Saved {folder}: {frame.count()} rows")

print("\nHourly results:")
hourly.show(50, truncate=False)
print("\nWeekday results:")
weekday.show(30, truncate=False)
print("\nWeekday vs weekend results:")
weekday_weekend.show(10, truncate=False)
print("\nWeekend/weekday by hour:")
weekend_hour.show(30, truncate=False)
print("\nTemporal analysis completed.")
print("Output directory:", OUTPUT)
spark.stop()
