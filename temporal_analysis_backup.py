from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, lit, to_timestamp, unix_timestamp, timestamp_seconds,
    regexp_replace, hour, dayofweek, date_format, month, year, count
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
            regexp_replace(
                col("utcTimestamp"),
                r"^[A-Za-z]{3} ",
                ""
            ),
            "MMM dd HH:mm:ss Z yyyy"
        ).alias("utc_timestamp")
    )

    # Convert UTC timestamp to local time using each record's offset.
    df = df.withColumn(
        "local_timestamp",
        timestamp_seconds(
            unix_timestamp("utc_timestamp")
            + col("timezone_offset") * 60
        )
    )

    return df.withColumn("city", lit(city))

print("Loading NYC and Tokyo datasets...")

nyc = load_city(NYC_FILE, "NYC")
tokyo = load_city(TKY_FILE, "Tokyo")

data = nyc.unionByName(tokyo)

# Remove records with invalid timestamps or offsets.
data = data.filter(
    col("utc_timestamp").isNotNull()
    & col("timezone_offset").isNotNull()
)

print("Total valid records:", data.count())

# 1. Check-ins by local hour
hourly = (
    data.groupBy("city", hour("local_timestamp").alias("hour"))
    .agg(count("*").alias("checkins"))
    .orderBy("city", "hour")
)

# 2. Check-ins by weekday
weekday = (
    data.groupBy(
        "city",
        dayofweek("local_timestamp").alias("weekday_number"),
        date_format("local_timestamp", "EEEE").alias("weekday")
    )
    .agg(count("*").alias("checkins"))
    .orderBy("city", "weekday_number")
)

# 3. Monthly trends
monthly = (
    data.groupBy(
        "city",
        year("local_timestamp").alias("year"),
        month("local_timestamp").alias("month")
    )
    .agg(count("*").alias("checkins"))
    .orderBy("city", "year", "month")
)

# 4. Most popular categories by local hour
category_hour = (
    data.groupBy(
        "city",
        hour("local_timestamp").alias("hour"),
        "category"
    )
    .agg(count("*").alias("checkins"))
    .orderBy("city", "hour", col("checkins").desc())
)

# 5. Weekday vs weekend
weekend = (
    data.withColumn(
        "weekday_number",
        dayofweek("local_timestamp")
    )
    .withColumn(
        "day_type",
        col("weekday_number").isin([1, 7])
    )
    .groupBy("city", "day_type")
    .agg(count("*").alias("checkins"))
    .orderBy("city", "day_type")
)

print("Saving temporal analysis outputs...")

hourly.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/hourly"
)

weekday.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/weekday"
)

monthly.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/monthly"
)

category_hour.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/category_by_hour"
)

weekend.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/weekday_vs_weekend"
)

print("\nNYC and Tokyo hourly check-in results:")
hourly.show(50, truncate=False)

print("\nWeekday results:")
weekday.show(30, truncate=False)

print("\nWeekday vs weekend results:")
weekend.show(10, truncate=False)

print("\nTemporal analysis completed.")
print("Output directory:", OUTPUT)

spark.stop()
