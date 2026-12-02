from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, lit, to_timestamp, unix_timestamp, timestamp_seconds,
    regexp_replace, hour, dayofweek, date_format, month, year,
    to_date, count, countDistinct, when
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
data = load_city(NYC_FILE, "NYC").unionByName(load_city(TKY_FILE, "Tokyo"))

data = (
    data.filter(
        col("utc_timestamp").isNotNull()
        & col("timezone_offset").isNotNull()
        & col("local_timestamp").isNotNull()
    )
    .withColumn("local_date", to_date("local_timestamp"))
    .withColumn("hour", hour("local_timestamp"))
    .withColumn("weekday_number", dayofweek("local_timestamp"))
    .withColumn("weekday", date_format("local_timestamp", "EEEE"))
    .withColumn(
        "day_type",
        when(col("weekday_number").isin([1, 7]), "Weekend").otherwise("Weekday")
    )
    .withColumn("year", year("local_timestamp"))
    .withColumn("month", month("local_timestamp"))
)

print("Valid check-ins:", data.count())

# Count distinct recorded dates. These denominators make comparisons fairer
# when the dataset contains unequal numbers of weekdays and weekend days.
city_dates = data.select("city", "local_date").distinct()
city_date_counts = city_dates.groupBy("city").agg(
    count("*").alias("recorded_days")
)

weekday_dates = (
    data.select("city", "local_date", "weekday_number", "weekday")
    .distinct()
)
weekday_date_counts = weekday_dates.groupBy(
    "city", "weekday_number", "weekday"
).agg(count("*").alias("recorded_days"))

daytype_dates = (
    data.select("city", "local_date", "day_type")
    .distinct()
)
daytype_date_counts = daytype_dates.groupBy(
    "city", "day_type"
).agg(count("*").alias("recorded_days"))

month_dates = (
    data.select("city", "year", "month", "local_date")
    .distinct()
)
month_date_counts = month_dates.groupBy(
    "city", "year", "month"
).agg(count("*").alias("recorded_days"))

# Existing output: raw hourly totals.
hourly = data.groupBy("city", "hour").agg(count("*").alias("checkins"))
hourly.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/hourly"
)

# NEW: average recorded check-ins per observed date at each hour.
hourly_average = (
    data.groupBy("city", "hour")
    .agg(count("*").alias("checkins"))
    .join(city_date_counts, "city")
    .withColumn(
        "avg_checkins_per_day",
        col("checkins") / col("recorded_days")
    )
    .orderBy("city", "hour")
)
hourly_average.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/hourly_average"
)

# Existing weekday totals, plus fair average per recorded occurrence of that weekday.
weekday = data.groupBy(
    "city", "weekday_number", "weekday"
).agg(count("*").alias("checkins"))

weekday_average = (
    weekday.join(weekday_date_counts, ["city", "weekday_number", "weekday"])
    .withColumn(
        "avg_checkins_per_day",
        col("checkins") / col("recorded_days")
    )
    .orderBy("city", "weekday_number")
)
weekday_average.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/weekday_average"
)
weekday.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/weekday"
)

# Monthly totals and average check-ins per recorded date in each month.
monthly = data.groupBy("city", "year", "month").agg(
    count("*").alias("checkins")
)
monthly_average = (
    monthly.join(month_date_counts, ["city", "year", "month"])
    .withColumn(
        "avg_checkins_per_day",
        col("checkins") / col("recorded_days")
    )
    .orderBy("city", "year", "month")
)
monthly.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/monthly"
)
monthly_average.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/monthly_average"
)

# Category share by hour: each city's category mix within that hour sums to 100%.
category_hour = data.groupBy("city", "hour", "category").agg(
    count("*").alias("checkins")
)
hour_totals = category_hour.groupBy("city", "hour").agg(
    count("*").alias("category_rows")
)
# Use sum of category check-ins for the hour as the denominator.
from pyspark.sql.functions import sum as spark_sum
hour_totals = category_hour.groupBy("city", "hour").agg(
    spark_sum("checkins").alias("hour_checkins")
)
category_hour_share = (
    category_hour.join(hour_totals, ["city", "hour"])
    .withColumn(
        "share_percent",
        col("checkins") / col("hour_checkins") * 100
    )
)
category_hour.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/category_by_hour"
)
category_hour_share.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/category_by_hour_share"
)

# Weekday vs weekend totals and per-recorded-day averages.
daytype = data.groupBy("city", "day_type").agg(
    count("*").alias("checkins")
)
daytype_average = (
    daytype.join(daytype_date_counts, ["city", "day_type"])
    .withColumn(
        "avg_checkins_per_day",
        col("checkins") / col("recorded_days")
    )
)
daytype.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/weekday_vs_weekend"
)
daytype_average.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/weekday_vs_weekend_average"
)

# NEW: Hourly activity split by weekday/weekend, normalized by number of
# recorded dates in each day type (includes zero-check-in hours per date).
daytype_hour = data.groupBy("city", "day_type", "hour").agg(
    count("*").alias("checkins")
)
daytype_hour_average = (
    daytype_hour.join(daytype_date_counts, ["city", "day_type"])
    .withColumn(
        "avg_checkins_per_day_at_hour",
        col("checkins") / col("recorded_days")
    )
    .orderBy("city", "day_type", "hour")
)
daytype_hour.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/weekend_by_hour"
)
daytype_hour_average.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/weekend_by_hour_average"
)

# NEW: Category distribution on weekday/weekend, with within-city/day-type share.
category_daytype = data.groupBy("city", "day_type", "category").agg(
    count("*").alias("checkins")
)
category_daytype_totals = category_daytype.groupBy(
    "city", "day_type"
).agg(spark_sum("checkins").alias("daytype_checkins"))
category_daytype_share = (
    category_daytype.join(category_daytype_totals, ["city", "day_type"])
    .withColumn(
        "share_percent",
        col("checkins") / col("daytype_checkins") * 100
    )
)
category_daytype.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/category_by_day_type"
)
category_daytype_share.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/category_by_day_type_share"
)

# NEW: Category distribution by month/year, with within-month share.
category_month = data.groupBy(
    "city", "year", "month", "category"
).agg(count("*").alias("checkins"))
category_month_totals = category_month.groupBy(
    "city", "year", "month"
).agg(spark_sum("checkins").alias("month_checkins"))
category_month_share = (
    category_month.join(category_month_totals, ["city", "year", "month"])
    .withColumn(
        "share_percent",
        col("checkins") / col("month_checkins") * 100
    )
)
category_month.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/category_by_month"
)
category_month_share.write.mode("overwrite").option("header", "true").csv(
    f"{OUTPUT}/category_by_month_share"
)

print("Temporal analysis completed. New normalized outputs:")
for folder in [
    "hourly_average",
    "weekday_average",
    "monthly_average",
    "weekday_vs_weekend_average",
    "weekend_by_hour_average",
    "category_by_hour_share",
    "category_by_day_type_share",
    "category_by_month_share",
]:
    print(f"  {OUTPUT}/{folder}")

spark.stop()
