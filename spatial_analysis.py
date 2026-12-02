
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, lit, count, avg, min, max
)
from sklearn.cluster import DBSCAN
import pandas as pd
import numpy as np
import os

spark = (
    SparkSession.builder
    .appName("TouristBehaviour_SpatialDBSCAN")
    .master("local[*]")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

NYC_FILE = "/home/gauri/dataset_TSMC2014_NYC.csv"
TKY_FILE = "/home/gauri/dataset_TSMC2014_TKY.csv"
OUTPUT = "/home/gauri/bda_project/spatial_outputs"

os.makedirs(OUTPUT, exist_ok=True)

def load_city(path, city):
    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "false")
        .csv(path)
    )

    return (
        df.select(
            col("venueId").alias("venue_id"),
            col("venueCategory").alias("category"),
            col("latitude").cast("double").alias("latitude"),
            col("longitude").cast("double").alias("longitude")
        )
        .filter(
            col("latitude").isNotNull()
            & col("longitude").isNotNull()
            & col("venue_id").isNotNull()
        )
        .withColumn("city", lit(city))
    )

print("Loading NYC and Tokyo data...")

nyc = load_city(NYC_FILE, "NYC")
tokyo = load_city(TKY_FILE, "Tokyo")

# Correct city names
from pyspark.sql.functions import lit
nyc = nyc.withColumn("city", lit("NYC"))
tokyo = tokyo.withColumn("city", lit("Tokyo"))

data = nyc.unionByName(tokyo)

# Aggregate check-ins per venue
venues = (
    data.groupBy(
        "city", "venue_id", "category", "latitude", "longitude"
    )
    .agg(count("*").alias("checkins"))
    .filter(
        (col("latitude") >= -90)
        & (col("latitude") <= 90)
        & (col("longitude") >= -180)
        & (col("longitude") <= 180)
    )
)

print("Aggregating venues with PySpark...")
print("Venue records:", venues.count())

# Collect aggregated venue points for DBSCAN
pdf = venues.toPandas()

# DBSCAN uses coordinates in radians with haversine distance
earth_radius_km = 6371.0088
eps_km = 0.5
eps_radians = eps_km / earth_radius_km

results = []

for city in ["NYC", "Tokyo"]:
    city_df = pdf[pdf["city"] == city].copy()

    coords = np.radians(
        city_df[["latitude", "longitude"]].to_numpy()
    )

    model = DBSCAN(
        eps=eps_radians,
        min_samples=5,
        metric="haversine",
        algorithm="ball_tree"
    )

    city_df["cluster"] = model.fit_predict(coords)

    results.append(city_df)

clustered = pd.concat(results, ignore_index=True)

# Save venue-level cluster labels
clustered.to_csv(
    f"{OUTPUT}/venue_clusters.csv",
    index=False
)

# Cluster summary, excluding noise label -1
cluster_summary = (
    clustered[clustered["cluster"] != -1]
    .groupby(["city", "cluster"])
    .agg(
        venues=("venue_id", "count"),
        total_checkins=("checkins", "sum"),
        avg_latitude=("latitude", "mean"),
        avg_longitude=("longitude", "mean")
    )
    .reset_index()
    .sort_values(["city", "total_checkins"], ascending=[True, False])
)

cluster_summary.to_csv(
    f"{OUTPUT}/cluster_summary.csv",
    index=False
)

# Noise points summary
noise_summary = (
    clustered.assign(is_noise=clustered["cluster"] == -1)
    .groupby("city")
    .agg(
        total_venues=("venue_id", "count"),
        noise_venues=("is_noise", "sum")
    )
    .reset_index()
)

noise_summary["noise_percent"] = (
    noise_summary["noise_venues"]
    / noise_summary["total_venues"] * 100
)

noise_summary.to_csv(
    f"{OUTPUT}/noise_summary.csv",
    index=False
)

print("\nTop spatial clusters:")
print(cluster_summary.groupby("city").head(10).to_string(index=False))

print("\nNoise summary:")
print(noise_summary.to_string(index=False))

print("\nDBSCAN spatial analysis completed.")
print("Output:", OUTPUT)

spark.stop()
