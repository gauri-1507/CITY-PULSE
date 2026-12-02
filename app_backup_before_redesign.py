
from pathlib import Path
import glob

import pandas as pd
import streamlit as st
import plotly.express as px


# --------------------------------------------------
# App configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Tourist Behaviour Analytics",
    page_icon="🌍",
    layout="wide"
)

BASE = Path.home() / "bda_project"


# --------------------------------------------------
# Data loading helpers
# --------------------------------------------------

@st.cache_data
def read_spark_output(folder):
    """Read CSV part files written by Spark."""
    files = glob.glob(str(Path(folder) / "part-*.csv"))

    if not files:
        return pd.DataFrame()

    frames = [pd.read_csv(file) for file in files]
    return pd.concat(frames, ignore_index=True)


@st.cache_data
def read_category_counts(path):
    """Read Hadoop MapReduce category\tcount output."""
    if not Path(path).exists():
        return pd.DataFrame(columns=["category", "checkins"])

    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["category", "checkins"]
    )

    df["checkins"] = pd.to_numeric(
        df["checkins"], errors="coerce"
    )

    return df.dropna(subset=["category", "checkins"])


@st.cache_data
def load_all_data():
    data = {
        "nyc_categories": read_category_counts(
            Path.home() / "nyc_category_counts.txt"
        ),
        "tokyo_categories": read_category_counts(
            Path.home() / "tky_category_counts.txt"
        ),
        "hourly": read_spark_output(
            BASE / "temporal_outputs" / "hourly"
        ),
        "weekday": read_spark_output(
            BASE / "temporal_outputs" / "weekday"
        ),
        "monthly": read_spark_output(
            BASE / "temporal_outputs" / "monthly"
        ),
        "category_hour": read_spark_output(
            BASE / "temporal_outputs" / "category_by_hour"
        ),
        "weekend": read_spark_output(
            BASE / "temporal_outputs" / "weekday_vs_weekend"
        ),
        "clusters": pd.read_csv(
            BASE / "spatial_outputs" / "cluster_summary.csv"
        ),
        "noise": pd.read_csv(
            BASE / "spatial_outputs" / "noise_summary.csv"
        ),
        "movements": read_spark_output(
            BASE / "movement_outputs" / "category_transitions"
        )
    }

    return data


try:
    data = load_all_data()
except Exception as error:
    st.error(f"Could not load project outputs: {error}")
    st.info(
        "Check that the Hadoop, temporal, spatial and movement "
        "analysis output files have been generated."
    )
    st.stop()


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.title("🌍 Tourist Behaviour")
st.sidebar.caption("NYC vs Tokyo | Big Data Analytics")

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Category Analysis",
        "Temporal Analysis",
        "Spatial Hotspots",
        "Movement Patterns"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Powered by Hadoop, PySpark, DBSCAN and Streamlit")


# --------------------------------------------------
# Overview
# --------------------------------------------------

if page == "Overview":

    st.title("Tourist Behaviour Analytics")
    st.subheader("A comparative study of NYC and Tokyo")

    st.write(
        "Explore location-based check-in patterns, "
        "venue categories, temporal trends, geographic "
        "clusters and observed category transitions."
    )

    nyc_total = (
        data["nyc_categories"]["checkins"].sum()
        if not data["nyc_categories"].empty else 0
    )

    tokyo_total = (
        data["tokyo_categories"]["checkins"].sum()
        if not data["tokyo_categories"].empty else 0
    )

    total_records = nyc_total + tokyo_total

    c1, c2, c3 = st.columns(3)

    c1.metric("NYC check-ins", f"{int(nyc_total):,}")
    c2.metric("Tokyo check-ins", f"{int(tokyo_total):,}")
    c3.metric("Combined check-ins", f"{int(total_records):,}")

    st.divider()

    st.subheader("Project technology stack")

    st.markdown("""
    - **Hadoop HDFS:** Distributed storage
    - **Hadoop MapReduce:** Venue category frequency analysis
    - **PySpark:** Temporal, venue aggregation and movement analysis
    - **DBSCAN:** Geographic clustering of venues
    - **Pandas:** Result preparation
    - **Plotly + Streamlit:** Interactive dashboard
    """)

    st.info(
        "The dataset contains location-based check-ins. "
        "It does not verify that every user is a tourist."
    )


# --------------------------------------------------
# Category analysis
# --------------------------------------------------

elif page == "Category Analysis":

    st.title("Venue Category Analysis")

    city_choice = st.selectbox(
        "Select city",
        ["Compare both cities", "NYC", "Tokyo"]
    )

    nyc = data["nyc_categories"].copy()
    tokyo = data["tokyo_categories"].copy()

    if city_choice == "Compare both cities":

        comparison = pd.merge(
            nyc,
            tokyo,
            on="category",
            how="outer",
            suffixes=("_NYC", "_Tokyo")
        ).fillna(0)

        comparison["total"] = (
            comparison["checkins_NYC"]
            + comparison["checkins_Tokyo"]
        )

        comparison = comparison.nlargest(20, "total")

        fig = px.bar(
            comparison,
            x="category",
            y=["checkins_NYC", "checkins_Tokyo"],
            barmode="group",
            title="Top venue categories: NYC vs Tokyo"
        )

        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            comparison.sort_values("total", ascending=False),
            use_container_width=True
        )

    else:

        selected = nyc if city_choice == "NYC" else tokyo

        top = selected.nlargest(20, "checkins")

        fig = px.bar(
            top,
            x="checkins",
            y="category",
            orientation="h",
            title=f"Top 20 venue categories in {city_choice}"
        )

        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# Temporal analysis
# --------------------------------------------------

elif page == "Temporal Analysis":

    st.title("Temporal Check-in Analysis")

    city = st.selectbox("Select city", ["NYC", "Tokyo"])

    hourly = data["hourly"]
    weekday = data["weekday"]
    monthly = data["monthly"]

    h = hourly[hourly["city"] == city].copy()
    w = weekday[weekday["city"] == city].copy()
    m = monthly[monthly["city"] == city].copy()

    if not h.empty:

        h["hour"] = h["hour"].astype(int)

        fig = px.line(
            h.sort_values("hour"),
            x="hour",
            y="checkins",
            markers=True,
            title=f"Check-ins by local hour: {city}"
        )

        fig.update_xaxes(dtick=1)
        st.plotly_chart(fig, use_container_width=True)

    if not w.empty:

        fig = px.bar(
            w,
            x="weekday",
            y="checkins",
            title=f"Check-ins by weekday: {city}"
        )

        st.plotly_chart(fig, use_container_width=True)

    if not m.empty:

        m["month_date"] = pd.to_datetime(
            m["year"].astype(str)
            + "-"
            + m["month"].astype(str)
            + "-01"
        )

        fig = px.line(
            m.sort_values("month_date"),
            x="month_date",
            y="checkins",
            markers=True,
            title=f"Monthly check-in trends: {city}"
        )

        st.plotly_chart(fig, use_container_width=True)

    weekend = data["weekend"]
    selected_weekend = weekend[weekend["city"] == city].copy()

    if not selected_weekend.empty:

        selected_weekend["day_type"] = (
            selected_weekend["day_type"]
            .astype(str)
            .map({"true": "Weekend", "false": "Weekday"})
        )

        fig = px.pie(
            selected_weekend,
            names="day_type",
            values="checkins",
            title=f"Weekday vs weekend: {city}"
        )

        st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# Spatial hotspots
# --------------------------------------------------

elif page == "Spatial Hotspots":

    st.title("Spatial Hotspot Analysis")
    st.write("Geographic venue clusters identified using DBSCAN.")

    city = st.selectbox("Select city", ["NYC", "Tokyo"])

    clusters = data["clusters"].copy()
    clusters = clusters[clusters["city"] == city]

    if clusters.empty:

        st.warning("No spatial cluster data found for this city.")

    else:

        st.metric(
            "Detected clusters",
            clusters["cluster"].nunique()
        )

        st.metric(
            "Check-ins in clustered venues",
            f"{int(clusters['total_checkins'].sum()):,}"
        )

        center = (
            {"lat": 40.73, "lon": -73.95}
            if city == "NYC"
            else {"lat": 35.68, "lon": 139.70}
        )

        fig = px.scatter_mapbox(
            clusters,
            lat="avg_latitude",
            lon="avg_longitude",
            size="total_checkins",
            color="total_checkins",
            hover_name="cluster",
            hover_data=[
                "venues",
                "total_checkins",
                "avg_latitude",
                "avg_longitude"
            ],
            center=center,
            zoom=9,
            mapbox_style="open-street-map",
            title=f"DBSCAN venue clusters: {city}"
        )

        fig.update_layout(height=650)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Largest clusters")

        st.dataframe(
            clusters.sort_values(
                "total_checkins", ascending=False
            ).head(20),
            use_container_width=True
        )

        st.subheader("Noise venues")

        noise = data["noise"]
        st.dataframe(
            noise[noise["city"] == city],
            use_container_width=True
        )


# --------------------------------------------------
# Movement patterns
# --------------------------------------------------

elif page == "Movement Patterns":

    st.title("Observed Category Transitions")

    city = st.selectbox("Select city", ["NYC", "Tokyo"])

    movements = data["movements"].copy()
    movements = movements[movements["city"] == city]

    if movements.empty:

        st.warning("No movement transition data found.")

    else:

        movements["transition_count"] = pd.to_numeric(
            movements["transition_count"],
            errors="coerce"
        )

        top = movements.nlargest(20, "transition_count")

        top["transition"] = (
            top["previous_category"]
            + " → "
            + top["next_category"]
        )

        fig = px.bar(
            top.sort_values("transition_count"),
            x="transition_count",
            y="transition",
            orientation="h",
            title=f"Top 20 observed transitions: {city}"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Transition table")

        st.dataframe(
            top[
                [
                    "previous_category",
                    "next_category",
                    "transition_count"
                ]
            ],
            use_container_width=True
        )

        st.caption(
            "Transitions represent consecutive recorded check-ins "
            "for a user, not complete physical travel routes."
        )
