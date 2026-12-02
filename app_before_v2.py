
from pathlib import Path
import glob

import pandas as pd
import streamlit as st
import plotly.express as px
from datetime import date, timedelta


# --------------------------------------------------
# App configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Tourist Behaviour Analytics",
    layout="wide"
)

BASE = Path.home() / "bda_project"

# --------------------------------------------------
# Clean dashboard styling
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background: #f3f5f7;
        color: #243447;
    }
    .block-container {
        max-width: 1400px;
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
    }
    [data-testid="stSidebar"] {
        background: #173b5b;
        border-right: 1px solid #d9e1e8;
    }
    [data-testid="stSidebar"] * {
        color: #f5f7fa;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.22);
    }
    h1, h2, h3 {
        color: #20364b;
        font-weight: 600;
        letter-spacing: 0;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e1e7ed;
        border-radius: 4px;
        padding: 16px 18px;
        box-shadow: 0 2px 6px rgba(25, 45, 65, 0.08);
    }
    [data-testid="stPlotlyChart"],
    [data-testid="stDataFrame"] {
        background: #ffffff;
        border: 1px solid #e1e7ed;
        border-radius: 4px;
        padding: 8px;
    }
    div[data-testid="stAlert"] {
        border-radius: 4px;
    }
    .stButton button,
    .stDownloadButton button {
        border-radius: 4px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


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

st.sidebar.title("Tourist Behaviour")
st.sidebar.caption("NYC vs Tokyo | Big Data Analytics")

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Category Analysis",
        "Temporal Analysis",
        "Spatial Hotspots",
        "Movement Patterns",
        "Trip Planner"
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


# --------------------------------------------------
# Trip planner
# --------------------------------------------------

elif page == "Trip Planner":

    st.title("Trip Planner")
    st.write(
        "Build a simple day-wise plan using historical check-in patterns "
        "for the selected city and the venue categories you want to explore."
    )

    city = st.selectbox("City", ["NYC", "Tokyo"], key="planner_city")

    left, right = st.columns(2)
    with left:
        start_date = st.date_input(
            "Start date",
            value=date.today(),
            key="planner_start"
        )
    with right:
        end_date = st.date_input(
            "End date",
            value=date.today() + timedelta(days=2),
            key="planner_end"
        )

    pace_choice = st.selectbox(
        "Daily pace",
        ["Relaxed (3 stops)", "Balanced (4 stops)", "Full day (5 stops)"],
        index=1
    )

    city_key = "nyc_categories" if city == "NYC" else "tokyo_categories"
    city_categories = data[city_key].copy()
    category_hour = data["category_hour"].copy()

    if start_date > end_date:
        st.error("The end date must be on or after the start date.")
        st.stop()

    if (end_date - start_date).days > 13:
        st.warning("Please choose a trip of 14 days or less for this planner.")
        st.stop()

    if category_hour.empty:
        st.warning("Hourly category data is missing. Please regenerate the temporal analysis.")
        st.stop()

    category_hour = category_hour[category_hour["city"] == city].copy()
    category_hour["hour"] = pd.to_numeric(category_hour["hour"], errors="coerce")
    category_hour["checkins"] = pd.to_numeric(
        category_hour["checkins"], errors="coerce"
    )
    category_hour = category_hour.dropna(subset=["hour", "checkins", "category"])

    excluded_categories = {
        "Home (private)",
        "Residential Building (Apartment / Condo)",
        "Office"
    }

    if city_categories.empty:
        available_categories = sorted(category_hour["category"].dropna().unique().tolist())
    else:
        city_categories["checkins"] = pd.to_numeric(
            city_categories["checkins"], errors="coerce"
        )
        available_categories = (
            city_categories
            .sort_values("checkins", ascending=False)["category"]
            .dropna()
            .astype(str)
            .tolist()
        )

    available_categories = [
        category for category in available_categories
        if category not in excluded_categories
    ]

    default_interests = available_categories[:6]
    interests = st.multiselect(
        "What would you like to explore?",
        options=available_categories,
        default=default_interests
    )

    if not interests:
        st.info("Select at least one category to build your itinerary.")
        st.stop()

    pace_count = {
        "Relaxed (3 stops)": 3,
        "Balanced (4 stops)": 4,
        "Full day (5 stops)": 5
    }[pace_choice]

    time_blocks = [
        ("Morning", "09:00–11:00", 9, 11),
        ("Lunch", "12:00–14:00", 12, 14),
        ("Afternoon", "15:00–17:00", 15, 17),
        ("Evening", "18:00–20:00", 18, 20),
        ("Late evening", "20:00–22:00", 20, 22)
    ][:pace_count]

    itinerary_rows = []
    current_day = start_date

    while current_day <= end_date:
        used_categories = set()

        for block_name, time_label, start_hour, end_hour in time_blocks:
            block_data = category_hour[
                (category_hour["hour"] >= start_hour)
                & (category_hour["hour"] <= end_hour)
                & (category_hour["category"].isin(interests))
            ]

            ranked = (
                block_data.groupby("category", as_index=False)["checkins"]
                .sum()
                .sort_values("checkins", ascending=False)
            )

            ranked = ranked[~ranked["category"].isin(used_categories)]

            if ranked.empty:
                ranked = (
                    block_data.groupby("category", as_index=False)["checkins"]
                    .sum()
                    .sort_values("checkins", ascending=False)
                )

            if ranked.empty:
                suggestion = "No matching category data for this time"
                historical_count = 0
            else:
                suggestion = str(ranked.iloc[0]["category"])
                historical_count = int(ranked.iloc[0]["checkins"])
                used_categories.add(suggestion)

            itinerary_rows.append({
                "Date": current_day.strftime("%a, %d %b %Y"),
                "Time": time_label,
                "Plan": f"Explore {suggestion}",
                "Category": suggestion,
                "Historical check-ins in time block": historical_count
            })

        current_day += timedelta(days=1)

    itinerary = pd.DataFrame(itinerary_rows)

    st.subheader("Your itinerary")
    st.caption(
        "Suggestions are based on recorded check-in frequency by category and hour. "
        "They are historical patterns, not live opening hours or confirmed bookings."
    )
    st.dataframe(
        itinerary[["Date", "Time", "Plan"]],
        use_container_width=True,
        hide_index=True
    )

    csv_data = itinerary.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download itinerary (CSV)",
        data=csv_data,
        file_name=f"{city.lower()}_itinerary.csv",
        mime="text/csv"
    )

    st.subheader("Popular areas")
    st.write(
        "These are DBSCAN cluster centres from your spatial analysis. "
        "They indicate areas with recorded venue activity, not named attractions."
    )

    clusters = data["clusters"].copy()
    clusters = clusters[clusters["city"] == city]

    if not clusters.empty and {
        "avg_latitude", "avg_longitude", "total_checkins"
    }.issubset(clusters.columns):
        clusters["total_checkins"] = pd.to_numeric(
            clusters["total_checkins"], errors="coerce"
        )
        clusters = clusters.dropna(
            subset=["avg_latitude", "avg_longitude", "total_checkins"]
        ).nlargest(15, "total_checkins")

        if not clusters.empty:
            center = (
                {"lat": 40.73, "lon": -73.95}
                if city == "NYC"
                else {"lat": 35.68, "lon": 139.70}
            )

            map_fig = px.scatter_mapbox(
                clusters,
                lat="avg_latitude",
                lon="avg_longitude",
                size="total_checkins",
                hover_name="cluster" if "cluster" in clusters.columns else None,
                hover_data=["total_checkins"],
                center=center,
                zoom=9,
                mapbox_style="open-street-map"
            )
            map_fig.update_layout(
                height=460,
                margin={"l": 0, "r": 0, "t": 10, "b": 0}
            )
            st.plotly_chart(map_fig, use_container_width=True)

            display_columns = [
                column for column in
                ["cluster", "venues", "total_checkins", "avg_latitude", "avg_longitude"]
                if column in clusters.columns
            ]
            st.dataframe(
                clusters[display_columns],
                use_container_width=True,
                hide_index=True
            )
    else:
        st.info("Cluster coordinates are not available for this city.")

