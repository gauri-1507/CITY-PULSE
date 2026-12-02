from pathlib import Path
import glob
from datetime import date, timedelta

import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Tourist Behaviour Analytics", layout="wide")

BASE = Path.home() / "bda_project"

# --------------------------------------------------
# Styling: restrained dashboard, no decorative effects
# --------------------------------------------------
st.markdown("""
<style>
:root { --navy:#173b5b; --cyan:#00a9c7; --ink:#263746; --muted:#657586; --line:#dfe5eb; --paper:#ffffff; }
.stApp { background:#f3f5f7; color:var(--ink); }
.block-container { max-width:1240px; padding-top:1.25rem; padding-bottom:2rem; }
[data-testid="stSidebar"] { background:var(--navy); border-right:1px solid #d5dde5; }
[data-testid="stSidebar"] * { color:#f5f7fa; }
[data-testid="stSidebar"] hr { border-color:rgba(255,255,255,.2); }
[data-testid="stSidebar"] [data-testid="stRadio"] label { font-size:.92rem; }
h1 { color:#20364b; font-size:2rem !important; font-weight:650 !important; margin-bottom:.35rem !important; }
h2 { color:#20364b; font-size:1.35rem !important; font-weight:600 !important; }
h3 { color:#20364b; font-size:1.08rem !important; font-weight:600 !important; }
p, label, .stCaption { color:#34495b; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:3px; padding:13px 16px; box-shadow:0 1px 3px rgba(25,45,65,.06); }
[data-testid="stMetricLabel"] { color:#647586 !important; font-size:.85rem !important; }
[data-testid="stMetricValue"] { color:#20364b !important; font-size:1.75rem !important; }
[data-testid="stPlotlyChart"] { background:#fff; border:1px solid var(--line); border-radius:3px; padding:6px; }
[data-testid="stDataFrame"] { background:#fff; border:1px solid var(--line); border-radius:3px; }
.stButton button, .stDownloadButton button { border-radius:3px; font-weight:500; }
[data-testid="stSelectbox"], [data-testid="stMultiSelect"], [data-testid="stDateInput"] { max-width:100%; }
</style>
""", unsafe_allow_html=True)

PLOT_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Arial, sans-serif", color="#34495b", size=12),
    paper_bgcolor="#ffffff",
    plot_bgcolor="#ffffff",
    margin=dict(l=18, r=18, t=55, b=35),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)


def polish(fig, height=360):
    fig.update_layout(**PLOT_LAYOUT, height=height)
    fig.update_xaxes(showgrid=True, gridcolor="#e8edf2", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#e8edf2", zeroline=False)
    return fig


@st.cache_data
def read_spark_output(folder):
    files = glob.glob(str(Path(folder) / "part-*.csv"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(file) for file in files], ignore_index=True)


@st.cache_data
def read_category_counts(path):
    if not Path(path).exists():
        return pd.DataFrame(columns=["category", "checkins"])
    df = pd.read_csv(path, sep="\t", header=None, names=["category", "checkins"])
    df["checkins"] = pd.to_numeric(df["checkins"], errors="coerce")
    return df.dropna(subset=["category", "checkins"])


@st.cache_data
def load_all_data():
    return {
        "nyc_categories": read_category_counts(Path.home() / "nyc_category_counts.txt"),
        "tokyo_categories": read_category_counts(Path.home() / "tky_category_counts.txt"),
        "hourly": read_spark_output(BASE / "temporal_outputs" / "hourly"),
        "weekday": read_spark_output(BASE / "temporal_outputs" / "weekday"),
        "monthly": read_spark_output(BASE / "temporal_outputs" / "monthly"),
        "category_hour": read_spark_output(BASE / "temporal_outputs" / "category_by_hour"),
        "weekend": read_spark_output(BASE / "temporal_outputs" / "weekday_vs_weekend"),
        "clusters": pd.read_csv(BASE / "spatial_outputs" / "cluster_summary.csv"),
        "noise": pd.read_csv(BASE / "spatial_outputs" / "noise_summary.csv"),
        "movements": read_spark_output(BASE / "movement_outputs" / "category_transitions"),
    }


try:
    data = load_all_data()
except Exception as error:
    st.error(f"Could not load project outputs: {error}")
    st.info("Check that Hadoop, temporal, spatial and movement output files have been generated.")
    st.stop()


def city_counts(city):
    key = "nyc_categories" if city == "NYC" else "tokyo_categories"
    frame = data[key].copy()
    if not frame.empty:
        frame["checkins"] = pd.to_numeric(frame["checkins"], errors="coerce").fillna(0)
    return frame


def share_frame(frame, value_col="checkins"):
    frame = frame.copy()
    total = frame[value_col].sum()
    frame["share_pct"] = (frame[value_col] / total * 100) if total else 0
    return frame


def city_center(city):
    return {"NYC": (40.73, -73.95), "Tokyo": (35.68, 139.70)}[city]


def cluster_geo_chart(clusters, city, title):
    """Geographic projection using scatter_geo; avoids Plotly Express mapbox API dependency."""
    frame = clusters.copy()
    for col in ["avg_latitude", "avg_longitude", "total_checkins"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["avg_latitude", "avg_longitude", "total_checkins"])
    if frame.empty:
        return None
    frame = frame.nlargest(250, "total_checkins")
    center_lat, center_lon = city_center(city)
    hover = [c for c in ["cluster", "venues", "total_checkins"] if c in frame.columns]
    fig = px.scatter_geo(
        frame, lat="avg_latitude", lon="avg_longitude",
        size="total_checkins", color="total_checkins",
        hover_data=hover, title=title,
        projection="mercator", size_max=18,
        color_continuous_scale="Blues"
    )
    fig.update_geos(
        center=dict(lat=center_lat, lon=center_lon),
        projection_scale=7,
        showcountries=True, countrycolor="#cbd5df",
        showland=True, landcolor="#f4f6f8",
        showocean=True, oceancolor="#eaf2f7",
        showcoastlines=True, coastlinecolor="#cbd5df",
        lataxis_range=[center_lat - 0.22, center_lat + 0.22],
        lonaxis_range=[center_lon - 0.28, center_lon + 0.28],
    )
    return polish(fig, 500)


# --------------------------------------------------
# Sidebar navigation
# --------------------------------------------------
st.sidebar.title("Tourist Behaviour")
st.sidebar.caption("NYC vs Tokyo  |  Big Data Analytics")
st.sidebar.divider()
page = st.sidebar.radio(
    "Pages",
    ["Overview", "Category Analysis", "Temporal Analysis", "Spatial Hotspots", "Movement Patterns", "Trip Planner"],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.caption("Hadoop  ·  PySpark  ·  DBSCAN  ·  Streamlit")


# --------------------------------------------------
# Overview
# --------------------------------------------------
if page == "Overview":
    st.title("Tourist Behaviour Analytics")
    st.caption("A comparative analysis of location-based check-ins in New York City and Tokyo.")

    nyc = city_counts("NYC")
    tokyo = city_counts("Tokyo")
    nyc_total = int(nyc["checkins"].sum()) if not nyc.empty else 0
    tokyo_total = int(tokyo["checkins"].sum()) if not tokyo.empty else 0
    cluster_df = data["clusters"].copy()
    nyc_cluster = cluster_df[cluster_df["city"] == "NYC"] if "city" in cluster_df else pd.DataFrame()
    tokyo_cluster = cluster_df[cluster_df["city"] == "Tokyo"] if "city" in cluster_df else pd.DataFrame()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("NYC check-ins", f"{nyc_total:,}")
    m2.metric("Tokyo check-ins", f"{tokyo_total:,}")
    m3.metric("NYC clusters", f"{nyc_cluster['cluster'].nunique():,}" if "cluster" in nyc_cluster else "—")
    m4.metric("Tokyo clusters", f"{tokyo_cluster['cluster'].nunique():,}" if "cluster" in tokyo_cluster else "—")

    st.markdown("### Check-in distribution by category")
    st.caption("Each city is shown as a percentage of its own recorded check-ins. This avoids comparing raw totals from differently sized datasets.")
    combined = []
    for city, frame in [("NYC", nyc), ("Tokyo", tokyo)]:
        if not frame.empty:
            temp = share_frame(frame)
            temp["city"] = city
            combined.append(temp)
    if combined:
        plot_data = pd.concat(combined, ignore_index=True)
        top_cats = plot_data.groupby("category")["share_pct"].sum().nlargest(12).index
        plot_data = plot_data[plot_data["category"].isin(top_cats)]
        fig = px.bar(plot_data, x="share_pct", y="category", color="city", barmode="group", orientation="h",
                     labels={"share_pct":"Share of city check-ins (%)", "category":"Venue category", "city":"City"})
        fig.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(polish(fig, 420), use_container_width=True)
    else:
        st.info("Category count files are missing.")

    left, right = st.columns(2)
    with left:
        st.markdown("### Check-ins by hour")
        hourly = data["hourly"].copy()
        if not hourly.empty and {"city", "hour", "checkins"}.issubset(hourly.columns):
            hourly["checkins"] = pd.to_numeric(hourly["checkins"], errors="coerce").fillna(0)
            hourly["share_pct"] = hourly.groupby("city")["checkins"].transform(lambda s: s / s.sum() * 100 if s.sum() else 0)
            fig = px.line(hourly, x="hour", y="share_pct", color="city", markers=True,
                          labels={"hour":"Local hour", "share_pct":"Share of check-ins (%)", "city":"City"})
            fig.update_xaxes(dtick=2)
            st.plotly_chart(polish(fig, 330), use_container_width=True)
        else:
            st.info("Hourly data is unavailable.")
    with right:
        st.markdown("### Most frequent recorded transitions")
        moves = data["movements"].copy()
        if not moves.empty and {"previous_category", "next_category", "transition_count"}.issubset(moves.columns):
            moves["transition_count"] = pd.to_numeric(moves["transition_count"], errors="coerce").fillna(0)
            moves = moves.groupby(["city", "previous_category", "next_category"], as_index=False)["transition_count"].sum()
            moves["transition"] = moves["previous_category"].astype(str) + " → " + moves["next_category"].astype(str)
            moves["city_transition"] = moves["city"].astype(str) + " | " + moves["transition"]
            top_moves = moves.nlargest(10, "transition_count").sort_values("transition_count")
            fig = px.bar(top_moves, x="transition_count", y="city_transition", orientation="h",
                         labels={"transition_count":"Recorded transitions", "city_transition":"City | category sequence"})
            st.plotly_chart(polish(fig, 330), use_container_width=True)
        else:
            st.info("Movement data is unavailable.")
    st.caption("The dataset records check-ins; it does not confirm that every user is a tourist or that a transition is a complete travel route.")


# --------------------------------------------------
# Category analysis
# --------------------------------------------------
elif page == "Category Analysis":
    st.title("Venue Category Analysis")
    st.caption("Compare category mix, rather than raw totals alone.")
    city_choice = st.selectbox("City", ["Compare both cities", "NYC", "Tokyo"])
    frames = []
    cities = ["NYC", "Tokyo"] if city_choice == "Compare both cities" else [city_choice]
    for city in cities:
        frame = city_counts(city)
        if not frame.empty:
            frame = share_frame(frame)
            frame["city"] = city
            frames.append(frame)
    if not frames:
        st.warning("Category count files were not found.")
    else:
        comparison = pd.concat(frames, ignore_index=True)
        top_categories = comparison.groupby("category")["share_pct"].sum().nlargest(15).index
        chart_data = comparison[comparison["category"].isin(top_categories)]
        fig = px.bar(chart_data, x="share_pct", y="category", color="city", barmode="group", orientation="h",
                     labels={"share_pct":"Share of city check-ins (%)", "category":"Venue category", "city":"City"},
                     title="Top categories by within-city share")
        fig.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(polish(fig, 520), use_container_width=True)
        st.info("A percentage compares category mix within each city. Raw check-in counts are shown in the table for context.")
        table = comparison.pivot_table(index="category", columns="city", values=["checkins", "share_pct"], aggfunc="sum", fill_value=0)
        table.columns = [f"{metric}_{city}" for metric, city in table.columns]
        table = table.reset_index()
        st.dataframe(table.sort_values(table.columns[1], ascending=False), use_container_width=True, hide_index=True)


# --------------------------------------------------
# Temporal analysis
# --------------------------------------------------
elif page == "Temporal Analysis":
    st.title("Temporal Check-in Analysis")
    city = st.selectbox("City", ["NYC", "Tokyo"])
    hourly = data["hourly"].copy()
    weekday = data["weekday"].copy()
    monthly = data["monthly"].copy()

    h = hourly[hourly["city"] == city].copy() if not hourly.empty and "city" in hourly else pd.DataFrame()
    w = weekday[weekday["city"] == city].copy() if not weekday.empty and "city" in weekday else pd.DataFrame()
    m = monthly[monthly["city"] == city].copy() if not monthly.empty and "city" in monthly else pd.DataFrame()

    if not h.empty and {"hour", "checkins"}.issubset(h.columns):
        h["hour"] = pd.to_numeric(h["hour"], errors="coerce")
        h["checkins"] = pd.to_numeric(h["checkins"], errors="coerce").fillna(0)
        total = h["checkins"].sum()
        h["share_pct"] = h["checkins"] / total * 100 if total else 0
        fig = px.line(h.sort_values("hour"), x="hour", y="share_pct", markers=True,
                      labels={"hour":"Local hour (0–23)", "share_pct":"Share of city check-ins (%)"},
                      title=f"When check-ins occur in {city}")
        fig.update_xaxes(dtick=1)
        st.plotly_chart(polish(fig, 360), use_container_width=True)
        st.caption("Each point is the share of this city's recorded check-ins at that local hour.")

    left, right = st.columns(2)
    with left:
        if not w.empty and {"weekday", "checkins"}.issubset(w.columns):
            w["checkins"] = pd.to_numeric(w["checkins"], errors="coerce").fillna(0)
            total = w["checkins"].sum()
            w["share_pct"] = w["checkins"] / total * 100 if total else 0
            order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            w["weekday"] = pd.Categorical(w["weekday"], categories=order, ordered=True)
            w = w.sort_values("weekday")
            fig = px.bar(w, x="weekday", y="share_pct", labels={"weekday":"Day of week", "share_pct":"Share (%)"},
                         title="Distribution by day of week")
            st.plotly_chart(polish(fig, 340), use_container_width=True)
    with right:
        if not m.empty and {"year", "month", "checkins"}.issubset(m.columns):
            m["checkins"] = pd.to_numeric(m["checkins"], errors="coerce").fillna(0)
            m["month_date"] = pd.to_datetime(m["year"].astype(str) + "-" + m["month"].astype(str) + "-01", errors="coerce")
            total = m["checkins"].sum()
            m["share_pct"] = m["checkins"] / total * 100 if total else 0
            fig = px.line(m.sort_values("month_date"), x="month_date", y="share_pct", markers=True,
                          labels={"month_date":"Month", "share_pct":"Share of check-ins (%)"},
                          title="Distribution by month")
            st.plotly_chart(polish(fig, 340), use_container_width=True)

    weekend = data["weekend"].copy()
    selected = weekend[weekend["city"] == city].copy() if not weekend.empty and "city" in weekend else pd.DataFrame()
    if not selected.empty and {"day_type", "checkins"}.issubset(selected.columns):
        selected["checkins"] = pd.to_numeric(selected["checkins"], errors="coerce").fillna(0)
        selected["day_type"] = selected["day_type"].astype(str).str.lower().map({"true":"Weekend", "false":"Weekday"}).fillna(selected["day_type"].astype(str))
        total = selected["checkins"].sum()
        selected["share_pct"] = selected["checkins"] / total * 100 if total else 0
        fig = px.bar(selected, x="day_type", y="share_pct", labels={"day_type":"Day type", "share_pct":"Share (%)"},
                     title="Weekday compared with weekend")
        st.plotly_chart(polish(fig, 300), use_container_width=True)


# --------------------------------------------------
# Spatial analysis
# --------------------------------------------------
elif page == "Spatial Hotspots":
    st.title("Spatial Hotspot Analysis")
    st.caption("DBSCAN clusters show groups of nearby venues with recorded activity.")
    city = st.selectbox("City", ["NYC", "Tokyo"])
    clusters = data["clusters"].copy()
    clusters = clusters[clusters["city"] == city] if "city" in clusters else pd.DataFrame()
    if clusters.empty:
        st.warning("No spatial cluster data found for this city.")
    else:
        total_checkins = pd.to_numeric(clusters.get("total_checkins", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()
        cluster_count = clusters["cluster"].nunique() if "cluster" in clusters else len(clusters)
        c1, c2 = st.columns(2)
        c1.metric("Detected clusters", f"{cluster_count:,}")
        c2.metric("Check-ins in clustered venues", f"{int(total_checkins):,}")
        fig = cluster_geo_chart(clusters, city, f"Cluster centres in {city}")
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Geographic projection of cluster centres. Marker size represents recorded check-ins; this is not a street-level navigation map.")
        st.markdown("### Largest clusters")
        display_cols = [c for c in ["cluster", "venues", "total_checkins", "avg_latitude", "avg_longitude"] if c in clusters.columns]
        st.dataframe(clusters.sort_values("total_checkins", ascending=False)[display_cols].head(20), use_container_width=True, hide_index=True)
        noise = data["noise"].copy()
        if not noise.empty and "city" in noise:
            st.markdown("### Noise venues")
            st.caption("Points DBSCAN did not assign to a dense cluster.")
            st.dataframe(noise[noise["city"] == city], use_container_width=True, hide_index=True)


# --------------------------------------------------
# Movement patterns
# --------------------------------------------------
elif page == "Movement Patterns":
    st.title("Observed Category Transitions")
    st.caption("These are consecutive recorded check-in categories, not full travel routes.")
    city = st.selectbox("City", ["NYC", "Tokyo"])
    movements = data["movements"].copy()
    movements = movements[movements["city"] == city] if not movements.empty and "city" in movements else pd.DataFrame()
    required = {"previous_category", "next_category", "transition_count"}
    if movements.empty or not required.issubset(movements.columns):
        st.warning("No movement transition data found.")
    else:
        movements["transition_count"] = pd.to_numeric(movements["transition_count"], errors="coerce").fillna(0)
        movements = movements.groupby(["previous_category", "next_category"], as_index=False)["transition_count"].sum()
        movements["transition"] = movements["previous_category"].astype(str) + " → " + movements["next_category"].astype(str)
        top = movements.nlargest(15, "transition_count").sort_values("transition_count")
        fig = px.bar(top, x="transition_count", y="transition", orientation="h",
                     labels={"transition_count":"Number of observed transitions", "transition":"From category → To category"},
                     title=f"Most frequent consecutive categories in {city}")
        st.plotly_chart(polish(fig, 470), use_container_width=True)
        st.markdown("### Transition details")
        st.dataframe(top[["previous_category", "next_category", "transition_count"]].sort_values("transition_count", ascending=False),
                     use_container_width=True, hide_index=True)


# --------------------------------------------------
# Trip planner
# --------------------------------------------------
elif page == "Trip Planner":
    st.title("Trip Planner")
    st.caption("A sample itinerary based on historical category-by-hour check-in patterns.")
    city = st.selectbox("City", ["NYC", "Tokyo"], key="planner_city")
    a, b = st.columns(2)
    with a:
        start_date = st.date_input("Start date", value=date.today(), key="planner_start")
    with b:
        end_date = st.date_input("End date", value=date.today() + timedelta(days=2), key="planner_end")
    pace = st.selectbox("Daily pace", ["Relaxed (3 stops)", "Balanced (4 stops)", "Full day (5 stops)"], index=1)

    city_categories = city_counts(city)
    category_hour = data["category_hour"].copy()
    if start_date > end_date:
        st.error("End date must be on or after the start date.")
        st.stop()
    if (end_date - start_date).days > 13:
        st.warning("Choose a trip of 14 days or fewer.")
        st.stop()
    if category_hour.empty or not {"city", "hour", "category", "checkins"}.issubset(category_hour.columns):
        st.warning("Hourly category data is missing. Regenerate the temporal analysis outputs.")
        st.stop()
    category_hour = category_hour[category_hour["city"] == city].copy()
    category_hour["hour"] = pd.to_numeric(category_hour["hour"], errors="coerce")
    category_hour["checkins"] = pd.to_numeric(category_hour["checkins"], errors="coerce")
    category_hour = category_hour.dropna(subset=["hour", "checkins", "category"])
    exclude = {"Home (private)", "Residential Building (Apartment / Condo)", "Office"}
    available = city_categories.sort_values("checkins", ascending=False)["category"].dropna().astype(str).tolist() if not city_categories.empty else category_hour["category"].dropna().unique().tolist()
    available = [x for x in available if x not in exclude]
    default_interests = available[:6]
    interests = st.multiselect("Categories to include", available, default=default_interests)
    if not interests:
        st.info("Select at least one category to generate an itinerary.")
        st.stop()

    stops = {"Relaxed (3 stops)":3, "Balanced (4 stops)":4, "Full day (5 stops)":5}[pace]
    blocks = [("Morning", "09:00–11:00", 9, 11), ("Lunch", "12:00–14:00", 12, 14),
              ("Afternoon", "15:00–17:00", 15, 17), ("Evening", "18:00–20:00", 18, 20),
              ("Late evening", "20:00–22:00", 20, 22)][:stops]
    rows = []
    current = start_date
    while current <= end_date:
        used = set()
        for block_name, time_label, begin, finish in blocks:
            block = category_hour[(category_hour["hour"] >= begin) & (category_hour["hour"] < finish) & (category_hour["category"].isin(interests))]
            ranked = block.groupby("category", as_index=False)["checkins"].sum().sort_values("checkins", ascending=False)
            fresh = ranked[~ranked["category"].isin(used)]
            if not fresh.empty:
                ranked = fresh
            if ranked.empty:
                category = "No matching historical category"
                count = 0
            else:
                category = str(ranked.iloc[0]["category"])
                count = int(ranked.iloc[0]["checkins"])
                used.add(category)
            rows.append({"Date": current.strftime("%a, %d %b %Y"), "Time": time_label, "Suggested category": category,
                         "Historical check-ins in time block": count})
        current += timedelta(days=1)
    itinerary = pd.DataFrame(rows)
    st.markdown("### Itinerary")
    st.caption("This suggests venue categories, not specific businesses. Counts describe historical activity, not opening hours or live availability.")
    st.dataframe(itinerary[["Date", "Time", "Suggested category"]], use_container_width=True, hide_index=True)
    st.download_button("Download itinerary CSV", itinerary.to_csv(index=False).encode("utf-8"),
                       file_name=f"{city.lower()}_itinerary.csv", mime="text/csv")

    st.markdown("### Popular areas")
    st.caption("DBSCAN cluster centres from your spatial analysis; not named attractions or verified routes.")
    clusters = data["clusters"].copy()
    clusters = clusters[clusters["city"] == city] if "city" in clusters else pd.DataFrame()
    if not clusters.empty:
        clusters["total_checkins"] = pd.to_numeric(clusters["total_checkins"], errors="coerce")
        clusters = clusters.dropna(subset=["avg_latitude", "avg_longitude", "total_checkins"]).nlargest(15, "total_checkins")
        fig = cluster_geo_chart(clusters, city, f"Popular cluster centres in {city}")
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)
        display_cols = [c for c in ["cluster", "venues", "total_checkins", "avg_latitude", "avg_longitude"] if c in clusters.columns]
        st.dataframe(clusters[display_cols], use_container_width=True, hide_index=True)
    else:
        st.info("Cluster coordinates are not available for this city.")
