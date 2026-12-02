from pathlib import Path
import glob
from datetime import date, timedelta

import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Tourist Behaviour Analytics", layout="wide")
BASE = Path.home() / "bda_project"

# Dashboard styling inspired by the supplied reference: cyan header, white navigation,
# light workspace, white chart panels and restrained shadows.
st.markdown("""
<style>
:root { --cyan:#08bce8; --cyan-dark:#079fd0; --ink:#263746; --muted:#71808d; --line:#e0e5e9; --workspace:#eef0f2; }
.stApp { background:var(--workspace); color:var(--ink); }
.block-container { max-width:1380px; padding-top:1.15rem; padding-bottom:2rem; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:#ffffff; border-right:1px solid #e1e6ea; min-width:215px; }
[data-testid="stSidebar"] * { color:#238bb8; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { font-size:.93rem; padding:.28rem .2rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] > label { color:#71808d !important; font-weight:600; }
[data-testid="stSidebar"] [role="radiogroup"] { gap:.28rem; }
[data-testid="stSidebar"] [role="radiogroup"] label { border-radius:2px; padding:.42rem .55rem; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:#eaf8fd; border-left:3px solid var(--cyan); }
[data-testid="stSidebar"] hr { border-color:#e8edf0; }
.dashboard-topbar { width:100%; background:var(--cyan); color:#ffffff; padding:13px 22px; margin-bottom:1.15rem; display:flex; align-items:center; justify-content:space-between; font-size:.9rem; font-weight:600; letter-spacing:.04em; }
.dashboard-topbar .brand { background:#079fd0; padding:13px 18px; margin:-13px 18px -13px -22px; }
.dashboard-topbar .context { font-size:.76rem; font-weight:500; letter-spacing:.02em; }
h1 { color:#263746; font-size:1.85rem !important; font-weight:650 !important; }
h2 { color:#263746; font-size:1.3rem !important; font-weight:600 !important; }
h3 { color:#263746; font-size:1.05rem !important; font-weight:600 !important; }
p, label, .stCaption { color:#455968; }
[data-testid="stMetric"] { background:#ffffff; border:1px solid #e0e5e9; border-radius:2px; padding:14px 16px; box-shadow:0 2px 7px rgba(25,48,65,.10); }
[data-testid="stMetricLabel"] { color:#778590 !important; font-size:.82rem !important; }
[data-testid="stMetricValue"] { color:#079fd0 !important; font-size:1.65rem !important; }
[data-testid="stPlotlyChart"] { background:#ffffff; border:1px solid #e0e5e9; border-radius:2px; padding:8px; box-shadow:0 2px 7px rgba(25,48,65,.08); }
[data-testid="stDataFrame"] { background:#ffffff; border:1px solid #e0e5e9; border-radius:2px; box-shadow:0 2px 7px rgba(25,48,65,.06); }
.stButton button, .stDownloadButton button { border-radius:2px; font-weight:500; }
.stButton button[kind="primary"] { background:var(--cyan); border-color:var(--cyan); }
</style>
<div class="dashboard-topbar"><span class="brand">CITYPULSE</span><span>NYC &amp; TOKYO CHECK-IN ANALYTICS</span><span class="context">BIG DATA ANALYSIS</span></div>
""", unsafe_allow_html=True)

LAYOUT = dict(template="plotly_white", font=dict(family="Arial, sans-serif", color="#34495b", size=12),
               paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", margin=dict(l=18,r=18,t=55,b=35),
               legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))

def polish(fig, height=360):
    fig.update_layout(**LAYOUT, height=height)
    fig.update_xaxes(showgrid=True, gridcolor="#e8edf2", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#e8edf2", zeroline=False)
    return fig

@st.cache_data
def read_parts(folder):
    files = sorted(glob.glob(str(Path(folder) / "part-*.csv")))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

@st.cache_data
def read_categories(path):
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=["category", "checkins"])
    df = pd.read_csv(p, sep="\t", header=None, names=["category", "checkins"])
    df["checkins"] = pd.to_numeric(df["checkins"], errors="coerce")
    return df.dropna(subset=["category", "checkins"])

@st.cache_data
def load_data():
    return {
        "nyc_cat": read_categories(Path.home()/"nyc_category_counts.txt"),
        "tokyo_cat": read_categories(Path.home()/"tky_category_counts.txt"),
        "hourly": read_parts(BASE/"temporal_outputs"/"hourly"),
        "weekday": read_parts(BASE/"temporal_outputs"/"weekday"),
        "monthly": read_parts(BASE/"temporal_outputs"/"monthly"),
        "cat_hour": read_parts(BASE/"temporal_outputs"/"category_by_hour"),
        "weekend": read_parts(BASE/"temporal_outputs"/"weekday_vs_weekend"),
        "clusters": pd.read_csv(BASE/"spatial_outputs"/"cluster_summary.csv"),
        "noise": pd.read_csv(BASE/"spatial_outputs"/"noise_summary.csv"),
        "grid": pd.read_csv(BASE/"spatial_outputs"/"grid_density.csv"),
        "moves": read_parts(BASE/"movement_outputs"/"category_transitions"),
    }

try:
    data = load_data()
except Exception as e:
    st.error(f"Could not load project outputs: {e}")
    st.info("Check that category, temporal, spatial, grid-density and movement outputs exist in ~/bda_project.")
    st.stop()

def city_categories(city):
    key = "nyc_cat" if city == "NYC" else "tokyo_cat"
    df = data[key].copy()
    if not df.empty:
        df["checkins"] = pd.to_numeric(df["checkins"], errors="coerce").fillna(0)
    return df

def city_frame(key, city):
    df = data[key].copy()
    if not df.empty and "city" in df:
        df = df[df.city == city].copy()
    return df

def city_center(city):
    return {"NYC": (40.73, -73.95), "Tokyo": (35.68, 139.70)}[city]

def density_map(city):
    df = data["grid"].copy()
    df = df[df.city == city].copy()
    for col in ["latitude", "longitude", "venues", "checkins"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude", "checkins"])
    if df.empty:
        return None
    df = df.nlargest(900, "checkins")
    fig = px.scatter_geo(df, lat="latitude", lon="longitude", size="checkins", color="checkins",
        hover_data={"venues":True,"checkins":True,"latitude":":.4f","longitude":":.4f"},
        color_continuous_scale="Blues", size_max=22,
        labels={"checkins":"Recorded check-ins","venues":"Venues"},
        title=f"Check-in density by grid cell — {city}")
    lat, lon = city_center(city)
    fig.update_geos(projection_type="mercator", center=dict(lat=lat,lon=lon), projection_scale=7,
        showcountries=True, countrycolor="#cbd5df", showland=True, landcolor="#f4f6f8",
        showocean=True, oceancolor="#eaf2f7", showcoastlines=True, coastlinecolor="#cbd5df",
        lataxis_range=[lat-.22,lat+.22], lonaxis_range=[lon-.28,lon+.28])
    return polish(fig, 500)

st.sidebar.markdown("### CITYPULSE")
st.sidebar.caption("NYC vs Tokyo")
st.sidebar.divider()
page = st.sidebar.radio(
    "Navigate",
    ["Dashboard", "Places & Categories", "When People Check In", "Hotspot Map", "Movement Patterns", "Sample Day Planner"],
    label_visibility="collapsed"
)
st.sidebar.divider()
st.sidebar.caption("Built with Hadoop, PySpark & DBSCAN")

if page == "Dashboard":
    st.title("Tourist Behaviour Analytics")
    st.caption("Comparative analysis of location-based check-ins in New York City and Tokyo.")
    nyc, tokyo = city_categories("NYC"), city_categories("Tokyo")
    n_total, t_total = int(nyc.checkins.sum()), int(tokyo.checkins.sum())
    h = data["hourly"].copy()
    h["checkins"] = pd.to_numeric(h.get("checkins"), errors="coerce")
    wk = data["weekday"].copy()
    wk["checkins"] = pd.to_numeric(wk.get("checkins"), errors="coerce")
    def peak_label(df, col, val):
        if df.empty or col not in df or val not in df: return "—"
        row = df.loc[df[val].idxmax()]
        return str(row[col])
    top_n = nyc.sort_values("checkins", ascending=False).iloc[0]["category"] if not nyc.empty else "—"
    top_t = tokyo.sort_values("checkins", ascending=False).iloc[0]["category"] if not tokyo.empty else "—"
    k1,k2,k3,k4 = st.columns(4)
    k1.metric("NYC recorded check-ins", f"{n_total:,}")
    k2.metric("Tokyo recorded check-ins", f"{t_total:,}")
    k3.metric("NYC leading category", str(top_n))
    k4.metric("Tokyo leading category", str(top_t))
    st.markdown("### Category mix")
    st.caption("Percentages are calculated within each city's category totals. Raw totals reflect the dataset's recorded coverage, not equivalent sampling periods.")
    frames=[]
    for city, frame in [("NYC",nyc),("Tokyo",tokyo)]:
        if not frame.empty:
            f=frame.copy(); total=f.checkins.sum(); f["share_pct"]=f.checkins/total*100 if total else 0; f["city"]=city; frames.append(f)
    if frames:
        c=pd.concat(frames,ignore_index=True); cats=c.groupby("category").share_pct.sum().nlargest(12).index; c=c[c.category.isin(cats)]
        fig=px.bar(c,x="share_pct",y="category",color="city",barmode="group",orientation="h",labels={"share_pct":"Share of city check-ins (%)","category":"Venue category","city":"City"})
        fig.update_yaxes(categoryorder="total ascending"); st.plotly_chart(polish(fig,430),width="stretch")
    left,right=st.columns(2)
    with left:
        st.markdown("### Hourly pattern")
        if not h.empty and {"city","hour","checkins"}.issubset(h.columns):
            h["share_pct"]=h.groupby("city").checkins.transform(lambda x:x/x.sum()*100 if x.sum() else 0)
            fig=px.line(h.sort_values("hour"),x="hour",y="share_pct",color="city",markers=True,labels={"hour":"Local hour","share_pct":"Share of city check-ins (%)","city":"City"})
            fig.update_xaxes(dtick=2); st.plotly_chart(polish(fig,330),width="stretch")
    with right:
        st.markdown("### Leading observed transitions")
        mv=data["moves"].copy()
        if not mv.empty:
            mv["transition_count"]=pd.to_numeric(mv.transition_count,errors="coerce").fillna(0)
            mv=mv.groupby(["city","previous_category","next_category"],as_index=False).transition_count.sum().nlargest(10,"transition_count")
            mv["sequence"]=mv.city+" | "+mv.previous_category+" → "+mv.next_category
            fig=px.bar(mv.sort_values("transition_count"),x="transition_count",y="sequence",orientation="h",labels={"transition_count":"Observed transitions","sequence":"City | category sequence"})
            st.plotly_chart(polish(fig,330),width="stretch")
    st.markdown("### Key observations")
    if not h.empty:
        for city in ["NYC","Tokyo"]:
            hc=h[h.city==city]
            if not hc.empty:
                r=hc.loc[hc.checkins.idxmax()]
                st.write(f"- **{city}:** the largest hourly total is at {int(r.hour):02d}:00 ({int(r.checkins):,} check-ins in the available records).")
    st.caption("Check-ins do not prove that users are tourists. Consecutive categories are not verified journeys; dataset coverage differs by city.")

elif page == "Places & Categories":
    st.title("Explore Places & Categories")
    st.caption("See which types of venues appear most often in the recorded check-ins.")
    choice=st.selectbox("City",["Compare both cities","NYC","Tokyo"])
    frames=[]
    for city in (["NYC","Tokyo"] if choice=="Compare both cities" else [choice]):
        f=city_categories(city)
        if not f.empty:
            f["share_pct"]=f.checkins/f.checkins.sum()*100 if f.checkins.sum() else 0; f["city"]=city; frames.append(f)
    if frames:
        df=pd.concat(frames,ignore_index=True); top=df.groupby("category").share_pct.sum().nlargest(18).index; df=df[df.category.isin(top)]
        fig=px.bar(df,x="share_pct",y="category",color="city",barmode="group",orientation="h",labels={"share_pct":"Within-city share (%)","category":"Category","city":"City"})
        fig.update_yaxes(categoryorder="total ascending"); st.plotly_chart(polish(fig,540),width="stretch")
        st.dataframe(df.sort_values("checkins",ascending=False),width="stretch",hide_index=True)
    else: st.warning("Category count files were not found.")

elif page == "When People Check In":
    st.title("When People Check In")
    st.caption("Explore the hours, days and months represented in the check-in records.")
    city=st.selectbox("City",["NYC","Tokyo"])
    h=city_frame("hourly",city); w=city_frame("weekday",city); m=city_frame("monthly",city)
    for df,col in [(h,"checkins"),(w,"checkins"),(m,"checkins")]:
        if not df.empty: df[col]=pd.to_numeric(df[col],errors="coerce").fillna(0)
    if not h.empty:
        h=h.groupby("hour",as_index=False).checkins.sum().sort_values("hour"); h["share_pct"]=h.checkins/h.checkins.sum()*100 if h.checkins.sum() else 0
        fig=px.line(h,x="hour",y="share_pct",markers=True,labels={"hour":"Local hour (0–23)","share_pct":"Share of recorded check-ins (%)"},title="Hourly distribution")
        fig.update_xaxes(dtick=1); st.plotly_chart(polish(fig,360),width="stretch")
        r=h.loc[h.checkins.idxmax()]; st.info(f"Peak recorded hour: {int(r.hour):02d}:00 — {int(r.checkins):,} check-ins in the available data.")
    a,b=st.columns(2)
    with a:
        if not w.empty:
            order=["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            w=w.groupby(["weekday_number","weekday"],as_index=False).checkins.sum().sort_values("weekday_number"); w["share_pct"]=w.checkins/w.checkins.sum()*100 if w.checkins.sum() else 0
            fig=px.bar(w,x="weekday",y="share_pct",category_orders={"weekday":order},labels={"weekday":"Day","share_pct":"Share (%)"},title="Weekday distribution")
            st.plotly_chart(polish(fig,330),width="stretch")
    with b:
        if not m.empty:
            m["month_date"]=pd.to_datetime(m.year.astype(int).astype(str)+"-"+m.month.astype(int).astype(str)+"-01",errors="coerce"); m=m.groupby("month_date",as_index=False).checkins.sum(); m["share_pct"]=m.checkins/m.checkins.sum()*100 if m.checkins.sum() else 0
            fig=px.line(m.sort_values("month_date"),x="month_date",y="share_pct",markers=True,labels={"month_date":"Month","share_pct":"Share (%)"},title="Monthly distribution")
            st.plotly_chart(polish(fig,330),width="stretch")
    we=city_frame("weekend",city)
    if not we.empty:
        we["checkins"]=pd.to_numeric(we.checkins,errors="coerce").fillna(0); we["day_type"]=we.day_type.astype(str)
        we["share_pct"]=we.checkins/we.checkins.sum()*100 if we.checkins.sum() else 0
        fig=px.bar(we,x="day_type",y="share_pct",labels={"day_type":"Day type","share_pct":"Share (%)"},title="Weekday vs weekend share")
        st.plotly_chart(polish(fig,300),width="stretch")
    st.caption("These are totals over the recorded dataset. The current aggregate files do not include distinct-day denominators, so charts are not labelled as daily averages. Monthly changes may reflect data coverage as well as behaviour.")

elif page == "Hotspot Map":
    st.title("Where Check-ins Cluster")
    st.caption("Approximate geographic grid cells aggregate recorded venue activity.")
    city=st.selectbox("City",["NYC","Tokyo"])
    df=data["grid"]; df=df[df.city==city]
    if df.empty: st.warning("Grid density output is missing for this city.")
    else:
        total=int(pd.to_numeric(df.checkins,errors="coerce").sum()); venues=int(pd.to_numeric(df.venues,errors="coerce").sum())
        x,y=st.columns(2); x.metric("Recorded check-ins in grid",f"{total:,}"); y.metric("Venues represented",f"{venues:,}")
        fig=density_map(city)
        if fig is not None: st.plotly_chart(fig,width="stretch")
        st.caption("Grid cells are based on latitude/longitude degree bins, not exact equal-area kilometre squares. Marker size and colour represent recorded check-ins; this is not a navigation map.")
        st.markdown("### Highest-density grid cells")
        st.dataframe(df.sort_values("checkins",ascending=False).head(20),width="stretch",hide_index=True)
        clusters=city_frame("clusters",city)
        if not clusters.empty:
            st.markdown("### DBSCAN cluster summary")
            st.caption("DBSCAN may connect large continuous dense areas; a cluster is not necessarily one individual hotspot.")
            st.dataframe(clusters.sort_values("total_checkins",ascending=False).head(12),width="stretch",hide_index=True)

elif page == "Movement Patterns":
    st.title("Observed Category Transitions")
    st.caption(
        "Consecutive category check-ins in the dataset. These are not verified "
        "routes or causal journeys."
    )

    city = st.selectbox("City", ["NYC", "Tokyo"])
    mv = city_frame("moves", city)

    if mv.empty:
        st.warning("Movement transition output is unavailable.")
    else:
        mv["transition_count"] = pd.to_numeric(
            mv["transition_count"], errors="coerce"
        ).fillna(0)

        mv = (
            mv.groupby(["previous_category", "next_category"], as_index=False)
            ["transition_count"].sum()
            .sort_values("transition_count", ascending=False)
            .head(12)
        )
        mv["transition"] = (
            mv["previous_category"] + "  →  " + mv["next_category"]
        )

        strongest = mv.iloc[0]
        k1, k2 = st.columns(2)
        k1.metric("Top transitions shown", f"{len(mv):,}")
        k2.metric(
            "Most frequent sequence",
            f"{int(strongest['transition_count']):,} records"
        )

        st.markdown("### Most frequent category sequences")
        st.caption(
            "Ranked by the number of consecutive category transitions "
            "recorded in the dataset."
        )

        ranked = mv.sort_values("transition_count", ascending=True)
        fig = px.bar(
            ranked,
            x="transition_count",
            y="transition",
            orientation="h",
            text="transition_count",
            labels={
                "transition_count": "Recorded transitions",
                "transition": "Category sequence"
            },
            hover_data={
                "previous_category": True,
                "next_category": True,
                "transition_count": ":,",
                "transition": False
            }
        )
        fig.update_traces(
            texttemplate="%{text:,}",
            textposition="outside",
            cliponaxis=False
        )
        fig.update_layout(
            yaxis_title="",
            xaxis_title="Recorded transitions",
            margin=dict(l=20, r=50, t=25, b=35)
        )
        st.plotly_chart(polish(fig, height=440), width="stretch")

        st.markdown("### Transition details")
        details = mv[
            ["previous_category", "next_category", "transition_count"]
        ].rename(columns={
            "previous_category": "From category",
            "next_category": "To category",
            "transition_count": "Recorded transitions"
        })
        st.dataframe(details, width="stretch", hide_index=True)

        if city == "Tokyo":
            st.info(
                "Tokyo's frequent observed sequences include Subway → Train "
                "Station and Train Station → Subway. This shows strong "
                "representation of transit-related categories in the records; "
                "it does not establish individual journeys."
            )
        else:
            st.info(
                "NYC's frequent observed sequences include Office → Bar, "
                "Coffee Shop → Office and Bar → Home. These are category "
                "sequences in the dataset, not confirmed individual trips."
            )

elif page == "Sample Day Planner":
    st.title("Build a Sample Day")
    st.caption("Creates a category-based sample plan from historical check-in patterns; it does not verify attractions, opening hours or live availability.")
    city=st.selectbox("City",["NYC","Tokyo"],key="planner_city")
    c1,c2=st.columns(2)
    with c1: start_date=st.date_input("Start date", value=date.today(), key="planner_start")
    with c2: end_date=st.date_input("End date",value=start_date+timedelta(days=2),key="planner_end")
    pace=st.selectbox("Daily pace",["Relaxed (3 stops)","Balanced (4 stops)","Full day (5 stops)"],index=1)
    cats=city_categories(city); ch=data["cat_hour"].copy()
    if start_date>end_date: st.error("End date must be on or after start date."); st.stop()
    if (end_date-start_date).days>13: st.warning("Choose a trip of 14 days or fewer."); st.stop()
    if ch.empty: st.warning("Category-by-hour output is missing."); st.stop()
    ch=ch[ch.city==city].copy(); ch["hour"]=pd.to_numeric(ch.hour,errors="coerce"); ch["checkins"]=pd.to_numeric(ch.checkins,errors="coerce"); ch=ch.dropna(subset=["hour","checkins","category"])
    exclude={"Home (private)","Residential Building (Apartment / Condo)","Office"}
    available=[str(v) for v in cats.sort_values("checkins",ascending=False).category.dropna().tolist() if str(v) not in exclude]
    if not available: available=ch.category.dropna().astype(str).unique().tolist()
    interests=st.multiselect("Categories to include",available,default=available[:6])
    if not interests: st.info("Select at least one category."); st.stop()
    n={"Relaxed (3 stops)":3,"Balanced (4 stops)":4,"Full day (5 stops)":5}[pace]
    blocks=[("Morning","09:00–11:00",9,11),("Lunch","12:00–14:00",12,14),("Afternoon","15:00–17:00",15,17),("Evening","18:00–20:00",18,20),("Late evening","20:00–22:00",20,22)][:n]
    rows=[]; current=start_date
    while current<=end_date:
        used=set()
        for label,time,lo,hi in blocks:
            b=ch[(ch.hour>=lo)&(ch.hour<hi)&(ch.category.isin(interests))]
            ranked=b.groupby("category",as_index=False).checkins.sum().sort_values("checkins",ascending=False)
            fresh=ranked[~ranked.category.isin(used)]
            if not fresh.empty: ranked=fresh
            if ranked.empty: cat="No matching historical category"; count=0
            else: cat=str(ranked.iloc[0].category); count=int(ranked.iloc[0].checkins); used.add(cat)
            rows.append({"Date":current.strftime("%a, %d %b %Y"),"Time block":time,"Suggested category":cat,"Historical check-ins in block":count})
        current+=timedelta(days=1)
    itinerary=pd.DataFrame(rows)
    st.markdown("### Suggested itinerary")
    st.dataframe(itinerary[["Date","Time block","Suggested category"]],width="stretch",hide_index=True)
    st.download_button("Download itinerary CSV",itinerary.to_csv(index=False).encode("utf-8"),file_name=f"{city.lower()}_itinerary.csv",mime="text/csv")
    st.caption("The suggestions are category patterns, not named venues, confirmed tourist activities or actual travel routes.")
