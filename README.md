# CITYPULSE 
### Urban Check-in Analytics with PySpark & Streamlit

CITYPULSE is an urban analytics project that explores how people interact with cities through historical location-based check-in data. It analyzes check-in patterns across **New York City and Tokyo**, uncovering popular places, temporal trends, geographic hotspots, and movement patterns.

The project combines **PySpark-based data processing** with an interactive **Streamlit dashboard** to make urban data exploration accessible and intuitive.

##  Features

- **City Comparison:** Compare check-in activity across NYC and Tokyo.
- **Places & Categories:** Explore popular venues and place categories.
- **Temporal Analysis:** Understand check-in patterns by hour, weekday, and weekend.
- **Hotspot Analysis:** Identify geographic areas with high check-in density.
- **Movement Patterns:** Explore transitions between venue categories.
- **Sample Day Planner:** Discover activity patterns to explore a sample day.

##  Tech Stack

- Python
- Apache PySpark
- Pandas
- Streamlit
- Plotly
- Scikit-learn

##  Dataset

The project uses historical Foursquare check-in data from the TSMC2014 dataset for:

- New York City (NYC)
- Tokyo (TKY)

Raw datasets are not included in this repository.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/CITYPULSE.git
cd CITYPULSE
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the dashboard

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit in your browser.

## Project Structure

```text
CITYPULSE/
├── app.py
├── temporal_analysis.py
├── spatial_analysis.py
├── movement_analysis.py
├── requirements.txt
├── nyc_category_counts.txt
├── tky_category_counts.txt
├── temporal_outputs/
├── spatial_outputs/
└── movement_outputs/
```

##  Key Insights

- NYC and Tokyo exhibit different check-in and venue-category patterns.
- Check-in activity varies across hours and days of the week.
- Spatial analysis highlights areas with concentrated check-in activity.
- Category transitions provide a view of observed activity sequences.

##  Limitations

- The analysis uses historical check-ins and does not represent live activity.
- Geographic density bins are approximate.
- Category transitions are observed sequences, not verified individual journeys.
- Dense DBSCAN clusters may represent connected high-density areas.
