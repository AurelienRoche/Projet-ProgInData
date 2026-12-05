"""Interactive ultramarathon dashboard — Programming for Data Science."""
from pathlib import Path
import calendar

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, dash_table
import dash_bootstrap_components as dbc
import geopandas as gpd
from sklearn.cluster import OPTICS, KMeans

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/processed/ultramarathon_cleaned.parquet"
GEO_PATH = ROOT / "data/countries_shp/ne_110m_admin_0_countries.shp"
TEAM_MEMBERS = "[Complete team member names here]"
DATASET_NAME = "Two Centuries of Ultra-Marathon Races"
DISTANCES = {50.0: "50 km", 80.4672: "50 miles", 100.0: "100 km", 160.9344: "100 miles"}
DISTANCE_GROUPS = ["Under 60 km", "60–99 km", "100–159 km", "160+ km"]
GENDER_COLORS = {"Male": "steelblue", "Female": "salmon"}
DISTANCE_COLORS = dict(zip(DISTANCES.values(), ["#4682b4", "#e69f00", "#24936e", "#c44e52"]))
COLUMNS = ["Athlete ID", "Athlete gender", "Athlete age", "Athlete average speed",
           "Distance km", "Race type", "Intermediate result", "Start date",
           "Event country", "Athlete country ISO", "Continent"]


# Input: path to the cleaned Parquet. Output: analysis-ready dataframe.
def load_data(file_path):
    # Only read the columns needed by the dashboard.
    data = pd.read_parquet(file_path, columns=COLUMNS)
    data["Start date"] = pd.to_datetime(data["Start date"], errors="coerce")
    data["Year"] = data["Start date"].dt.year.astype("Int16")
    data["Month"] = data["Start date"].dt.month.astype("Int8")
    data["Distance group"] = pd.cut(data["Distance km"], [0, 60, 100, 160, np.inf],
                                    labels=DISTANCE_GROUPS, right=False)
    for col in ["Athlete gender", "Event country", "Athlete country ISO", "Continent", "Race type"]:
        data[col] = data[col].astype("category")
    # Count earlier recorded, dated, non-intermediate results for each athlete.
    # Tied dates receive the same rank, so same-day results are not counted as prior races.
    eligible = data["Start date"].notna() & data["Athlete ID"].notna() & ~data["Intermediate result"].fillna(False).astype(bool)
    previous = data.loc[eligible].groupby("Athlete ID")["Start date"].rank(method="min") - 1
    data["Previous races"] = previous.reindex(data.index).astype("Int32")
    return data


# Input: dataframe and filter values. Output: subset of recorded results.
def filter_data(data, years, genders, continents, distances, ages, age_bounds, exclude_splits):
    mask = pd.Series(True, index=data.index)
    if exclude_splits:
        mask &= ~data["Intermediate result"].fillna(False).astype(bool)
    if years != [int(data["Year"].min()), int(data["Year"].max())]:
        mask &= data["Year"].between(*years).fillna(False)
    if genders:
        mask &= data["Athlete gender"].isin(genders)
    if continents:
        mask &= data["Continent"].isin(continents)
    if distances:
        mask &= (data["Race type"].eq("Fixed distance") & data["Distance group"].isin(distances))
    if list(ages) != list(age_bounds):
        mask &= data["Athlete age"].between(*ages)
    return data.loc[mask]


# Input: Plotly figure. Output: styled figure shared by all tabs.
def style(fig):
    fig.update_layout(template="plotly_white", height=390,
                      margin=dict(l=45, r=25, t=65, b=45),
                      font=dict(color="#26384b"), legend_title_text="")
    return fig


# Input: title. Output: empty figure for a filter with no valid observations.
def empty_chart(title):
    fig = go.Figure()
    fig.add_annotation(text="No data for this selection", x=.5, y=.5,
                       xref="paper", yref="paper", showarrow=False)
    fig.update_layout(title=title, xaxis_visible=False, yaxis_visible=False)
    return style(fig)


# Input: figure and explanation. Output: dashboard card.
def chart_card(fig, explanation):
    return dbc.Card(dbc.CardBody([dcc.Graph(figure=fig, config={"displaylogo": False}),
                                html.P(explanation, className="small text-muted mb-0")]),
                    className="h-100 shadow-sm")


# Input: cards. Output: responsive row with two charts on a wide screen.
def chart_row(*cards):
    return dbc.Row([dbc.Col(card, xs=12, lg=6, className="mb-3") for card in cards])


# Input: label and value. Output: KPI card.
def metric_card(label, value):
    return dbc.Col(dbc.Card(dbc.CardBody([html.Div(label, className="text-muted small"),
                     html.H3(value, className="mb-0 mt-2")]), className="h-100 shadow-sm"),
                   xs=6, lg=3, className="mb-3")


# Input: filtered records. Output: four KPI cards.
def build_metrics(data):
    age = data["Athlete age"].mean()
    return [metric_card("Recorded results", f"{len(data):,}"),
            metric_card("Unique athletes", f'{data["Athlete ID"].nunique():,}'),
            metric_card("Host countries / territories", f'{data["Event country"].nunique():,}'),
            metric_card("Mean age at participation", f"{age:.1f} years" if pd.notna(age) else "N/A")]


# Input: filtered records. Output: fixed-distance records for comparable race formats.
def standard_races(data):
    # Match the four standard distances with a small floating-point tolerance.
    parts = []
    for km, name in DISTANCES.items():
        mask = data["Race type"].eq("Fixed distance") & np.isclose(data["Distance km"].to_numpy(dtype=float, na_value=np.nan), km, atol=1e-4, rtol=0)
        subset = data.loc[mask, ["Athlete age", "Athlete gender", "Athlete average speed"]].copy()
        subset["Race distance"] = name
        parts.append(subset)
    return pd.concat(parts, ignore_index=True)


# Input: filtered records. Output: grouping analysis charts and explanations.
def grouping_tab(data):
    g = data.loc[data["Athlete gender"].isin(["M", "F"]), "Athlete gender"]
    counts = g.value_counts().rename_axis("Gender").reset_index(name="Participations")
    counts["Gender"] = counts["Gender"].astype(str).map({"M": "Male", "F": "Female"})
    counts = counts[counts["Participations"] > 0]
    gender = style(px.pie(counts, names="Gender", values="Participations", hole=.45,
                        color="Gender", color_discrete_map=GENDER_COLORS, title="Participation by gender")) if len(counts) else empty_chart("Participation by gender")
    ages = data["Athlete age"].dropna().value_counts().sort_index().rename_axis("Age").reset_index(name="Participations")
    age = style(px.bar(ages, x="Age", y="Participations", title="Age distribution")) if len(ages) else empty_chart("Age distribution")
    age.update_traces(marker_color="steelblue")
    std = standard_races(data)
    speeds = std.groupby(["Race distance", "Athlete gender"], observed=True)["Athlete average speed"].mean().unstack().reindex(index=list(DISTANCES.values()), columns=["M", "F"])
    gap = ((speeds["M"] - speeds["F"]) / speeds["M"].replace(0, np.nan) * 100).dropna()
    gapfig = style(px.line(gap.rename("Gap (%)").reset_index(), x="Race distance", y="Gap (%)", markers=True,
                           title="Gender performance gap")) if len(gap) else empty_chart("Gender performance gap")
    gapfig.update_traces(line_color="steelblue")
    std["Age group"] = pd.cut(std["Athlete age"], range(15, 81, 5), right=False)
    a = std.groupby(["Age group", "Race distance"], observed=True)["Athlete average speed"].agg(["mean", "count"]).reset_index()
    # Avoid interpreting an age-distance group with only a few results.
    a = a[a["count"] >= 30].copy()
    a["Relative speed (%)"] = a["mean"] / a.groupby("Race distance")["mean"].transform("max") * 100
    a["Age group"] = a["Age group"].astype(str)
    agefig = style(px.line(a, x="Age group", y="Relative speed (%)", color="Race distance", markers=True,
                          color_discrete_map=DISTANCE_COLORS, category_orders={"Race distance": list(DISTANCES.values())},
                          title="Relative performance by age and distance")) if len(a) else empty_chart("Relative performance by age and distance")
    dist = data.loc[data["Race type"].eq("Fixed distance"), "Distance km"].value_counts().head(10).rename_axis("Distance").reset_index(name="Participations")
    dist["Distance"] = dist["Distance"].map(lambda x: f"{x:.1f} km")
    distfig = style(px.bar(dist, x="Distance", y="Participations", title="Most popular distances")) if len(dist) else empty_chart("Most popular distances")
    # Experience is computed once from the full observed history, before applying filters.
    exp = data.loc[data["Race type"].eq("Fixed distance") & data["Previous races"].notna() & data["Distance km"].notna(), ["Previous races", "Distance km"]].copy()
    exp["Experience"] = pd.cut(exp["Previous races"], [0, 1, 5, 10, 20, 50, 100, np.inf], labels=["0", "1–4", "5–9", "10–19", "20–49", "50–99", "100+"], right=False)
    exp["Long race"] = exp["Distance km"] >= 100
    exp_stats = exp.groupby("Experience", observed=True)["Long race"].agg(["mean", "size"]).reset_index()
    exp_stats = exp_stats[exp_stats["size"] >= 30].copy()
    exp_stats["Long-distance share (%)"] = exp_stats["mean"] * 100
    exp_stats["Experience"] = exp_stats["Experience"].astype(str)
    expfig = style(px.line(exp_stats, x="Experience", y="Long-distance share (%)", markers=True, title="Long-distance participation by experience")) if len(exp_stats) else empty_chart("Long-distance participation by experience")
    return html.Div([html.H4("Athlete profiles and performance", className="mt-3"),
        chart_row(chart_card(gender, "Share of recorded results with gender M or F; other/missing values excluded."),
                  chart_card(age, "Count of recorded results at each known age, not distinct athletes.")),
        chart_row(chart_card(gapfig, "(Mean male speed − mean female speed) / mean male speed × 100 for each standard distance. Both groups must be present."),
                  chart_card(agefig, "Mean speed in each five-year age group divided by the highest group mean for that distance. Groups with fewer than 30 valid speeds are excluded.")),
        chart_row(chart_card(distfig, "Number of recorded results for each fixed race distance; timed races are excluded."),
                  chart_card(expfig, "Share of fixed-distance results at 100 km or longer, by number of earlier recorded results. Experience is based on the full dated non-intermediate history, not necessarily the athlete's entire career; groups below 30 results excluded."))])


# Input: none. Output: seven association rules validated in the project notebook.
def reference_rules():
    # Full-data values transcribed from the validation table in the notebook.
    return pd.DataFrame([
        ("Q2 + Age 30–39", "Fast", .055, .455, 1.365),
        ("Q2", "Fast", .163, .414, 1.242),
        ("Q3", "Slow", .110, .442, 1.326),
        ("Q3 + 60–99 km", "Slow", .034, .485, 1.455),
        ("20+ previous races", "160+ km", .015, .121, 2.374),
        ("5–19 previous races + Q3", "160+ km", .011, .133, 2.619),
        ("Under 30 + event in Africa", "Fast", .011, .839, 2.517),
    ], columns=["Antecedent", "Consequent", "Support", "Confidence", "Lift"])


# Input: lift threshold and consequent selection. Output: reference-rule chart and table.
def patterns_tab(min_lift, target):
    rules = reference_rules()
    rules = rules[rules["Lift"] >= min_lift]
    if target != "All":
        rules = rules[rules["Consequent"] == target]
    rules = rules.sort_values("Lift", ascending=False).copy()
    rules["Rule"] = rules["Antecedent"] + " → " + rules["Consequent"]
    fig = style(px.scatter(rules, x="Support", y="Confidence", color="Lift", size="Lift", hover_name="Rule",
                           color_continuous_scale="Viridis", title="Validated association rules")) if len(rules) else empty_chart("Validated association rules")
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    table = rules[["Antecedent", "Consequent", "Support", "Confidence", "Lift"]].copy()
    for col in ["Support", "Confidence"]:
        table[col] = table[col].map(lambda x: f"{x:.1%}")
    return html.Div([chart_card(fig, "Support: P(A and B). Confidence: P(B | A). Lift: P(B | A) / P(B). A lift above 1 indicates positive association, not causation."),
        dash_table.DataTable(data=table.to_dict("records"), columns=[{"name": c, "id": c} for c in table.columns],
                             style_cell={"textAlign": "left", "padding": "10px", "whiteSpace": "normal", "height": "auto"},
                             style_header={"fontWeight": "bold", "backgroundColor": "#eef3f8"},
                             style_table={"overflowX": "auto"})])


# Input: none. Output: annual actual and Prophet counterfactual values from notebook.
def covid_reference():
    return pd.DataFrame({"Year": [2020, 2021, 2022], "Actual": [219631, 366235, 459998],
                         "Expected": [753006.35, 810257.96, 869181.80]})


# Input: filtered data. Output: temporal charts plus fixed Prophet reference.
def temporal_tab(data):
    annual = data.dropna(subset=["Year"]).groupby("Year", observed=True).size().reset_index(name="Participations")
    annual["Year"] = annual["Year"].astype(int)
    trend = style(px.line(annual, x="Year", y="Participations", title="Historical participation")) if len(annual) else empty_chart("Historical participation")
    trend.update_xaxes(rangeslider_visible=True)
    g = data[data["Athlete gender"].isin(["M", "F"])].dropna(subset=["Year"])
    g = g.groupby(["Year", "Athlete gender"], observed=True).size().unstack(fill_value=0).reindex(columns=["M", "F"], fill_value=0)
    share = (g["F"] / g.sum(axis=1).replace(0, np.nan) * 100).rename("Female share (%)").reset_index()
    share["Year"] = share["Year"].astype(int)
    female = style(px.line(share, x="Year", y="Female share (%)", markers=True, title="Evolution of female participation")) if len(share) else empty_chart("Evolution of female participation")
    female.update_traces(line_color="salmon")
    monthly = data["Month"].value_counts().reindex(range(1, 13), fill_value=0).rename_axis("Month").reset_index(name="Participations")
    monthly["Month"] = monthly["Month"].map(lambda x: calendar.month_abbr[x])
    season = style(px.bar(monthly, x="Month", y="Participations", title="Monthly seasonality"))
    ref = covid_reference()
    ref["Deficit"] = ref["Expected"] - ref["Actual"]
    covid = style(px.bar(ref, x="Year", y=["Actual", "Expected"], barmode="group", title="Actual vs pre-COVID forecast (2020–2022)", color_discrete_sequence=["steelblue", "orange"]))
    covid.update_xaxes(dtick=1)
    return html.Div([html.H4("Historical trends and forecasting", className="mt-3"),
        chart_row(chart_card(trend, "Recorded results per start year. Use the range slider to zoom."),
                  chart_card(female, "Female results divided by all M/F results for each year.")),
        chart_card(season, "Recorded results grouped by start month across the selected years."),
        html.Hr(), html.H5("Prophet — fixed notebook result"),
        dbc.Alert("Historical reference: the Prophet forecast below does not change with the global filters. Pre-pandemic test MAPE: 9.53%; R²: 0.890.", color="info"),
        html.H3(f'{ref["Deficit"].sum():,.0f} estimated missing participations', className="text-primary"),
        chart_card(covid, "Expected minus actual participation, based on a continuation of pre-2020 trends. This counterfactual is not a causal estimate of the pandemic impact.")])


# Input: shapefile path
# Output: country names and geographical coordinates
def load_geography(path):

    geo = gpd.read_file(path)

    names = geo.set_index("adm0_a3")["admin"].to_dict()

    names.update({
        "HKG": "Hong Kong",
        "SGP": "Singapore",
        "AND": "Andorra",
        "MCO": "Monaco",
        "MLT": "Malta"
    })

    centroids = (
        geo.to_crs("EPSG:6933")
        .geometry.centroid
        .to_crs("EPSG:4326")
    )

    coords = pd.DataFrame({
        "Latitude": centroids.y.to_numpy(),
        "Longitude": centroids.x.to_numpy()
    }, index=geo["adm0_a3"].to_numpy())

    coords.loc["HKG"] = [22.32, 114.17]

    coords = coords[~coords.index.duplicated(keep="first")]

    return names, coords


# Input: unfiltered dataset and coordinates. Output: fixed clustering results.
def build_clusters(data, coords):
    data = data.loc[~data["Intermediate result"].fillna(False).astype(bool)]
    counts = data.groupby("Event country", observed=True).size().rename("Participations")
    clusters = counts[counts >= 1000].to_frame().join(coords, how="inner").dropna()
    if len(clusters) < 3:
        return clusters.assign(OPTICS="Not available", KMeans="Not available")
    xy = np.radians(clusters[["Latitude", "Longitude"]].to_numpy())
    labels = OPTICS(min_samples=3, metric="haversine", max_eps=3000/6371, xi=.05).fit_predict(xy)
    lat, lon = xy.T
    xyz = np.column_stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    km = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(xyz)
    clusters["OPTICS"] = ["Noise" if x == -1 else f"Cluster {x+1}" for x in labels]
    clusters["KMeans"] = [f"Cluster {x+1}" for x in km]
    return clusters


# Input: country totals and labels. Output: world choropleth with logarithmic colors.
def world_map(counts, title, names):
    frame = counts.rename("Count").rename_axis("ISO").reset_index()
    frame = frame[frame["Count"] > 0].copy()
    frame["Country"] = frame["ISO"].astype(str).map(names).fillna(frame["ISO"].astype(str))
    frame["Log count"] = np.log10(frame["Count"])
    if frame.empty:
        return empty_chart(title)
    fig = px.choropleth(frame, locations="ISO", color="Log count", hover_name="Country",
                        hover_data={"Count": ":,", "Log count": False, "ISO": False},
                        color_continuous_scale="YlOrRd", title=title)
    fig.update_coloraxes(colorbar=dict(title="Count (log scale)", tickvals=[0, 1, 2, 3, 4, 5, 6], ticktext=["1", "10", "100", "1k", "10k", "100k", "1M"]))
    fig.update_geos(projection_type="natural earth", showframe=False)
    return style(fig)


# Input: filtered data, country names, coordinates, fixed clusters and algorithm choice.
# Output: spatial maps, mobility indicators and clustering visualization.
def spatial_tab(data, names, coords, clusters, algorithm):
    host = data.groupby("Event country", observed=True).size()
    origin = data.groupby("Athlete country ISO", observed=True)["Athlete ID"].nunique()
    hostfig = world_map(host, "Participation by host country", names)
    originfig = world_map(origin, "Unique athletes by reported country", names)
    originfig.update_coloraxes(colorscale="Blues")
    mobility = data.dropna(subset=["Event country", "Athlete country ISO"])[["Event country", "Athlete country ISO"]].copy()
    mobility["International"] = mobility["Event country"].astype(str) != mobility["Athlete country ISO"].astype(str)
    counts = mobility["International"].value_counts().rename_axis("International").reset_index(name="Participations")
    counts["Type"] = counts["International"].map({True: "International", False: "Domestic"})
    pie = style(px.pie(counts, names="Type", values="Participations", hole=.45, title="Domestic vs international participation",
                       color="Type", color_discrete_map={"Domestic": "steelblue", "International": "salmon"})) if len(counts) else empty_chart("Domestic vs international participation")
    foreign = mobility[mobility["International"]]
    flows = foreign.groupby(["Athlete country ISO", "Event country"], observed=True).size().nlargest(15).reset_index(name="Participations")
    flows["Origin"] = flows["Athlete country ISO"].astype(str).map(names).fillna(flows["Athlete country ISO"].astype(str))
    flows["Destination"] = flows["Event country"].astype(str).map(names).fillna(flows["Event country"].astype(str))
    flows["Flow"] = flows["Origin"] + " → " + flows["Destination"]
    bars = style(px.bar(flows.sort_values("Participations"), x="Participations", y="Flow", orientation="h", title="Top international flows")) if len(flows) else empty_chart("Top international flows")
    bars.update_layout(height=470, yaxis_title="")
    dest = mobility.groupby("Event country", observed=True)["International"].agg(["size", "sum"])
    dest = dest[dest["size"] >= 10000].copy()
    dest["Foreign share (%)"] = dest["sum"] / dest["size"] * 100
    dest = dest.nlargest(15, "Foreign share (%)").reset_index()
    dest["Country"] = dest["Event country"].astype(str).map(names).fillna(dest["Event country"].astype(str))
    attract = style(px.bar(dest.sort_values("Foreign share (%)"), x="Foreign share (%)", y="Country", orientation="h", title="Most international host countries")) if len(dest) else empty_chart("Most international host countries (minimum 10,000 results)")
    attract.update_traces(marker_color="salmon")
    lines = go.Figure()
    for _, row in flows.iterrows():
        a, b = row["Athlete country ISO"], row["Event country"]
        if a not in coords.index or b not in coords.index:
            continue
        start, end = coords.loc[a], coords.loc[b]
        lines.add_trace(go.Scattergeo(lat=[start.Latitude, end.Latitude], lon=[start.Longitude, end.Longitude], mode="lines+markers",
            line=dict(width=1+7*row.Participations/flows.Participations.max(), color="steelblue"), opacity=.65,
            name=row.Flow, text=f"{row.Flow}: {row.Participations:,}", hoverinfo="text", showlegend=False))
    if lines.data:
        lines.update_layout(title="Main international participation flows", geo=dict(projection_type="natural earth", showland=True, landcolor="#eceff1", showcountries=True))
        lines = style(lines)
    else:
        lines = empty_chart("Main international participation flows")
    c = clusters.rename_axis("ISO").reset_index()
    c["Country"] = c["ISO"].astype(str).map(names).fillna(c["ISO"].astype(str))
    cmap = style(px.choropleth(c, locations="ISO", color=algorithm, hover_name="Country", hover_data=["Participations"],
                               color_discrete_map={"Noise": "lightgrey"}, title=f"Spatial clustering — {algorithm}")) if len(c) else empty_chart("Spatial clustering")
    cmap.update_geos(projection_type="natural earth", showframe=False)
    return html.Div([html.H4("Geography and international mobility", className="mt-3"),
        chart_row(chart_card(hostfig, "Number of recorded results by event country; logarithmic scale."),
                  chart_card(originfig, "Distinct athlete IDs by reported country. An athlete may appear in more than one country over time.")),
        chart_row(chart_card(pie, "Different reported athlete and event country codes count as international; missing codes excluded. Not a measure of actual travel routes."),
                  chart_card(attract, "Foreign results / all results with known country codes. Minimum 10,000 results per host in the current selection.")),
        chart_row(chart_card(bars, "Top 15 directed origin–destination pairs by number of recorded results."),
                  chart_card(lines, "Connections between approximate country centroids; missing coordinates and actual travel paths are not represented.")),
        html.Hr(), dbc.Alert("Fixed reference clustering: all eligible host countries with at least 1,000 non-intermediate results and available coordinates. Global filters do not change these clusters.", color="info"),
        chart_card(cmap, "OPTICS: Haversine distance, min_samples=3, maximum neighbourhood 3,000 km. K-Means: k=3 on spherical Cartesian coordinates. Clusters describe country proximity, not actual race locations.")])


# Input: cleaned dataframe and geography. Output: configured Dash application.
def create_dashboard(data, names, coords):
    clusters = build_clusters(data, coords)
    print("Number of clustered countries:", len(clusters))

    print(clusters["KMeans"].value_counts())

    print(clusters["OPTICS"].value_counts())    
    years = [int(data["Year"].min()), int(data["Year"].max())]
    age_bounds = [int(np.floor(data["Athlete age"].min())), int(np.ceil(data["Athlete age"].max()))]
    app = Dash(__name__, external_stylesheets=[dbc.themes.FLATLY])
    app.title = "Ultramarathon Data Explorer"
    app.layout = dbc.Container([
        html.Div([html.H1("Ultramarathon Data Explorer", className="mb-2"),
                  html.P("Worldwide participation • Athlete profiles • Trends • Mobility", className="mb-2"),
                  html.Div(f"Dataset: {DATASET_NAME} | Team: {TEAM_MEMBERS}", className="small")],
                 className="bg-primary text-white rounded-3 p-4 mt-3 mb-4"),
        dbc.Card(dbc.CardBody([
            html.H5("Explore the data"),
            dbc.Row([dbc.Col([html.Label("Years (start date)"), dcc.RangeSlider(id="years", min=years[0], max=years[1], value=years, step=1,
                marks={y:str(y) for y in sorted(set([years[0], years[1]]+[y for y in range(1800, 2030, 40) if years[0] <= y <= years[1]]))}, tooltip={"placement":"bottom"})], lg=6),
                dbc.Col([html.Label("Age range"), dcc.RangeSlider(id="ages", min=age_bounds[0], max=age_bounds[1], value=age_bounds, step=1,
                marks={a:str(a) for a in range(10,101,20) if age_bounds[0] <= a <= age_bounds[1]}, tooltip={"placement":"bottom"})], lg=6)]),
            dbc.Row([dbc.Col([html.Label("Gender"), dcc.Dropdown(id="genders", options=[{"label":"Male","value":"M"},{"label":"Female","value":"F"}], multi=True, placeholder="All genders")]),
                dbc.Col([html.Label("Event continent"), dcc.Dropdown(id="continents", options=sorted(data["Continent"].dropna().astype(str).unique()), multi=True, placeholder="All continents")]),
                dbc.Col([html.Label("Fixed race distance"), dcc.Dropdown(id="distances", options=DISTANCE_GROUPS, multi=True, placeholder="All race formats")])], className="mt-3"),
            dbc.Checklist(id="splits", options=[{"label":"Exclude intermediate results", "value":"exclude"}], value=["exclude"], switch=True, className="mt-3"),
            html.Small("Empty dropdowns mean no restriction. Full age/year ranges retain unknown values; narrower ranges exclude them. Fixed-distance filters exclude timed races.", className="text-muted")]), className="mb-3 shadow-sm"),
        dbc.Row(id="metrics"),
        dbc.Tabs([dbc.Tab(label="Grouping Analysis", tab_id="grouping"), dbc.Tab(label="Frequent Patterns", tab_id="patterns"),
                  dbc.Tab(label="Temporal Analysis", tab_id="temporal"), dbc.Tab(label="Spatial Analysis", tab_id="spatial")], id="tabs", active_tab="grouping"),
        # Controls remain mounted; callback shows only the controls relevant to the active tab.
        html.Div([dbc.Alert("Seven selected rules validated on the full pattern-analysis dataset. Global filters do not recompute the rules.", color="info"),
                  dbc.Row([dbc.Col([html.Label("Minimum lift"), dcc.Slider(id="lift", min=1, max=3, step=.1, value=1, marks={1:"1",2:"2",3:"3"})]),
                           dbc.Col([html.Label("Consequent"), dcc.Dropdown(id="target", options=["All","Fast","Slow","160+ km"], value="All", clearable=False)])])], id="pattern-controls", className="mt-3"),
        html.Div([html.Label("Reference clustering method"), dcc.Dropdown(id="algorithm", options=["OPTICS","KMeans"], value="KMeans", clearable=False)], id="spatial-controls", className="mt-3"),
        dcc.Loading(html.Div(id="tab-content", className="mt-3")),
        html.Hr(), html.P("Programming for Data Science | Recorded results are not necessarily unique races. Historical coverage and geographical resolution limit interpretation.", className="small text-muted")
    ], fluid=True, className="px-3 px-lg-4 pb-4")

    # Input: dashboard controls. Output: KPI cards, visible tab and control visibility.
    @app.callback(Output("metrics", "children"), Output("tab-content", "children"),
                  Output("pattern-controls", "style"), Output("spatial-controls", "style"),
                  Input("tabs", "active_tab"), Input("years", "value"), Input("genders", "value"),
                  Input("continents", "value"), Input("distances", "value"), Input("ages", "value"),
                  Input("splits", "value"), Input("lift", "value"), Input("target", "value"), Input("algorithm", "value"))
    def update_dashboard(tab, selected_years, genders, continents, distances, ages, splits, lift, target, algorithm):
        subset = filter_data(data, selected_years, genders, continents, distances, ages, age_bounds, "exclude" in (splits or []))
        if tab == "patterns":
            content = patterns_tab(lift, target)
        elif subset.empty:
            content = dbc.Alert("No recorded results match these filters.", color="warning")
        elif tab == "temporal":
            content = temporal_tab(subset)
        elif tab == "spatial":
            content = spatial_tab(subset, names, coords, clusters, algorithm)
        else:
            content = grouping_tab(subset)
        return build_metrics(subset), content, {"display":"block" if tab == "patterns" else "none"}, {"display":"block" if tab == "spatial" else "none"}
    return app


# Input: project files on disk. Output: launches the interactive Dash application.
def main():
    data = load_data(DATA_PATH)
    names, coords = load_geography(GEO_PATH)
    app = create_dashboard(data, names, coords)
    app.run(debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
