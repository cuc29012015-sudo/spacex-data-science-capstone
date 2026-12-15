"""Reproduce the SpaceX course analyses from the bundled historical snapshots."""

import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import re
import sqlite3

from bs4 import BeautifulSoup
import folium
from folium.plugins import MarkerCluster
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)
BLUE, TEAL, ORANGE = "#385D91", "#007E82", "#B45D2E"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, stem):
    fig.savefig(OUTPUT / f"{stem}.png", dpi=145, facecolor="white")
    plt.close(fig)


def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8-sig"))


def collect_api():
    launches = pd.json_normalize(load_json("API_call_spacex_api.json"))
    launches["date"] = pd.to_datetime(launches["date_utc"], utc=True, format="mixed")
    launches = launches.sort_values("date")
    for name in ("rockets", "launchpads", "payloads", "cores"):
        path = DATA / f"{name}.json"
        if path.is_file():
            catalog = load_json(path.name)
            assert isinstance(catalog, list)
            lookup = {item["id"]: item for item in catalog}
            if name == "rockets":
                launches["rocket_name"] = launches["rocket"].map(lambda key: lookup.get(key, {}).get("name"))
            elif name == "launchpads":
                launches["launch_site"] = launches["launchpad"].map(lambda key: lookup.get(key, {}).get("name"))
            elif name == "payloads":
                launches["payload_mass_kg"] = launches["payloads"].map(
                    lambda ids: lookup.get(ids[0], {}).get("mass_kg") if len(ids) == 1 else None)
            else:
                launches["core_serial"] = launches["cores"].map(
                    lambda cores: lookup.get(cores[0]["core"], {}).get("serial") if len(cores) == 1 else None)
    fields = ["id", "flight_number", "date", "name", "rocket", "launchpad", "success"]
    fields += [c for c in ["rocket_name", "launch_site", "payload_mass_kg", "core_serial"] if c in launches]
    launches[fields].to_csv(OUTPUT / "api_launches.csv", index=False)
    return len(launches)


def scrape_history():
    page = BeautifulSoup((DATA / "history.html").read_text(encoding="utf-8"), "html.parser")
    records = []
    for table in page.select("table.wikitable"):
        first = table.find("tr")
        if first is None:
            continue
        heading = " ".join(first.stripped_strings).lower()
        if "launch site" not in heading or "payload" not in heading:
            continue
        for row in table.find_all("tr"):
            cells = row.find_all(["th", "td"], recursive=False)
            if len(cells) < 8 or not re.fullmatch(r"\d+", cells[0].get_text(strip=True)):
                continue
            for citation in row.select("sup"):
                citation.decompose()
            values = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in cells]
            records.append({
                "flight": int(values[0]), "date_time": values[1], "booster": values[2],
                "site": values[3], "payload": values[4], "mass": values[5],
                "orbit": values[6], "customer": values[7],
                "mission_outcome": values[8] if len(values) > 8 else "",
                "landing_outcome": values[9] if len(values) > 9 else "",
            })
    result = pd.DataFrame(records).drop_duplicates("flight")
    assert len(result) > 50
    result.to_csv(OUTPUT / "web_scraped_launches.csv", index=False)
    return len(result)


def clean_launches():
    frame = pd.read_csv(DATA / "dataset_part_1.csv", parse_dates=["Date"])
    frame = frame.drop_duplicates("FlightNumber").sort_values("Date")
    frame["PayloadMass"] = frame["PayloadMass"].fillna(frame["PayloadMass"].median())
    frame["Class"] = frame["Outcome"].str.startswith("True ").astype(int)
    frame["Year"] = frame["Date"].dt.year
    expected = pd.read_csv(DATA / "dataset_part_2.csv").set_index("FlightNumber")
    assert frame.set_index("FlightNumber")["Class"].equals(expected["Class"])
    frame.to_csv(OUTPUT / "clean_launches.csv", index=False)
    return frame


def eda(frame):
    for stem, x, y, xlabel, ylabel in [
        ("18", "FlightNumber", "LaunchSite", "Flight number", "Launch site"),
        ("19", "PayloadMass", "LaunchSite", "Payload mass (kg)", "Launch site"),
        ("21", "FlightNumber", "Orbit", "Flight number", "Orbit"),
        ("22", "PayloadMass", "Orbit", "Payload mass (kg)", "Orbit"),
    ]:
        fig, ax = plt.subplots(figsize=(9.3, 4.1), layout="constrained")
        order = sorted(frame[y].unique())
        for flag, shade, label in [(0, ORANGE, "No successful landing"), (1, TEAL, "Successful landing")]:
            subset = frame.loc[frame["Class"].eq(flag)]
            ax.scatter(subset[x], subset[y].map({name: i for i, name in enumerate(order)}),
                       color=shade, s=29, alpha=.72, label=label)
        ax.set(yticks=range(len(order)), yticklabels=order, xlabel=xlabel, ylabel=ylabel)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
        ax.grid(alpha=.2)
        save(fig, stem)
    grouped = frame.groupby("Orbit")["Class"].agg(["mean", "size"]).sort_values("mean", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.1), layout="constrained")
    ax.bar(grouped.index, 100*grouped["mean"], color=TEAL)
    for i, (_, row) in enumerate(grouped.iterrows()):
        ax.text(i, row["mean"]*100 + 2, f"n={row['size']:.0f}", ha="center", fontsize=8)
    ax.set(ylabel="Landing success (%)", xlabel="Orbit type", ylim=(0, 114))
    save(fig, "20")
    yearly = frame.groupby("Year")["Class"].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(9, 4.1), layout="constrained")
    ax.plot(yearly.index, yearly["mean"]*100, color=TEAL, marker="o")
    for year, row in yearly.iterrows():
        ax.annotate(f"n={row['size']:.0f}", (year, row["mean"]*100), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.set(ylabel="Landing success (%)", xlabel="Year", xticks=yearly.index, ylim=(-4, 115))
    ax.grid(alpha=.2)
    save(fig, "23")
    return grouped, yearly


SQL = {
    24: "SELECT DISTINCT Launch_Site FROM launches ORDER BY Launch_Site",
    25: "SELECT Date, Launch_Site, Booster_Version FROM launches WHERE Launch_Site LIKE 'CCA%' ORDER BY Date, Booster_Version LIMIT 5",
    26: "SELECT SUM(PAYLOAD_MASS__KG_) AS payload_kg FROM launches WHERE Customer LIKE '%NASA%'",
    27: "SELECT ROUND(AVG(PAYLOAD_MASS__KG_),1) AS avg_kg FROM launches WHERE Booster_Version LIKE 'F9 v1.1%'",
    28: "SELECT MIN(Date) AS first_ground_success FROM launches WHERE lower(Landing_Outcome) LIKE 'success%ground pad%'",
    29: """SELECT DISTINCT Booster_Version FROM launches
           WHERE lower(Landing_Outcome) LIKE 'success%drone ship%'
           AND PAYLOAD_MASS__KG_ > 4000 AND PAYLOAD_MASS__KG_ < 6000 ORDER BY Booster_Version""",
    30: """SELECT CASE WHEN lower(Mission_Outcome) LIKE 'success%' THEN 'Success'
                   ELSE 'Failure or partial failure' END AS outcome, COUNT(*) AS missions
           FROM launches GROUP BY 1 ORDER BY missions DESC""",
    31: """SELECT Booster_Version, PAYLOAD_MASS__KG_ AS payload_kg FROM launches
           WHERE PAYLOAD_MASS__KG_ = (SELECT MAX(PAYLOAD_MASS__KG_) FROM launches)
           ORDER BY Booster_Version""",
    32: """SELECT Date, Booster_Version, Launch_Site, Landing_Outcome FROM launches
           WHERE Date BETWEEN '2015-01-01' AND '2015-12-31'
           AND lower(Landing_Outcome) LIKE 'failure%drone ship%' ORDER BY Date""",
    33: """SELECT Landing_Outcome, COUNT(*) AS events FROM launches
           WHERE Date BETWEEN '2010-06-04' AND '2017-03-20'
           GROUP BY Landing_Outcome ORDER BY events DESC, Landing_Outcome""",
}


def sql_results():
    frame = pd.read_csv(DATA / "Spacex.csv")
    frame["Landing_Outcome"] = frame["Landing_Outcome"].str.replace(r"\s+", " ", regex=True).str.strip()
    results = {}
    with sqlite3.connect(":memory:") as conn:
        frame.to_sql("launches", conn, index=False)
        for slide, query in SQL.items():
            table = pd.read_sql_query(query, conn).fillna("Unavailable")
            results[slide] = table.to_dict("split")
            table.to_csv(OUTPUT / f"sql-{slide}.csv", index=False)
    (OUTPUT / "queries.sql").write_text(
        "\n\n".join(f"-- Slide {number}\n{query};" for number, query in SQL.items()), encoding="utf-8")
    return len(frame), results


def distance_km(a, b):
    lat1, lon1, lat2, lon2 = map(radians, (*a, *b))
    term = sin((lat2-lat1)/2)**2 + cos(lat1)*cos(lat2)*sin((lon2-lon1)/2)**2
    return 6371.0088 * 2 * asin(sqrt(term))


def maps():
    geo = pd.read_csv(DATA / "spacex_launch_geo.csv")
    sites = geo.groupby("Launch Site")[["Lat", "Long"]].first()
    overview = folium.Map(location=(34, -100), zoom_start=4, control_scale=True)
    outcomes = folium.Map(location=(32, -99), zoom_start=4, control_scale=True)
    cluster = MarkerCluster(name="Individual launch records", show=False).add_to(outcomes)
    for site, point in sites.iterrows():
        coords = (point.Lat, point.Long)
        folium.CircleMarker(coords, radius=7, color="#007e82", fill=True, fill_opacity=.8,
                            tooltip=site).add_to(overview)
        folium.Marker(coords, tooltip=site).add_to(overview)
    for _, row in geo.iterrows():
        label = "Successful landing" if row["class"] else "No successful landing"
        folium.Marker((row["Lat"], row["Long"]), icon=folium.Icon(color="green" if row["class"] else "red"),
                      tooltip=f"{row['Launch Site']} | {row['Date']} | {label}").add_to(cluster)
    totals = folium.FeatureGroup(name="Site outcome counts").add_to(outcomes)
    for index, (site, group) in enumerate(geo.groupby("Launch Site")):
        lat, lon = group[["Lat", "Long"]].iloc[0]
        positive = int(group["class"].sum())
        label = (f'<div style="padding:4px 7px;background:white;border:1px solid #52677b;'
                 f'border-radius:4px;width:max-content;white-space:nowrap"><b>{site}</b> '
                 f'<b style="color:#08743c">{positive} success</b> / '
                 f'<b style="color:#a8362a">{len(group)-positive} no success</b></div>')
        anchor = (0, 16 + 28*index if "VAFB" not in site else 0)
        folium.CircleMarker((lat, lon), radius=5, color="#385d91", fill=True).add_to(totals)
        folium.Marker((lat, lon), icon=folium.DivIcon(html=label, icon_anchor=anchor)).add_to(totals)
    folium.LayerControl().add_to(outcomes)
    site = tuple(sites.loc["KSC LC-39A"])
    points = {"Atlantic shoreline (reference point)": (28.6095, -80.5838),
              "Titusville (city reference point)": (28.6122, -80.8076)}
    proximity = folium.Map(location=(28.61, -80.700), zoom_start=11, control_scale=True)
    folium.Marker(site, tooltip="KSC LC-39A").add_to(proximity)
    distances = {}
    for label, point in points.items():
        km = distance_km(site, point)
        distances[label] = round(km, 2)
        folium.Marker(point, tooltip=f"{label} | {km:.2f} km").add_to(proximity)
        folium.PolyLine([site, point], color="#385D91", tooltip=f"{km:.2f} km straight-line").add_to(proximity)
    for name, obj in [("sites", overview), ("outcomes", outcomes), ("proximity", proximity)]:
        obj.get_root().header.add_child(folium.Element('<meta name="viewport" content="width=device-width,initial-scale=1">'))
        obj.save(OUTPUT / f"map-{name}.html")
    # Offline fallback when a browser cannot fetch public map tiles.
    for stage, show_outcome in [("35", False), ("36", True)]:
        fig, ax = plt.subplots(figsize=(8.9, 4.0), layout="constrained")
        for site_name, group in geo.groupby("Launch Site"):
            lat, lon = group[["Lat","Long"]].iloc[0]
            if show_outcome:
                lat += {"CCAFS LC-40": -.65, "CCAFS SLC-40": 0, "KSC LC-39A": .65}.get(site_name, 0)
            ax.scatter(lon, lat, color=TEAL, s=55)
            text = f"{site_name} | {int(group['class'].sum())}/{len(group)}" if show_outcome else site_name
            ax.annotate(text, (lon, lat), xytext=(5, 6), textcoords="offset points", fontsize=9)
        ax.set(xlabel="Longitude", ylabel="Latitude", xlim=(-126, -66), ylim=(25, 38))
        ax.grid(alpha=.25)
        save(fig, stage)
    fig, ax = plt.subplots(figsize=(8.9, 4.0), layout="constrained")
    for label, point in points.items():
        ax.plot([site[1], point[1]], [site[0], point[0]], marker="o", label=f"{label} ({distances[label]:.2f} km)")
    ax.set(xlabel="Longitude", ylabel="Latitude", ylim=(28.603,28.621))
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=.25)
    save(fig, "37")
    return len(geo), len(sites), distances


def model_analysis(frame):
    # No post-flight fields, booster serial, recovery pad, or flight number.
    numeric = ["PayloadMass", "Flights", "Block"]
    categorical = ["Orbit", "LaunchSite", "GridFins", "Reused", "Legs"]
    columns = numeric + categorical
    x = frame[columns]
    y = frame["Class"]
    split = int(len(frame)*.8)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    estimator_specs = [
        ("Logistic regression", LogisticRegression(max_iter=2000), {"logisticregression__C": [.1, 1, 10]}),
        ("Support vector machine", SVC(), {"svc__C": [.1, 1, 10]}),
        ("Decision tree", DecisionTreeClassifier(random_state=42), {"decisiontreeclassifier__max_depth": [2, 3, 5]}),
        ("K-nearest neighbors", KNeighborsClassifier(), {"kneighborsclassifier__n_neighbors": [3, 5, 9]}),
    ]
    rows, fitted = [], {}
    for name, estimator, grid in estimator_specs:
        prep = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ])
        search = GridSearchCV(make_pipeline(prep, estimator), grid, cv=cv, scoring="balanced_accuracy")
        search.fit(x.iloc[:split], y.iloc[:split])
        predicted = search.predict(x.iloc[split:])
        rows.append({"model": name, "cv": round(search.best_score_*100, 1),
                     "test": round(accuracy_score(y.iloc[split:], predicted)*100, 1),
                     "settings": search.best_params_})
        fitted[name] = (search.best_score_, predicted)
    best = max(fitted, key=lambda name: fitted[name][0])
    holdout = y.iloc[split:]
    baseline = DummyClassifier(strategy="most_frequent").fit(x.iloc[:split], y.iloc[:split])
    base_acc = round(accuracy_score(holdout, baseline.predict(x.iloc[split:]))*100, 1)
    best_balanced = round(balanced_accuracy_score(holdout, fitted[best][1])*100, 1)
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    data = pd.DataFrame(rows).set_index("model")[["cv", "test"]]
    data.columns = ["Training CV balanced accuracy", "Later holdout accuracy"]
    data.plot.barh(ax=ax, color=[BLUE, TEAL], width=.72)
    ax.set(xlabel="Score (%)", ylabel="", xlim=(0, 111))
    ax.axvline(base_acc, ls="--", color=ORANGE, alpha=.8, label="Holdout majority baseline")
    ax.legend(loc="lower right", fontsize=8)
    ax.invert_yaxis()
    save(fig, "43")
    fig, ax = plt.subplots(figsize=(7, 4.1), layout="constrained")
    cm = ConfusionMatrixDisplay.from_predictions(holdout, fitted[best][1], labels=[0,1],
                 display_labels=["No success", "Success"], cmap="Blues", colorbar=False, ax=ax)
    ax.set_title("Later-flight holdout | " + best)
    save(fig, "44")
    return {"rows": rows, "best": best, "base": base_acc, "balanced": best_balanced,
            "matrix": cm.confusion_matrix.tolist(), "train": split, "test": len(holdout),
            "test_success": int(holdout.sum())}


def main():
    api = collect_api()
    scraped = scrape_history()
    frame = clean_launches()
    grouped, yearly = eda(frame)
    sql_count, sql = sql_results()
    map_count, sites, distances = maps()
    results = model_analysis(frame)
    dash_data = pd.read_csv(DATA / "spacex_launch_dash.csv")
    by_site = dash_data.groupby("Launch Site")["class"].agg(["sum", "size", "mean"])
    top = by_site["mean"].idxmax()
    summary = dict(api=api, scraped=scraped, launches=len(frame), successes=int(frame["Class"].sum()),
                   by_launch_site=frame.groupby("LaunchSite")["Class"].agg(["sum","size"]).to_dict("index"),
                   yearly=yearly.to_dict("index"), orbit=grouped.to_dict("index"),
                   sql_count=sql_count, sql=sql, map_count=map_count, sites=sites, distances=distances,
                   dash_count=len(dash_data), dash_site=top, dash_sites=by_site.to_dict("index"), models=results)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
