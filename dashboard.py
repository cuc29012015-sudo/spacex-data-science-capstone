"""Plotly Dash explorer for the historical IBM SpaceX dashboard sample."""

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, dcc, html

DATA = Path(__file__).resolve().parent / "data" / "spacex_launch_dash.csv"
df = pd.read_csv(DATA)
SITE, MASS = "Launch Site", "Payload Mass (kg)"
ALL = "All sites"
sites = sorted(df[SITE].unique())
max_mass = int(df[MASS].max())
df["Outcome"] = df["class"].map({1: "Successful landing", 0: "No successful landing"})
colors = ["#007e82", "#385d91", "#b45d2e", "#785691", "#7e8138"]

app = Dash(__name__, title="Falcon 9 Landing Dashboard")
app.layout = html.Main([
    html.H1("Falcon 9 Landing Dashboard"),
    html.P("IBM historical dashboard sample | Select a launch site and payload range."),
    html.Label("Launch site", htmlFor="site"),
    dcc.Dropdown([ALL, *sites], ALL, id="site", clearable=False),
    html.P("Payload mass range (kg)"),
    dcc.RangeSlider(0, max_mass, 25, value=[0, max_mass], id="mass",
                    marks={n: str(n) for n in range(0, max_mass+1, 2000)}),
    html.Div([
        dcc.Graph(id="pie", style={"height": "380px", "minWidth": 0}),
        dcc.Graph(id="scatter", style={"height": "380px", "minWidth": 0}),
    ], style={"display":"grid", "gridTemplateColumns":"repeat(auto-fit,minmax(min(100%,490px),1fr))",
              "gap":"12px", "marginTop":"25px"}),
], style={"maxWidth":"1220px", "padding":"22px", "margin":"auto",
          "fontFamily":"system-ui,sans-serif", "color":"#182f49"})


def success_pie(site):
    if site == ALL:
        counts = df.loc[df["class"].eq(1)].groupby(SITE).size().rename("Count").reset_index()
        return px.pie(counts, values="Count", names=SITE, title="Successful landings by launch site",
                      color_discrete_sequence=colors)
    counts = df.loc[df[SITE].eq(site), "Outcome"].value_counts().rename("Count").reset_index()
    return px.pie(counts, values="Count", names="Outcome",
                  title=f"{site} | Landing outcomes", color="Outcome",
                  color_discrete_map={"Successful landing": colors[0], "No successful landing": colors[2]})


def payload_scatter(site, limits):
    subset = df.loc[df[MASS].between(*limits)]
    if site != ALL:
        subset = subset.loc[subset[SITE].eq(site)]
    fig = px.scatter(subset, x=MASS, y="class", color="Booster Version Category",
                     hover_data=[SITE, "Flight Number"], color_discrete_sequence=colors,
                     title=f"Payload vs. landing outcome | {site}")
    fig.update_yaxes(title="Landing class", tickvals=[0,1],
                     ticktext=["0 | No success", "1 | Success"], range=[-.22,1.22])
    if subset.empty:
        fig.add_annotation(text="No missions match these filters.", xref="paper", yref="paper",
                           x=.5, y=.5, showarrow=False)
    return fig


@app.callback(Output("pie", "figure"), Output("scatter", "figure"),
              Input("site", "value"), Input("mass", "value"))
def update_dashboard(site, limits):
    return success_pie(site), payload_scatter(site, limits)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "8050")))
