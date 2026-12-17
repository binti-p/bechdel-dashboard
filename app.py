from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dash import Dash, Input, Output, State, ctx, dcc, html
from dash.exceptions import PreventUpdate
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

# CONFIGURATION

DATA_FILE = Path(__file__).resolve().parent / "bechdel_clean.csv"

TITLE = "What types of films pass the Bechdel Test?"
SUBTITLE = (
    "1,794 films, 1970–2013 · Bechdel results from FiveThirtyEight, "
    "genres from TMDB · dollars in 2013 terms"
)

PERIODS = [
    "1970–74", "1975–79", "1980–84", "1985–89", "1990–94",
    "1995–99", "2000–04", "2005–09", "2010–13"
]

LEVELS = ["ok", "men", "notalk", "nowomen", "dubious"]

LEVEL_NAMES = {
    "ok": "Passes",
    "men": "Men only",
    "notalk": "No talk",
    "nowomen": "<2 women",
    "dubious": "Dubious"
}

COLORS = {
    "ok": "#1A2C4C",
    "men": "#B54D16",
    "notalk": "#E69041",
    "nowomen": "#F6C898",
    "dubious": "#E6E6E8"
}

PASS_COLOR = "#1A2C4C"
NOT_PASS_COLOR = "#B54D16"

MIN_FILMS = 5
LOW_SAMPLE = 15
DIM_OPACITY = 0.3

TRANSITION = {"duration": 400, "easing": "cubic-in-out"}

GENRE_COLOR_SCALE = [
    [0, "#FFFFFF"],
    [0.2, "#DEEBF7"],
    [0.4, "#9ECAE1"],
    [0.6, "#4292C6"],
    [0.8, "#08519C"],
    [1, "#000814"]
]

GLOSSARY = [
    ("Passes", "meets all three rules above"),
    ("Men only", "has two or more named women, but they only talk about men"),
    ("No talk", "has two or more named women, but they never talk to each other"),
    ("<2 women", "fewer than two named women in the film"),
    ("Dubious", "sources disagree on whether it passes (counted as not passing here)")
]

VIEW1_LABEL = "Bechdel results over time"
VIEW1_TITLE = (
    "The passing share jumped from about a third to nearly half by the "
    "late 1990s, then stalled at 45–51%"
)

VIEW2_LABEL = "Cost and return"
VIEW2_TITLE = (
    "Since the late-1990s, films that fail cost more to make, "
    "but earn back about the same per dollar"
)

VIEW3_LABEL = "Pass rate by genre"
VIEW3_TITLE = (
    "Across all films, Horror and Romance pass most often "
    "and Action passes least"
)

HINT = (
    "DRAG across the years in View 1 or 2 to filter every view "
    "(double-click to clear) · CLICK a genre in View 3 to filter Views 1 and 2 "
    "· hover any mark for details"
)

# DATA LOADING

def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_FILE.name}. "
            "Place the CSV file in the same directory as app.py."
        )

    films = pd.read_csv(DATA_FILE)

    required = {
        "imdb_id", "budget_2013", "genres_all", "genre_group",
        "period", "clean_test", "roi", "pass_group"
    }

    missing = required - set(films.columns)
    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(sorted(missing))
        )

    films = films.copy()
    films["budget_m"] = films["budget_2013"] / 1e6

    # Expand genres so each film has one row per genre.
    # (clean_data.py already grouped the small genres into Other.)
    films_by_genre = films.assign(
        genre_group=films["genres_all"].str.split("|")
    ).explode("genre_group")

    return films, films_by_genre


films, films_by_genre = load_data()


# DATA FILTERING AND CALCULATIONS

def filter_data(source, genre=None, periods=None, mode="first"):
    result = source

    if genre and mode == "all":
        matching_ids = films_by_genre.loc[
            films_by_genre["genre_group"] == genre, "imdb_id"
        ].unique()
        result = result[result["imdb_id"].isin(matching_ids)]

    elif genre:
        result = result[result["genre_group"] == genre]

    if periods:
        result = result[result["period"].isin(periods)]

    return result


def get_periods(selected):
    return (
        [period for period in PERIODS if period in selected]
        if selected else PERIODS.copy()
    )


def get_selected_periods(selection, axis):
    if not selection:
        return []

    ranges = selection.get("range")
    if ranges:
        x_range = next(
            (value for key, value in ranges.items() if key.startswith("x")),
            None
        )

        if x_range:
            left, right = sorted(x_range)
            selected = [
                period for i, period in enumerate(axis)
                if i + 0.4 > left and i - 0.4 < right
            ]
        else:
            selected = []

    else:
        points = selection.get("points", [])
        if not points:
            return None
        selected = [point["x"] for point in points if "x" in point]

    selected = [period for period in PERIODS if period in selected]
    return [] if len(selected) == len(PERIODS) else selected


def empty_figure(message):
    fig = go.Figure()
    fig.add_annotation(
        text=message, x=0.5, y=0.5,
        xref="paper", yref="paper", showarrow=False,
        font=dict(size=14, color="#666")
    )
    fig.update_layout(
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        plot_bgcolor="white"
    )
    return fig


def calculate_period_stats(source, group, column, periods):
    subset = source[source["pass_group"] == group].dropna(subset=[column])

    stats = (
        subset.groupby("period")[column]
        .agg(n="size", median="median")
        .reindex(periods)
    )

    stats["n"] = stats["n"].fillna(0)
    stats.loc[stats["n"] < MIN_FILMS, "median"] = np.nan
    return stats


def get_view3_note(mode):
    counting = (
        "A film with several genres is counted in each of them."
        if mode == "all"
        else "Each film is counted once, under the first genre TMDB lists for it."
    )

    return (
        "Dot and % = share that passes; band = 95% interval; "
        "darker shade = higher pass rate (white = 0%, black = 100%). "
        "Hollow dot = fewer than 15 films. "
        "The 12 genres with the most films (counting all genres) are shown. "
        f"{counting} Click a genre to filter Views 1 and 2."
    )


# CHARTS

def make_view1(source, selected_periods):
    axis = get_periods(selected_periods)

    counts = pd.crosstab(
        source["period"], source["clean_test"]
    ).reindex(index=axis, columns=LEVELS, fill_value=0)

    totals = counts.sum(axis=1)
    percentages = counts.div(totals.replace(0, np.nan), axis=0) * 100
    percentages.loc[totals < MIN_FILMS] = np.nan

    widths = [
        0.8 if totals[p] >= LOW_SAMPLE
        else 0.8 * max(totals[p] / LOW_SAMPLE, 0.3)
        for p in axis
    ]
    opacity = [1.0 if totals[p] >= LOW_SAMPLE else 0.45 for p in axis]

    fig = go.Figure()

    for level in LEVELS:
        marker = dict(
            color=COLORS[level],
            opacity=opacity,
            line=dict(color="white", width=1)
        )

        if level == "dubious":
            marker["pattern"] = dict(
                shape="/", fgcolor="#727276", bgcolor="#E6E6E8",
                size=6, solidity=0.45
            )

        fig.add_bar(
            x=axis, y=percentages[level], width=widths,
            name=LEVEL_NAMES[level], marker=marker,
            customdata=counts[level],
            hovertemplate=(
                "%{x}<br>" + LEVEL_NAMES[level]
                + ": %{y:.0f}% (%{customdata} films)<extra></extra>"
            )
        )

    for period in axis:
        star = "*" if totals[period] < LOW_SAMPLE else ""
        fig.add_annotation(
            x=period, y=103, text=f"n={totals[period]}{star}",
            showarrow=False, yanchor="bottom",
            font=dict(size=11, color="#555")
        )

    fig.update_layout(
        barmode="stack",
        plot_bgcolor="white",
        margin=dict(l=55, r=130, t=22, b=40),
        legend=dict(
            orientation="v", yanchor="top", y=1,
            xanchor="left", x=1.01, font=dict(size=11),
            bgcolor="rgba(0,0,0,0)", traceorder="reversed",
            itemclick=False, itemdoubleclick=False
        ),
        dragmode="select", selectdirection="h"
    )

    fig.update_yaxes(
        title="Share of films", ticksuffix="%", range=[0, 112],
        gridcolor="#eee", fixedrange=True
    )
    fig.update_xaxes(
        title="Release period (5 years)",
        categoryorder="array", categoryarray=axis, fixedrange=True
    )
    return fig


def make_view2(source, context, selected_periods, show_context,
               full_data, full_context):
    axis = get_periods(selected_periods)
    groups = ["Not pass", "Pass"]

    styles = {
        "Pass": (PASS_COLOR, "circle"),
        "Not pass": (NOT_PASS_COLOR, "triangle-up")
    }

    panels = [(1, "budget_m", "$M"), (2, "roi", "×")]

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.13,
        subplot_titles=(
            "What studios spend: median budget",
            "What they get back: median return per dollar"
        )
    )

    stats = {
        (row, group): calculate_period_stats(source, group, column, axis)
        for row, column, _ in panels
        for group in groups
    }

    # Use the full available data to keep chart scales consistent
    # when the selected periods or genre change.
    budget_values, return_values = [], []
    sources = [full_data, full_context] if show_context else [full_data]

    for _, column, _ in panels:
        for group in groups:
            for data_source in sources:
                values = calculate_period_stats(
                    data_source, group, column, PERIODS
                )["median"].dropna().tolist()

                if column == "budget_m":
                    budget_values.extend(values)
                else:
                    return_values.extend(values)

    for row, column, unit in panels:
        for group in groups:
            color, symbol = styles[group]

            if show_context:
                reference = calculate_period_stats(
                    context, group, column, axis
                )
                fig.add_trace(
                    go.Scatter(
                        x=axis, y=reference["median"], mode="lines",
                        opacity=0.25, line=dict(color=color, width=3),
                        hoverinfo="skip", showlegend=False
                    ),
                    row=row, col=1
                )

            current = stats[(row, group)]
            hollow = current["n"] < LOW_SAMPLE

            fig.add_trace(
                go.Scatter(
                    x=axis, y=current["median"], mode="lines+markers",
                    showlegend=False, cliponaxis=False,
                    line=dict(color=color, width=3.5),
                    marker=dict(
                        symbol=symbol, size=11,
                        color=["white" if small else color for small in hollow],
                        line=dict(color=color, width=2)
                    ),
                    customdata=current["n"],
                    hovertemplate=(
                        group + "<br>%{x}<br>Median: %{y:.1f}" + unit
                        + "<br>n = %{customdata:.0f} films<extra></extra>"
                    )
                ),
                row=row, col=1
            )

    legend_names = {
        "Pass": "Passes Bechdel",
        "Not pass": "Does not pass"
    }

    for group in groups:
        color, symbol = styles[group]
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers",
            name=legend_names[group],
            marker=dict(symbol=symbol, size=12, color=color)
        ))

    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers",
        name="Empty marker =<br>not enough data<br>(under 15 films)",
        marker=dict(
            symbol="circle", size=11, color="white",
            line=dict(color=PASS_COLOR, width=2)
        )
    ))

    fig.add_trace(
        go.Scatter(
            x=axis, y=[1] * len(axis), mode="lines+text",
            showlegend=False,
            line=dict(color="#888", width=1, dash="dash"),
            hoverinfo="skip",
            text=["Break-even (1×)"] + [""] * (len(axis) - 1),
            textposition="top right",
            textfont=dict(size=11, color="#666")
        ),
        row=2, col=1
    )

    budget_top = max(budget_values) * 1.15 if budget_values else 1
    top = max([10] + [value * 1.4 for value in return_values])
    bottom = min([0.5] + [value / 1.4 for value in return_values])

    # A log axis requires positive bounds.
    bottom = max(bottom, 0.001)

    ticks = [
        value for value in [0.1, 0.3, 1, 3, 10, 30, 100]
        if bottom <= value <= top
    ]

    fig.update_yaxes(
        title="Budget (2013 $M)", range=[0, budget_top],
        gridcolor="#eee", row=1, col=1
    )
    fig.update_yaxes(
        title="Gross ÷ budget (log)", type="log",
        range=[np.log10(bottom), np.log10(top)],
        tickvals=ticks, ticktext=[f"{value:g}×" for value in ticks],
        gridcolor="#eee", row=2, col=1
    )
    fig.update_yaxes(fixedrange=True)
    fig.update_xaxes(
        categoryorder="array", categoryarray=axis, fixedrange=True
    )
    fig.update_xaxes(title="Release period (5 years)", row=2, col=1)

    fig.update_layout(
        plot_bgcolor="white",
        margin=dict(l=65, r=150, t=28, b=40),
        legend=dict(
            orientation="v", yanchor="top", y=1,
            xanchor="left", x=1.01, font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
            itemclick=False, itemdoubleclick=False
        ),
        dragmode="select", selectdirection="h"
    )
    return fig


def make_view3(genre_data, selected_genre, all_films):
    data = genre_data[genre_data["genre_group"] != "Other"]

    stats = (
        data.groupby("genre_group")
        .agg(
            n=("clean_test", "size"),
            k=("clean_test", lambda values: (values == "ok").sum())
        )
        .reset_index()
    )

    if stats.empty:
        return empty_figure("No films match this selection")

    stats["p"] = stats["k"] / stats["n"]

    # 95% Wilson confidence intervals.
    z = 1.96
    denominator = 1 + z**2 / stats["n"]
    center = (stats["p"] + z**2 / (2 * stats["n"])) / denominator
    half_width = (
        z * np.sqrt(
            stats["p"] * (1 - stats["p"]) / stats["n"]
            + z**2 / (4 * stats["n"]**2)
        ) / denominator
    )

    stats["lo"] = center - half_width
    stats["hi"] = center + half_width
    stats = stats.sort_values("p", ascending=False).reset_index(drop=True)

    stats["label"] = (
        stats["genre_group"] + "  (n=" + stats["n"].astype(str) + ")"
    )

    # Calculate the overall rate per film, not per genre.
    overall_rate = (all_films["clean_test"] == "ok").mean()

    opacity = [
        1.0 if selected_genre in (None, name) else DIM_OPACITY
        for name in stats["genre_group"]
    ]
    shades = sample_colorscale(GENRE_COLOR_SCALE, list(stats["p"]))
    hollow = stats["n"] < LOW_SAMPLE

    fig = go.Figure()

    fig.add_bar(
        y=stats["label"],
        x=(stats["hi"] - stats["lo"]) * 100,
        base=stats["lo"] * 100,
        orientation="h", width=0.66,
        marker=dict(
            color=shades, opacity=opacity,
            line=dict(color="#333", width=1)
        ),
        hoverinfo="skip", showlegend=False
    )

    fig.add_scatter(
        y=stats["label"], x=stats["p"] * 100,
        mode="markers", showlegend=False,
        marker=dict(
            size=10, opacity=opacity,
            color=["white" if small else "#111" for small in hollow],
            line=dict(
                color=["#111" if small else "white" for small in hollow],
                width=2
            )
        ),
        customdata=np.c_[
            stats["n"], stats["k"], stats["lo"] * 100, stats["hi"] * 100
        ],
        hovertemplate=(
            "%{y}<br>Passes: %{x:.0f}% "
            "(%{customdata[1]:.0f} of %{customdata[0]:.0f} films)"
            "<br>95% interval: %{customdata[2]:.0f}% "
            "to %{customdata[3]:.0f}%<extra></extra>"
        )
    )

    for label, high, rate, alpha in zip(
        stats["label"], stats["hi"], stats["p"], opacity
    ):
        fig.add_annotation(
            x=high * 100, y=label, text=f"<b>{rate:.0%}</b>",
            xanchor="left", xshift=14, showarrow=False,
            font=dict(size=13, color="#222"), opacity=alpha
        )

    fig.add_vline(
        x=overall_rate * 100,
        line=dict(color="#222", width=1.5, dash="dash")
    )
    fig.add_annotation(
        x=overall_rate * 100, y=1.0, yref="paper",
        yanchor="bottom", xanchor="center", showarrow=False,
        text=f"All films: {overall_rate:.0%}",
        font=dict(size=12, color="#222")
    )

    fig.update_layout(
        plot_bgcolor="white", transition=TRANSITION,
        margin=dict(l=140, r=20, t=40, b=60),
        xaxis=dict(
            title="Share of films that pass",
            range=[0, 100], ticksuffix="%", gridcolor="#eee"
        ),
        yaxis=dict(
            autorange="reversed",
            categoryorder="array",
            categoryarray=list(stats["label"])
        )
    )
    return fig


# DASHBOARD LAYOUT

CARD_STYLE = {
    "background": "white", "border": "1px solid #d9d9d9",
    "borderRadius": "8px", "padding": "10px 14px",
    "display": "flex", "flexDirection": "column", "minHeight": "0"
}

COLUMN_STYLE = {
    "display": "flex", "flexDirection": "column",
    "gap": "12px", "minHeight": "0"
}

LABEL_STYLE = {
    "fontSize": "12px", "color": "#666",
    "textTransform": "uppercase", "letterSpacing": "0.05em"
}

HEADING_STYLE = {
    "fontSize": "15px", "fontWeight": "600",
    "margin": "2px 0 4px 0", "lineHeight": "1.25",
    "color": "#08306B"
}

NOTE_STYLE = {
    "fontSize": "11px", "color": "#666",
    "margin": "4px 0 0 0", "lineHeight": "1.3"
}


def create_card(label, title, graph_id, note, height,
                show_drag_hint=False, extra=None):
    drag_hint = (
        [html.Span([
            html.Span("↔", className="arrows"),
            " Drag across years to filter all views"
        ], className="drag-pill")]
        if show_drag_hint else []
    )

    children = [
        html.Div([html.Span(label)] + drag_hint, style=LABEL_STYLE),
        html.H3(title, style=HEADING_STYLE)
    ]

    if extra is not None:
        children.append(extra)

    children.extend([
        html.Div(
            dcc.Graph(
                id=graph_id, style={"height": "100%"},
                config={"displayModeBar": False, "responsive": True}
            ),
            style={"flex": "1", "minHeight": "0"}
        ),
        html.P(note, id=f"{graph_id}-note", style=NOTE_STYLE)
    ])

    return html.Div(
        children, style={**CARD_STYLE, "flex": height}
    )


view2_note = (
    "Medians per 5-year period. Hollow marker = fewer than 15 films; "
    "no line under 5. Gross is worldwide, not profit; all dollars "
    "are 2013 dollars. Not pass = the four other levels, Dubious included. "
    "Faded lines = all genres (shown when a genre is selected). "
    f"Return covers only {films['roi'].notna().sum():,} "
    f"of {len(films):,} films with a known gross and budget, "
    "from one matched list that ends in 2013, so it is not a random "
    "sample of all films. The headline describes all films."
)

about_section = html.Details(
    style={"position": "relative"},
    children=[
        html.Summary(
            "About the Bechdel test",
            style={
                "cursor": "pointer", "fontWeight": "600",
                "color": "#08306B", "fontSize": "13px"
            }
        ),
        html.Div(
            style={
                "position": "absolute", "right": "0", "top": "26px",
                "width": "380px", "zIndex": "20", "background": "white",
                "border": "1px solid #999", "borderRadius": "6px",
                "padding": "10px 12px", "fontSize": "13px",
                "lineHeight": "1.45",
                "boxShadow": "0 4px 14px rgba(0,0,0,.25)"
            },
            children=[
                (
                    "A film passes if it has (1) at least two named women who "
                    "(2) talk to each other (3) about something besides a man. "
                    "It's a rough proxy for how prominent women are on screen, "
                    "not a judgement of the film."
                ),
                html.Div(html.B("Category meanings:"), style={"marginTop": "8px"}),
                html.Ul(
                    [html.Li([html.B(name + ": "), description])
                     for name, description in GLOSSARY],
                    style={"margin": "4px 0 0 18px", "padding": 0}
                ),
                html.Div(
                    [
                        html.B("Data: "),
                        (
                            "1,794 films, 1970–2013 (FiveThirtyEight). "
                            "Budget and gross are in 2013 dollars. Genres from TMDB. "
                            "View 3 shows the 12 genres with the most films. "
                            "You can count each film under all of its genres, "
                            "or only under its first listed genre."
                        )
                    ],
                    style={"marginTop": "8px"}
                )
            ]
        )
    ]
)

controls_card = html.Div(
    style={**CARD_STYLE, "flex": "none", "position": "relative"},
    children=[
        html.Div(
            HINT,
            style={
                "color": "#222", "fontSize": "13px",
                "fontWeight": "600", "marginBottom": "8px"
            }
        ),
        html.Div(
            style={"display": "flex", "alignItems": "center", "gap": "12px"},
            children=[
                html.Button("Reset", id="reset", n_clicks=0),
                html.Div(
                    id="status",
                    style={"fontWeight": "600", "color": "#08306B", "flex": "1"}
                ),
                about_section
            ]
        )
    ]
)

genre_controls = html.Div(
    style={
        "display": "flex", "alignItems": "center", "gap": "10px",
        "fontSize": "13px", "marginBottom": "4px"
    },
    children=[
        html.Span("Count each film under:", style={"color": "#444"}),
        dcc.RadioItems(
            id="genre_mode", value="all", inline=True,
            options=[
                {"label": "all its genres", "value": "all"},
                {"label": "its first genre only", "value": "first"}
            ],
            inputStyle={"marginLeft": "0", "marginRight": "4px"},
            labelStyle={"marginRight": "14px"}
        )
    ]
)

# The layout is constructed once. Callbacks update only the figures and status.
app = Dash(__name__)
app.title = "Bechdel Dashboard"

app.layout = html.Div(
    style={
        "fontFamily": "Arial, sans-serif", "background": "#f3f5f8",
        "padding": "12px 18px", "boxSizing": "border-box",
        "height": "100vh", "minHeight": "720px",
        "display": "flex", "flexDirection": "column"
    },
    children=[
        dcc.Store(
            id="state",
            data={"periods": [], "genre": None, "mode": "all"}
        ),
        html.H1(
            TITLE,
            style={"fontSize": "22px", "margin": "0", "color": "#08306B"}
        ),
        html.Div(
            SUBTITLE,
            style={"color": "#555", "margin": "2px 0 8px 0", "fontSize": "13px"}
        ),
        html.Div(
            style={
                "display": "grid",
                "gridTemplateColumns": "1.6fr 1fr",
                "gridTemplateRows": "minmax(0, 1fr)",
                "gap": "12px", "flex": "1", "minHeight": "0"
            },
            children=[
                html.Div(
                    style=COLUMN_STYLE,
                    children=[
                        create_card(
                            VIEW1_LABEL, VIEW1_TITLE, "view1",
                            (
                                "Dubious (hatched) counts as not passing. "
                                "Narrow, faded bar or * = fewer than 15 films; "
                                "bars are hidden under 5 films. "
                                "Drag across periods to filter every view; "
                                "double-click to clear. "
                                "The headline describes all films."
                            ),
                            "2 1 0", show_drag_hint=True
                        ),
                        create_card(
                            VIEW2_LABEL, VIEW2_TITLE, "view2",
                            view2_note, "3 1 0", show_drag_hint=True
                        )
                    ]
                ),
                html.Div(
                    style=COLUMN_STYLE,
                    children=[
                        controls_card,
                        create_card(
                            VIEW3_LABEL, VIEW3_TITLE, "view3",
                            get_view3_note("all"), "1", extra=genre_controls
                        )
                    ]
                )
            ]
        )
    ]
)


# CALLBACKS

@app.callback(
    Output("state", "data"),
    Output("view3", "clickData"),
    Input("view1", "selectedData"),
    Input("view2", "selectedData"),
    Input("view3", "clickData"),
    Input("reset", "n_clicks"),
    Input("genre_mode", "value"),
    State("state", "data"),
    prevent_initial_call=True
)
def update_state(select1, select2, click3, _reset_clicks, mode, state):
    state = state or {"periods": [], "genre": None, "mode": "all"}
    periods = list(state["periods"])
    genre = state["genre"]
    trigger = ctx.triggered_id

    if trigger == "reset":
        periods, genre = [], None

    elif trigger == "genre_mode":
        genre = None

    elif trigger in ("view1", "view2"):
        selection = select1 if trigger == "view1" else select2
        new_periods = get_selected_periods(selection, get_periods(periods))

        if new_periods is None:
            raise PreventUpdate

        periods = new_periods

    elif trigger == "view3":
        if not click3 or not click3.get("points"):
            raise PreventUpdate

        selected_name = click3["points"][0]["y"].split("  (n=")[0]
        genre = None if genre == selected_name else selected_name

    else:
        raise PreventUpdate

    return {"periods": periods, "genre": genre, "mode": mode}, None


@app.callback(
    Output("view1", "figure"),
    Output("view2", "figure"),
    Output("view3", "figure"),
    Output("status", "children"),
    Output("view3-note", "children"),
    Input("state", "data")
)
def draw_dashboard(state):
    periods = state["periods"]
    genre = state["genre"]
    mode = state["mode"]

    filtered_films = filter_data(
        films, genre=genre, periods=periods, mode=mode
    )

    genre_source = films_by_genre if mode == "all" else films
    genre_data = filter_data(genre_source, periods=periods)
    context_data = filter_data(films, periods=periods)

    fig1 = make_view1(filtered_films, periods)

    fig2 = make_view2(
        filtered_films,
        context_data,
        periods,
        show_context=genre is not None,
        full_data=filter_data(films, genre=genre, mode=mode),
        full_context=films
    )

    fig3 = make_view3(genre_data, genre, context_data)

    status_parts = [genre + " films" if genre else "all genres"]
    status_parts.append(
        "years: " + ", ".join(sorted(periods)) if periods else "all years"
    )

    return (
        fig1, fig2, fig3,
        "Showing: " + " · ".join(status_parts),
        get_view3_note(mode)
    )


# APP ENTRY POINT

app.index_string = app.index_string.replace(
    "</head>",
    """<style>
    body {
        margin: 0;
        background: #f3f5f8;
    }

    .drag-pill {
        background: #222;
        color: white;
        border-radius: 12px;
        padding: 2px 10px;
        font-size: 11px;
        font-weight: 600;
        white-space: nowrap;
        float: right;
        text-transform: none;
        letter-spacing: 0;
    }

    .drag-pill .arrows {
        display: inline-block;
        animation: slide 1.2s ease-in-out 5;
    }

    @keyframes slide {
        0%, 100% { transform: translateX(-3px); }
        50% { transform: translateX(3px); }
    }
    </style></head>"""
)

server = app.server

if __name__ == "__main__":
    app.run(debug=False)
