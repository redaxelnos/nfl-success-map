"""Pure Power Rankings leaderboard and EPA Tiers scatter chart helpers.

Kept free of Streamlit runtime side effects so unit tests can verify CSV schema
backward compatibility, conference/division/text filtering, default Elo sorting,
and accessible Vega-Lite scatter chart specifications directly.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from a11y_helpers import get_audit_bar_palette
from nfl_utils import NFL_DIVISIONS, TEAM_CONF, TEAM_DIV

CONFERENCE_OPTIONS: tuple[str, ...] = ("All", "AFC", "NFC")
ALL_DIVISIONS_LABEL: str = "All Divisions"

LEADERBOARD_DISPLAY_COLUMNS: tuple[str, ...] = (
    "Rank",
    "Team",
    "Conference",
    "Division",
    "Elo Rating",
    "Offense Rank",
    "Defense Rank",
    "Turnover Margin",
    "SOS",
    "Base Playoff %",
    "Adjusted Playoff %",
)


def get_division_options(conference: str = "All") -> list[str]:
    """Return Division dropdown options scoped to the selected conference."""
    conf = str(conference).strip().upper()
    if conf in {"AFC", "NFC"}:
        return [ALL_DIVISIONS_LABEL, *[d for d in NFL_DIVISIONS if d.startswith(f"{conf} ")]]
    return [ALL_DIVISIONS_LABEL, *NFL_DIVISIONS]


def prepare_power_rankings_df(df_teams: pd.DataFrame) -> pd.DataFrame:
    """Normalize, enrich with Conf/Div, sort by Rating descending, and rank all teams."""
    if df_teams is None or df_teams.empty:
        return pd.DataFrame(
            columns=[
                "Rank",
                "abbr",
                "team",
                "Conf",
                "Div",
                "Rating",
                "Off",
                "Def",
                "TO",
                "SOS",
                "BasePlayoff",
                "adjusted_playoff",
                "OffEPA",
                "DefEPA",
            ]
        )

    df = df_teams.copy()
    abbr_series = df["abbr"].astype(str).str.strip().str.upper() if "abbr" in df.columns else ""
    df["abbr"] = abbr_series

    fallback_conf = df["abbr"].map(TEAM_CONF).fillna("Unknown")
    if "Conf" in df.columns:
        conf_clean = df["Conf"].astype("object").where(df["Conf"].notna(), None)
        conf_clean = conf_clean.apply(
            lambda v: str(v).strip().upper() if v is not None and str(v).strip() else None
        )
        df["Conf"] = conf_clean.fillna(fallback_conf)
    else:
        df["Conf"] = fallback_conf

    fallback_div = df["abbr"].map(TEAM_DIV).fillna("Unknown")
    if "Div" in df.columns:
        div_clean = df["Div"].astype("object").where(df["Div"].notna(), None)
        div_clean = div_clean.apply(
            lambda v: str(v).strip() if v is not None and str(v).strip() else None
        )
        df["Div"] = div_clean.fillna(fallback_div)
    else:
        df["Div"] = fallback_div

    for num_col, default_val in [
        ("Rating", 1500.0),
        ("BasePlayoff", 50.0),
    ]:
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce").fillna(default_val)
        else:
            df[num_col] = default_val

    if "adjusted_playoff" in df.columns:
        df["adjusted_playoff"] = pd.to_numeric(df["adjusted_playoff"], errors="coerce").fillna(
            df["BasePlayoff"]
        )
    else:
        df["adjusted_playoff"] = df["BasePlayoff"]

    for int_col, default_int in [("Off", 16), ("Def", 16), ("TO", 0)]:
        if int_col in df.columns:
            df[int_col] = (
                pd.to_numeric(df[int_col], errors="coerce").fillna(default_int).astype(int)
            )
        else:
            df[int_col] = default_int

    if "SOS" in df.columns:
        df["SOS"] = df["SOS"].apply(
            lambda v: "N/A" if pd.isna(v) or str(v).strip().lower() in {"", "nan"} else str(v)
        )
    else:
        df["SOS"] = "N/A"

    for epa_col in ("OffEPA", "DefEPA"):
        if epa_col in df.columns:
            df[epa_col] = pd.to_numeric(df[epa_col], errors="coerce")
        else:
            df[epa_col] = float("nan")

    if "team" not in df.columns:
        df["team"] = df["abbr"]

    df = df.sort_values(
        by=["Rating", "BasePlayoff", "abbr"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    df["Rank"] = range(1, len(df) + 1)
    return df


def filter_power_rankings(
    df: pd.DataFrame,
    *,
    conference: str = "All",
    division: str = ALL_DIVISIONS_LABEL,
    query: str = "",
) -> pd.DataFrame:
    """Filter prepared power rankings by Conference, Division, and team search query."""
    if df is None or df.empty:
        return df.copy() if df is not None else pd.DataFrame()

    mask = pd.Series(True, index=df.index)

    conf = str(conference or "All").strip().upper()
    if conf in {"AFC", "NFC"} and "Conf" in df.columns:
        mask &= df["Conf"].astype(str).str.upper() == conf

    div = str(division or ALL_DIVISIONS_LABEL).strip()
    if div and div.lower() not in {"all", ALL_DIVISIONS_LABEL.lower()} and "Div" in df.columns:
        div_series = df["Div"].astype(str).str.strip()
        if div.lower() in {"east", "north", "south", "west"}:
            mask &= div_series.str.lower().str.endswith(f" {div.lower()}")
        else:
            mask &= div_series.str.lower() == div.lower()

    q = str(query or "").strip().lower()
    if q:
        team_match = (
            df["team"].astype(str).str.lower().str.contains(q, regex=False)
            if "team" in df.columns
            else pd.Series(False, index=df.index)
        )
        abbr_match = (
            df["abbr"].astype(str).str.lower().str.contains(q, regex=False)
            if "abbr" in df.columns
            else pd.Series(False, index=df.index)
        )
        mask &= team_match | abbr_match

    return df.loc[mask].reset_index(drop=True)


def build_leaderboard_display_df(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Build the display DataFrame for the Power Rankings sortable leaderboard."""
    if filtered_df is None or filtered_df.empty:
        return pd.DataFrame(columns=list(LEADERBOARD_DISPLAY_COLUMNS))

    return pd.DataFrame(
        {
            "Rank": filtered_df["Rank"].astype(int),
            "Team": filtered_df["team"].astype(str),
            "Conference": filtered_df["Conf"].astype(str),
            "Division": filtered_df["Div"].astype(str),
            "Elo Rating": filtered_df["Rating"].astype(float).round(1),
            "Offense Rank": filtered_df["Off"].astype(int),
            "Defense Rank": filtered_df["Def"].astype(int),
            "Turnover Margin": filtered_df["TO"].astype(int),
            "SOS": filtered_df["SOS"].astype(str),
            "Base Playoff %": filtered_df["BasePlayoff"].astype(float).round(1),
            "Adjusted Playoff %": filtered_df["adjusted_playoff"].astype(float).round(1),
        }
    )


def has_epa_columns(df: pd.DataFrame) -> bool:
    """Return True when both OffEPA and DefEPA contain at least two valid numeric rows."""
    if df is None or df.empty:
        return False
    if "OffEPA" not in df.columns or "DefEPA" not in df.columns:
        return False
    off_valid = pd.to_numeric(df["OffEPA"], errors="coerce").notna()
    def_valid = pd.to_numeric(df["DefEPA"], errors="coerce").notna()
    return int((off_valid & def_valid).sum()) >= 2


def build_epa_tiers_chart_spec(
    filtered_df: pd.DataFrame,
    league_df: pd.DataFrame,
    *,
    theme: str = "light",
    selected_team: str | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, str, str, bool]:
    """Build a WCAG 2.2 AA Vega-Lite scatter chart spec, data table, caption, and summary.

    Uses ``OffEPA`` vs. ``DefEPA`` when available in ``league_df``; otherwise falls
    back gracefully to ``Off`` Rank vs. ``Def`` Rank with inverted axes so that the
    top-right quadrant always represents Contenders (strong offense and strong defense).
    """
    use_epa = has_epa_columns(league_df)
    palette = get_audit_bar_palette(theme)
    afc_color, nfc_color = palette[0], palette[1]
    is_dark = str(theme).strip().lower() == "dark"
    rule_color = "#8B92A5" if is_dark else "#6E7385"
    quad_color = "#C7CBD6" if is_dark else "#4A4E5C"
    label_color = "#FAFAFA" if is_dark else "#31333F"
    highlight_color = "#FF5C77" if is_dark else "#BB0027"

    if use_epa:
        x_col, y_col = "OffEPA", "DefEPA"
        x_title = "Offensive Early-Down Pass EPA / Play (Higher = Better)"
        y_title = "Defensive Success Rate Allowed (Lower = Better)"
        x_reverse = False
        y_reverse = True

        league_x = pd.to_numeric(league_df[x_col], errors="coerce").dropna()
        league_y = pd.to_numeric(league_df[y_col], errors="coerce").dropna()
        avg_x = float(league_x.mean()) if not league_x.empty else 0.0
        avg_y = float(league_y.mean()) if not league_y.empty else 0.45

        x_span = max(float(league_x.max() - league_x.min()), 0.1) if not league_x.empty else 0.4
        y_span = max(float(league_y.max() - league_y.min()), 0.06) if not league_y.empty else 0.2
        x_min = float(league_x.min()) - 0.12 * x_span if not league_x.empty else -0.2
        x_max = float(league_x.max()) + 0.12 * x_span if not league_x.empty else 0.2
        y_min = float(league_y.min()) - 0.12 * y_span if not league_y.empty else 0.35
        y_max = float(league_y.max()) + 0.12 * y_span if not league_y.empty else 0.55

        # Because y_reverse=True, y_min is at the TOP and y_max is at the BOTTOM.
        # Because x_reverse=False, x_min is at the LEFT and x_max is at the RIGHT.
        left_x, right_x = x_min, x_max
        top_y, bottom_y = y_min, y_max
        x_fmt, y_fmt = "+.3f", ".3f"
    else:
        x_col, y_col = "Off", "Def"
        x_title = "Offense Rank (Lower = Better, #1 on Right)"
        y_title = "Defense Rank (Lower = Better, #1 at Top)"
        x_reverse = True
        y_reverse = True

        avg_x = 16.5
        avg_y = 16.5
        x_min, x_max = 0.0, 33.5
        y_min, y_max = 0.0, 33.5

        # Both axes reversed: x_max is LEFT, x_min is RIGHT; y_min is TOP, y_max is BOTTOM.
        left_x, right_x = x_max, x_min
        top_y, bottom_y = y_min, y_max
        x_fmt, y_fmt = "d", "d"

    plot_df = filtered_df.copy()
    plot_df["x_val"] = pd.to_numeric(plot_df[x_col], errors="coerce")
    plot_df["y_val"] = pd.to_numeric(plot_df[y_col], errors="coerce")
    plot_df = plot_df[plot_df["x_val"].notna() & plot_df["y_val"].notna()].copy()

    records: list[dict[str, Any]] = []
    for _, row in plot_df.iterrows():
        records.append(
            {
                "abbr": str(row["abbr"]),
                "team": str(row["team"]),
                "Conf": str(row["Conf"]),
                "Div": str(row["Div"]),
                "Rating": round(float(row["Rating"]), 1),
                "Off": int(row["Off"]),
                "Def": int(row["Def"]),
                "x_val": float(row["x_val"]),
                "y_val": float(row["y_val"]),
                "is_selected": bool(selected_team and str(row["team"]) == str(selected_team)),
            }
        )

    quadrant_labels = [
        {
            "x_val": right_x,
            "y_val": top_y,
            "label": "Contenders",
            "align": "right",
            "dx": -8,
            "dy": 14,
        },
        {
            "x_val": left_x,
            "y_val": top_y,
            "label": "Defensive Grinders",
            "align": "left",
            "dx": 8,
            "dy": 14,
        },
        {
            "x_val": right_x,
            "y_val": bottom_y,
            "label": "High-Powered Offense",
            "align": "right",
            "dx": -8,
            "dy": -8,
        },
        {
            "x_val": left_x,
            "y_val": bottom_y,
            "label": "Rebuilding",
            "align": "left",
            "dx": 8,
            "dy": -8,
        },
    ]

    x_scale = {"domain": [x_min, x_max], "reverse": x_reverse, "nice": False}
    y_scale = {"domain": [y_min, y_max], "reverse": y_reverse, "nice": False}

    tooltip_fields = [
        {"field": "team", "type": "nominal", "title": "Team"},
        {"field": "Conf", "type": "nominal", "title": "Conference"},
        {"field": "Div", "type": "nominal", "title": "Division"},
        {"field": "Rating", "type": "quantitative", "title": "Elo Rating", "format": ".1f"},
        {
            "field": "x_val",
            "type": "quantitative",
            "title": "Off EPA/Play" if use_epa else "Offense Rank",
            "format": x_fmt,
        },
        {
            "field": "y_val",
            "type": "quantitative",
            "title": "Def Success Rate" if use_epa else "Defense Rank",
            "format": y_fmt,
        },
    ]

    layers: list[dict[str, Any]] = [
        # Vertical league-average dashed line
        {
            "data": {"values": [{"avg_x": avg_x}]},
            "mark": {"type": "rule", "strokeDash": [5, 4], "strokeWidth": 1.2, "color": rule_color},
            "encoding": {"x": {"field": "avg_x", "type": "quantitative", "scale": x_scale}},
        },
        # Horizontal league-average dashed line
        {
            "data": {"values": [{"avg_y": avg_y}]},
            "mark": {"type": "rule", "strokeDash": [5, 4], "strokeWidth": 1.2, "color": rule_color},
            "encoding": {"y": {"field": "avg_y", "type": "quantitative", "scale": y_scale}},
        },
        # Corner quadrant labels (split by alignment so Vega-Lite applies align cleanly)
        {
            "data": {"values": [q for q in quadrant_labels if q["align"] == "right"]},
            "mark": {
                "type": "text",
                "align": "right",
                "dx": -8,
                "fontSize": 11,
                "fontWeight": 600,
                "color": quad_color,
            },
            "encoding": {
                "x": {"field": "x_val", "type": "quantitative", "scale": x_scale},
                "y": {"field": "y_val", "type": "quantitative", "scale": y_scale},
                "text": {"field": "label", "type": "nominal"},
            },
        },
        {
            "data": {"values": [q for q in quadrant_labels if q["align"] == "left"]},
            "mark": {
                "type": "text",
                "align": "left",
                "dx": 8,
                "fontSize": 11,
                "fontWeight": 600,
                "color": quad_color,
            },
            "encoding": {
                "x": {"field": "x_val", "type": "quantitative", "scale": x_scale},
                "y": {"field": "y_val", "type": "quantitative", "scale": y_scale},
                "text": {"field": "label", "type": "nominal"},
            },
        },
        # Conference-encoded scatter points (color + shape for WCAG SC 1.4.1)
        {
            "data": {"values": records},
            "mark": {"type": "point", "filled": True, "size": 95, "opacity": 0.92},
            "encoding": {
                "x": {
                    "field": "x_val",
                    "type": "quantitative",
                    "title": x_title,
                    "scale": x_scale,
                    "axis": {"grid": False},
                },
                "y": {
                    "field": "y_val",
                    "type": "quantitative",
                    "title": y_title,
                    "scale": y_scale,
                    "axis": {"grid": False},
                },
                "color": {
                    "field": "Conf",
                    "type": "nominal",
                    "title": "Conference",
                    "scale": {"domain": ["AFC", "NFC"], "range": [afc_color, nfc_color]},
                    "legend": {"orient": "top", "direction": "horizontal", "title": None},
                },
                "shape": {
                    "field": "Conf",
                    "type": "nominal",
                    "title": "Conference",
                    "scale": {"domain": ["AFC", "NFC"], "range": ["circle", "diamond"]},
                },
                "tooltip": tooltip_fields,
            },
        },
        # Team abbreviation labels next to markers
        {
            "data": {"values": records},
            "mark": {
                "type": "text",
                "align": "left",
                "baseline": "middle",
                "dx": 7,
                "fontSize": 11,
                "fontWeight": 600,
                "color": label_color,
            },
            "encoding": {
                "x": {"field": "x_val", "type": "quantitative", "scale": x_scale},
                "y": {"field": "y_val", "type": "quantitative", "scale": y_scale},
                "text": {"field": "abbr", "type": "nominal"},
            },
        },
    ]

    selected_records = [r for r in records if r["is_selected"]]
    if selected_records:
        layers.append(
            {
                "data": {"values": selected_records},
                "mark": {
                    "type": "point",
                    "filled": False,
                    "size": 240,
                    "strokeWidth": 2.5,
                    "color": highlight_color,
                },
                "encoding": {
                    "x": {"field": "x_val", "type": "quantitative", "scale": x_scale},
                    "y": {"field": "y_val", "type": "quantitative", "scale": y_scale},
                    "tooltip": tooltip_fields,
                },
            }
        )

    spec: dict[str, Any] = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "height": 400,
        "padding": {"left": 8, "right": 12, "top": 12, "bottom": 8},
        "layer": layers,
        "config": {"view": {"stroke": "#e6eaf1" if not is_dark else "#262730"}},
    }

    if use_epa:
        table_df = (
            plot_df[["team", "Conf", "Div", "Rating", "OffEPA", "DefEPA"]]
            .rename(
                columns={
                    "Conf": "Conference",
                    "Div": "Division",
                    "Rating": "Elo Rating",
                    "OffEPA": "Off EPA/Play",
                    "DefEPA": "Def Success Rate",
                }
            )
            .set_index("team")
        )
        caption = (
            "Markers encode conference by both color and shape: **AFC** (circles) vs. **NFC** "
            "(diamonds). Dashed lines mark league-average Offensive Early-Down Pass EPA and "
            "Defensive Success Rate Allowed; top-right **Contenders** pair above-average offense "
            "with stingy defense."
        )
        top_team = plot_df.iloc[0]["team"] if not plot_df.empty else "N/A"
        summary = (
            f"Offensive vs. Defensive EPA Tiers across {len(plot_df)} team(s) "
            f"(league avg Off EPA {avg_x:+.3f}, Def Success Rate {avg_y:.3f}). "
            f"Top-rated team shown: {top_team}."
        )
    else:
        table_df = (
            plot_df[["team", "Conf", "Div", "Rating", "Off", "Def"]]
            .rename(
                columns={
                    "Conf": "Conference",
                    "Div": "Division",
                    "Rating": "Elo Rating",
                    "Off": "Offense Rank",
                    "Def": "Defense Rank",
                }
            )
            .set_index("team")
        )
        caption = (
            "Legacy `team_rankings.csv` snapshot detected (raw `OffEPA` and `DefEPA` columns "
            "absent): displaying **Offense Rank vs. Defense Rank** with inverted axes (#1 Offense "
            "on right, #1 Defense at top). **AFC** teams use circles and **NFC** teams use diamonds."
        )
        top_team = plot_df.iloc[0]["team"] if not plot_df.empty else "N/A"
        summary = (
            f"Offense Rank vs. Defense Rank fallback across {len(plot_df)} team(s) "
            f"(league midpoint #16.5). Top-rated team shown: {top_team}."
        )

    return spec, table_df, caption, summary, use_epa
