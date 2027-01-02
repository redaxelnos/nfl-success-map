"""Unit tests for the Power Rankings tab, EPA Tiers chart, shared mappings, and Elo tooltips."""

from __future__ import annotations

import ast
from collections import Counter
from html import escape as html_escape
from pathlib import Path
from unittest.mock import MagicMock, patch

import folium
import pandas as pd
import pytest

import a11y_helpers
import update_model
from feed_status import build_adjusted_rankings_csv
from forecast_state import (
    init_forecast_session_state,
    queue_power_rankings_selection,
    sync_pending_team_and_forecast_state,
)
from nfl_utils import AFC_TEAMS, NFC_TEAMS, NFL_DIVISIONS, TEAM_CONF, TEAM_DIV
from power_rankings import (
    ALL_DIVISIONS_LABEL,
    LEADERBOARD_DISPLAY_COLUMNS,
    build_epa_tiers_chart_spec,
    build_leaderboard_display_df,
    filter_power_rankings,
    get_division_options,
    has_epa_columns,
    prepare_power_rankings_df,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "app.py"


LEGACY_TEAM_RANKINGS_COLUMNS = ["abbr", "Off", "Def", "TO", "SOS", "Rating", "BasePlayoff"]


def _make_legacy_32_team_df() -> pd.DataFrame:
    """Build a 32-team DataFrame matching the legacy 7-column team_rankings.csv schema."""
    rankings = pd.read_csv(REPO_ROOT / "team_rankings.csv")[LEGACY_TEAM_RANKINGS_COLUMNS].copy()
    rankings["team"] = rankings["abbr"].apply(lambda a: f"Team {a}")
    return rankings


def _make_epa_32_team_df() -> pd.DataFrame:
    """Build a 32-team DataFrame with the expanded 11-column schema including OffEPA/DefEPA."""
    df = _make_legacy_32_team_df()
    df["OffEPA"] = ((33 - df["Off"]) / 100.0) - 0.16
    df["DefEPA"] = (df["Def"] - 16.5) / 100.0
    df["Conf"] = df["abbr"].map(TEAM_CONF)
    df["Div"] = df["abbr"].map(TEAM_DIV)
    df["adjusted_playoff"] = df["BasePlayoff"]
    return df


def _load_build_nfl_map():
    """Compile build_nfl_map from app.py without executing top-level Streamlit calls."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "build_nfl_map"
    )
    func_node = ast.FunctionDef(
        name=func_node.name,
        args=func_node.args,
        body=func_node.body,
        decorator_list=[],
        returns=func_node.returns,
        type_comment=func_node.type_comment,
    )
    module = ast.Module(body=[func_node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "folium": folium,
        "html_escape": html_escape,
        "create_accessible_team_marker": a11y_helpers.create_accessible_team_marker,
        "add_map_a11y_attributes": a11y_helpers.add_map_a11y_attributes,
        "DEFAULT_MAP_ACCESSIBLE_TITLE": a11y_helpers.DEFAULT_MAP_ACCESSIBLE_TITLE,
        "resolve_map_tiles": lambda _url=None, carto_api_key=None: ("CartoDB positron", None),
    }
    exec(compile(module, str(APP_PATH), "exec"), namespace)
    return namespace["build_nfl_map"]


def test_shared_conference_and_division_mappings_cover_all_32_teams():
    assert len(AFC_TEAMS) == 16
    assert len(NFC_TEAMS) == 16
    assert AFC_TEAMS.isdisjoint(NFC_TEAMS)
    assert len(TEAM_CONF) == 32
    assert set(TEAM_CONF) == AFC_TEAMS | NFC_TEAMS
    assert len(NFL_DIVISIONS) == 8
    assert set(TEAM_DIV) == set(TEAM_CONF)

    div_counts = Counter(TEAM_DIV.values())
    assert set(div_counts) == set(NFL_DIVISIONS)
    assert all(count == 4 for count in div_counts.values())

    for abbr, div in TEAM_DIV.items():
        assert div.startswith(f"{TEAM_CONF[abbr]} ")

    # update_model re-exports the exact same mappings from nfl_utils
    assert update_model.AFC_TEAMS == AFC_TEAMS
    assert update_model.NFC_TEAMS == NFC_TEAMS
    assert update_model.TEAM_CONF == TEAM_CONF
    assert update_model.TEAM_DIV == TEAM_DIV


def test_prepare_power_rankings_legacy_csv_backward_compatibility():
    legacy_df = _make_legacy_32_team_df()
    assert "Conf" not in legacy_df.columns
    assert "Div" not in legacy_df.columns
    assert "OffEPA" not in legacy_df.columns
    assert "DefEPA" not in legacy_df.columns

    prepared = prepare_power_rankings_df(legacy_df)
    assert len(prepared) == 32
    assert prepared["Rank"].tolist() == list(range(1, 33))
    assert prepared["Rating"].is_monotonic_decreasing
    assert set(prepared["Conf"]) == {"AFC", "NFC"}
    assert set(prepared["Div"]) == set(NFL_DIVISIONS)
    assert not has_epa_columns(prepared)

    display_df = build_leaderboard_display_df(prepared)
    assert tuple(display_df.columns) == LEADERBOARD_DISPLAY_COLUMNS
    assert len(display_df) == 32


def test_conference_division_and_text_filtering():
    df = prepare_power_rankings_df(_make_epa_32_team_df())

    afc_df = filter_power_rankings(df, conference="AFC")
    assert len(afc_df) == 16
    assert set(afc_df["Conf"]) == {"AFC"}

    nfc_west_df = filter_power_rankings(df, conference="NFC", division="NFC West")
    assert len(nfc_west_df) == 4
    assert set(nfc_west_df["abbr"]) == {"ARI", "LAR", "SEA", "SF"}

    # Short cardinal division filter is also supported
    north_df = filter_power_rankings(df, division="North")
    assert len(north_df) == 8

    # Text query matches abbreviation and team name case-insensitively
    kc_df = filter_power_rankings(df, query="kc")
    assert kc_df["abbr"].tolist() == ["KC"]

    empty_df = filter_power_rankings(df, query="nonexistent-franchise")
    assert empty_df.empty

    assert get_division_options("All") == [ALL_DIVISIONS_LABEL, *NFL_DIVISIONS]
    assert get_division_options("AFC") == [
        ALL_DIVISIONS_LABEL,
        "AFC East",
        "AFC North",
        "AFC South",
        "AFC West",
    ]
    assert get_division_options("NFC") == [
        ALL_DIVISIONS_LABEL,
        "NFC East",
        "NFC North",
        "NFC South",
        "NFC West",
    ]


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_epa_tiers_chart_spec_epa_mode_wcag_contrast_and_accessibility(theme):
    league_df = prepare_power_rankings_df(_make_epa_32_team_df())
    filtered_df = filter_power_rankings(league_df, conference="AFC")

    spec, table_df, caption, summary, used_epa = build_epa_tiers_chart_spec(
        filtered_df,
        league_df,
        theme=theme,
        selected_team="Team KC",
    )

    assert used_epa is True
    assert len(table_df) == 16
    assert "Off EPA/Play" in table_df.columns
    assert "Def EPA/Play Allowed" in table_df.columns
    assert "Def Success Rate" not in table_df.columns
    assert "AFC" in caption and "NFC" in caption
    assert "Offensive EPA per Play" in caption
    assert "Defensive EPA per Play Allowed" in caption
    assert "Success Rate" not in caption
    assert "Early-Down Pass" not in caption
    assert "Offensive vs. Defensive EPA Tiers" in summary
    assert "Off EPA/Play" in summary
    assert "Def EPA/Play Allowed" in summary

    layers = spec["layer"]
    # Reference lines present (vertical + horizontal dashed rules)
    rule_layers = [layer for layer in layers if layer["mark"]["type"] == "rule"]
    assert len(rule_layers) == 2
    assert all("strokeDash" in layer["mark"] for layer in rule_layers)

    # All 4 quadrant labels present
    quad_labels = {
        row["label"]
        for layer in layers
        if layer["mark"]["type"] == "text"
        for row in layer["data"]["values"]
        if "label" in row
    }
    assert quad_labels == {
        "Contenders",
        "Defensive Grinders",
        "High-Powered Offense",
        "Rebuilding",
    }

    # Scatter point layer uses WCAG 2.2 AA (>= 3.0:1) conference palette and distinct shapes
    point_layer = next(
        layer
        for layer in layers
        if layer["mark"]["type"] == "point" and layer["mark"].get("filled")
    )
    assert point_layer["encoding"]["x"]["title"] == "Offensive EPA / Play (Higher = Better)"
    assert point_layer["encoding"]["y"]["title"] == "Defensive EPA / Play Allowed (Lower = Better)"
    tooltip_by_field = {t["field"]: t for t in point_layer["encoding"]["tooltip"]}
    assert tooltip_by_field["x_val"]["title"] == "Off EPA/Play"
    assert tooltip_by_field["x_val"]["format"] == "+.3f"
    assert tooltip_by_field["y_val"]["title"] == "Def EPA/Play Allowed"
    assert tooltip_by_field["y_val"]["format"] == "+.3f"
    palette = point_layer["encoding"]["color"]["scale"]["range"]
    shapes = point_layer["encoding"]["shape"]["scale"]["range"]
    assert len(set(shapes)) == 2
    bg = a11y_helpers.DARK_SURFACE_BG if theme == "dark" else a11y_helpers.LIGHT_SURFACE_BG
    for color in palette:
        assert a11y_helpers.contrast_ratio(color, bg) >= 3.0
    assert a11y_helpers.contrast_ratio(palette[0], palette[1]) >= 3.0

    # Collapsible semantic HTML table escapes dynamic strings
    table_html = a11y_helpers.build_semantic_table_html(
        table_df, caption="Offensive vs. Defensive EPA Tiers", index_label="Team"
    )
    assert "<details" in table_html and "<table" in table_html
    assert "Team KC" in table_html


def test_epa_tiers_chart_spec_legacy_rank_fallback():
    legacy_league = prepare_power_rankings_df(_make_legacy_32_team_df())

    spec, table_df, caption, summary, used_epa = build_epa_tiers_chart_spec(
        legacy_league,
        legacy_league,
        theme="light",
    )

    assert used_epa is False
    assert "Offense Rank" in table_df.columns
    assert "Defense Rank" in table_df.columns
    assert "legacy" in caption.lower()
    assert "16.5" in summary

    point_layer = next(
        layer
        for layer in spec["layer"]
        if layer["mark"]["type"] == "point" and layer["mark"].get("filled")
    )
    assert point_layer["encoding"]["x"]["scale"]["reverse"] is True
    assert point_layer["encoding"]["y"]["scale"]["reverse"] is True


def test_queue_power_rankings_selection_updates_state_and_deduplicates():
    state: dict = {}
    init_forecast_session_state(state, default_week=5, default_team="Kansas City Chiefs")
    state["inj_slider"] = 6

    changed = queue_power_rankings_selection(
        state,
        "San Francisco 49ers",
        selection_token=("San Francisco 49ers", "All", "All Divisions", ""),
    )
    assert changed is True
    assert state["selected_team"] == "San Francisco 49ers"
    assert state["_pending_forecast_reset"] is True

    # Same selection token on next rerun does not trigger another switch
    assert (
        queue_power_rankings_selection(
            state,
            "San Francisco 49ers",
            selection_token=("San Francisco 49ers", "All", "All Divisions", ""),
        )
        is False
    )

    # Pending sync updates sidebar_team_select and resets sliders
    was_reset = sync_pending_team_and_forecast_state(
        state, ["Kansas City Chiefs", "San Francisco 49ers"]
    )
    assert was_reset is True
    assert state["sidebar_team_select"] == "San Francisco 49ers"
    assert state["inj_slider"] == 0

    # Clearing selection resets token
    assert queue_power_rankings_selection(state, None) is False
    assert state["_last_handled_rankings_selection"] is None


def test_build_nfl_map_includes_elo_rating_and_preserves_11_tuple_compatibility():
    build_nfl_map = _load_build_nfl_map()
    markers_with_rating = (
        (
            "Kansas City Chiefs",
            39.0489,
            -94.4839,
            "https://a.espncdn.com/i/teamlogos/nfl/500/kc.png",
            13,
            6,
            "+9",
            ".475",
            100.0,
            95.5,
            "GEHA Field at Arrowhead Stadium",
            1599.1,
        ),
        (
            "San Francisco <49ers>",
            37.4033,
            -121.9694,
            "https://a.espncdn.com/i/teamlogos/nfl/500/sf.png",
            1,
            14,
            "+11",
            ".447",
            100.0,
            100.0,
            "Levi's Stadium",
            1728.9,
        ),
    )

    m = build_nfl_map(markers_with_rating, active_team="Kansas City Chiefs")
    markers = [child for child in m._children.values() if type(child) is folium.Marker]
    assert len(markers) == 2

    popups_html = [
        next(c for c in mk._children.values() if isinstance(c, folium.Popup)).html.render()
        for mk in markers
    ]
    assert "Elo Rating:" in popups_html[0] and "1599.1" in popups_html[0]
    assert "Elo Rating:" in popups_html[1] and "1728.9" in popups_html[1]
    assert "San Francisco &lt;49ers&gt;" in popups_html[1]

    # Backward compatibility with legacy 11-element marker tuples
    legacy_markers = tuple(item[:11] for item in markers_with_rating)
    m_legacy = build_nfl_map(legacy_markers, active_team="Kansas City Chiefs")
    legacy_folium_markers = [
        child for child in m_legacy._children.values() if type(child) is folium.Marker
    ]
    assert len(legacy_folium_markers) == 2


def test_app_exposes_four_top_tabs_and_export_uses_adjusted_rankings_csv():
    source = APP_PATH.read_text(encoding="utf-8")
    assert (
        'tab_labels = ["Matchup Map", "Power Rankings", "Model Performance", "Fantasy Manager"]'
        in source
    )
    assert 'st.sidebar.metric("Elo Rating", rating_display)' in source

    df = prepare_power_rankings_df(_make_epa_32_team_df())
    csv_bytes = build_adjusted_rankings_csv(df)
    parsed = pd.read_csv(pd.io.common.BytesIO(csv_bytes))
    assert len(parsed) == 32
    assert "Rating" in parsed.columns
    assert "adjusted_playoff" in parsed.columns


def test_render_accessible_vega_lite_chart_emits_summary_and_html_table():
    df = pd.DataFrame(
        {"Elo Rating": [1728.9, 1599.1]}, index=pd.Index(["SF <49ers>", "KC"], name="Team")
    )
    spec = {"$schema": "https://vega.github.io/schema/vega-lite/v5.json", "layer": []}

    with (
        patch.object(a11y_helpers.st, "vega_lite_chart", MagicMock()) as mock_chart,
        patch.object(a11y_helpers.st, "caption", MagicMock()) as mock_caption,
        patch.object(a11y_helpers.st, "markdown", MagicMock()) as mock_md,
    ):
        summary, html_table = a11y_helpers.render_accessible_vega_lite_chart(
            None,
            spec,
            title="Offensive vs. Defensive EPA Tiers",
            table_df=df,
            index_label="Team",
            caption="Test caption",
        )
        mock_chart.assert_called_once()
        assert mock_caption.call_count == 2
        mock_md.assert_called_once()
        assert "Offensive vs. Defensive EPA Tiers" in summary
        assert "SF &lt;49ers&gt;" in html_table
        assert "<49ers>" not in html_table
