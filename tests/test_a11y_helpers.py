"""Unit tests for shared accessibility helpers and app.py WCAG 2.2 compliance."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import MagicMock

import folium
import pandas as pd
import pytest

import a11y_helpers

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------
# 1. Color contrast & non-color-only caption tests (SC 1.4.11, SC 1.4.1)
# ---------------------------------------------------------------------
def test_light_palette_meets_wcag_aa_contrast():
    c1, c2 = a11y_helpers.get_audit_bar_palette("light")
    assert a11y_helpers.contrast_ratio(c1, "#FFFFFF") >= 3.0
    assert a11y_helpers.contrast_ratio(c2, "#FFFFFF") >= 3.0
    assert a11y_helpers.contrast_ratio(c1, c2) >= 3.0


def test_dark_palette_meets_wcag_aa_contrast():
    c1, c2 = a11y_helpers.get_audit_bar_palette("dark")
    assert a11y_helpers.contrast_ratio(c1, "#0E1117") >= 3.0
    assert a11y_helpers.contrast_ratio(c2, "#0E1117") >= 3.0
    assert a11y_helpers.contrast_ratio(c1, c2) >= 3.0


def test_audit_caption_has_no_color_only_references():
    caption = a11y_helpers.build_audit_chart_caption()
    assert "Model Expectation" in caption
    assert "Actual Outcome" in caption
    lowered = caption.lower()
    assert "blue" not in lowered
    assert "green" not in lowered


# ---------------------------------------------------------------------
# 2. Consolidated hidden analytics iframe tests (SC 1.1.1, SC 4.1.2)
# ---------------------------------------------------------------------
def test_hidden_analytics_html_consolidates_scripts_and_hides_frame():
    s1 = '<script defer src="/_vercel/insights/script.js"></script>'
    s2 = '<script defer src="/_vercel/speed-insights/script.js"></script>'
    payload = a11y_helpers.build_hidden_analytics_html(
        [s1, s2], title="Background analytics scripts (non-visual)"
    )

    assert s1 in payload
    assert s2 in payload
    assert "<title>Background analytics scripts (non-visual)</title>" in payload
    assert 'setAttribute("aria-hidden", "true")' in payload
    assert 'setAttribute("tabindex", "-1")' in payload
    assert 'setAttribute("title", frameTitle)' in payload
    assert "try {" in payload and "catch (_err)" in payload


def test_render_hidden_analytics_iframe_calls_components_html_once(monkeypatch):
    mock_html = MagicMock()
    monkeypatch.setattr(a11y_helpers, "st_components_html", mock_html)

    a11y_helpers.render_hidden_analytics_iframe(
        ["<script>window.va=1;</script>", "<script>window.si=1;</script>"]
    )

    assert mock_html.call_count == 1
    _, kwargs = mock_html.call_args
    assert kwargs["height"] == 0


# ---------------------------------------------------------------------
# 3. Folium markers & map ARIA labeling tests (SC 1.1.1, SC 2.4.6, SC 4.1.2)
# ---------------------------------------------------------------------
def test_build_team_marker_alt_is_descriptive():
    alt = a11y_helpers.build_team_marker_alt(
        team="Kansas City Chiefs",
        stadium="GEHA Field at Arrowhead",
        off_rank=4,
        def_rank=2,
        base_playoff=92.0,
    )
    assert "Kansas City Chiefs" in alt
    assert "GEHA Field at Arrowhead" in alt
    assert "Offense #4" in alt
    assert "Defense #2" in alt
    assert "92.0%" in alt
    assert alt != "Marker"


def test_32_team_markers_produce_unique_alt_attributes():
    teams = [
        (f"Team {i}", 35.0 + i * 0.1, -90.0 - i * 0.1, f"Stadium {i}", i, 33 - i, 50.0 + i)
        for i in range(1, 33)
    ]
    m = folium.Map(location=[39.8283, -98.5795], zoom_start=4)
    alts = []
    for team, lat, lon, stadium, off_r, def_r, base_p in teams:
        marker = a11y_helpers.create_accessible_team_marker(
            location=[lat, lon],
            logo_url=f"https://example.com/{off_r}.png",
            team=team,
            stadium=stadium,
            off_rank=off_r,
            def_rank=def_r,
            to_margin="+1",
            sos=".500",
            base_playoff=base_p,
        )
        alts.append(marker.options["alt"])
        marker.add_to(m)

    assert len(alts) == 32
    assert len(set(alts)) == 32
    assert all(a != "Marker" for a in alts)

    a11y_helpers.add_map_a11y_attributes(m)
    rendered_html = m.get_root().render()
    for alt in alts:
        assert alt in rendered_html
    assert 'setAttribute("role", "region")' in rendered_html
    assert 'setAttribute("aria-label", mapTitle)' in rendered_html
    assert "window.frameElement" in rendered_html

    import streamlit_folium

    leaflet_js = streamlit_folium._get_map_string(m)
    assert 'setAttribute("role", "region")' in leaflet_js
    assert 'setAttribute("aria-label", mapTitle)' in leaflet_js
    assert "window.frameElement" in leaflet_js


# ---------------------------------------------------------------------
# 4. Accessible chart summary & semantic table tests (SC 1.1.1; G95, G92)
# ---------------------------------------------------------------------
def test_build_chart_summary_and_semantic_table_html():
    df = pd.DataFrame(
        {"Model Expectation": [3.5, -2.0], "Actual Outcome": [7.0, -3.0]},
        index=pd.Index(["Wk 01", "Wk 02"], name="Week"),
    )
    summary = a11y_helpers.build_chart_summary(df, title="Audit Comparison")
    assert "Audit Comparison" in summary
    assert "Model Expectation" in summary
    assert "Actual Outcome" in summary

    table_html = a11y_helpers.build_semantic_table_html(
        df, caption="Audit Comparison", index_label="Week"
    )
    assert "<details" in table_html
    assert "<summary" in table_html
    assert "<table" in table_html
    assert "<caption" in table_html and "Audit Comparison" in table_html
    assert '<th scope="col"' in table_html
    assert '<th scope="row"' in table_html
    assert "Wk 01" in table_html and "Wk 02" in table_html


def test_build_semantic_table_html_escapes_html_and_handles_empty_df():
    df = pd.DataFrame({"Val <script>": [1.23456]}, index=["Row & 1"])
    table_html = a11y_helpers.build_semantic_table_html(df, caption="Test <Caption>")
    assert "<script>" not in table_html
    assert "&lt;script&gt;" in table_html
    assert "Row &amp; 1" in table_html
    assert "Test &lt;Caption&gt;" in table_html

    empty_html = a11y_helpers.build_semantic_table_html(pd.DataFrame(), caption="Empty")
    assert "No data available" in empty_html


def test_render_accessible_chart_dispatches_bar_and_line(monkeypatch):
    bar_mock = MagicMock()
    line_mock = MagicMock()
    caption_mock = MagicMock()
    markdown_mock = MagicMock()
    monkeypatch.setattr(a11y_helpers.st, "bar_chart", bar_mock)
    monkeypatch.setattr(a11y_helpers.st, "line_chart", line_mock)
    monkeypatch.setattr(a11y_helpers.st, "caption", caption_mock)
    monkeypatch.setattr(a11y_helpers.st, "markdown", markdown_mock)

    df = pd.DataFrame({"Points": [-3.0, -4.5]}, index=["Vegas Spread", "Model Spread"])
    a11y_helpers.render_accessible_chart("bar", df, title="Spread", height=150)
    assert bar_mock.call_count == 1
    assert bar_mock.call_args.kwargs["height"] == 150

    a11y_helpers.render_accessible_chart("line", df, title="Trend")
    assert line_mock.call_count == 1
    assert markdown_mock.call_count == 2

    with pytest.raises(ValueError):
        a11y_helpers.render_accessible_chart("pie", df, title="Invalid")


# ---------------------------------------------------------------------
# 4b. Heading, progress bar, and semantic bulleted alert helper tests
# ---------------------------------------------------------------------
def test_render_section_heading_dispatches_and_validates(monkeypatch):
    header_mock = MagicMock()
    subheader_mock = MagicMock()
    sidebar_header_mock = MagicMock()
    sidebar_subheader_mock = MagicMock()
    monkeypatch.setattr(a11y_helpers.st, "header", header_mock)
    monkeypatch.setattr(a11y_helpers.st, "subheader", subheader_mock)
    monkeypatch.setattr(a11y_helpers.st.sidebar, "header", sidebar_header_mock)
    monkeypatch.setattr(a11y_helpers.st.sidebar, "subheader", sidebar_subheader_mock)

    a11y_helpers.render_section_heading("Interactive NFL Landscape", level=2)
    header_mock.assert_called_once_with("Interactive NFL Landscape")

    a11y_helpers.render_section_heading("Decision Matrix", level=3)
    subheader_mock.assert_called_once_with("Decision Matrix")

    a11y_helpers.render_section_heading("Matchup & Vitals Hub", level=2, sidebar=True)
    sidebar_header_mock.assert_called_once_with("Matchup & Vitals Hub")

    a11y_helpers.render_section_heading("Game Tracker", level=3, sidebar=True)
    sidebar_subheader_mock.assert_called_once_with("Game Tracker")

    with pytest.raises(ValueError):
        a11y_helpers.render_section_heading("Duplicate H1", level=1)
    with pytest.raises(ValueError):
        a11y_helpers.render_section_heading("   ", level=2)


def test_render_labeled_progress_enforces_non_empty_label(monkeypatch):
    progress_mock = MagicMock()
    sidebar_progress_mock = MagicMock()
    monkeypatch.setattr(a11y_helpers.st, "progress", progress_mock)
    monkeypatch.setattr(a11y_helpers.st.sidebar, "progress", sidebar_progress_mock)

    a11y_helpers.render_labeled_progress(64, "  Projected win likelihood: 64%  ")
    progress_mock.assert_called_once_with(64, text="Projected win likelihood: 64%")

    a11y_helpers.render_labeled_progress(52, "In-game win probability: 52%", sidebar=True)
    sidebar_progress_mock.assert_called_once_with(52, text="In-game win probability: 52%")

    with pytest.raises(ValueError):
        a11y_helpers.render_labeled_progress(50, "")
    with pytest.raises(ValueError):
        a11y_helpers.render_labeled_progress(50, "   ")


def test_render_labeled_segmented_control_validates_and_preserves_value_on_none(monkeypatch):
    fake_state: dict[str, object] = {}
    segmented_mock = MagicMock(side_effect=["manual", None])
    monkeypatch.setattr(a11y_helpers.st, "session_state", fake_state)
    monkeypatch.setattr(a11y_helpers.st, "segmented_control", segmented_mock, raising=False)

    fmt = lambda v: f"Mode: {v}"  # noqa: E731
    selected = a11y_helpers.render_labeled_segmented_control(
        "  Roster Source Mode  ",
        options=["demo", "manual", "sleeper"],
        current_value="demo",
        key="fantasy_mode_switcher",
        format_func=fmt,
    )
    assert selected == "manual"
    assert fake_state["fantasy_mode_switcher"] == "demo"
    segmented_mock.assert_called_once_with(
        "Roster Source Mode",
        options=["demo", "manual", "sleeper"],
        label_visibility="visible",
        format_func=fmt,
        key="fantasy_mode_switcher",
    )

    # Clicking the active pill can return None; active value must be preserved.
    preserved = a11y_helpers.render_labeled_segmented_control(
        "Roster Source Mode",
        options=["demo", "manual", "sleeper"],
        current_value="manual",
        key="fantasy_mode_switcher",
        format_func=fmt,
    )
    assert preserved == "manual"

    with pytest.raises(ValueError):
        a11y_helpers.render_labeled_segmented_control("", ["PPR", "Standard"], current_value="PPR")
    with pytest.raises(ValueError):
        a11y_helpers.render_labeled_segmented_control(
            "   ", ["PPR", "Standard"], current_value="PPR"
        )
    with pytest.raises(ValueError):
        a11y_helpers.render_labeled_segmented_control("Scoring Format", [], current_value="PPR")


def test_render_labeled_segmented_control_radio_fallback_visible_label_and_safe_index(monkeypatch):
    radio_mock = MagicMock(side_effect=["Half-PPR", "PPR"])
    monkeypatch.delattr(a11y_helpers.st, "segmented_control", raising=False)
    monkeypatch.setattr(a11y_helpers.st, "radio", radio_mock)

    fmt = lambda v: f"Fmt: {v}"  # noqa: E731
    selected = a11y_helpers.render_labeled_segmented_control(
        "Scoring Format",
        options=["PPR", "Half-PPR", "Standard"],
        current_value="Half-PPR",
        key="fantasy_scoring_switcher",
        format_func=fmt,
    )
    assert selected == "Half-PPR"
    radio_mock.assert_called_once_with(
        "Scoring Format",
        options=["PPR", "Half-PPR", "Standard"],
        index=1,
        horizontal=True,
        label_visibility="visible",
        format_func=fmt,
    )

    # Out-of-range current_value falls back safely to index=0 without raising ValueError.
    fallback = a11y_helpers.render_labeled_segmented_control(
        "Scoring Format",
        options=["PPR", "Half-PPR", "Standard"],
        current_value="UnknownFormat",
    )
    assert fallback == "PPR"
    assert radio_mock.call_args.kwargs["index"] == 0
    assert radio_mock.call_args.kwargs["horizontal"] is True
    assert radio_mock.call_args.kwargs["label_visibility"] == "visible"


def test_format_and_render_bulleted_alert_uses_native_markdown_lists(monkeypatch):
    error_mock = MagicMock()
    info_mock = MagicMock()
    monkeypatch.setattr(a11y_helpers.st, "error", error_mock)
    monkeypatch.setattr(a11y_helpers.st, "info", info_mock)

    body = a11y_helpers.format_bulleted_alert(
        "STRUCTURAL BOTTLENECK: IR Overflow",
        ["• **Asset:** Player A", "- **Cause:** IR full"],
        icon="⛔",
    )
    assert body.startswith("⛔ **STRUCTURAL BOTTLENECK: IR Overflow**\n\n- ")
    assert "•" not in body
    assert "\n- **Asset:** Player A\n- **Cause:** IR full" in body

    rendered = a11y_helpers.render_bulleted_alert(
        "error",
        "IR Overflow",
        ["Item 1", "Item 2"],
        icon="⛔",
    )
    error_mock.assert_called_once_with(rendered)

    a11y_helpers.render_bulleted_alert("info", "Open IR", ["Shift player"])
    assert info_mock.call_count == 1

    with pytest.raises(ValueError):
        a11y_helpers.format_bulleted_alert("", ["Item 1"])
    with pytest.raises(ValueError):
        a11y_helpers.format_bulleted_alert("Heading", [])
    with pytest.raises(ValueError):
        a11y_helpers.render_bulleted_alert("critical", "Heading", ["Item 1"])


# ---------------------------------------------------------------------
# 5. Static regression checks on app.py & requirements.txt
# ---------------------------------------------------------------------
def test_app_py_uses_helpers_and_has_no_raw_chart_or_legacy_palette():
    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    # Ensure no raw st.bar_chart, st.line_chart, or components html() calls remain in app.py
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in {
                "bar_chart",
                "line_chart",
            }:
                pytest.fail(f"Found unwrapped st.{node.func.attr} at line {node.lineno}")
            if isinstance(node.func, ast.Name) and node.func.id == "html":
                pytest.fail(f"Found unwrapped components html() at line {node.lineno}")

    assert "#2ca02c" not in source
    assert "(Blue)" not in source
    assert "(Green)" not in source
    assert source.count("render_accessible_chart(") >= 5
    assert source.count("render_hidden_analytics_iframe(") == 1
    assert "def build_nfl_map(" in source
    assert "create_accessible_team_marker(" in source
    assert "add_map_a11y_attributes(" in source
    assert "render_accessible_map(" in source


# ---------------------------------------------------------------------
# 6. Theme detection, adaptive tokens, live region & AST checks
#    (SC 1.4.3, SC 1.4.11, SC 3.3.2, SC 4.1.3)
# ---------------------------------------------------------------------
def test_detect_streamlit_theme_reads_context_and_falls_back_safely(monkeypatch):
    class _ThemeObj:
        def __init__(self, theme_type):
            self.type = theme_type

    class _ContextObj:
        def __init__(self, theme):
            self.theme = theme

    monkeypatch.setattr(a11y_helpers.st, "context", _ContextObj(_ThemeObj("dark")), raising=False)
    assert a11y_helpers.detect_streamlit_theme() == "dark"

    monkeypatch.setattr(
        a11y_helpers.st, "context", _ContextObj(_ThemeObj("  LIGHT  ")), raising=False
    )
    assert a11y_helpers.detect_streamlit_theme() == "light"

    monkeypatch.setattr(a11y_helpers.st, "context", _ContextObj({"type": "dark"}), raising=False)
    assert a11y_helpers.detect_streamlit_theme() == "dark"

    monkeypatch.setattr(a11y_helpers.st, "context", _ContextObj(None), raising=False)
    assert a11y_helpers.detect_streamlit_theme() == "light"

    class _BrokenContext:
        @property
        def theme(self):
            raise RuntimeError("context unavailable")

    monkeypatch.setattr(a11y_helpers.st, "context", _BrokenContext(), raising=False)
    monkeypatch.setattr(a11y_helpers.st, "get_option", lambda _key: None, raising=False)
    assert a11y_helpers.detect_streamlit_theme() == "light"

    monkeypatch.setattr(a11y_helpers.st, "get_option", lambda _key: "dark", raising=False)
    assert a11y_helpers.detect_streamlit_theme() == "dark"


def test_slate_summary_tokens_meet_wcag_aa_contrast():
    light = a11y_helpers.get_slate_summary_tokens("light")
    assert a11y_helpers.contrast_ratio(light["text"], a11y_helpers.LIGHT_SURFACE_BG) >= 4.5
    assert a11y_helpers.contrast_ratio(light["muted"], a11y_helpers.LIGHT_SURFACE_BG) >= 4.5

    dark = a11y_helpers.get_slate_summary_tokens("dark")
    assert a11y_helpers.contrast_ratio(dark["text"], a11y_helpers.DARK_SURFACE_BG) >= 4.5
    assert a11y_helpers.contrast_ratio(dark["muted"], a11y_helpers.DARK_SURFACE_BG) >= 4.5


def test_slate_edge_cell_tokens_meet_wcag_aa_contrast():
    light = a11y_helpers.get_slate_edge_cell_tokens("light")
    assert a11y_helpers.contrast_ratio(light["na_fg"], a11y_helpers.LIGHT_SURFACE_BG) >= 4.5
    assert a11y_helpers.contrast_ratio(light["actionable_fg"], light["actionable_bg"]) >= 4.5

    dark = a11y_helpers.get_slate_edge_cell_tokens("dark")
    assert a11y_helpers.contrast_ratio(dark["na_fg"], a11y_helpers.DARK_TABLE_SURFACE_BG) >= 4.5
    assert a11y_helpers.contrast_ratio(dark["na_fg"], a11y_helpers.DARK_SURFACE_BG) >= 4.5
    assert a11y_helpers.contrast_ratio(dark["actionable_fg"], dark["actionable_bg"]) >= 4.5


def test_map_legend_tokens_meet_wcag_aa_contrast():
    light = a11y_helpers.get_map_legend_tokens("light")
    assert a11y_helpers.contrast_ratio(light["text"], a11y_helpers.LIGHT_SURFACE_BG) >= 4.5
    assert (
        a11y_helpers.contrast_ratio(light["selected_marker"], a11y_helpers.LIGHT_SURFACE_BG) >= 3.0
    )
    assert (
        a11y_helpers.contrast_ratio(light["opponent_marker"], a11y_helpers.LIGHT_SURFACE_BG) >= 3.0
    )
    assert a11y_helpers.contrast_ratio(light["travel_arc"], a11y_helpers.LIGHT_SURFACE_BG) >= 3.0

    dark = a11y_helpers.get_map_legend_tokens("dark")
    assert a11y_helpers.contrast_ratio(dark["text"], a11y_helpers.DARK_SURFACE_BG) >= 4.5
    assert a11y_helpers.contrast_ratio(dark["selected_marker"], a11y_helpers.DARK_SURFACE_BG) >= 3.0
    assert a11y_helpers.contrast_ratio(dark["opponent_marker"], a11y_helpers.DARK_SURFACE_BG) >= 3.0
    assert a11y_helpers.contrast_ratio(dark["travel_arc"], a11y_helpers.DARK_SURFACE_BG) >= 3.0


def test_build_slate_summary_html_has_live_region_and_theme_fallbacks():
    light_html = a11y_helpers.build_slate_summary_html(16, 14, 5, theme="light")
    dark_html = a11y_helpers.build_slate_summary_html(8, 6, 2, theme="dark")

    for markup in (light_html, dark_html):
        assert 'role="status"' in markup
        assert 'aria-live="polite"' in markup
        assert 'aria-atomic="true"' in markup
        assert "var(--text-color," in markup
        assert "@media (prefers-color-scheme: dark)" in markup
        assert "#555867" not in markup

    assert "a11y-theme-light" in light_html
    assert "<strong>16</strong> Games on Slate" in light_html
    assert "<strong>14</strong> Published Lines" in light_html
    assert "<strong>5</strong> Actionable Edges" in light_html

    assert "a11y-theme-dark" in dark_html
    assert "<strong>8</strong> Games on Slate" in dark_html
    assert "a11y-slate-badge" not in light_html.split("</style>", 1)[1]

    badged_html = a11y_helpers.build_slate_summary_html(
        16, 14, 5, theme="dark", ats_badge="Season ATS: 24-12 <66.7%>"
    )
    assert '<span class="a11y-slate-badge">Season ATS: 24-12 &lt;66.7%&gt;</span>' in badged_html
    assert a11y_helpers.SLATE_EDGE_CELL_TOKENS["dark"]["actionable_bg"] in badged_html
    assert a11y_helpers.SLATE_EDGE_CELL_TOKENS["dark"]["actionable_fg"] in badged_html


def test_style_slate_edge_cell_handles_actionable_na_and_themes():
    light_tokens = a11y_helpers.get_slate_edge_cell_tokens("light")
    dark_tokens = a11y_helpers.get_slate_edge_cell_tokens("dark")

    assert light_tokens["actionable_fg"] in a11y_helpers.style_slate_edge_cell("2.5 pts", "light")
    assert dark_tokens["actionable_fg"] in a11y_helpers.style_slate_edge_cell(3.0, "dark")
    assert a11y_helpers.style_slate_edge_cell("1.5 pts", "light") == ""
    assert a11y_helpers.style_slate_edge_cell(1.2, "dark") == ""

    light_na = a11y_helpers.style_slate_edge_cell("N/A", "light")
    dark_na = a11y_helpers.style_slate_edge_cell("N/A", "dark")
    assert light_tokens["na_fg"] in light_na
    assert dark_tokens["na_fg"] in dark_na
    assert "#808495" not in light_na
    assert "#808495" not in dark_na
    assert dark_tokens["na_fg"] in a11y_helpers.style_slate_edge_cell(None, "dark")


def test_build_map_legend_html_adapts_theme_and_travel_arc():
    light_no_arc = a11y_helpers.build_map_legend_html(
        selected_week=5, has_matchup=False, travel_distance_miles=0.0, theme="light"
    )
    assert "Selected Franchise" in light_no_arc
    assert "Opponent / Venue" in light_no_arc
    assert "Travel Arc" not in light_no_arc
    assert "a11y-theme-light" in light_no_arc
    assert "var(--text-color," in light_no_arc
    assert "@media (prefers-color-scheme: dark)" in light_no_arc
    assert "#44474e" not in light_no_arc

    dark_with_arc = a11y_helpers.build_map_legend_html(
        selected_week=7, has_matchup=True, travel_distance_miles=1245.4, theme="dark"
    )
    assert "a11y-theme-dark" in dark_with_arc
    assert "Week 7 Travel Arc (1,245 mi)" in dark_with_arc
    assert a11y_helpers.MAP_LEGEND_TOKENS["dark"]["selected_marker"] in dark_with_arc
    assert a11y_helpers.MAP_LEGEND_TOKENS["dark"]["travel_arc"] in dark_with_arc


def test_app_py_restores_visible_labels_and_passes_theme_to_audit_palette():
    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    assert "#808495" not in source
    assert "#555867" not in source
    assert "detect_streamlit_theme(" in source
    assert "build_slate_summary_html(" in source
    assert "style_slate_edge_cell(" in source
    assert "build_map_legend_html(" in source

    audit_palette_calls = 0
    found_filter_input = False
    found_roster_helper = False
    found_scoring_helper = False

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        if isinstance(node.func, ast.Name) and node.func.id == "get_audit_bar_palette":
            audit_palette_calls += 1
            has_theme_arg = bool(node.args) or any(kw.arg == "theme" for kw in node.keywords)
            assert has_theme_arg, (
                f"get_audit_bar_palette() at line {node.lineno} must pass the active theme"
            )

        if isinstance(node.func, ast.Name) and node.func.id == "render_labeled_segmented_control":
            first_arg = (
                node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else None
            )
            if first_arg == "Roster Source Mode":
                found_roster_helper = True
            elif first_arg == "Scoring Format":
                found_scoring_helper = True

        if isinstance(node.func, ast.Attribute) and node.func.attr in {
            "text_input",
            "segmented_control",
            "radio",
        }:
            first_arg = (
                node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else None
            )
            label_vis_kw = next((kw for kw in node.keywords if kw.arg == "label_visibility"), None)
            label_vis = (
                label_vis_kw.value.value
                if label_vis_kw is not None and isinstance(label_vis_kw.value, ast.Constant)
                else "visible"
            )
            if node.func.attr == "text_input" and first_arg == "Filter by team":
                found_filter_input = True
                assert label_vis == "visible", (
                    f"Filter by team input at line {node.lineno} must use visible label"
                )
            elif node.func.attr in {"segmented_control", "radio"}:
                assert label_vis == "visible", (
                    f"st.{node.func.attr} at line {node.lineno} must use visible label"
                )

    assert audit_palette_calls >= 1
    assert found_filter_input
    assert found_roster_helper
    assert found_scoring_helper


def test_requirements_txt_unchanged():
    req_lines = [
        line.strip()
        for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert req_lines, "requirements.txt should not be empty"
    assert all("==" in line for line in req_lines)
    pinned_packages = {line.split("==", 1)[0].lower() for line in req_lines}
    assert {
        "streamlit",
        "pandas",
        "pyarrow",
        "requests",
        "folium",
        "streamlit-folium",
    }.issubset(pinned_packages)
    assert "yfpy" not in pinned_packages


# ---------------------------------------------------------------------
# 7. Auto dark-mode CSS fallback & automatic chart palette injection
#    (SC 1.4.3, SC 1.4.11)
# ---------------------------------------------------------------------
def test_detect_streamlit_theme_auto_fallback(monkeypatch):
    class _ThemeObj:
        def __init__(self, theme_type):
            self.type = theme_type

    class _ContextObj:
        def __init__(self, theme):
            self.theme = theme

    monkeypatch.setattr(a11y_helpers.st, "context", _ContextObj(None), raising=False)
    monkeypatch.setattr(a11y_helpers.st, "get_option", lambda _key: None, raising=False)
    assert a11y_helpers.detect_streamlit_theme(default="auto") == "auto"
    assert a11y_helpers.detect_streamlit_theme() == "light"

    monkeypatch.setattr(a11y_helpers.st, "context", _ContextObj(_ThemeObj("light")), raising=False)
    assert a11y_helpers.detect_streamlit_theme(default="auto") == "light"

    monkeypatch.setattr(a11y_helpers.st, "context", _ContextObj(_ThemeObj("dark")), raising=False)
    assert a11y_helpers.detect_streamlit_theme(default="auto") == "dark"

    class _BrokenContext:
        @property
        def theme(self):
            raise RuntimeError("context unavailable")

    monkeypatch.setattr(a11y_helpers.st, "context", _BrokenContext(), raising=False)
    monkeypatch.setattr(a11y_helpers.st, "get_option", lambda _key: None, raising=False)
    assert a11y_helpers.detect_streamlit_theme(default="auto") == "auto"


def test_build_slate_summary_html_auto_theme_uses_css_custom_properties():
    auto_html = a11y_helpers.build_slate_summary_html(
        16, 14, 5, theme="auto", ats_badge="Season ATS: 24-12 (66.7%)"
    )
    style_part, body_part = auto_html.split("</style>", 1)

    assert 'class="a11y-slate-summary a11y-theme-auto"' in body_part
    assert "a11y-theme-light" not in auto_html
    assert 'role="status"' in body_part
    assert 'aria-live="polite"' in body_part
    assert 'aria-atomic="true"' in body_part

    for prop in (
        "--a11y-slate-text:",
        "--a11y-slate-muted:",
        "--a11y-slate-divider:",
        "--a11y-slate-badge-bg:",
        "--a11y-slate-badge-fg:",
    ):
        assert prop in style_part

    media_dark_block = style_part.split("@media (prefers-color-scheme: dark)", 1)[1]
    assert ".a11y-slate-summary.a11y-theme-auto" in media_dark_block
    assert "#C7CBD6" in media_dark_block
    assert "#FAFAFA" in media_dark_block
    assert "#143D2B" in media_dark_block
    assert "#86EFAC" in media_dark_block

    # Explicit light theme must not be overridden by OS dark mode
    light_html = a11y_helpers.build_slate_summary_html(16, 14, 5, theme="light")
    light_media_block = light_html.split("@media (prefers-color-scheme: dark)", 1)[1]
    assert ".a11y-slate-summary.a11y-theme-auto" in light_media_block
    assert ".a11y-theme-light" not in light_media_block


def test_build_map_legend_html_auto_theme_uses_css_custom_properties():
    auto_html = a11y_helpers.build_map_legend_html(
        selected_week=7, has_matchup=True, travel_distance_miles=1245.0, theme="auto"
    )
    style_part, body_part = auto_html.split("</style>", 1)

    assert 'class="a11y-map-legend a11y-theme-auto"' in body_part
    assert "a11y-theme-light" not in auto_html
    assert 'role="group"' in body_part
    assert 'aria-label="Map legend"' in body_part

    for prop in (
        "--a11y-legend-text:",
        "--a11y-legend-selected:",
        "--a11y-legend-opponent:",
        "--a11y-legend-arc:",
    ):
        assert prop in style_part

    media_dark_block = style_part.split("@media (prefers-color-scheme: dark)", 1)[1]
    assert ".a11y-map-legend.a11y-theme-auto" in media_dark_block
    assert "#E6E9F0" in media_dark_block
    assert "#FF5C77" in media_dark_block
    assert "#63B3ED" in media_dark_block


def test_extended_chart_palettes_meet_wcag_aa_contrast():
    for color in a11y_helpers.CHART_PALETTE_EXTENDED_LIGHT:
        assert a11y_helpers.contrast_ratio(color, a11y_helpers.LIGHT_SURFACE_BG) >= 3.0
    for color in a11y_helpers.CHART_PALETTE_EXTENDED_DARK:
        assert a11y_helpers.contrast_ratio(color, a11y_helpers.DARK_SURFACE_BG) >= 3.0


def test_render_accessible_chart_injects_accessible_palette_when_color_omitted(monkeypatch):
    line_mock = MagicMock()
    bar_mock = MagicMock()
    monkeypatch.setattr(a11y_helpers.st, "line_chart", line_mock)
    monkeypatch.setattr(a11y_helpers.st, "bar_chart", bar_mock)
    monkeypatch.setattr(a11y_helpers.st, "caption", MagicMock())
    monkeypatch.setattr(a11y_helpers.st, "markdown", MagicMock())

    cal_df = pd.DataFrame(
        {"Log Loss": [0.65, 0.62], "Brier Score": [0.23, 0.21]},
        index=["2026-09-15", "2026-10-15"],
    )
    single_df = pd.DataFrame({"Accuracy %": [61.0, 64.2]}, index=["2026-09-15", "2026-10-15"])
    multi_df = pd.DataFrame({"A": [1.0, 2.0], "B": [2.0, 3.0], "C": [3.0, 4.0]})

    # Light mode
    monkeypatch.setattr(a11y_helpers, "detect_streamlit_theme", lambda default="light": "light")
    a11y_helpers.render_accessible_chart("line", cal_df, title="Calibration")
    assert line_mock.call_args.kwargs["color"] == ["#002B5C", "#D97706"]

    a11y_helpers.render_accessible_chart("line", single_df, title="Accuracy")
    assert line_mock.call_args.kwargs["color"] == ["#002B5C"]

    a11y_helpers.render_accessible_chart("bar", multi_df, title="Multi")
    multi_light_colors = bar_mock.call_args.kwargs["color"]
    assert len(multi_light_colors) == 3
    assert multi_light_colors[:2] == ["#002B5C", "#D97706"]
    assert all(
        a11y_helpers.contrast_ratio(c, a11y_helpers.LIGHT_SURFACE_BG) >= 3.0
        for c in multi_light_colors
    )

    # Dark mode
    monkeypatch.setattr(a11y_helpers, "detect_streamlit_theme", lambda default="light": "dark")
    a11y_helpers.render_accessible_chart("line", cal_df, title="Calibration")
    assert line_mock.call_args.kwargs["color"] == ["#2B6CB0", "#F6E05E"]

    a11y_helpers.render_accessible_chart("line", single_df, title="Accuracy")
    assert line_mock.call_args.kwargs["color"] == ["#2B6CB0"]

    a11y_helpers.render_accessible_chart("bar", multi_df, title="Multi")
    multi_dark_colors = bar_mock.call_args.kwargs["color"]
    assert len(multi_dark_colors) == 3
    assert multi_dark_colors[:2] == ["#2B6CB0", "#F6E05E"]
    assert all(
        a11y_helpers.contrast_ratio(c, a11y_helpers.DARK_SURFACE_BG) >= 3.0
        for c in multi_dark_colors
    )

    # Explicit color= must be preserved unchanged
    a11y_helpers.render_accessible_chart("bar", single_df, title="Custom", color="#1f77b4")
    assert bar_mock.call_args.kwargs["color"] == "#1f77b4"


def test_app_py_uses_auto_theme_fallback_for_map_legend_and_slate_summary():
    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    auto_theme_calls = 0
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "detect_streamlit_theme"
        ):
            for kw in node.keywords:
                if (
                    kw.arg == "default"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value == "auto"
                ):
                    auto_theme_calls += 1

    assert auto_theme_calls >= 2, (
        "Expected app.py to pass default='auto' to detect_streamlit_theme for both "
        "map legend and Weekly Slate summary bar"
    )
