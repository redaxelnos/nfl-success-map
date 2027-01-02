"""Unit tests for the module-private UI and spread-edge helpers extracted in app.py."""

from __future__ import annotations

import ast
import datetime
import json
import math
import os
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

import a11y_helpers
from forecast_state import resolve_live_weather_state

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "app.py"

TARGET_HELPERS = (
    "_format_spread",
    "_compute_spread_edge",
    "_compute_matchup_context",
    "_render_spread_edge_section",
    "_load_algorithmic_metrics",
    "_render_algorithmic_performance_section",
    "_render_map_header_and_legend",
    "_render_fantasy_mode_switch_buttons",
)


class _DummyContext:
    def __init__(self):
        self.metrics = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def metric(self, *args, **kwargs):
        self.metrics.append((args, kwargs))


def _load_helpers(namespace_overrides=None):
    """Extract and compile the target module-private helpers from app.py without UI side effects."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    needed = set(TARGET_HELPERS) | {"_get_file_mtime_ns", "get_pipeline_freshness_label"}
    func_nodes = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in needed
    ]
    assert len(func_nodes) == len(needed), (
        f"Expected helpers {sorted(needed)}, found {sorted(n.name for n in func_nodes)}"
    )

    module = ast.Module(body=func_nodes, type_ignores=[])
    ast.fix_missing_locations(module)

    st_mock = MagicMock()
    st_mock.columns.side_effect = lambda spec: [
        _DummyContext() for _ in range(spec if isinstance(spec, int) else len(spec))
    ]
    st_mock.tabs.side_effect = lambda labels: [_DummyContext() for _ in labels]

    namespace = {
        "datetime": datetime,
        "json": json,
        "math": math,
        "os": os,
        "pd": pd,
        "st": st_mock,
        "STALE_METRICS_DAYS": 14,
        "render_accessible_chart": MagicMock(),
        "render_section_heading": MagicMock(),
        "build_map_legend_html": a11y_helpers.build_map_legend_html,
        "detect_streamlit_theme": MagicMock(return_value="light"),
        "load_model_metrics_csv": lambda path, _mtime: pd.read_csv(path),
        "load_weekly_predictions_csv": lambda path, _mtime: pd.read_csv(path),
        "resolve_live_weather_state": resolve_live_weather_state,
    }
    if namespace_overrides:
        namespace.update(namespace_overrides)

    exec(compile(module, str(APP_PATH), "exec"), namespace)
    return namespace


def test_app_py_defines_all_private_helpers_and_removes_duplicates():
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    top_level_defs = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    for helper_name in TARGET_HELPERS:
        assert helper_name in top_level_defs, f"Missing module-private helper {helper_name}"

    nested_format_spread = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "format_spread"
    ]
    assert nested_format_spread == [], "Duplicate inner format_spread definitions must be removed"
    assert source.count("render_accessible_chart(") >= 5


def test_format_spread_handles_pk_positive_and_negative():
    ns = _load_helpers()
    fmt = ns["_format_spread"]
    assert fmt(0.0) == "PK"
    assert fmt(-0.04) == "PK"
    assert fmt(3.5) == "+3.5"
    assert fmt(-7.0) == "-7.0"


def test_compute_spread_edge_home_away_and_missing_cases():
    ns = _load_helpers()
    compute = ns["_compute_spread_edge"]

    sched = pd.DataFrame([{"game_id": "2026_01_KC_BAL", "spread_line": 3.0}])
    game_match = pd.DataFrame(
        [{"game_id": "2026_01_KC_BAL", "home_team": "BAL", "model_margin": 6.5}]
    )

    # Home team perspective: model +6.5, market +3.0 => edge +3.5
    home_edge = compute(
        True, game_match, sched, "BAL", True, "Baltimore Ravens", "Kansas City Chiefs"
    )
    assert home_edge["market_margin"] == 3.0
    assert home_edge["team_market_spread"] == -3.0
    assert home_edge["team_model_spread"] == -6.5
    assert home_edge["team_edge"] == pytest.approx(3.5)
    assert home_edge["edge_val"] == pytest.approx(3.5)
    assert home_edge["favored_team"] == "Baltimore Ravens"

    # Away team perspective: model -6.5, market -3.0 => edge -3.5 (favors opponent)
    away_edge = compute(
        True, game_match, sched, "KC", False, "Kansas City Chiefs", "Baltimore Ravens"
    )
    assert away_edge["market_margin"] == -3.0
    assert away_edge["team_market_spread"] == 3.0
    assert away_edge["team_model_spread"] == 6.5
    assert away_edge["team_edge"] == pytest.approx(-3.5)
    assert away_edge["favored_team"] == "Baltimore Ravens"

    # Missing Vegas spread line keeps market_margin=None
    sched_na = pd.DataFrame([{"game_id": "2026_01_KC_BAL", "spread_line": float("nan")}])
    na_edge = compute(
        True, game_match, sched_na, "BAL", True, "Baltimore Ravens", "Kansas City Chiefs"
    )
    assert na_edge["market_margin"] is None
    assert na_edge["team_model_spread"] == -6.5

    # Disabled ML or missing model_margin returns None
    assert (
        compute(False, game_match, sched, "BAL", True, "Baltimore Ravens", "Kansas City Chiefs")
        is None
    )
    nan_match = pd.DataFrame(
        [{"game_id": "2026_01_KC_BAL", "home_team": "BAL", "model_margin": float("nan")}]
    )
    assert (
        compute(True, nan_match, sched, "BAL", True, "Baltimore Ravens", "Kansas City Chiefs")
        is None
    )


@pytest.mark.parametrize(
    ("column_layout", "chart_height", "delta_label"),
    [
        (3, 150, "Baltimore Ravens"),
        ([1, 1, 1.35], 180, "BAL"),
    ],
)
def test_render_spread_edge_section_respects_layout_height_and_delta_label(
    column_layout, chart_height, delta_label
):
    ns = _load_helpers()
    st_mock = ns["st"]
    chart_mock = ns["render_accessible_chart"]

    cols = [_DummyContext(), _DummyContext(), _DummyContext()]
    st_mock.columns.side_effect = None
    st_mock.columns.return_value = cols

    edge = {
        "market_margin": -2.5,
        "team_market_spread": 2.5,
        "team_model_spread": -1.5,
        "team_edge": 4.0,
        "edge_val": 4.0,
        "favored_team": "Baltimore Ravens",
    }
    ns["_render_spread_edge_section"](
        edge,
        "Baltimore Ravens",
        delta_team_label=delta_label,
        column_layout=column_layout,
        chart_height=chart_height,
    )

    st_mock.columns.assert_called_once_with(column_layout)
    assert cols[0].metrics[0][0] == ("Market Spread", "+2.5")
    assert cols[1].metrics[0][0] == ("Model Spread", "-1.5")
    assert cols[2].metrics[0][1]["delta"] == f"+4.0 for {delta_label}"
    assert chart_mock.call_count == 1
    assert chart_mock.call_args.kwargs["height"] == chart_height
    assert "UPSET victory" in st_mock.caption.call_args.args[0]
    assert "Actionable Edge" in st_mock.caption.call_args.args[0]


def test_load_and_render_algorithmic_performance_sorts_by_date_and_flags_staleness(tmp_path):
    metrics_csv = tmp_path / "model_metrics.csv"
    metrics_csv.write_text(
        "date,accuracy,brier_score,log_loss\n"
        "2025-11-15,0.680,0.201,0.580\n"
        "2025-10-01,0.610,0.230,0.640\n",
        encoding="utf-8",
    )
    manifest_json = tmp_path / "data_manifest.json"
    stale_date = datetime.date.today() - datetime.timedelta(days=25)
    manifest_json.write_text(
        json.dumps({"last_run_utc": f"{stale_date.isoformat()}T12:00:00Z"}),
        encoding="utf-8",
    )

    ns = _load_helpers()
    state = ns["_load_algorithmic_metrics"](str(metrics_csv), str(manifest_json))
    # Date-sorted latest row is 2025-11-15 (68.0%), not iloc[-1] (61.0%)
    assert state["acc"] == 68.0
    assert state["brier"] == 0.201
    assert state["ll"] == 0.58
    assert state["latest_run_date"] == stale_date
    assert state["stale_days"] == 25

    ns["_render_algorithmic_performance_section"](str(metrics_csv), str(manifest_json))
    ns["render_section_heading"].assert_called_once_with(
        "📊 Algorithmic Performance (Out-of-Time Backtested)", level=2
    )
    assert ns["st"].info.call_count == 1
    assert "may be stale" in ns["st"].info.call_args.args[0]
    assert ns["render_accessible_chart"].call_count == 2


def test_render_map_header_and_legend_calls_heading_and_legend_html():
    ns = _load_helpers()
    ns["_render_map_header_and_legend"](
        selected_week=7, has_matchup=True, travel_distance_miles=900.0
    )
    ns["render_section_heading"].assert_called_once_with("Interactive NFL Landscape", level=2)
    ns["st"].markdown.assert_called_once()
    html_arg = ns["st"].markdown.call_args.args[0]
    assert "Week 7 Travel Arc (900 mi)" in html_arg
    assert ns["st"].markdown.call_args.kwargs["unsafe_allow_html"] is True


def test_render_fantasy_mode_switch_buttons_wires_callbacks_and_optional_keys():
    ns = _load_helpers()
    callback = MagicMock()

    ns["_render_fantasy_mode_switch_buttons"](
        callback,
        demo_key="sleeper_fallback_demo_btn",
        manual_key="sleeper_fallback_manual_btn",
    )
    assert ns["st"].button.call_count == 2
    demo_call, manual_call = ns["st"].button.call_args_list
    assert demo_call.args == ("Switch to Demo Roster",)
    assert demo_call.kwargs == {
        "type": "primary",
        "width": "stretch",
        "on_click": callback,
        "args": ("demo",),
        "key": "sleeper_fallback_demo_btn",
    }
    assert manual_call.args == ("Open Manual Roster Builder",)
    assert manual_call.kwargs == {
        "width": "stretch",
        "on_click": callback,
        "args": ("manual",),
        "key": "sleeper_fallback_manual_btn",
    }

    ns["st"].button.reset_mock()
    ns["_render_fantasy_mode_switch_buttons"](callback)
    demo_call_2, manual_call_2 = ns["st"].button.call_args_list
    assert "key" not in demo_call_2.kwargs
    assert "key" not in manual_call_2.kwargs

    ns["st"].button.reset_mock()
    ns["_render_fantasy_mode_switch_buttons"](
        callback,
        include_sleeper=True,
        demo_key="yahoo_demo_btn",
        sleeper_key="yahoo_sleeper_btn",
        manual_key="yahoo_manual_btn",
    )
    assert ns["st"].button.call_count == 3
    demo_call_3, sleeper_call_3, manual_call_3 = ns["st"].button.call_args_list
    assert demo_call_3.args == ("Switch to Demo Roster",)
    assert demo_call_3.kwargs == {
        "type": "primary",
        "width": "stretch",
        "on_click": callback,
        "args": ("demo",),
        "key": "yahoo_demo_btn",
    }
    assert sleeper_call_3.args == ("Sync Sleeper Leagues",)
    assert sleeper_call_3.kwargs == {
        "width": "stretch",
        "on_click": callback,
        "args": ("sleeper",),
        "key": "yahoo_sleeper_btn",
    }
    assert manual_call_3.args == ("Open Manual Roster Builder",)
    assert manual_call_3.kwargs == {
        "width": "stretch",
        "on_click": callback,
        "args": ("manual",),
        "key": "yahoo_manual_btn",
    }

    ns["st"].button.reset_mock()
    ns["_render_fantasy_mode_switch_buttons"](callback, include_sleeper=True)
    assert ns["st"].button.call_count == 3
    _, sleeper_call_4, _ = ns["st"].button.call_args_list
    assert sleeper_call_4.args == ("Sync Sleeper Leagues",)
    assert "key" not in sleeper_call_4.kwargs


def _dotted_name(node: ast.AST) -> str | None:
    parts = []
    curr = node
    while isinstance(curr, ast.Attribute):
        parts.append(curr.attr)
        curr = curr.value
    if isinstance(curr, ast.Name):
        parts.append(curr.id)
        return ".".join(reversed(parts))
    return None


def test_app_py_consolidates_matchup_panels_and_gates_team_news():
    """Verify single call sites for matchup panels and on-demand load_team_news gating."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    spread_edge_calls = []
    live_game_calls = []
    matchup_ctx_calls = []
    get_tickets_calls = []
    load_news_calls = []
    sidebar_expander_calls = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _dotted_name(node.func)
        if name == "_render_spread_edge_section":
            spread_edge_calls.append(node)
        elif name == "get_live_game_data":
            live_game_calls.append(node)
        elif name == "_compute_matchup_context":
            matchup_ctx_calls.append(node)
        elif name == "load_team_news":
            load_news_calls.append(node)
        elif name in {"st.link_button", "st.sidebar.link_button"}:
            if (
                node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and "Get Tickets" in node.args[0].value
            ):
                get_tickets_calls.append((name, node.lineno))
        elif name == "st.sidebar.expander":
            sidebar_expander_calls.append(node.lineno)

    assert len(spread_edge_calls) == 1, (
        f"Expected 1 _render_spread_edge_section call, found {[n.lineno for n in spread_edge_calls]}"
    )
    assert len(live_game_calls) == 1, (
        f"Expected 1 get_live_game_data call, found {[n.lineno for n in live_game_calls]}"
    )
    assert len(matchup_ctx_calls) == 1, (
        f"Expected 1 _compute_matchup_context call, found {[n.lineno for n in matchup_ctx_calls]}"
    )
    assert len(get_tickets_calls) == 1, (
        f"Expected 1 Get Tickets link_button call, found {get_tickets_calls}"
    )
    assert get_tickets_calls[0][0] == "st.link_button", (
        f"Get Tickets must live in tab_map (st.link_button), not {get_tickets_calls[0][0]}"
    )
    assert sidebar_expander_calls == [], (
        f"Legacy matchup expanders must be removed from st.sidebar, found at lines {sidebar_expander_calls}"
    )

    assert len(load_news_calls) == 1, (
        f"Expected 1 load_team_news call, found {[n.lineno for n in load_news_calls]}"
    )

    # Verify load_team_news is guarded inside an `if` block tied to team_news_requested
    news_call = load_news_calls[0]
    enclosing_if = None
    enclosing_with_container = None
    cur: ast.AST | None = news_call
    while cur is not None:
        if isinstance(cur, ast.If) and enclosing_if is None:
            enclosing_if = cur
        if (
            isinstance(cur, ast.With)
            and enclosing_if is not None
            and enclosing_with_container is None
        ):
            enclosing_with_container = cur
        cur = parent_map.get(cur)

    assert enclosing_if is not None, "load_team_news must be guarded inside an if-statement"
    container_source = ast.unparse(enclosing_with_container or enclosing_if)
    assert "team_news_requested" in container_source, (
        "load_team_news guard must be wired to st.session_state.team_news_requested"
    )
    assert "Load Team News & Injuries" in container_source, (
        "On-demand news container must render the Load Team News & Injuries button"
    )


def test_compute_matchup_context_ml_elo_and_no_matchup(tmp_path):
    preds_csv = tmp_path / "weekly_predictions.csv"
    preds_csv.write_text(
        "week,home_team,away_team,home_win_prob,model_margin,game_id\n"
        "1,BAL,KC,0.60,4.5,2026_01_KC_BAL\n",
        encoding="utf-8",
    )
    sched = pd.DataFrame([{"game_id": "2026_01_KC_BAL", "spread_line": 2.5}])
    team_dict = {"BAL": {"Rating": 1600}, "KC": {"Rating": 1550}}

    ns = _load_helpers()
    compute_ctx = ns["_compute_matchup_context"]

    common = {
        "selected_week": 1,
        "selected_abbr": "BAL",
        "selected_team": "Baltimore Ravens",
        "home_abbr": "BAL",
        "away_abbr": "KC",
        "is_home": True,
        "opp_name": "Kansas City Chiefs",
        "loc": "Home",
        "venue_name": "M&T Bank Stadium",
        "dest_surface": "Grass",
        "dest_roof": "Open",
        "travel_distance_miles": 0.0,
        "actual_away_flight": 964.0,
        "hfa_points": 45,
        "away_team_name": "Kansas City Chiefs",
        "away_usual_surface": "Grass",
        "away_usual_roof": "Open",
        "team_dict": team_dict,
        "official_schedule": sched,
        "inj_val": 0,
        "wea_val": 0,
        "trv_val": 0,
        "apply_live_weather": False,
        "weather_available": False,
        "live_weather": None,
        "weather_affects_matchup": False,
        "ml_file": str(preds_csv),
    }

    no_game = compute_ctx(has_matchup=False, **common)
    assert no_game["has_game"] is False
    assert no_game["used_ml"] is False
    assert no_game["win_prob"] == 50.0
    assert no_game["spread_edge"] is None

    ml_ctx = compute_ctx(has_matchup=True, **common)
    assert ml_ctx["has_game"] is True
    assert ml_ctx["used_ml"] is True
    assert ml_ctx["win_prob"] > 60.0
    assert ml_ctx["spread_edge"] is not None
    assert ml_ctx["spread_edge"]["team_edge"] == pytest.approx(2.0)

    elo_ctx = compute_ctx(
        has_matchup=True,
        **{**common, "ml_file": str(tmp_path / "missing.csv")},
    )
    assert elo_ctx["has_game"] is True
    assert elo_ctx["used_ml"] is False
    assert elo_ctx["spread_edge"] is None
    assert 50.0 < elo_ctx["win_prob"] < 99.0
