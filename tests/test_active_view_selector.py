"""Regression tests for replacing top-level st.tabs with an active view selector."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

import a11y_helpers
import ats_audit
import fantasy_pipeline
import fantasy_roster
from fantasy_roster import (
    DEFAULT_SCORING_FORMAT,
    adjust_fallback_ppg,
    get_opponent_matchup_info,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "app.py"


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def _sample_schedule_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "game_id": "2026_01_KC_BAL",
                "season": 2026,
                "game_type": "REG",
                "week": 1,
                "home_team": "KC",
                "away_team": "BAL",
                "result": 7.0,
                "spread_line": 3.0,
            },
            {
                "game_id": "2026_01_BUF_CIN",
                "season": 2026,
                "game_type": "REG",
                "week": 1,
                "home_team": "BUF",
                "away_team": "CIN",
                "result": 3.0,
                "spread_line": 2.5,
            },
            {
                "game_id": "2026_05_BUF_KC",
                "season": 2026,
                "game_type": "REG",
                "week": 5,
                "home_team": "BUF",
                "away_team": "KC",
                "result": None,
                "spread_line": 1.5,
            },
        ]
    )


def _sample_weekly_stats_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "season_type": "REG",
                "player_display_name": "Patrick Mahomes",
                "fantasy_points_ppr": 24.5,
                "fantasy_points": 24.5,
                "receptions": 0.0,
                "team": "KC",
                "position": "QB",
                "week": 1,
            },
            {
                "season_type": "REG",
                "player_display_name": "Joe Burrow",
                "fantasy_points_ppr": 22.0,
                "fantasy_points": 22.0,
                "receptions": 0.0,
                "team": "CIN",
                "position": "QB",
                "week": 1,
            },
            {
                "season_type": "REG",
                "player_display_name": "Ja'Marr Chase",
                "fantasy_points_ppr": 21.0,
                "fantasy_points": 14.0,
                "receptions": 7.0,
                "team": "CIN",
                "position": "WR",
                "week": 1,
            },
            {
                "season_type": "REG",
                "player_display_name": "Christian McCaffrey",
                "fantasy_points_ppr": 23.0,
                "fantasy_points": 18.0,
                "receptions": 5.0,
                "team": "SF",
                "position": "RB",
                "week": 1,
            },
        ]
    )


def _load_projection_helpers():
    """Extract clean_player_name, get_opponent_def_rank, and get_algorithmic_projection from app.py via AST."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))
    wanted = {"clean_player_name", "get_opponent_def_rank", "get_algorithmic_projection"}
    nodes = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    ns = {
        "pd": pd,
        "re": re,
        "DEFAULT_SCORING_FORMAT": DEFAULT_SCORING_FORMAT,
        "adjust_fallback_ppg": adjust_fallback_ppg,
        "get_opponent_matchup_info": get_opponent_matchup_info,
    }
    exec(compile(module, str(APP_PATH), "exec"), ns)
    return ns


def test_top_level_navigation_replaces_st_tabs_with_view_selector_and_radio_fallback():
    """Regression guard: top-level st.tabs(tab_labels) must not return."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    # Ensure st.tabs(tab_labels) is not called at top level
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id == "st"
                and node.func.attr == "tabs"
            ):
                arg_names = [arg.id for arg in node.args if isinstance(arg, ast.Name)]
                assert "tab_labels" not in arg_names, (
                    f"Top-level st.tabs(tab_labels) must not be used (line {node.lineno})"
                )

    assert (
        'tab_labels = ["Matchup Map", "Power Rankings", "Model Performance", "Fantasy Manager"]'
        in source
    )
    assert 'key="active_view_selector"' in source
    assert 'if active_view == "Matchup Map":' in source
    assert 'elif active_view == "Power Rankings":' in source
    assert 'elif active_view == "Model Performance":' in source
    assert 'if active_view == "Fantasy Manager":' in source


def test_matchup_map_cold_load_and_rerun_skip_hidden_views(monkeypatch):
    """Cold load and widget reruns on Matchup Map must issue zero hidden-tab fetch or chart calls."""
    monkeypatch.chdir(REPO_ROOT)
    st.cache_data.clear()
    st.cache_resource.clear()

    # Configure authorized Yahoo user to prove even authorized visitors do NOT fetch Yahoo on Matchup Map
    monkeypatch.setattr(
        st,
        "secrets",
        {
            "yahoo": {
                "consumer_key": "k",
                "consumer_secret": "s",
                "access_token": "a",
                "refresh_token": "r",
            },
            "FANTASY_ALLOWED_EMAILS": ["owner@example.com"],
        },
    )
    monkeypatch.setattr(
        st,
        "user",
        SimpleNamespace(
            is_logged_in=True,
            email="owner@example.com",
            get=lambda k, d=None: "owner@example.com" if k == "email" else d,
        ),
    )

    calls = {
        "stats_player": 0,
        "yahoo_rosters": 0,
        "ppg_baselines": 0,
        "player_catalog": 0,
        "deduplicate_predictions": 0,
        "render_accessible_chart": 0,
        "epa_tiers_chart": 0,
    }

    sched_df = _sample_schedule_df()
    stats_df = _sample_weekly_stats_df()
    real_dedup = ats_audit.deduplicate_predictions
    real_chart = a11y_helpers.render_accessible_chart
    real_vega = a11y_helpers.render_accessible_vega_lite_chart
    real_ppg = fantasy_roster.compute_scoring_points_series
    real_catalog = fantasy_roster.build_player_catalog_from_weekly

    def fake_read_parquet(url, *args, **kwargs):
        url_str = str(url)
        if "schedules/games.parquet" in url_str:
            return sched_df.copy()
        if "stats_player_week_" in url_str:
            calls["stats_player"] += 1
            return stats_df.copy()
        return pd.DataFrame()

    def fake_get(url, *args, **kwargs):
        if "scoreboard" in url:
            return _FakeResponse({"events": []})
        return _FakeResponse({})

    def spy_yahoo(*args, **kwargs):
        calls["yahoo_rosters"] += 1
        return pd.DataFrame(), {}

    def spy_ppg(*args, **kwargs):
        calls["ppg_baselines"] += 1
        return real_ppg(*args, **kwargs)

    def spy_catalog(*args, **kwargs):
        calls["player_catalog"] += 1
        return real_catalog(*args, **kwargs)

    def spy_dedup(*args, **kwargs):
        calls["deduplicate_predictions"] += 1
        return real_dedup(*args, **kwargs)

    def spy_chart(*args, **kwargs):
        calls["render_accessible_chart"] += 1
        return real_chart(*args, **kwargs)

    def spy_vega(*args, **kwargs):
        calls["epa_tiers_chart"] += 1
        return real_vega(*args, **kwargs)

    with (
        patch.object(pd, "read_parquet", side_effect=fake_read_parquet),
        patch.object(requests, "get", side_effect=fake_get),
        patch.object(fantasy_pipeline, "fetch_complete_fantasy_state", side_effect=spy_yahoo),
        patch.object(fantasy_roster, "compute_scoring_points_series", side_effect=spy_ppg),
        patch.object(fantasy_roster, "build_player_catalog_from_weekly", side_effect=spy_catalog),
        patch.object(ats_audit, "deduplicate_predictions", side_effect=spy_dedup),
        patch.object(a11y_helpers, "render_accessible_chart", side_effect=spy_chart),
        patch.object(a11y_helpers, "render_accessible_vega_lite_chart", side_effect=spy_vega),
    ):
        # 1. Cold load on default Matchup Map
        at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        assert not at.exception
        assert at.session_state["active_view"] == "Matchup Map"
        assert calls["stats_player"] == 0
        assert calls["yahoo_rosters"] == 0
        assert calls["ppg_baselines"] == 0
        assert calls["player_catalog"] == 0
        assert calls["render_accessible_chart"] == 0
        assert calls["epa_tiers_chart"] == 0

        # 2. Widget rerun on Matchup Map (changing sidebar Weather Severity slider)
        for k in calls:
            calls[k] = 0
        weather_slider = next(s for s in at.sidebar.slider if "Weather Severity" in s.label)
        weather_slider.set_value(5).run()
        assert not at.exception
        assert at.session_state["active_view"] == "Matchup Map"
        assert calls["stats_player"] == 0
        assert calls["yahoo_rosters"] == 0
        assert calls["ppg_baselines"] == 0
        assert calls["player_catalog"] == 0
        assert calls["deduplicate_predictions"] == 0
        assert calls["render_accessible_chart"] == 0
        assert calls["epa_tiers_chart"] == 0

        # 3. Switching to Power Rankings renders leaderboard + EPA tiers without fantasy/perf work
        at.segmented_control(key="active_view_selector").set_value("Power Rankings").run()
        assert not at.exception
        assert at.session_state["active_view"] == "Power Rankings"
        assert any("32-Team NFL Power Rankings" in h.value for h in at.header)
        assert calls["epa_tiers_chart"] == 1
        assert calls["stats_player"] == 0
        assert calls["yahoo_rosters"] == 0
        assert calls["render_accessible_chart"] == 0

        # 4. Switching to Model Performance renders performance summary + audit charts without fantasy work
        for k in calls:
            calls[k] = 0
        at.segmented_control(key="active_view_selector").set_value("Model Performance").run()
        assert not at.exception
        assert at.session_state["active_view"] == "Model Performance"
        assert any("Algorithmic Performance" in h.value for h in at.header)
        assert any("Model Calibration & Accuracy Audit" in h.value for h in at.header)
        assert calls["deduplicate_predictions"] >= 1
        assert calls["render_accessible_chart"] >= 3
        assert calls["stats_player"] == 0
        assert calls["yahoo_rosters"] == 0
        assert calls["player_catalog"] == 0

        # 5. Switching to Fantasy Manager loads nflverse stats, checks Yahoo auth, and builds catalog
        for k in calls:
            calls[k] = 0
        at.segmented_control(key="active_view_selector").set_value("Fantasy Manager").run()
        assert not at.exception
        assert at.session_state["active_view"] == "Fantasy Manager"
        assert any("Live Fantasy Intelligence" in h.value for h in at.header)
        assert calls["stats_player"] == 1
        assert calls["yahoo_rosters"] == 1
        assert calls["ppg_baselines"] >= 1
        assert calls["player_catalog"] == 1
        assert calls["render_accessible_chart"] == 0

        # 6. Returning to Matchup Map stops fantasy reruns while keeping caches warm
        for k in calls:
            calls[k] = 0
        at.segmented_control(key="active_view_selector").set_value("Matchup Map").run()
        assert not at.exception
        assert at.session_state["active_view"] == "Matchup Map"
        assert calls["stats_player"] == 0
        assert calls["yahoo_rosters"] == 0
        assert calls["player_catalog"] == 0
        assert calls["render_accessible_chart"] == 0

        # Returning again to Fantasy Manager hits warm caches (zero stats_player Parquet reload)
        at.segmented_control(key="active_view_selector").set_value("Fantasy Manager").run()
        assert not at.exception
        assert calls["stats_player"] == 0
        assert calls["yahoo_rosters"] == 0

    st.cache_data.clear()
    st.cache_resource.clear()


def test_state_preserved_across_view_switches_and_none_deselection(monkeypatch):
    """Sidebar selections and fantasy state survive view switches; None deselection keeps active view."""
    monkeypatch.chdir(REPO_ROOT)
    st.cache_data.clear()
    st.cache_resource.clear()

    sched_df = _sample_schedule_df()
    stats_df = _sample_weekly_stats_df()

    def fake_read_parquet(url, *args, **kwargs):
        url_str = str(url)
        if "schedules/games.parquet" in url_str:
            return sched_df.copy()
        if "stats_player_week_" in url_str:
            return stats_df.copy()
        return pd.DataFrame()

    def fake_get(url, *args, **kwargs):
        if "scoreboard" in url:
            return _FakeResponse({"events": []})
        return _FakeResponse({})

    with (
        patch.object(pd, "read_parquet", side_effect=fake_read_parquet),
        patch.object(requests, "get", side_effect=fake_get),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        assert not at.exception

        # Change sidebar team and week on Matchup Map
        team_sb = next(sb for sb in at.sidebar.selectbox if "Team" in sb.label)
        week_sb = next(sb for sb in at.sidebar.selectbox if "Week" in sb.label)
        team_sb.set_value("Buffalo Bills").run()
        week_sb.set_value(5).run()
        assert at.session_state["selected_team"] == "Buffalo Bills"
        assert at.session_state["selected_week"] == 5

        # Switch to Fantasy Manager, customize mode, scoring format, and manual_roster_entries
        at.segmented_control(key="active_view_selector").set_value("Fantasy Manager").run()
        assert not at.exception
        assert at.session_state["selected_team"] == "Buffalo Bills"
        assert at.session_state["selected_week"] == 5

        at.segmented_control(key="fantasy_mode_switcher").set_value("manual").run()
        at.segmented_control(key="fantasy_scoring_switcher").set_value("Half-PPR").run()
        custom_entries = [
            {
                "Fantasy_Slot": "QB",
                "Player": "Joe Burrow",
                "Real_Pos": "QB",
                "NFL_Team": "CIN",
                "Health_Status": "Healthy",
            }
        ]
        at.session_state["manual_roster_entries"] = custom_entries
        at.run()
        assert not at.exception

        # Switch to Matchup Map -> Model Performance -> back to Fantasy Manager
        at.segmented_control(key="active_view_selector").set_value("Matchup Map").run()
        assert not at.exception
        assert at.session_state["selected_team"] == "Buffalo Bills"
        assert at.session_state["selected_week"] == 5
        assert at.session_state["fantasy_roster_mode"] == "manual"
        assert at.session_state["fantasy_scoring_format"] == "Half-PPR"
        assert at.session_state["manual_roster_entries"] == custom_entries

        # Deselecting the active segmented_control pill (None) keeps current view instead of blanking
        at.segmented_control(key="active_view_selector").set_value(None).run()
        assert not at.exception
        assert at.session_state["active_view"] == "Matchup Map"

        at.segmented_control(key="active_view_selector").set_value("Fantasy Manager").run()
        assert not at.exception
        assert at.session_state["selected_team"] == "Buffalo Bills"
        assert at.session_state["selected_week"] == 5
        assert at.session_state["fantasy_roster_mode"] == "manual"
        assert at.session_state["fantasy_scoring_format"] == "Half-PPR"
        assert at.session_state["manual_roster_entries"] == custom_entries

    st.cache_data.clear()
    st.cache_resource.clear()


def test_get_algorithmic_projection_reuses_precomputed_matchup_info():
    """Passing matchup_info to get_algorithmic_projection avoids duplicate get_opponent_def_rank calls."""
    ns = _load_projection_helpers()
    sched_df = _sample_schedule_df()
    team_dict = {"KC": {"Def": 8}, "BAL": {"Def": 24}}
    ppg_dict = {"Patrick Mahomes": 24.0}

    precomputed = ns["get_opponent_def_rank"]("KC", 1, sched_df, team_dict)
    baseline_proj = ns["get_algorithmic_projection"](
        "Patrick Mahomes",
        "KC",
        "QB",
        "Healthy",
        ppg_dict,
        1,
        sched_df,
        team_dict,
    )

    lookup_calls = []

    def fail_if_called(*args, **kwargs):
        lookup_calls.append((args, kwargs))
        raise AssertionError(
            "get_opponent_def_rank should not be called when matchup_info is passed"
        )

    ns["get_opponent_def_rank"] = fail_if_called
    reused_proj = ns["get_algorithmic_projection"](
        "Patrick Mahomes",
        "KC",
        "QB",
        "Healthy",
        ppg_dict,
        1,
        sched_df,
        team_dict,
        matchup_info=precomputed,
    )

    assert lookup_calls == []
    assert reused_proj == baseline_proj


def test_radio_fallback_when_segmented_control_unavailable(monkeypatch):
    """When st.segmented_control is absent, top-level navigation falls back to horizontal st.radio."""
    monkeypatch.chdir(REPO_ROOT)
    st.cache_data.clear()
    st.cache_resource.clear()

    sched_df = _sample_schedule_df()

    def fake_read_parquet(url, *args, **kwargs):
        if "schedules/games.parquet" in str(url):
            return sched_df.copy()
        return pd.DataFrame()

    def fake_get(url, *args, **kwargs):
        if "scoreboard" in url:
            return _FakeResponse({"events": []})
        return _FakeResponse({})

    with (
        patch.object(pd, "read_parquet", side_effect=fake_read_parquet),
        patch.object(requests, "get", side_effect=fake_get),
    ):
        monkeypatch.delattr(st, "segmented_control", raising=False)
        at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        assert not at.exception
        assert at.session_state["active_view"] == "Matchup Map"
        view_radios = [r for r in at.radio if r.label == "Active View"]
        assert len(view_radios) == 1
        assert list(view_radios[0].options) == [
            "Matchup Map",
            "Power Rankings",
            "Model Performance",
            "Fantasy Manager",
        ]

        view_radios[0].set_value("Model Performance").run()
        assert not at.exception
        assert at.session_state["active_view"] == "Model Performance"
        assert any("Model Calibration & Accuracy Audit" in h.value for h in at.header)

    st.cache_data.clear()
    st.cache_resource.clear()
