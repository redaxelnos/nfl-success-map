"""Unit and AppTest coverage for FeedResult loaders, degraded banners, and multi-view exports."""

from __future__ import annotations

import ast
import csv
import datetime
import inspect
import io
import json
import math
import os
import pickle
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

import fantasy_pipeline
from feed_status import (
    ADJUSTED_RANKINGS_COLUMNS,
    FeedResult,
    build_adjusted_rankings_csv,
    build_scenario_json,
    build_scenario_payload,
    build_weekly_slate_csv,
    feed_empty,
    feed_error,
    feed_ok,
    sanitize_csv_cell,
    sanitize_dataframe_for_csv,
)
from slate_board import DISPLAY_COLUMNS, build_weekly_slate_df, filter_weekly_slate

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "app.py"


def _extract_app_loaders():
    """Extract the six external loaders and helpers from app.py for isolated unit testing."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    wanted_funcs = {
        "get_secret_safe",
        "fetch_csv_from_url",
        "_read_nflverse_parquet_with_csv_fallback",
        "get_yahoo_oauth_credentials",
        "load_official_schedules",
        "load_league_injuries",
        "load_team_headlines",
        "load_team_news",
        "_build_weather_metrics",
        "_parse_nws_wind_mph",
        "_resolve_nws_hourly_url",
        "_fetch_open_meteo_current",
        "_fetch_nws_current",
        "_fetch_live_stadium_weather_cached",
        "get_live_stadium_weather",
        "fetch_espn_scoreboard",
        "get_live_game_data",
        "load_live_rosters_and_meta",
        "clean_player_name",
        "get_locked_nfl_teams",
        "_load_nflverse_weekly_stats",
        "load_real_ppg_baselines",
    }
    wanted_assigns = {
        "HTTP_TIMEOUT_SECONDS",
        "HTTP_FALLBACK_TIMEOUT_SECONDS",
        "NFL_ABBR_MAP",
        "CURRENT_YEAR",
        "_now",
        "NFLVERSE_SCHEDULE_COLUMNS",
        "NFLVERSE_INJURY_COLUMNS",
        "NFLVERSE_WEEKLY_STATS_PARQUET_COLUMNS",
        "NFLVERSE_WEEKLY_STATS_CSV_COLUMNS",
    }

    selected_nodes = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in {
            "nfl_utils",
            "feed_status",
            "fantasy_roster",
        }:
            selected_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            selected_nodes.append(node)
        elif isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & wanted_assigns:
                selected_nodes.append(node)

    mod = ast.Module(body=selected_nodes, type_ignores=[])
    ns = {
        "inspect": inspect,
        "io": io,
        "os": os,
        "json": json,
        "math": math,
        "datetime": datetime,
        "time": time,
        "pd": pd,
        "requests": requests,
        "st": st,
        "fetch_complete_fantasy_state": fantasy_pipeline.fetch_complete_fantasy_state,
        "get_allowed_league_ids": fantasy_pipeline.get_allowed_league_ids,
    }
    exec(compile(mod, str(APP_PATH), "exec"), ns)
    return ns


@pytest.fixture
def loaders():
    st.cache_data.clear()
    ns = _extract_app_loaders()
    yield ns
    st.cache_data.clear()


def _http_500_response():
    resp = MagicMock()
    resp.status_code = 500
    resp.raise_for_status.side_effect = requests.HTTPError("500 Server Error")
    return resp


def _ok_text_response(text: str):
    resp = MagicMock()
    resp.status_code = 200
    resp.text = text
    resp.raise_for_status.return_value = None
    return resp


def _ok_json_response(payload):
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


# ---------------------------------------------------------------------
# 1. FeedResult dataclass & pickle serializability for @st.cache_data
# ---------------------------------------------------------------------
def test_feed_result_dataclass_and_pickle_roundtrip():
    df = pd.DataFrame([{"team": "KC", "val": 1}])
    ok_res = feed_ok(df, source="test-feed")
    assert isinstance(ok_res, FeedResult)
    assert ok_res.status == "ok"
    assert ok_res.is_ok
    assert not ok_res.is_empty
    assert not ok_res.is_error
    assert ok_res.error_message is None
    assert ok_res.source == "test-feed"

    restored = pickle.loads(pickle.dumps(ok_res))
    assert restored.status == "ok"
    assert restored.source == "test-feed"
    pd.testing.assert_frame_equal(restored.data, df)

    empty_res = feed_empty([], source="empty-feed")
    assert empty_res.is_empty and empty_res.error_message is None

    err_res = feed_error(None, error_message="Upstream unavailable.", source="err-feed")
    assert err_res.is_error
    assert err_res.error_message == "Upstream unavailable."
    assert err_res.source == "err-feed"


# ---------------------------------------------------------------------
# 2. All six external loaders: HTTP 500, timeout, empty, and ok transitions
# ---------------------------------------------------------------------
def test_load_official_schedules_transitions(loaders):
    year = loaders["CURRENT_YEAR"]
    parquet_fail = patch.object(pd, "read_parquet", side_effect=OSError("parquet unavailable"))

    # HTTP 500 on both URLs -> status="error"
    with parquet_fail, patch.object(requests, "get", return_value=_http_500_response()):
        res = loaders["load_official_schedules"](year)
        assert isinstance(res, FeedResult)
        assert res.status == "error"
        assert res.data.empty
        assert res.error_message
        assert res.source == "nflverse Official Schedule"

    # Timeout -> status="error"
    st.cache_data.clear()
    with parquet_fail, patch.object(requests, "get", side_effect=requests.Timeout("timed out")):
        res = loaders["load_official_schedules"](year)
        assert res.status == "error"

    # Valid CSV with no matching season -> status="empty"
    st.cache_data.clear()
    csv_other_year = (
        "game_id,season,game_type,week,home_team,away_team\n2020_01_A_B,2020,REG,1,KC,BUF\n"
    )
    with (
        parquet_fail,
        patch.object(requests, "get", return_value=_ok_text_response(csv_other_year)),
    ):
        res = loaders["load_official_schedules"](year)
        assert res.status == "empty"
        assert res.data.empty
        assert res.error_message is None

    # Valid CSV -> status="ok" with normalized abbreviations
    st.cache_data.clear()
    csv_ok = (
        f"game_id,season,game_type,week,home_team,away_team\n{year}_01_LA_WSH,{year},REG,1,WSH,LA\n"
    )
    with parquet_fail, patch.object(requests, "get", return_value=_ok_text_response(csv_ok)):
        res = loaders["load_official_schedules"](year)
        assert res.status == "ok"
        assert len(res.data) == 1
        assert res.data.iloc[0]["home_team"] == "WAS"
        assert res.data.iloc[0]["away_team"] == "LAR"


def test_load_league_injuries_and_headlines_transitions(loaders):
    year = loaders["CURRENT_YEAR"]
    parquet_fail = patch.object(pd, "read_parquet", side_effect=OSError("parquet unavailable"))

    # HTTP 500 on both injuries & headlines -> distinct error FeedResults
    with parquet_fail, patch.object(requests, "get", return_value=_http_500_response()):
        inj_res = loaders["load_league_injuries"](year)
        news_res = loaders["load_team_headlines"]("KC")
        combined = loaders["load_team_news"]("KC", year)

        assert inj_res.status == "error"
        assert inj_res.data.empty
        assert news_res.status == "error"
        assert news_res.data == []
        assert combined["injuries"].status == "error"
        assert combined["news"].status == "error"
        # Must never contain the legacy green checkmark fallback
        assert combined["injuries"].data == []

    # True empty state (200 OK with empty articles & no team injuries) -> status="empty"
    st.cache_data.clear()
    inj_csv = (
        "team,week,full_name,position,report_status,practice_status,report_primary_injury,practice_primary_injury\n"
        "BUF,1,Healthy Player,WR,,Full Participation in Practice,,Rest\n"
    )

    def _empty_get(url, *args, **kwargs):
        if "injuries_" in url:
            return _ok_text_response(inj_csv)
        return _ok_json_response({"articles": []})

    with parquet_fail, patch.object(requests, "get", side_effect=_empty_get):
        combined = loaders["load_team_news"]("KC", year)
        assert combined["injuries"].status == "empty"
        assert combined["injuries"].error_message is None
        assert combined["news"].status == "empty"
        assert combined["news"].error_message is None


def test_get_live_stadium_weather_transitions(loaders):
    # Indoor dome -> always ok without HTTP call
    with patch.object(requests, "get", side_effect=AssertionError("should not call HTTP for dome")):
        dome_res = loaders["get_live_stadium_weather"](33.75, -84.4, "Retractable Roof")
        assert dome_res.status == "ok"
        assert dome_res.data["condition"] == "Controlled (Indoor)"
        assert dome_res.data["temp"] == 72.0

    # Outdoor HTTP 500 -> status="error", data=None (never fabricated 70.0°F / 0.0 mph)
    st.cache_data.clear()
    with patch.object(requests, "get", return_value=_http_500_response()):
        err_res = loaders["get_live_stadium_weather"](39.0489, -94.4839, "Open / Outdoor")
        assert err_res.status == "error"
        assert err_res.data is None
        assert err_res.error_message
        assert err_res.source == "Open-Meteo Stadium Weather"

    # Outdoor timeout -> status="error"
    st.cache_data.clear()
    with patch.object(requests, "get", side_effect=requests.Timeout("open-meteo timeout")):
        err_res = loaders["get_live_stadium_weather"](39.0489, -94.4839, "Open / Outdoor")
        assert err_res.status == "error"
        assert err_res.data is None

    # Outdoor 200 OK -> status="ok"
    st.cache_data.clear()
    payload = {"current": {"temperature_2m": 28.0, "wind_speed_10m": 22.0, "precipitation": 0.1}}
    with patch.object(requests, "get", return_value=_ok_json_response(payload)):
        ok_res = loaders["get_live_stadium_weather"](39.0489, -94.4839, "Open / Outdoor")
        assert ok_res.status == "ok"
        assert ok_res.data["temp"] == 28.0
        assert ok_res.data["wind"] == 22.0
        assert ok_res.data["penalty"] == 10.0


def test_espn_scoreboard_and_live_game_data_transitions(loaders):
    year = loaders["CURRENT_YEAR"]

    # HTTP 500 -> both fetch_espn_scoreboard and get_live_game_data return status="error"
    with patch.object(requests, "get", return_value=_http_500_response()):
        sb_res = loaders["fetch_espn_scoreboard"](year, 5)
        game_res = loaders["get_live_game_data"]("KC", 5)
        assert sb_res.status == "error"
        assert sb_res.data == {}
        assert game_res.status == "error"
        assert game_res.data is None
        assert game_res.error_message
        assert loaders["get_locked_nfl_teams"](year, 5) == set()

    # Valid empty events -> status="empty" (true upcoming/bye state, NOT error)
    st.cache_data.clear()
    with patch.object(requests, "get", return_value=_ok_json_response({"events": []})):
        sb_res = loaders["fetch_espn_scoreboard"](year, 5)
        game_res = loaders["get_live_game_data"]("KC", 5)
        assert sb_res.status == "empty"
        assert game_res.status == "empty"
        assert game_res.data is None
        assert game_res.error_message is None


def test_yahoo_rosters_and_nflverse_weekly_stats_transitions(loaders, monkeypatch):
    year = loaders["CURRENT_YEAR"]

    # Yahoo roster failure -> status="error" without leaking OAuth token
    monkeypatch.setattr(
        st,
        "secrets",
        {"yahoo": {"consumer_key": "k", "access_token": "SUPER_SECRET_TOKEN_123"}},
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("OAuth failure SUPER_SECRET_TOKEN_123")

    loaders["load_live_rosters_and_meta"].clear()
    loaders["fetch_complete_fantasy_state"] = _boom
    # Re-bind module global in extracted namespace
    loaders["load_live_rosters_and_meta"].__wrapped__.__globals__[
        "fetch_complete_fantasy_state"
    ] = _boom
    res = loaders["load_live_rosters_and_meta"]()
    assert res.status == "error"
    assert res.data[0].empty
    assert res.data[1] == {}
    assert "SUPER_SECRET_TOKEN_123" not in (res.error_message or "")
    assert res.source == "Yahoo Fantasy Rosters"

    # nflverse weekly stats HTTP 500 -> status="error"
    st.cache_data.clear()
    parquet_fail = patch.object(pd, "read_parquet", side_effect=OSError("parquet unavailable"))
    with parquet_fail, patch.object(requests, "get", return_value=_http_500_response()):
        stats_res = loaders["_load_nflverse_weekly_stats"](year)
        assert stats_res.status == "error"
        assert stats_res.data.empty
        assert stats_res.source == "nflverse Player Stats"
        assert loaders["load_real_ppg_baselines"](year) == {}

    # nflverse weekly stats 200 OK -> status="ok"
    st.cache_data.clear()
    stats_csv = (
        "season_type,player_display_name,fantasy_points_ppr\n"
        "REG,Patrick Mahomes,24.0\n"
        "REG,Patrick Mahomes,26.0\n"
        "REG,Patrick Mahomes,25.0\n"
    )
    with parquet_fail, patch.object(requests, "get", return_value=_ok_text_response(stats_csv)):
        stats_res = loaders["_load_nflverse_weekly_stats"](year)
        assert stats_res.status == "ok"
        assert not stats_res.data.empty
        ppg = loaders["load_real_ppg_baselines"](year)
        assert ppg["Patrick Mahomes"] == pytest.approx(25.0)


# ---------------------------------------------------------------------
# 3. Export payload schema integrity tests (all three exports)
# ---------------------------------------------------------------------
def test_weekly_slate_csv_export_schema():
    sample_slate = pd.DataFrame(
        [
            {
                "game_id": "2026_01_DEN_KC",
                "week": 1,
                "home_team": "KC",
                "away_team": "DEN",
                "select_team_abbr": "KC",
                "Matchup": "DEN @ KC",
                "Market Spread": "KC -2.5",
                "Model Spread": "KC -7.0",
                "Spread Edge (pts)": 4.5,
                "Recommended Side": "KC",
                "Home Win %": 65.4,
                "Away Win %": 34.6,
                "Line Status": "Published",
            }
        ]
    )
    raw_bytes = build_weekly_slate_csv(sample_slate)
    assert isinstance(raw_bytes, bytes)
    parsed = pd.read_csv(io.BytesIO(raw_bytes))
    assert list(parsed.columns) == DISPLAY_COLUMNS
    assert len(parsed) == 1
    assert parsed.iloc[0]["Matchup"] == "DEN @ KC"
    assert parsed.iloc[0]["Spread Edge (pts)"] == pytest.approx(4.5)


def test_adjusted_rankings_csv_export_schema():
    df_teams = pd.DataFrame(
        [
            {
                "abbr": f"T{i:02d}",
                "team": f"Team {i:02d}",
                "Off": i,
                "Def": 33 - i,
                "TO": i - 16,
                "SOS": ".500",
                "Rating": 1500.0 + i,
                "BasePlayoff": 50.0,
                "adjusted_playoff": 45.6 if i == 1 else 50.0,
                "lat": 39.0,
                "lon": -94.0,
            }
            for i in range(1, 33)
        ]
    )
    raw_bytes = build_adjusted_rankings_csv(df_teams)
    parsed = pd.read_csv(io.BytesIO(raw_bytes))
    assert len(parsed) == 32
    assert list(parsed.columns) == ADJUSTED_RANKINGS_COLUMNS
    assert "adjusted_playoff" in parsed.columns
    assert parsed.loc[parsed["abbr"] == "T01", "adjusted_playoff"].iloc[0] == pytest.approx(45.6)


def test_what_if_scenario_json_export_schema():
    raw_bytes = build_scenario_json(
        team="Kansas City Chiefs",
        team_abbr="KC",
        week=5,
        opponent="Buffalo Bills",
        opponent_abbr="BUF",
        inj_val=4,
        wea_val=3,
        trv_val=2,
        apply_live_weather=False,
        active_weather_penalty=3.0,
        adjusted_playoff_odds=78.4,
        adjusted_matchup_win_prob=58.2,
        weather_available=False,
    )
    assert isinstance(raw_bytes, bytes)
    parsed = json.loads(raw_bytes.decode("utf-8"))
    expected = build_scenario_payload(
        team="Kansas City Chiefs",
        team_abbr="KC",
        week=5,
        opponent="Buffalo Bills",
        opponent_abbr="BUF",
        inj_val=4,
        wea_val=3,
        trv_val=2,
        apply_live_weather=False,
        active_weather_penalty=3.0,
        adjusted_playoff_odds=78.4,
        adjusted_matchup_win_prob=58.2,
        weather_available=False,
    )
    assert parsed == expected
    assert parsed["team"] == "Kansas City Chiefs"
    assert parsed["team_abbr"] == "KC"
    assert parsed["week"] == 5
    assert parsed["opponent"] == "Buffalo Bills"
    assert parsed["sliders"] == {"inj_val": 4, "wea_val": 3, "trv_val": 2}
    assert parsed["apply_live_weather"] is False
    assert parsed["weather_available"] is False
    assert parsed["adjusted_playoff_odds"] == 78.4
    assert parsed["adjusted_matchup_win_prob"] == 58.2


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("=1+1", "'=1+1"),
        ("+1+1", "'+1+1"),
        ("-1+1", "'-1+1"),
        ("@SUM(1,1)", "'@SUM(1,1)"),
        ("\t=1+1", "'\t=1+1"),
        ("\r=1+1", "'\r'=1+1"),
        ("  =1+1", "'  =1+1"),
        (" \tKC", "' \tKC"),
        ("safe\n=1+1", "safe\n'=1+1"),
        ("safe\r\n  +1+1", "safe\r\n'  +1+1"),
        ("-3.5", "-3.5"),
        ("-2", "-2"),
        ("DEN @ KC", "DEN @ KC"),
        ("", ""),
        (-3, -3),
        (-3.5, -3.5),
        (None, None),
    ],
)
def test_sanitize_csv_cell_neutralizes_formulas_and_preserves_numbers(raw, expected):
    assert sanitize_csv_cell(raw) == expected


def test_sanitize_csv_cell_preserves_missing_scalars():
    nan_result = sanitize_csv_cell(np.nan)
    assert isinstance(nan_result, float) and np.isnan(nan_result)
    assert sanitize_csv_cell(pd.NA) is pd.NA


def test_sanitize_dataframe_for_csv_sanitizes_headers_and_preserves_dtypes():
    original = pd.DataFrame(
        {
            "=Header": pd.Series(["=1+1", None, pd.NA, "Safe"], dtype="object"),
            "notes": pd.Series(["+1+1", pd.NA, "-3.5", "safe\n=1+1"], dtype="string"),
            "TO": [-3, -2, 0, 4],
            "Spread Edge (pts)": [4.5, np.nan, 1.2, 0.0],
        }
    )
    sanitized = sanitize_dataframe_for_csv(original)

    # Original DataFrame is not mutated
    assert list(original.columns) == ["=Header", "notes", "TO", "Spread Edge (pts)"]
    assert original["=Header"].iloc[0] == "=1+1"

    assert list(sanitized.columns) == ["'=Header", "notes", "TO", "Spread Edge (pts)"]
    assert sanitized["'=Header"].iloc[0] == "'=1+1"
    assert pd.isna(sanitized["'=Header"].iloc[1])
    assert pd.isna(sanitized["'=Header"].iloc[2])
    assert sanitized["'=Header"].iloc[3] == "Safe"

    assert sanitized["notes"].iloc[0] == "'+1+1"
    assert pd.isna(sanitized["notes"].iloc[1])
    assert sanitized["notes"].iloc[2] == "-3.5"
    assert sanitized["notes"].iloc[3] == "safe\n'=1+1"

    assert pd.api.types.is_integer_dtype(sanitized["TO"])
    assert pd.api.types.is_float_dtype(sanitized["Spread Edge (pts)"])
    assert sanitized["TO"].iloc[0] == -3
    assert pd.isna(sanitized["Spread Edge (pts)"].iloc[1])

    csv_text = sanitized.to_csv(index=False)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert rows[1]["'=Header"] == ""
    assert rows[2]["'=Header"] == ""
    assert rows[1]["notes"] == ""


def test_weekly_slate_csv_neutralizes_formula_injection_and_preserves_numbers():
    preds_df = pd.DataFrame(
        [
            {
                "game_id": "2026_01_F1_F2",
                "week": 1,
                "home_team": "=1+1",
                "away_team": "+1+1",
                "model_margin": 4.5,
                "market_margin": 2.0,
                "home_win_prob": 0.654,
                "away_win_prob": 0.346,
            },
            {
                "game_id": "2026_01_F3_F4",
                "week": 1,
                "home_team": "@SUM(1,1)",
                "away_team": "safe\n=1+1",
                "model_margin": -1.5,
                "market_margin": 1.0,
                "home_win_prob": 0.421,
                "away_win_prob": 0.579,
            },
        ]
    )
    slate_df = build_weekly_slate_df(preds_df, official_schedule=None, season=2026)
    filtered = filter_weekly_slate(slate_df, week=1)
    # Add extra rows testing leading space, leading tab, minus formula, plain negative string, and missing values
    extra = pd.DataFrame(
        [
            {
                "Matchup": "  =1+1",
                "Market Spread": "-3.5",
                "Model Spread": "-1+1",
                "Spread Edge (pts)": 3.5,
                "Recommended Side": "\t=1+1",
                "Home Win %": 60.0,
                "Away Win %": 40.0,
                "Line Status": pd.NA,
            }
        ]
    )
    combined = pd.concat([filtered[DISPLAY_COLUMNS], extra], ignore_index=True)

    slate_csv = build_weekly_slate_csv(combined).decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(slate_csv)))
    assert list(rows[0].keys()) == DISPLAY_COLUMNS

    by_status_or_matchup = {r["Matchup"]: r for r in rows}
    first = by_status_or_matchup["'+1+1 @ =1+1"]
    assert first["Market Spread"].startswith("'=1+1")
    assert first["Model Spread"].startswith("'=1+1")
    assert first["Recommended Side"] == "'=1+1"
    assert float(first["Spread Edge (pts)"]) == pytest.approx(2.5)

    second = by_status_or_matchup["safe\n'=1+1 @ @SUM(1,1)"]
    assert second["Market Spread"].startswith("'@SUM(1,1)")
    assert second["Model Spread"].startswith("'@SUM(1,1)")
    assert second["Recommended Side"] == "safe\n'=1+1"

    third = by_status_or_matchup["'  =1+1"]
    assert third["Market Spread"] == "-3.5"
    assert third["Model Spread"] == "'-1+1"
    assert third["Recommended Side"] == "'\t=1+1"
    assert third["Line Status"] == ""
    assert float(third["Spread Edge (pts)"]) == pytest.approx(3.5)

    # Empty DataFrame still yields valid UTF-8 header row
    empty_csv = build_weekly_slate_csv(pd.DataFrame()).decode("utf-8").strip()
    assert empty_csv == ",".join(DISPLAY_COLUMNS)


def test_adjusted_rankings_csv_neutralizes_formula_injection_and_preserves_numbers():
    df_teams = pd.DataFrame(
        [
            {
                "abbr": "=1+1",
                "team": "+1+1",
                "Off": 1,
                "Def": 3,
                "TO": -3,
                "SOS": "-3.5",
                "Rating": 1525.4,
                "BasePlayoff": 72.5,
                "adjusted_playoff": 68.4,
            },
            {
                "abbr": "@SUM(1,1)",
                "team": "safe\n=1+1",
                "Off": 4,
                "Def": 2,
                "TO": -2,
                "SOS": "-1+1",
                "Rating": 1490.0,
                "BasePlayoff": 50.0,
                "adjusted_playoff": 48.2,
            },
            {
                "abbr": "  =1+1",
                "team": "\t=1+1",
                "Off": 8,
                "Def": 9,
                "TO": 5,
                "SOS": None,
                "Rating": 1450.0,
                "BasePlayoff": 35.0,
                "adjusted_playoff": 31.0,
            },
        ]
    )

    rankings_csv = build_adjusted_rankings_csv(df_teams).decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(rankings_csv)))
    assert list(rows[0].keys()) == ADJUSTED_RANKINGS_COLUMNS

    assert rows[0]["abbr"] == "'=1+1"
    assert rows[0]["team"] == "'+1+1"
    assert rows[0]["TO"] == "-3"
    assert rows[0]["SOS"] == "-3.5"
    assert float(rows[0]["adjusted_playoff"]) == pytest.approx(68.4)

    assert rows[1]["abbr"] == "'@SUM(1,1)"
    assert rows[1]["team"] == "safe\n'=1+1"
    assert rows[1]["TO"] == "-2"
    assert rows[1]["SOS"] == "'-1+1"

    assert rows[2]["abbr"] == "'  =1+1"
    assert rows[2]["team"] == "'\t=1+1"
    assert rows[2]["SOS"] == ""

    # Empty DataFrame still yields valid UTF-8 header row
    empty_csv = build_adjusted_rankings_csv(pd.DataFrame()).decode("utf-8").strip()
    assert empty_csv == ",".join(ADJUSTED_RANKINGS_COLUMNS)


# ---------------------------------------------------------------------
# 4. End-to-end AppTest verification under simulated upstream outages
# ---------------------------------------------------------------------
def test_apptest_degraded_feeds_show_warnings_and_disable_weather_checkbox(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    st.cache_data.clear()
    st.cache_resource.clear()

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
            "FANTASY_ALLOWED_EMAILS": "owner@example.com",
        },
    )
    monkeypatch.setattr(
        st,
        "user",
        SimpleNamespace(is_logged_in=True, email="owner@example.com"),
    )

    # Simulate total upstream outage across all external HTTP & Yahoo calls
    def _failing_get(url, *args, **kwargs):
        return _http_500_response()

    def _failing_yahoo(*args, **kwargs):
        raise requests.Timeout("Yahoo Fantasy timed out")

    def _failing_parquet(*args, **kwargs):
        raise OSError("500 Server Error")

    monkeypatch.setattr(requests, "get", _failing_get)
    monkeypatch.setattr(pd, "read_parquet", _failing_parquet)
    monkeypatch.setattr(fantasy_pipeline, "fetch_complete_fantasy_state", _failing_yahoo)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception

    # Trigger on-demand Team News & Injuries fetch so injury/headline warnings render too
    news_btns = [b for b in at.button if "Load Team News" in b.label]
    if news_btns:
        news_btns[0].click().run()
        assert not at.exception

    # Warning banners appear across degraded Matchup Map feeds (without eager Fantasy fetches)
    all_warnings = [w.value for w in at.warning] + [w.value for w in at.sidebar.warning]
    combined_warnings = "\n".join(all_warnings)
    assert "Official Schedule" in combined_warnings or "schedule" in combined_warnings.lower()
    assert "Live Scoreboard Unavailable" in combined_warnings
    assert "nflverse Injury Report" in combined_warnings
    assert "ESPN Team Headlines" in combined_warnings
    assert "nflverse Player Stats" not in combined_warnings
    assert "Yahoo Fantasy Rosters" not in combined_warnings

    # Must NEVER show false healthy / upcoming / fabricated weather states on outage
    all_info = "\n".join([i.value for i in at.info] + [i.value for i in at.sidebar.info])
    all_md = "\n".join([m.value for m in at.markdown] + [m.value for m in at.sidebar.markdown])
    assert "No active impact injuries reported (or injury feed unavailable)" not in all_md
    assert "Upcoming Matchup" not in all_info
    assert "70.0°F" not in all_md

    # Live weather checkbox is disabled and manual weather slider remains enabled
    weather_cbs = [
        cb for cb in at.sidebar.checkbox if "Inject live weather penalty into odds" in cb.label
    ]
    assert len(weather_cbs) == 1
    assert weather_cbs[0].disabled is True
    assert weather_cbs[0].value is False

    weather_sliders = [s for s in at.sidebar.slider if "Weather Severity" in s.label]
    assert len(weather_sliders) == 1
    assert weather_sliders[0].disabled is False

    # Switching to Fantasy Manager surfaces nflverse Player Stats and Yahoo Fantasy Rosters warnings
    at.segmented_control(key="active_view_selector").set_value("Fantasy Manager").run()
    assert not at.exception
    fantasy_warnings = "\n".join(w.value for w in at.warning)
    assert "nflverse Player Stats" in fantasy_warnings
    assert "Yahoo Fantasy Rosters" in fantasy_warnings

    # Verify all three download buttons exist in app.py with expected filenames
    app_src = APP_PATH.read_text(encoding="utf-8")
    assert 'file_name=f"nfl_weekly_slate_w{active_slate_week}.csv"' in app_src
    assert 'file_name=f"nfl_adjusted_rankings_w{selected_week}.csv"' in app_src
    assert 'file_name=f"nfl_scenario_{selected_abbr}_w{selected_week}.json"' in app_src
    assert app_src.count("download_button(") >= 3

    st.cache_data.clear()
    st.cache_resource.clear()
