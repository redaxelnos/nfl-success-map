import ast
import copy
import datetime
import math
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests
import streamlit as st

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def load_app_functions():
    """Extract and execute target functions and constants from app.py with real st.cache_data."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    wanted_funcs = {
        "load_team_data",
        "load_league_injuries",
        "load_team_headlines",
        "load_team_news",
        "fetch_espn_scoreboard",
        "get_live_game_data",
        "get_locked_nfl_teams",
    }
    wanted_assigns = {"NFL_ABBR_MAP", "CURRENT_YEAR", "_now"}

    selected_nodes = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "nfl_utils":
            selected_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            selected_nodes.append(node)
        elif isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & wanted_assigns:
                selected_nodes.append(node)

    mod = ast.Module(body=selected_nodes, type_ignores=[])
    ns = {
        "os": os,
        "math": math,
        "datetime": datetime,
        "pd": pd,
        "requests": requests,
        "st": st,
    }
    exec(compile(mod, str(APP_PATH), "exec"), ns)
    return ns


@pytest.fixture
def app_ns():
    st.cache_data.clear()
    ns = load_app_functions()
    yield ns
    st.cache_data.clear()


def _sample_injuries_df():
    return pd.DataFrame(
        [
            {
                "team": "KC",
                "week": 4,
                "full_name": "Old Week Player",
                "position": "RB",
                "report_status": "Out",
                "practice_status": "DNP",
                "report_primary_injury": "Hamstring",
                "practice_primary_injury": "Hamstring",
            },
            {
                "team": "KC",
                "week": 5,
                "full_name": "Healthy Full",
                "position": "TE",
                "report_status": "",
                "practice_status": "Full Participation in Practice",
                "report_primary_injury": "",
                "practice_primary_injury": "Rest",
            },
            {
                "team": "KC",
                "week": 5,
                "full_name": "Questionable WR",
                "position": "WR",
                "report_status": "Questionable",
                "practice_status": "Limited",
                "report_primary_injury": "Ankle",
                "practice_primary_injury": "Ankle",
            },
            {
                "team": "KC",
                "week": 5,
                "full_name": "Out CB",
                "position": "CB",
                "report_status": "Out",
                "practice_status": "DNP",
                "report_primary_injury": "",
                "practice_primary_injury": "Knee",
            },
            {
                "team": "WSH",
                "week": 5,
                "full_name": "Commanders QB",
                "position": "QB",
                "report_status": "Doubtful",
                "practice_status": "DNP",
                "report_primary_injury": "Shoulder",
                "practice_primary_injury": "Shoulder",
            },
            {
                "team": "LA",
                "week": 5,
                "full_name": "Rams WR",
                "position": "WR",
                "report_status": "Out",
                "practice_status": "DNP",
                "report_primary_injury": "Foot",
                "practice_primary_injury": "Foot",
            },
        ]
    )


def _sample_scoreboard_payload():
    return {
        "events": [
            {
                "status": {"type": {"state": "in", "shortDetail": "Q3 08:15"}},
                "competitions": [
                    {
                        "competitors": [
                            {"homeAway": "home", "score": "21", "team": {"abbreviation": "KC"}},
                            {"homeAway": "away", "score": "17", "team": {"abbreviation": "WSH"}},
                        ],
                        "situation": {
                            "lastPlay": {
                                "text": "P.Mahomes pass short right to T.Kelce",
                                "probability": {
                                    "homeWinPercentage": 0.684,
                                    "awayWinPercentage": 0.316,
                                },
                            }
                        },
                    }
                ],
            },
            {
                "status": {"type": {"state": "post", "shortDetail": "Final"}},
                "competitions": [
                    {
                        "competitors": [
                            {"homeAway": "home", "score": "24", "team": {"abbreviation": "LAR"}},
                            {"homeAway": "away", "score": "10", "team": {"abbreviation": "LV"}},
                        ]
                    }
                ],
            },
            {
                "status": {"type": {"state": "pre", "shortDetail": "Sun 4:25 PM"}},
                "competitions": [
                    {
                        "competitors": [
                            {"homeAway": "home", "score": "0", "team": {"abbreviation": "BUF"}},
                            {"homeAway": "away", "score": "0", "team": {"abbreviation": "MIA"}},
                        ]
                    }
                ],
            },
        ]
    }


def test_decorator_configuration():
    """Verify league loaders are cached with expected TTLs and team filters are uncached."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

    def get_cache_ttl(func_node):
        for dec in func_node.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and dec.func.attr == "cache_data"
            ):
                for kw in dec.keywords:
                    if kw.arg == "ttl" and isinstance(kw.value, ast.Constant):
                        return kw.value.value
        return None

    assert get_cache_ttl(funcs["load_league_injuries"]) == 3600
    assert get_cache_ttl(funcs["load_team_headlines"]) == 3600
    assert get_cache_ttl(funcs["fetch_espn_scoreboard"]) == 30

    assert get_cache_ttl(funcs["load_team_news"]) is None
    assert get_cache_ttl(funcs["get_live_game_data"]) is None
    assert get_cache_ttl(funcs["get_locked_nfl_teams"]) is None


def test_32_team_sweep_injuries_csv_downloaded_once(app_ns):
    """Calling load_team_news for all 32 teams downloads injuries_{year}.csv exactly once."""
    abbrs = app_ns["load_team_data"]()["abbr"].tolist()
    assert len(abbrs) == 32

    year = app_ns["CURRENT_YEAR"]
    csv_urls = []
    headline_urls = []

    def fake_read_csv(url, *args, **kwargs):
        csv_urls.append(str(url))
        return _sample_injuries_df()

    def fake_get(url, *args, **kwargs):
        headline_urls.append(url)
        resp = MagicMock()
        resp.json.return_value = {
            "articles": [{"headline": "Breaking", "links": {"web": {"href": "https://espn.com/a"}}}]
        }
        return resp

    with (
        patch.object(pd, "read_csv", side_effect=fake_read_csv),
        patch.object(requests, "get", side_effect=fake_get),
    ):
        for abbr in abbrs:
            res = app_ns["load_team_news"](abbr, year)
            assert set(res.keys()) == {"injuries", "news"}

    injury_csv_calls = [u for u in csv_urls if f"injuries_{year}.csv" in u]
    assert len(injury_csv_calls) == 1
    assert len(headline_urls) == 32
    assert any("/teams/WSH/news" in u for u in headline_urls)
    assert not any("/teams/WAS/news" in u for u in headline_urls)


def test_32_team_sweep_scoreboard_fetched_once_shared_with_locked_teams(app_ns):
    """32x get_live_game_data + get_locked_nfl_teams hits ESPN scoreboard URL exactly once."""
    abbrs = app_ns["load_team_data"]()["abbr"].tolist()
    assert len(abbrs) == 32

    year = app_ns["CURRENT_YEAR"]
    week = 5
    scoreboard_urls = []

    def fake_get(url, *args, **kwargs):
        scoreboard_urls.append(url)
        resp = MagicMock()
        resp.json.return_value = _sample_scoreboard_payload()
        return resp

    with patch.object(requests, "get", side_effect=fake_get):
        for abbr in abbrs:
            app_ns["get_live_game_data"](abbr, week)
        locked = app_ns["get_locked_nfl_teams"](year, week)

    assert len(scoreboard_urls) == 1
    assert f"dates={year}&seasontype=2&week={week}" in scoreboard_urls[0]
    assert {"KC", "WSH", "WAS", "LAR", "LA", "LV", "OAK"} == locked


def test_load_team_news_regression_normal_alias_and_failures(app_ns):
    """Verify exact output schemas, ranking, alias mapping, and fallbacks for load_team_news."""
    year = app_ns["CURRENT_YEAR"]

    def fake_get(url, *args, **kwargs):
        resp = MagicMock()
        if "/teams/WSH/news" in url:
            resp.json.return_value = {
                "articles": [
                    {"headline": "WSH Story", "links": {"web": {"href": "https://espn.com/wsh"}}}
                ]
            }
        else:
            resp.json.return_value = {"articles": []}
        return resp

    with (
        patch.object(pd, "read_csv", return_value=_sample_injuries_df()),
        patch.object(requests, "get", side_effect=fake_get),
    ):
        kc = app_ns["load_team_news"]("KC", year)
        # Out ranks ahead of Questionable; Full Participation is excluded; week 4 ignored
        assert kc["injuries"] == [
            "**CB Out CB:** Out (Knee)",
            "**WR Questionable WR:** Questionable (Ankle)",
        ]
        assert kc["news"] == ["No breaking team headlines right now."]

        # WAS maps to WSH in both normalized injuries and ESPN headlines
        was = app_ns["load_team_news"]("WAS", year)
        assert was["injuries"] == ["**QB Commanders QB:** Doubtful (Shoulder)"]
        assert was["news"] == ["📰 [WSH Story](https://espn.com/wsh)"]

        # LA normalized to LAR via NFL_ABBR_MAP
        lar = app_ns["load_team_news"]("LAR", year)
        assert lar["injuries"] == ["**WR Rams WR:** Out (Foot)"]

        # Team with no injuries returns fallback string
        buf = app_ns["load_team_news"]("BUF", year)
        assert buf["injuries"] == [
            "✅ No active impact injuries reported (or injury feed unavailable)."
        ]

    # Network failure fallbacks
    st.cache_data.clear()
    with (
        patch.object(pd, "read_csv", side_effect=RuntimeError("csv down")),
        patch.object(requests, "get", side_effect=requests.RequestException("espn down")),
    ):
        failed = app_ns["load_team_news"]("KC", year)
        assert failed == {
            "injuries": ["✅ No active impact injuries reported (or injury feed unavailable)."],
            "news": ["No breaking team headlines right now."],
        }


def test_scoreboard_functions_regression_aliases_and_failures(app_ns):
    """Verify get_live_game_data and get_locked_nfl_teams outputs, aliases, and fallbacks."""
    year = app_ns["CURRENT_YEAR"]
    week = 5

    resp = MagicMock()
    resp.json.return_value = _sample_scoreboard_payload()

    with patch.object(requests, "get", return_value=resp):
        kc_game = app_ns["get_live_game_data"]("KC", week)
        assert kc_game == {
            "status": "in",
            "clock": "Q3 08:15",
            "home_abbr": "KC",
            "home_score": "21",
            "away_abbr": "WSH",
            "away_score": "17",
            "wp": 68.4,
            "possession": "P.Mahomes pass short right to T.Kelce",
        }

        # WAS -> WSH alias gets awayWinPercentage
        was_game = app_ns["get_live_game_data"]("WAS", week)
        assert was_game["wp"] == 31.6
        assert was_game["away_abbr"] == "WSH"

        # Final game has wp=None, possession=None
        lar_game = app_ns["get_live_game_data"]("LAR", week)
        assert lar_game == {
            "status": "post",
            "clock": "Final",
            "home_abbr": "LAR",
            "home_score": "24",
            "away_abbr": "LV",
            "away_score": "10",
            "wp": None,
            "possession": None,
        }

        # Team not in scoreboard returns None
        assert app_ns["get_live_game_data"]("DAL", week) is None

        # Locked teams include in/post teams and aliases, exclude pre-game teams
        locked = app_ns["get_locked_nfl_teams"](year, week)
        assert locked == {"KC", "WSH", "WAS", "LAR", "LA", "LV", "OAK"}
        assert "BUF" not in locked
        assert "MIA" not in locked

    # Network failure fallbacks
    st.cache_data.clear()
    with patch.object(requests, "get", side_effect=requests.RequestException("timeout")):
        assert app_ns["get_live_game_data"]("KC", week) is None
        assert app_ns["get_locked_nfl_teams"](year, week) == set()


def test_cached_objects_not_mutated_and_cache_clear_refetches(app_ns):
    """Ensure cached DataFrame/dicts are not mutated and st.cache_data.clear() forces refetch."""
    year = app_ns["CURRENT_YEAR"]
    week = 5

    raw_payload = _sample_scoreboard_payload()
    payload_snapshot = copy.deepcopy(raw_payload)

    resp = MagicMock()
    resp.json.return_value = raw_payload

    csv_count = 0
    req_count = 0

    def fake_read_csv(*args, **kwargs):
        nonlocal csv_count
        csv_count += 1
        return _sample_injuries_df()

    def fake_get(url, *args, **kwargs):
        nonlocal req_count
        req_count += 1
        return resp

    with (
        patch.object(pd, "read_csv", side_effect=fake_read_csv),
        patch.object(requests, "get", side_effect=fake_get),
    ):
        cached_inj = app_ns["load_league_injuries"](year)
        cols_before = list(cached_inj.columns)
        app_ns["load_team_news"]("KC", year)
        # Cached DataFrame must not gain a 'rank' column
        assert list(cached_inj.columns) == cols_before

        # Mutating returned news list must not mutate cached headlines
        news_res = app_ns["load_team_news"]("KC", year)
        news_res["news"].append("MUTATED")
        assert "MUTATED" not in app_ns["load_team_headlines"]("KC")

        # Scoreboard payload must not be mutated
        cached_sb = app_ns["fetch_espn_scoreboard"](year, week)
        app_ns["get_live_game_data"]("KC", week)
        app_ns["get_locked_nfl_teams"](year, week)
        assert cached_sb == payload_snapshot

        assert csv_count == 1
        sb_before_clear = req_count

        # Force Real-Time Sync calls st.cache_data.clear()
        st.cache_data.clear()
        app_ns["load_team_news"]("KC", year)
        app_ns["get_live_game_data"]("KC", week)
        assert csv_count == 2
        assert req_count > sb_before_clear
