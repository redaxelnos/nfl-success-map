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
        "_read_nflverse_parquet_with_csv_fallback",
        "load_official_schedules",
        "load_league_injuries",
        "load_league_injuries_status",
        "load_team_headlines",
        "load_team_news",
        "fetch_espn_scoreboard",
        "get_live_game_data",
        "get_locked_nfl_teams",
        "_load_nflverse_weekly_stats",
    }
    wanted_assigns = {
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

    assert get_cache_ttl(funcs["load_official_schedules"]) == 3600
    assert get_cache_ttl(funcs["load_league_injuries"]) == 3600
    assert get_cache_ttl(funcs["load_league_injuries_status"]) == 3600
    assert get_cache_ttl(funcs["_load_nflverse_weekly_stats"]) == 3600
    assert get_cache_ttl(funcs["load_team_headlines"]) == 3600
    assert get_cache_ttl(funcs["fetch_espn_scoreboard"]) == 30

    assert get_cache_ttl(funcs["load_team_news"]) is None
    assert get_cache_ttl(funcs["get_live_game_data"]) is None
    assert get_cache_ttl(funcs["get_locked_nfl_teams"]) is None


def test_32_team_sweep_injuries_csv_downloaded_once(app_ns):
    """Calling load_team_news for all 32 teams downloads projected injuries_{year}.parquet once."""
    abbrs = app_ns["load_team_data"]()["abbr"].tolist()
    assert len(abbrs) == 32

    year = app_ns["CURRENT_YEAR"]
    parquet_calls = []
    csv_urls = []
    headline_urls = []

    def fake_read_parquet(url, *args, **kwargs):
        parquet_calls.append((str(url), kwargs.get("columns")))
        df = _sample_injuries_df()
        cols = kwargs.get("columns")
        return df[list(cols)].copy() if cols is not None else df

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
        patch.object(pd, "read_parquet", side_effect=fake_read_parquet),
        patch.object(pd, "read_csv", side_effect=fake_read_csv),
        patch.object(requests, "get", side_effect=fake_get),
    ):
        for abbr in abbrs:
            res = app_ns["load_team_news"](abbr, year)
            assert set(res.keys()) == {"injuries", "news"}

    assert len(parquet_calls) == 1
    assert f"injuries_{year}.parquet" in parquet_calls[0][0]
    assert parquet_calls[0][1] == list(app_ns["NFLVERSE_INJURY_COLUMNS"])
    assert csv_urls == []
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
        patch.object(pd, "read_parquet", return_value=_sample_injuries_df()),
        patch.object(pd, "read_csv", side_effect=AssertionError("Unexpected CSV fallback")),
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

    # Network failure fallbacks (both Parquet and CSV fail)
    st.cache_data.clear()
    with (
        patch.object(pd, "read_parquet", side_effect=RuntimeError("parquet down")),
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

    parquet_count = 0
    req_count = 0

    def fake_read_parquet(*args, **kwargs):
        nonlocal parquet_count
        parquet_count += 1
        return _sample_injuries_df()

    def fake_get(url, *args, **kwargs):
        nonlocal req_count
        req_count += 1
        return resp

    with (
        patch.object(pd, "read_parquet", side_effect=fake_read_parquet),
        patch.object(pd, "read_csv", side_effect=AssertionError("Unexpected CSV fallback")),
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

        assert parquet_count == 1
        sb_before_clear = req_count

        # Force Real-Time Sync calls st.cache_data.clear()
        st.cache_data.clear()
        app_ns["load_team_news"]("KC", year)
        app_ns["get_live_game_data"]("KC", week)
        assert parquet_count == 2
        assert req_count > sb_before_clear


def test_nflverse_loaders_request_projected_parquet_with_exact_columns(app_ns):
    """All nflverse loaders request projected Parquet assets with exact column allowlists."""
    year = app_ns["CURRENT_YEAR"]
    parquet_calls = []

    sample_sched = pd.DataFrame(
        [
            {
                "game_id": f"{year}_01_LA_WSH",
                "season": year,
                "game_type": "REG",
                "week": 1,
                "home_team": "WSH",
                "away_team": "LA",
                "result": 3.0,
                "spread_line": -2.5,
                "unused_col": "drop_me",
            },
            {
                "game_id": f"{year}_19_KC_BUF",
                "season": year,
                "game_type": "POST",
                "week": 19,
                "home_team": "KC",
                "away_team": "BUF",
                "result": 7.0,
                "spread_line": -1.5,
                "unused_col": "drop_me",
            },
        ]
    )
    sample_weekly = pd.DataFrame(
        [
            {
                "season_type": "REG",
                "player_display_name": "Patrick Mahomes",
                "fantasy_points_ppr": 24.5,
                "fantasy_points": 24.5,
                "receptions": 0,
                "team": "KC",
                "position": "QB",
                "week": 1,
                "passing_yards": 310,
            }
        ]
    )

    def fake_read_parquet(url, *args, **kwargs):
        cols = kwargs.get("columns")
        parquet_calls.append((str(url), cols))
        assert cols is not None, f"Missing column projection for {url}"
        if "schedules/games.parquet" in str(url):
            return sample_sched[list(cols)].copy()
        if f"injuries/injuries_{year}.parquet" in str(url):
            return _sample_injuries_df()[list(cols)].copy()
        if f"stats_player/stats_player_week_{year}.parquet" in str(url):
            return sample_weekly[list(cols)].copy()
        raise AssertionError(f"Unexpected Parquet URL: {url}")

    with (
        patch.object(pd, "read_parquet", side_effect=fake_read_parquet),
        patch.object(pd, "read_csv", side_effect=AssertionError("Unexpected CSV fallback")),
    ):
        sched_res = app_ns["load_official_schedules"](year)
        inj_df = app_ns["load_league_injuries"](year)
        inj_status = app_ns["load_league_injuries_status"](year)
        weekly_df = app_ns["_load_nflverse_weekly_stats"](year)

    assert sched_res["status"] == "ok"
    assert list(sched_res["data"].columns) == list(app_ns["NFLVERSE_SCHEDULE_COLUMNS"])
    assert len(sched_res["data"]) == 1
    assert sched_res["data"].iloc[0]["home_team"] == "WAS"
    assert sched_res["data"].iloc[0]["away_team"] == "LAR"

    assert list(inj_df.columns) == list(app_ns["NFLVERSE_INJURY_COLUMNS"])
    assert inj_status["status"] == "ok"
    assert list(inj_status["data"].columns) == list(app_ns["NFLVERSE_INJURY_COLUMNS"])
    assert list(weekly_df.columns) == list(app_ns["NFLVERSE_WEEKLY_STATS_PARQUET_COLUMNS"])

    assert parquet_calls == [
        (
            "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.parquet",
            list(app_ns["NFLVERSE_SCHEDULE_COLUMNS"]),
        ),
        (
            f"https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{year}.parquet",
            list(app_ns["NFLVERSE_INJURY_COLUMNS"]),
        ),
        (
            f"https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{year}.parquet",
            list(app_ns["NFLVERSE_INJURY_COLUMNS"]),
        ),
        (
            f"https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{year}.parquet",
            list(app_ns["NFLVERSE_WEEKLY_STATS_PARQUET_COLUMNS"]),
        ),
    ]


def test_nflverse_loaders_fallback_to_filtered_csv_when_parquet_fails(app_ns):
    """When Parquet fails, all loaders fall back to CSV with callable usecols projection."""
    year = app_ns["CURRENT_YEAR"]
    csv_calls = []

    sample_sched = pd.DataFrame(
        [
            {
                "game_id": f"{year}_01_BUF_KC",
                "season": year,
                "game_type": "REG",
                "week": 1,
                "home_team": "KC",
                "away_team": "BUF",
                "result": 3.0,
                "spread_line": 2.5,
                "gameday": f"{year}-09-08",
                "home_score": 27,
            }
        ]
    )
    sample_inj = _sample_injuries_df().assign(gsis_id="00-001", extra_unused="x")
    sample_weekly_legacy = pd.DataFrame(
        [
            {
                "season_type": "REG",
                "player_name": "P.Mahomes",
                "fantasy_points": 21.0,
                "recent_team": "KC",
                "position": "QB",
                "week": 1,
                "passing_yards": 300,
                "rushing_yards": 25,
            }
        ]
    )

    def _apply_usecols(df, usecols):
        assert callable(usecols), "CSV fallback must pass a callable usecols filter"
        return df[[c for c in df.columns if usecols(c)]].copy()

    def fake_read_csv(url, *args, **kwargs):
        url_str = str(url)
        usecols = kwargs.get("usecols")
        csv_calls.append((url_str, usecols))
        if "nflverse-data/releases/download/schedules/games.csv" in url_str:
            raise OSError("primary games.csv unavailable")
        if "nfldata/master/data/games.csv" in url_str:
            return _apply_usecols(sample_sched, usecols)
        if f"injuries_{year}.csv" in url_str:
            return _apply_usecols(sample_inj, usecols)
        if f"stats_player_week_{year}.csv" in url_str:
            raise OSError("current season weekly csv unavailable")
        if f"stats_player_week_{year - 1}.csv" in url_str:
            return _apply_usecols(sample_weekly_legacy, usecols)
        raise AssertionError(f"Unexpected CSV URL: {url_str}")

    with (
        patch.object(pd, "read_parquet", side_effect=OSError("parquet 404")),
        patch.object(pd, "read_csv", side_effect=fake_read_csv),
    ):
        sched_res = app_ns["load_official_schedules"](year)
        inj_df = app_ns["load_league_injuries"](year)
        inj_status = app_ns["load_league_injuries_status"](year)
        weekly_df = app_ns["_load_nflverse_weekly_stats"](year)

    assert sched_res["status"] == "ok"
    assert set(sched_res["data"].columns) == set(app_ns["NFLVERSE_SCHEDULE_COLUMNS"])
    assert "gameday" not in sched_res["data"].columns
    assert "home_score" not in sched_res["data"].columns

    assert set(inj_df.columns) == set(app_ns["NFLVERSE_INJURY_COLUMNS"])
    assert "gsis_id" not in inj_df.columns
    assert inj_status["status"] == "ok"
    assert set(inj_status["data"].columns) == set(app_ns["NFLVERSE_INJURY_COLUMNS"])

    # Legacy weekly CSV columns are preserved while unused stats columns are filtered out.
    assert set(weekly_df.columns) == {
        "season_type",
        "player_name",
        "fantasy_points",
        "recent_team",
        "position",
        "week",
    }
    assert "passing_yards" not in weekly_df.columns
    assert "rushing_yards" not in weekly_df.columns

    # Verify fallback hit both games.csv URLs, injuries_{year}.csv, and year -> year-1 weekly CSVs.
    called_urls = [u for u, _ in csv_calls]
    assert any("nflverse-data/releases/download/schedules/games.csv" in u for u in called_urls)
    assert any("nfldata/master/data/games.csv" in u for u in called_urls)
    assert any(f"injuries_{year}.csv" in u for u in called_urls)
    assert any(f"stats_player_week_{year}.csv" in u for u in called_urls)
    assert any(f"stats_player_week_{year - 1}.csv" in u for u in called_urls)
