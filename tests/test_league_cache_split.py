import ast
import copy
import datetime
import math
import os
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests
import streamlit as st

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def load_app_functions():
    """Extract and execute target functions and constants from app.py with real st.cache_data."""
    import io

    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    wanted_funcs = {
        "_get_file_mtime_ns",
        "_record_provenance_issue",
        "fetch_csv_from_url",
        "load_team_data",
        "_read_nflverse_parquet_with_csv_fallback",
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
        "fetch_live_matchup_feeds",
        "get_locked_nfl_teams",
        "_load_nflverse_weekly_stats",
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
        if isinstance(node, ast.ImportFrom) and node.module in {"nfl_utils", "feed_status"}:
            selected_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            selected_nodes.append(node)
        elif isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & wanted_assigns:
                selected_nodes.append(node)

    mod = ast.Module(body=selected_nodes, type_ignores=[])
    ns = {
        "io": io,
        "os": os,
        "math": math,
        "datetime": datetime,
        "time": time,
        "pd": pd,
        "requests": requests,
        "st": st,
        "_NFL_RUNTIME_PROVENANCE_ISSUES": [],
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

    def get_cache_ttls(func_node):
        ttls = []
        for dec in func_node.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and dec.func.attr == "cache_data"
            ):
                ttl_val = None
                for kw in dec.keywords:
                    if kw.arg == "ttl" and isinstance(kw.value, ast.Constant):
                        ttl_val = kw.value.value
                ttls.append(ttl_val)
        return ttls

    # Verify unified single @st.cache_data decorators with expected TTLs
    assert get_cache_ttls(funcs["load_official_schedules"]) == [3600]
    assert get_cache_ttls(funcs["load_league_injuries"]) == [3600]
    assert get_cache_ttls(funcs["_load_nflverse_weekly_stats"]) == [3600]
    assert get_cache_ttls(funcs["load_team_headlines"]) == [3600]
    assert get_cache_ttls(funcs["_fetch_live_stadium_weather_cached"]) == [900]
    assert get_cache_ttls(funcs["get_live_stadium_weather"]) == []
    # fetch_espn_scoreboard must have exactly ONE @st.cache_data(ttl=30) decorator
    assert get_cache_ttls(funcs["fetch_espn_scoreboard"]) == [30]

    # Duplicate legacy *_status loaders must not exist
    assert "load_league_injuries_status" not in funcs
    assert "load_team_headlines_status" not in funcs
    assert "load_team_news_status" not in funcs

    # Team filters and parallel orchestrators must remain uncached
    assert get_cache_ttls(funcs["load_team_news"]) == []
    assert get_cache_ttls(funcs["get_live_game_data"]) == []
    assert get_cache_ttls(funcs["fetch_live_matchup_feeds"]) == []
    assert get_cache_ttls(funcs["get_locked_nfl_teams"]) == []


def test_32_team_sweep_injuries_csv_downloaded_once(app_ns):
    """Calling load_team_news for all 32 teams downloads projected injuries_{year}.parquet once."""
    abbrs = app_ns["load_team_data"]()["abbr"].tolist()
    assert len(abbrs) == 32

    year = app_ns["CURRENT_YEAR"]
    parquet_calls = []
    csv_urls = []
    headline_urls = []
    injuries_csv_text = _sample_injuries_df().to_csv(index=False)

    def fake_read_parquet(url, *args, **kwargs):
        parquet_calls.append((str(url), kwargs.get("columns")))
        df = _sample_injuries_df()
        cols = kwargs.get("columns")
        return df[list(cols)].copy() if cols is not None else df

    def fake_read_csv(url, *args, **kwargs):
        csv_urls.append(str(url))
        return _sample_injuries_df()

    def fake_get(url, *args, **kwargs):
        resp = MagicMock()
        if f"injuries_{year}.csv" in url:
            csv_urls.append(url)
            resp.text = injuries_csv_text
        else:
            headline_urls.append(url)
            resp.json.return_value = {
                "articles": [
                    {"headline": "Breaking", "links": {"web": {"href": "https://espn.com/a"}}}
                ]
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
    """Verify exact output schemas, ranking, alias mapping, and FeedResult statuses for load_team_news."""
    year = app_ns["CURRENT_YEAR"]
    injuries_csv_text = _sample_injuries_df().to_csv(index=False)

    def fake_get(url, *args, **kwargs):
        resp = MagicMock()
        if f"injuries_{year}.csv" in url:
            resp.text = injuries_csv_text
        elif "/teams/WSH/news" in url:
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
        assert kc["injuries"].status == "ok"
        assert kc["injuries"].data == [
            "**CB Out CB:** Out (Knee)",
            "**WR Questionable WR:** Questionable (Ankle)",
        ]
        assert kc["news"].status == "empty"
        assert kc["news"].data == []

        # WAS maps to WSH in both normalized injuries and ESPN headlines
        was = app_ns["load_team_news"]("WAS", year)
        assert was["injuries"].status == "ok"
        assert was["injuries"].data == ["**QB Commanders QB:** Doubtful (Shoulder)"]
        assert was["news"].status == "ok"
        assert was["news"].data == ["📰 [WSH Story](https://espn.com/wsh)"]

        # LA normalized to LAR via NFL_ABBR_MAP
        lar = app_ns["load_team_news"]("LAR", year)
        assert lar["injuries"].data == ["**WR Rams WR:** Out (Foot)"]

        # Team with no injuries returns empty FeedResult (not error)
        buf = app_ns["load_team_news"]("BUF", year)
        assert buf["injuries"].status == "empty"
        assert buf["injuries"].data == []

    # Network failure fallbacks (both Parquet and CSV fail)
    st.cache_data.clear()
    with (
        patch.object(pd, "read_parquet", side_effect=RuntimeError("parquet down")),
        patch.object(pd, "read_csv", side_effect=RuntimeError("csv down")),
        patch.object(requests, "get", side_effect=requests.RequestException("espn down")),
    ):
        failed = app_ns["load_team_news"]("KC", year)
        assert failed["injuries"].status == "error"
        assert failed["injuries"].data == []
        assert failed["injuries"].error_message
        assert failed["news"].status == "error"
        assert failed["news"].data == []
        assert failed["news"].error_message


def test_scoreboard_functions_regression_aliases_and_failures(app_ns):
    """Verify get_live_game_data and get_locked_nfl_teams outputs, aliases, and FeedResult statuses."""
    year = app_ns["CURRENT_YEAR"]
    week = 5

    resp = MagicMock()
    resp.json.return_value = _sample_scoreboard_payload()

    with patch.object(requests, "get", return_value=resp):
        kc_res = app_ns["get_live_game_data"]("KC", week)
        assert kc_res.status == "ok"
        assert kc_res.data == {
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
        was_res = app_ns["get_live_game_data"]("WAS", week)
        assert was_res.status == "ok"
        assert was_res.data["wp"] == 31.6
        assert was_res.data["away_abbr"] == "WSH"

        # Final game has wp=None, possession=None
        lar_res = app_ns["get_live_game_data"]("LAR", week)
        assert lar_res.status == "ok"
        assert lar_res.data == {
            "status": "post",
            "clock": "Final",
            "home_abbr": "LAR",
            "home_score": "24",
            "away_abbr": "LV",
            "away_score": "10",
            "wp": None,
            "possession": None,
        }

        # Team not in scoreboard returns empty FeedResult with data=None
        dal_res = app_ns["get_live_game_data"]("DAL", week)
        assert dal_res.status == "empty"
        assert dal_res.data is None

        # Locked teams include in/post teams and aliases, exclude pre-game teams
        locked = app_ns["get_locked_nfl_teams"](year, week)
        assert locked == {"KC", "WSH", "WAS", "LAR", "LA", "LV", "OAK"}
        assert "BUF" not in locked
        assert "MIA" not in locked

    # Network failure returns status="error" for get_live_game_data and empty set for locked teams
    st.cache_data.clear()
    with patch.object(requests, "get", side_effect=requests.RequestException("timeout")):
        err_res = app_ns["get_live_game_data"]("KC", week)
        assert err_res.status == "error"
        assert err_res.data is None
        assert err_res.error_message
        assert app_ns["get_locked_nfl_teams"](year, week) == set()


def test_cached_objects_not_mutated_and_cache_clear_refetches(app_ns):
    """Ensure cached DataFrame/dicts are not mutated and st.cache_data.clear() forces refetch."""
    year = app_ns["CURRENT_YEAR"]
    week = 5

    raw_payload = _sample_scoreboard_payload()
    payload_snapshot = copy.deepcopy(raw_payload)
    injuries_csv_text = _sample_injuries_df().to_csv(index=False)

    parquet_count = 0
    req_count = 0

    def fake_read_parquet(*args, **kwargs):
        nonlocal parquet_count
        parquet_count += 1
        return _sample_injuries_df()

    def fake_get(url, *args, **kwargs):
        nonlocal req_count
        resp = MagicMock()
        if f"injuries_{year}.csv" in url:
            resp.text = injuries_csv_text
        else:
            req_count += 1
            resp.json.return_value = raw_payload
        return resp

    with (
        patch.object(pd, "read_parquet", side_effect=fake_read_parquet),
        patch.object(pd, "read_csv", side_effect=AssertionError("Unexpected CSV fallback")),
        patch.object(requests, "get", side_effect=fake_get),
    ):
        cached_inj = app_ns["load_league_injuries"](year).data
        cols_before = list(cached_inj.columns)
        app_ns["load_team_news"]("KC", year)
        # Cached DataFrame must not gain a 'rank' column
        assert list(cached_inj.columns) == cols_before

        # Mutating returned news list must not mutate cached headlines
        news_res = app_ns["load_team_news"]("KC", year)
        news_res["news"].data.append("MUTATED")
        assert "MUTATED" not in app_ns["load_team_headlines"]("KC").data

        # Scoreboard payload must not be mutated
        cached_sb = app_ns["fetch_espn_scoreboard"](year, week).data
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
        inj_res = app_ns["load_league_injuries"](year)
        weekly_res = app_ns["_load_nflverse_weekly_stats"](year)

    assert sched_res.status == "ok"
    assert list(sched_res.data.columns) == list(app_ns["NFLVERSE_SCHEDULE_COLUMNS"])
    assert len(sched_res.data) == 1
    assert sched_res.data.iloc[0]["home_team"] == "WAS"
    assert sched_res.data.iloc[0]["away_team"] == "LAR"

    assert inj_res.status == "ok"
    assert list(inj_res.data.columns) == list(app_ns["NFLVERSE_INJURY_COLUMNS"])
    assert weekly_res.status == "ok"
    assert list(weekly_res.data.columns) == list(app_ns["NFLVERSE_WEEKLY_STATS_PARQUET_COLUMNS"])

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

    real_read_csv = pd.read_csv
    csv_usecols_seen = []

    def fake_get(url, *args, **kwargs):
        url_str = str(url)
        csv_calls.append(url_str)
        resp = MagicMock()
        if "nflverse-data/releases/download/schedules/games.csv" in url_str:
            raise requests.RequestException("primary games.csv unavailable")
        if "nfldata/master/data/games.csv" in url_str:
            resp.text = sample_sched.to_csv(index=False)
            return resp
        if f"injuries_{year}.csv" in url_str:
            resp.text = sample_inj.to_csv(index=False)
            return resp
        if f"stats_player_week_{year}.csv" in url_str:
            resp.text = sample_weekly_legacy.to_csv(index=False)
            return resp
        raise AssertionError(f"Unexpected CSV URL: {url_str}")

    def spy_read_csv(*args, **kwargs):
        usecols = kwargs.get("usecols")
        assert callable(usecols), "CSV fallback must pass a callable usecols filter"
        csv_usecols_seen.append(usecols)
        return real_read_csv(*args, **kwargs)

    with (
        patch.object(pd, "read_parquet", side_effect=OSError("parquet 404")),
        patch.object(requests, "get", side_effect=fake_get),
        patch.object(pd, "read_csv", side_effect=spy_read_csv),
    ):
        sched_res = app_ns["load_official_schedules"](year)
        inj_res = app_ns["load_league_injuries"](year)
        weekly_res = app_ns["_load_nflverse_weekly_stats"](year)

    assert sched_res.status == "ok"
    assert set(sched_res.data.columns) == set(app_ns["NFLVERSE_SCHEDULE_COLUMNS"])
    assert "gameday" not in sched_res.data.columns
    assert "home_score" not in sched_res.data.columns

    assert inj_res.status == "ok"
    assert set(inj_res.data.columns) == set(app_ns["NFLVERSE_INJURY_COLUMNS"])
    assert "gsis_id" not in inj_res.data.columns

    # Legacy weekly CSV columns are preserved while unused stats columns are filtered out.
    assert weekly_res.status == "ok"
    assert set(weekly_res.data.columns) == {
        "season_type",
        "player_name",
        "fantasy_points",
        "recent_team",
        "position",
        "week",
    }
    assert "passing_yards" not in weekly_res.data.columns
    assert "rushing_yards" not in weekly_res.data.columns
    assert len(csv_usecols_seen) == 3

    # Verify fallback hit both games.csv URLs, injuries_{year}.csv, and current-season weekly CSV
    # without silently substituting prior-season (year - 1) stats.
    assert any("nflverse-data/releases/download/schedules/games.csv" in u for u in csv_calls)
    assert any("nfldata/master/data/games.csv" in u for u in csv_calls)
    assert any(f"injuries_{year}.csv" in u for u in csv_calls)
    assert any(f"stats_player_week_{year}.csv" in u for u in csv_calls)
    assert not any(f"stats_player_week_{year - 1}.csv" in u for u in csv_calls)


def test_fetch_live_matchup_feeds_runs_weather_and_scoreboard_in_parallel(app_ns):
    """Open-Meteo weather and ESPN scoreboard with 0.2s delays each complete in < 0.35s."""
    week = 5

    def delayed_get(url, *args, **kwargs):
        time.sleep(0.2)
        resp = MagicMock()
        if "open-meteo.com" in url:
            resp.json.return_value = {
                "current": {
                    "temperature_2m": 62.0,
                    "wind_speed_10m": 8.0,
                    "precipitation": 0.0,
                }
            }
        elif "scoreboard" in url:
            resp.json.return_value = _sample_scoreboard_payload()
        else:
            raise AssertionError(f"Unexpected URL: {url}")
        return resp

    with patch.object(requests, "get", side_effect=delayed_get):
        start = time.perf_counter()
        weather_res, live_res = app_ns["fetch_live_matchup_feeds"](
            39.0489, -94.4839, "Open / Outdoor", "KC", week
        )
        elapsed = time.perf_counter() - start

    assert weather_res.status == "ok"
    assert weather_res.data["temp"] == 62.0
    assert live_res.status == "ok"
    assert live_res.data["home_abbr"] == "KC"
    assert elapsed < 0.35, f"Expected parallel execution < 0.35s, took {elapsed:.3f}s"


def test_load_team_news_runs_injuries_and_headlines_in_parallel(app_ns):
    """On-demand load_team_news executes injuries and ESPN headlines concurrently (< 0.35s)."""
    year = app_ns["CURRENT_YEAR"]

    def delayed_read_parquet(url, *args, **kwargs):
        time.sleep(0.2)
        return _sample_injuries_df()

    def delayed_get(url, *args, **kwargs):
        time.sleep(0.2)
        resp = MagicMock()
        resp.json.return_value = {
            "articles": [
                {"headline": "KC Breaking", "links": {"web": {"href": "https://espn.com/kc"}}}
            ]
        }
        return resp

    with (
        patch.object(pd, "read_parquet", side_effect=delayed_read_parquet),
        patch.object(requests, "get", side_effect=delayed_get),
    ):
        start = time.perf_counter()
        result = app_ns["load_team_news"]("KC", year)
        elapsed = time.perf_counter() - start

    assert result["injuries"].status == "ok"
    assert result["news"].status == "ok"
    assert result["news"].data == ["📰 [KC Breaking](https://espn.com/kc)"]
    assert elapsed < 0.35, f"Expected parallel execution < 0.35s, took {elapsed:.3f}s"


def _load_sleeper_app_functions():
    """Extract Sleeper loader and parallel bundle helpers from app.py."""
    import fantasy_pipeline as fp

    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))
    wanted = {
        "load_sleeper_players_directory",
        "load_sleeper_league_data",
        "fetch_sleeper_league_and_players",
    }
    nodes = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    ns = {
        "requests": requests,
        "st": st,
        "SleeperAPIError": fp.SleeperAPIError,
        "fetch_sleeper_league_rosters": fp.fetch_sleeper_league_rosters,
        "fetch_sleeper_league_users": fp.fetch_sleeper_league_users,
        "fetch_sleeper_players_directory": fp.fetch_sleeper_players_directory,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(APP_PATH), "exec"), ns)
    return ns, fp.SleeperAPIError


def test_load_sleeper_league_data_runs_rosters_and_users_in_parallel():
    """load_sleeper_league_data fetches rosters and users concurrently and preserves SleeperAPIError."""
    st.cache_data.clear()
    ns, SleeperAPIError = _load_sleeper_app_functions()

    def delayed_rosters(league_id):
        time.sleep(0.2)
        return [{"roster_id": 1, "owner_id": "u1", "players": ["4046"]}]

    def delayed_users(league_id):
        time.sleep(0.2)
        return [{"user_id": "u1", "display_name": "ChiefsFan"}]

    ns["fetch_sleeper_league_rosters"] = delayed_rosters
    ns["fetch_sleeper_league_users"] = delayed_users

    start = time.perf_counter()
    res = ns["load_sleeper_league_data"]("league_123")
    elapsed = time.perf_counter() - start

    assert res["status"] == "ok"
    assert res["rosters"] == [{"roster_id": 1, "owner_id": "u1", "players": ["4046"]}]
    assert res["users"] == [{"user_id": "u1", "display_name": "ChiefsFan"}]
    assert elapsed < 0.35, f"Expected parallel execution < 0.35s, took {elapsed:.3f}s"

    # SleeperAPIError from either worker is caught and returned in the structured error payload.
    def failing_users(league_id):
        raise SleeperAPIError("timeout", "Sleeper API request timed out.")

    ns["fetch_sleeper_league_users"] = failing_users
    err_res = ns["load_sleeper_league_data"]("league_timeout")
    assert err_res == {
        "status": "error",
        "rosters": [],
        "users": [],
        "error_code": "timeout",
        "error": "Sleeper API request timed out.",
    }
    st.cache_data.clear()


def test_fetch_sleeper_league_and_players_runs_all_three_endpoints_in_parallel():
    """Sleeper rosters, users, and players directory run concurrently and preserve SleeperAPIError."""
    st.cache_data.clear()
    ns, SleeperAPIError = _load_sleeper_app_functions()

    def delayed_rosters(league_id):
        time.sleep(0.2)
        return [{"roster_id": 1, "owner_id": "u1", "players": ["4046"]}]

    def delayed_users(league_id):
        time.sleep(0.2)
        return [{"user_id": "u1", "display_name": "ChiefsFan"}]

    def delayed_players():
        time.sleep(0.2)
        return {"4046": {"full_name": "Patrick Mahomes", "position": "QB", "team": "KC"}}

    ns["fetch_sleeper_league_rosters"] = delayed_rosters
    ns["fetch_sleeper_league_users"] = delayed_users
    ns["fetch_sleeper_players_directory"] = delayed_players

    start = time.perf_counter()
    league_res, players_res = ns["fetch_sleeper_league_and_players"]("league_parallel")
    elapsed = time.perf_counter() - start

    assert league_res["status"] == "ok"
    assert len(league_res["rosters"]) == 1
    assert len(league_res["users"]) == 1
    assert players_res["status"] == "ok"
    assert "4046" in players_res["data"]
    assert elapsed < 0.38, f"Expected 3-way parallel execution < 0.38s, took {elapsed:.3f}s"

    # Verify SleeperAPIError on players directory does not break league data result (and vice versa).
    st.cache_data.clear()

    def failing_players():
        raise SleeperAPIError("http_error", "Sleeper API returned HTTP 503.")

    ns["fetch_sleeper_players_directory"] = failing_players
    league_ok, players_err = ns["fetch_sleeper_league_and_players"]("league_partial_err")
    assert league_ok["status"] == "ok"
    assert players_err == {
        "status": "error",
        "data": {},
        "error_code": "http_error",
        "error": "Sleeper API returned HTTP 503.",
    }
    st.cache_data.clear()


def test_app_wires_parallel_feed_helpers_and_reuses_scoreboard():
    """app.py invokes fetch_live_matchup_feeds and fetch_sleeper_league_and_players directly."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    top_level_calls = [
        child.func.id
        for node in tree.body
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for child in ast.walk(node)
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
    ]

    assert "fetch_live_matchup_feeds" in top_level_calls
    assert "fetch_sleeper_league_and_players" in top_level_calls
    assert "get_live_game_data" not in top_level_calls
    assert "get_live_stadium_weather" not in top_level_calls
