import datetime
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

import fantasy_pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent

APP_PATH = str(REPO_ROOT / "app.py")

_NOW = datetime.datetime.now()
_CURRENT_YEAR = _NOW.year if _NOW.month >= 8 else _NOW.year - 1


class _FakeResponse:
    def __init__(self, payload=None, status_code=200, text=""):
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def _build_mock_schedule_df():
    return pd.DataFrame(
        [
            {
                "game_id": f"{_CURRENT_YEAR}_01_BUF_KC",
                "season": _CURRENT_YEAR,
                "game_type": "REG",
                "week": 1,
                "home_team": "KC",
                "away_team": "BUF",
                "home_score": 27,
                "away_score": 24,
                "result": 3.0,
                "spread_line": 2.5,
                "gameday": f"{_CURRENT_YEAR}-09-08",
            },
            {
                "game_id": f"{_CURRENT_YEAR}_02_KC_CIN",
                "season": _CURRENT_YEAR,
                "game_type": "REG",
                "week": 2,
                "home_team": "CIN",
                "away_team": "KC",
                "home_score": None,
                "away_score": None,
                "result": None,
                "spread_line": -1.5,
                "gameday": f"{_CURRENT_YEAR}-09-15",
            },
        ]
    )


def _build_mock_injuries_df():
    return pd.DataFrame(
        [
            {
                "team": "KC",
                "week": 2,
                "full_name": "Test Player",
                "position": "WR",
                "report_status": "Questionable",
                "practice_status": "Limited Participation in Practice",
                "report_primary_injury": "Ankle",
                "practice_primary_injury": "Ankle",
                "gsis_id": "00-001",
            }
        ]
    )


def _build_mock_stats_df():
    return pd.DataFrame(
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
            },
            {
                "season_type": "REG",
                "player_display_name": "Patrick Mahomes",
                "fantasy_points_ppr": 22.0,
                "fantasy_points": 22.0,
                "receptions": 0,
                "team": "KC",
                "position": "QB",
                "week": 2,
                "passing_yards": 285,
            },
            {
                "season_type": "REG",
                "player_display_name": "Patrick Mahomes",
                "fantasy_points_ppr": 26.5,
                "fantasy_points": 26.5,
                "receptions": 0,
                "team": "KC",
                "position": "QB",
                "week": 3,
                "passing_yards": 340,
            },
        ]
    )


def _build_mock_roster():
    df = pd.DataFrame(
        [
            {
                "League": "Test League",
                "Fantasy_Slot": "QB",
                "Player": "Patrick Mahomes",
                "Real_Pos": "QB",
                "NFL_Team": "KC",
                "Health_Status": "Healthy",
            }
        ]
    )
    meta = {
        "Test League": {
            "league_key": "nfl.l.1",
            "settings": {"IR": 1, "BN": 6},
            "waivers": {},
        }
    }
    return df, meta


@pytest.fixture(autouse=True)
def _isolate_caches_and_cwd(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(
        st,
        "secrets",
        {
            "yahoo": {
                "consumer_key": "test-key",
                "consumer_secret": "test-secret",
                "access_token": "test-access",
                "refresh_token": "test-refresh",
            },
            "FANTASY_ALLOWED_EMAILS": "owner@example.com",
        },
    )
    monkeypatch.setattr(
        st,
        "user",
        SimpleNamespace(is_logged_in=True, email="owner@example.com"),
    )
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.fixture
def remote_fetches(monkeypatch):
    fetches = []
    real_read_csv = pd.read_csv
    real_read_parquet = pd.read_parquet

    def _mock_df_for_url(url):
        if "schedules/games." in url or "data/games.csv" in url:
            return _build_mock_schedule_df()
        if "injuries_" in url:
            return _build_mock_injuries_df()
        if "stats_player_week_" in url:
            return _build_mock_stats_df()
        return pd.DataFrame()

    def fake_read_parquet(path, *args, **kwargs):
        if isinstance(path, str) and path.startswith(("http://", "https://")):
            cols = kwargs.get("columns")
            fetches.append(("pd.read_parquet", path, list(cols) if cols is not None else None))
            df = _mock_df_for_url(path)
            if cols is not None and not df.empty:
                return df[list(cols)].copy()
            return df
        return real_read_parquet(path, *args, **kwargs)

    last_csv_url = {"url": None}

    def fake_read_csv(filepath_or_buffer, *args, **kwargs):
        if isinstance(filepath_or_buffer, str) and filepath_or_buffer.startswith(
            ("http://", "https://")
        ):
            usecols = kwargs.get("usecols")
            fetches.append(("pd.read_csv", filepath_or_buffer, usecols))
            df = _mock_df_for_url(filepath_or_buffer)
            if callable(usecols) and not df.empty:
                return df[[c for c in df.columns if usecols(c)]].copy()
            if usecols is not None and not df.empty:
                return df[list(usecols)].copy()
            return df
        if last_csv_url["url"] is not None:
            url = last_csv_url["url"]
            last_csv_url["url"] = None
            fetches.append(("pd.read_csv", url, kwargs.get("usecols")))
        return real_read_csv(filepath_or_buffer, *args, **kwargs)

    def fake_requests_get(url, *args, **kwargs):
        if "games.csv" in url:
            last_csv_url["url"] = url
            return _FakeResponse(text=_build_mock_schedule_df().to_csv(index=False))
        if "injuries_" in url:
            last_csv_url["url"] = url
            return _FakeResponse(text=_build_mock_injuries_df().to_csv(index=False))
        if "stats_player_week_" in url:
            last_csv_url["url"] = url
            return _FakeResponse(text=_build_mock_stats_df().to_csv(index=False))
        fetches.append(("requests.get", url, None))
        if "open-meteo.com" in url:
            return _FakeResponse(
                {
                    "current": {
                        "temperature_2m": 68.0,
                        "wind_speed_10m": 5.0,
                        "precipitation": 0.0,
                    }
                }
            )
        if "scoreboard" in url:
            return _FakeResponse({"events": []})
        if "/news" in url:
            return _FakeResponse({"articles": []})
        return _FakeResponse({})

    def fake_fetch_fantasy(credentials, allowed_league_ids=None, include_waivers=True):
        fetches.append(("fantasy_pipeline", (credentials, include_waivers), None))
        return _build_mock_roster()

    def fake_fetch_waivers(credentials, league_key, positions, count=3):
        fetches.append(("fantasy_waivers", (league_key, tuple(positions)), None))
        return {
            pos: [
                {"Player": f"Waiver {pos}", "NFL_Team": "MIA", "Position": pos, "Status": "Healthy"}
            ]
            for pos in positions
        }

    monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)
    monkeypatch.setattr(pd, "read_csv", fake_read_csv)
    monkeypatch.setattr(requests, "get", fake_requests_get)
    monkeypatch.setattr(fantasy_pipeline, "fetch_complete_fantasy_state", fake_fetch_fantasy)
    monkeypatch.setattr(fantasy_pipeline, "fetch_league_waivers", fake_fetch_waivers)
    return fetches


def _get_sync_button(at: AppTest):
    buttons = [b for b in at.button if "Force Real-Time Sync" in (b.label or "")]
    assert len(buttons) == 1, f"Expected 1 Force Real-Time Sync button, found {len(buttons)}"
    return buttons[0]


def _get_tab_news_button(at: AppTest):
    buttons = [
        b
        for b in at.button
        if (b.key or "").startswith("tab_load_news_btn_")
        or "Load Team News & Injuries" in (b.label or "")
    ]
    assert len(buttons) >= 1, f"Expected Load Team News button in tab_map, found {len(buttons)}"
    return buttons[0]


def test_manual_sync_preserves_csv_caches_and_enforces_cooldown(remote_fetches, monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])

    # Session 1 cold load on default Matchup Map populates schedule Parquet cache with ZERO eager
    # fantasy stats, Yahoo, injury, or news calls.
    at_session_1 = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at_session_1.exception
    initial_parquet_fetches = [(u, c) for m, u, c in remote_fetches if m == "pd.read_parquet"]
    initial_csv_fetches = [u for m, u, _ in remote_fetches if m == "pd.read_csv"]
    initial_news_fetches = [u for m, u, _ in remote_fetches if m == "requests.get" and "/news" in u]
    initial_injury_fetches = [
        u for _, u, _ in remote_fetches if isinstance(u, str) and "injuries_" in u
    ]
    initial_scoreboard_fetches = [
        u for m, u, _ in remote_fetches if m == "requests.get" and "scoreboard" in u
    ]
    assert len(initial_parquet_fetches) == 1
    assert initial_csv_fetches == []
    assert initial_injury_fetches == []
    assert initial_news_fetches == []
    assert len(initial_scoreboard_fetches) == 1

    parquet_by_url = dict(initial_parquet_fetches)
    assert parquet_by_url[
        "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.parquet"
    ] == [
        "game_id",
        "season",
        "game_type",
        "week",
        "home_team",
        "away_team",
        "result",
        "spread_line",
    ]

    # Clicking the on-demand tab_map news button fetches injuries Parquet and ESPN headlines once.
    remote_fetches.clear()
    _get_tab_news_button(at_session_1).click().run()
    assert not at_session_1.exception
    on_demand_parquet = {u: c for m, u, c in remote_fetches if m == "pd.read_parquet"}
    on_demand_news = [u for m, u, _ in remote_fetches if m == "requests.get" and "/news" in u]
    assert on_demand_parquet[
        f"https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{_CURRENT_YEAR}.parquet"
    ] == [
        "team",
        "week",
        "full_name",
        "position",
        "report_status",
        "practice_status",
        "report_primary_injury",
        "practice_primary_injury",
    ]
    assert len(on_demand_news) == 1

    # Switching Session 1 to Fantasy Manager populates stats_player Parquet cache on demand.
    remote_fetches.clear()
    at_session_1.segmented_control(key="active_view_selector").set_value("Fantasy Manager").run()
    assert not at_session_1.exception
    fantasy_parquet = {u: c for m, u, c in remote_fetches if m == "pd.read_parquet"}
    assert fantasy_parquet[
        f"https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{_CURRENT_YEAR}.parquet"
    ] == [
        "season_type",
        "player_display_name",
        "fantasy_points_ppr",
        "fantasy_points",
        "receptions",
        "team",
        "position",
        "week",
    ]

    # Session 2 opening Fantasy Manager hits the shared global cache with zero remote fetches.
    remote_fetches.clear()
    at_session_2 = AppTest.from_file(APP_PATH, default_timeout=30)
    at_session_2.session_state["active_view"] = "Fantasy Manager"
    at_session_2.run()
    assert not at_session_2.exception
    assert len(remote_fetches) == 0

    # Click 1 on session 1: must not evict 3600s nflverse caches or 900s weather cache,
    # while refreshing short-lived live endpoints (ESPN scoreboard + Yahoo rosters).
    sync_btn_1 = _get_sync_button(at_session_1)
    remote_fetches.clear()
    sync_btn_1.click().run()
    assert not at_session_1.exception

    nflverse_fetches_after_click_1 = [
        u for m, u, _ in remote_fetches if m in ("pd.read_parquet", "pd.read_csv")
    ]
    weather_fetches_after_click_1 = [
        u for m, u, _ in remote_fetches if m == "requests.get" and "open-meteo.com" in u
    ]
    news_fetches_after_click_1 = [
        u for m, u, _ in remote_fetches if m == "requests.get" and "/news" in u
    ]
    scoreboard_fetches_after_click_1 = [
        u for m, u, _ in remote_fetches if m == "requests.get" and "scoreboard" in u
    ]
    fantasy_fetches_after_click_1 = [u for m, u, _ in remote_fetches if m == "fantasy_pipeline"]

    assert len(nflverse_fetches_after_click_1) == 0
    assert len(weather_fetches_after_click_1) == 0
    assert len(news_fetches_after_click_1) == 0
    assert len(scoreboard_fetches_after_click_1) == 1  # shared fetch_espn_scoreboard
    assert len(fantasy_fetches_after_click_1) == 1  # load_live_rosters_and_meta

    # Immediate Click 2 on session 1 (within cooldown): zero remote fetches and shows cooldown notice.
    clock["now"] += 10.0
    remote_fetches.clear()
    _get_sync_button(at_session_1).click().run()
    assert not at_session_1.exception
    assert len(remote_fetches) == 0
    assert any(
        "wait" in info.value.lower() and "sync" in info.value.lower() for info in at_session_1.info
    )

    # Immediate Click 3 on session 2 (session-scoped cooldown): Session 2 is NOT blocked by Session 1.
    clock["now"] += 5.0
    remote_fetches.clear()
    _get_sync_button(at_session_2).click().run()
    assert not at_session_2.exception
    scoreboard_fetches_session_2 = [
        u for m, u, _ in remote_fetches if m == "requests.get" and "scoreboard" in u
    ]
    fantasy_fetches_session_2 = [u for m, u, _ in remote_fetches if m == "fantasy_pipeline"]
    assert len(scoreboard_fetches_session_2) == 1
    assert len(fantasy_fetches_session_2) == 1

    # Immediate repeat click on session 2 (within session 2's own 60s cooldown): zero remote fetches.
    clock["now"] += 5.0
    remote_fetches.clear()
    _get_sync_button(at_session_2).click().run()
    assert not at_session_2.exception
    assert len(remote_fetches) == 0
    assert any(
        "wait" in info.value.lower() and "sync" in info.value.lower() for info in at_session_2.info
    )

    # After cooldown expires: refresh is permitted again, still zero nflverse reloads.
    clock["now"] += 60.0
    remote_fetches.clear()
    _get_sync_button(at_session_2).click().run()
    assert not at_session_2.exception

    nflverse_fetches_after_expiry = [
        u for m, u, _ in remote_fetches if m in ("pd.read_parquet", "pd.read_csv")
    ]
    scoreboard_fetches_after_expiry = [
        u for m, u, _ in remote_fetches if m == "requests.get" and "scoreboard" in u
    ]
    fantasy_fetches_after_expiry = [u for m, u, _ in remote_fetches if m == "fantasy_pipeline"]
    assert len(nflverse_fetches_after_expiry) == 0
    assert len(scoreboard_fetches_after_expiry) == 1
    assert len(fantasy_fetches_after_expiry) == 1


def test_force_sync_enforces_session_scoped_cooldown_across_sessions(remote_fetches, monkeypatch):
    """Force Real-Time Sync enforces a 60s cooldown per session without blocking other sessions."""
    clock = {"now": 1500.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])

    at_session_1 = AppTest.from_file(APP_PATH, default_timeout=30)
    at_session_1.session_state["active_view"] = "Fantasy Manager"
    at_session_1.run()
    assert not at_session_1.exception
    at_session_2 = AppTest.from_file(APP_PATH, default_timeout=30)
    at_session_2.session_state["active_view"] = "Fantasy Manager"
    at_session_2.run()
    assert not at_session_2.exception

    # Click 1 on session 1 refreshes live endpoints with zero nflverse reloads.
    remote_fetches.clear()
    _get_sync_button(at_session_1).click().run()
    assert not at_session_1.exception
    assert [u for m, u, _ in remote_fetches if m in ("pd.read_parquet", "pd.read_csv")] == []
    assert len([u for m, u, _ in remote_fetches if m == "requests.get" and "scoreboard" in u]) == 1
    assert len([u for m, u, _ in remote_fetches if m == "fantasy_pipeline"]) == 1

    # Immediate repeat click on session 1 is blocked by session 1's cooldown.
    clock["now"] += 10.0
    remote_fetches.clear()
    _get_sync_button(at_session_1).click().run()
    assert not at_session_1.exception
    assert remote_fetches == []
    assert any(
        "wait" in info.value.lower() and "sync" in info.value.lower() for info in at_session_1.info
    )

    # Session 2 is NOT blocked by session 1's cooldown.
    clock["now"] += 5.0
    remote_fetches.clear()
    _get_sync_button(at_session_2).click().run()
    assert not at_session_2.exception
    assert [u for m, u, _ in remote_fetches if m in ("pd.read_parquet", "pd.read_csv")] == []
    assert len([u for m, u, _ in remote_fetches if m == "requests.get" and "scoreboard" in u]) == 1
    assert len([u for m, u, _ in remote_fetches if m == "fantasy_pipeline"]) == 1

    # Immediate repeat click on session 2 IS blocked by session 2's own cooldown.
    clock["now"] += 5.0
    remote_fetches.clear()
    _get_sync_button(at_session_2).click().run()
    assert not at_session_2.exception
    assert remote_fetches == []
    assert any(
        "wait" in info.value.lower() and "sync" in info.value.lower() for info in at_session_2.info
    )

    # After 60s expiry, session 2 can sync again with zero nflverse reloads.
    clock["now"] += 60.0
    remote_fetches.clear()
    _get_sync_button(at_session_2).click().run()
    assert not at_session_2.exception
    assert [u for m, u, _ in remote_fetches if m in ("pd.read_parquet", "pd.read_csv")] == []
    assert len([u for m, u, _ in remote_fetches if m == "requests.get" and "scoreboard" in u]) == 1
    assert len([u for m, u, _ in remote_fetches if m == "fantasy_pipeline"]) == 1


def test_force_sync_hidden_in_static_locked_and_empty_sleeper_modes(remote_fetches, monkeypatch):
    """Force Real-Time Sync renders only in authorized Yahoo or active Sleeper modes."""
    for static_mode in ("demo", "manual", "sleeper"):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.session_state["active_view"] = "Fantasy Manager"
        at.session_state["fantasy_roster_mode"] = static_mode
        at.session_state["fantasy_mode_switcher"] = static_mode
        at.run()
        assert not at.exception
        assert not any("Force Real-Time Sync" in (b.label or "") for b in at.button), (
            f"Force Real-Time Sync should not render in {static_mode} mode without active live sync"
        )

    # Locked Yahoo mode (unauthorized visitor) must also hide Force Real-Time Sync.
    monkeypatch.setattr(st, "user", SimpleNamespace(is_logged_in=False, email=None))
    at_locked = AppTest.from_file(APP_PATH, default_timeout=30)
    at_locked.session_state["active_view"] = "Fantasy Manager"
    at_locked.session_state["fantasy_roster_mode"] = "yahoo"
    at_locked.session_state["fantasy_mode_switcher"] = "yahoo"
    at_locked.run()
    assert not at_locked.exception
    assert not any("Force Real-Time Sync" in (b.label or "") for b in at_locked.button)


def test_force_sync_scopes_cooldown_and_cache_clearing_per_source_mode(remote_fetches, monkeypatch):
    """Syncing Yahoo does not block Sleeper or clear Sleeper caches in the same session, and vice versa."""
    clock = {"now": 2000.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])

    sleeper_fetches = []
    orig_get = requests.get

    def sleeper_aware_get(url, *args, **kwargs):
        if "api.sleeper.app/v1/user/" in url and "/leagues/" not in url:
            sleeper_fetches.append(("user", url))
            return _FakeResponse({"user_id": "u1", "display_name": "sleeper_user"})
        if "api.sleeper.app/v1/user/u1/leagues/nfl/" in url:
            sleeper_fetches.append(("leagues", url))
            return _FakeResponse([{"league_id": "lg1", "name": "Sleeper Test League"}])
        if "api.sleeper.app/v1/league/lg1/rosters" in url:
            sleeper_fetches.append(("rosters", url))
            return _FakeResponse([{"owner_id": "u1", "starters": ["4046"], "players": ["4046"]}])
        if "api.sleeper.app/v1/league/lg1/users" in url:
            sleeper_fetches.append(("users", url))
            return _FakeResponse([{"user_id": "u1", "display_name": "sleeper_user"}])
        if "api.sleeper.app/v1/players/nfl" in url:
            sleeper_fetches.append(("players", url))
            return _FakeResponse(
                {
                    "4046": {
                        "full_name": "Patrick Mahomes",
                        "position": "QB",
                        "team": "KC",
                        "injury_status": None,
                    }
                }
            )
        return orig_get(url, *args, **kwargs)

    monkeypatch.setattr(requests, "get", sleeper_aware_get)

    # Start in authorized Yahoo mode, then warm Sleeper cache in the same session.
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["active_view"] = "Fantasy Manager"
    at.run()
    assert not at.exception
    assert at.session_state["fantasy_roster_mode"] == "yahoo"

    at.session_state["fantasy_roster_mode"] = "sleeper"
    at.session_state["fantasy_mode_switcher"] = "sleeper"
    at.session_state["sleeper_active_username"] = "sleeper_user"
    at.run()
    assert not at.exception
    assert any("Force Real-Time Sync" in (b.label or "") for b in at.button)

    # Click Force Real-Time Sync in Sleeper mode: refreshes Sleeper + scoreboard, NOT Yahoo.
    remote_fetches.clear()
    sleeper_fetches.clear()
    _get_sync_button(at).click().run()
    assert not at.exception
    assert any(kind == "leagues" for kind, _ in sleeper_fetches)
    assert any(kind == "rosters" for kind, _ in sleeper_fetches)
    assert len([u for m, u, _ in remote_fetches if m == "requests.get" and "scoreboard" in u]) == 1
    assert len([u for m, u, _ in remote_fetches if m == "fantasy_pipeline"]) == 0

    # Switch back to Yahoo within 10s: Yahoo is NOT blocked by Sleeper's cooldown!
    clock["now"] += 10.0
    at.session_state["fantasy_roster_mode"] = "yahoo"
    at.session_state["fantasy_mode_switcher"] = "yahoo"
    at.run()
    assert not at.exception

    remote_fetches.clear()
    sleeper_fetches.clear()
    _get_sync_button(at).click().run()
    assert not at.exception
    assert len([u for m, u, _ in remote_fetches if m == "fantasy_pipeline"]) == 1
    assert len([u for m, u, _ in remote_fetches if m == "requests.get" and "scoreboard" in u]) == 1
    assert sleeper_fetches == []

    # Switching back to Sleeper: Sleeper caches were NOT evicted by Yahoo sync, and Sleeper is still on cooldown.
    clock["now"] += 5.0
    at.session_state["fantasy_roster_mode"] = "sleeper"
    at.session_state["fantasy_mode_switcher"] = "sleeper"
    sleeper_fetches.clear()
    at.run()
    assert not at.exception
    assert sleeper_fetches == []

    remote_fetches.clear()
    _get_sync_button(at).click().run()
    assert not at.exception
    assert sleeper_fetches == []
    assert any("wait" in info.value.lower() and "sync" in info.value.lower() for info in at.info)


@pytest.mark.parametrize("mode", ["demo", "manual"])
def test_demo_and_manual_modes_issue_zero_yahoo_calls(remote_fetches, mode):
    """Authorized users in Demo or Manual mode must trigger zero Yahoo roster or waiver calls."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["active_view"] = "Fantasy Manager"
    at.session_state["fantasy_roster_mode"] = mode
    at.session_state["fantasy_mode_switcher"] = mode
    at.run()

    assert not at.exception
    yahoo_roster_calls = [item for item in remote_fetches if item[0] == "fantasy_pipeline"]
    yahoo_waiver_calls = [item for item in remote_fetches if item[0] == "fantasy_waivers"]
    assert len(yahoo_roster_calls) == 0
    assert len(yahoo_waiver_calls) == 0


def test_yahoo_mode_skips_upfront_waivers_and_loads_waivers_only_for_unhedged_injured_starters(
    remote_fetches, monkeypatch
):
    """Yahoo mode passes include_waivers=False and fetches waivers only for unhedged unlocked injured starters."""
    # Case 1: Healthy starter -> 1 roster fetch with include_waivers=False, 0 waiver fetches.
    at_healthy = AppTest.from_file(APP_PATH, default_timeout=30)
    at_healthy.session_state["active_view"] = "Fantasy Manager"
    at_healthy.run()
    assert not at_healthy.exception
    roster_calls = [payload for kind, payload, _ in remote_fetches if kind == "fantasy_pipeline"]
    waiver_calls = [payload for kind, payload, _ in remote_fetches if kind == "fantasy_waivers"]
    assert len(roster_calls) == 1
    assert roster_calls[0][1] is False
    assert len(waiver_calls) == 0

    # Case 2: Injured starter WITH positional bench backup -> 0 waiver fetches.
    st.cache_data.clear()
    remote_fetches.clear()

    def _backed_up_roster(credentials, allowed_league_ids=None, include_waivers=True):
        remote_fetches.append(("fantasy_pipeline", (credentials, include_waivers), None))
        df = pd.DataFrame(
            [
                {
                    "League": "Test League",
                    "Fantasy_Slot": "QB",
                    "Player": "Patrick Mahomes",
                    "Real_Pos": "QB",
                    "NFL_Team": "KC",
                    "Health_Status": "Q",
                },
                {
                    "League": "Test League",
                    "Fantasy_Slot": "BN",
                    "Player": "Baker Mayfield",
                    "Real_Pos": "QB",
                    "NFL_Team": "TB",
                    "Health_Status": "Healthy",
                },
            ]
        )
        meta = {
            "Test League": {
                "league_key": "nfl.l.1",
                "settings": {"IR": 1, "BN": 6},
                "waivers": {},
            }
        }
        return df, meta

    monkeypatch.setattr(fantasy_pipeline, "fetch_complete_fantasy_state", _backed_up_roster)
    at_backed_up = AppTest.from_file(APP_PATH, default_timeout=30)
    at_backed_up.session_state["active_view"] = "Fantasy Manager"
    at_backed_up.run()
    assert not at_backed_up.exception
    assert len([p for k, p, _ in remote_fetches if k == "fantasy_waivers"]) == 0

    # Case 3: Unlocked injured starter with ZERO bench backups -> 1 waiver fetch for needed position.
    st.cache_data.clear()
    remote_fetches.clear()

    def _unhedged_roster(credentials, allowed_league_ids=None, include_waivers=True):
        remote_fetches.append(("fantasy_pipeline", (credentials, include_waivers), None))
        df = pd.DataFrame(
            [
                {
                    "League": "Test League",
                    "Fantasy_Slot": "QB",
                    "Player": "Patrick Mahomes",
                    "Real_Pos": "QB",
                    "NFL_Team": "KC",
                    "Health_Status": "Q",
                }
            ]
        )
        meta = {
            "Test League": {
                "league_key": "nfl.l.1",
                "settings": {"IR": 1, "BN": 6},
                "waivers": {},
            }
        }
        return df, meta

    monkeypatch.setattr(fantasy_pipeline, "fetch_complete_fantasy_state", _unhedged_roster)
    at_unhedged = AppTest.from_file(APP_PATH, default_timeout=30)
    at_unhedged.session_state["active_view"] = "Fantasy Manager"
    at_unhedged.run()
    assert not at_unhedged.exception
    waiver_calls = [payload for kind, payload, _ in remote_fetches if kind == "fantasy_waivers"]
    assert waiver_calls == [("nfl.l.1", ("QB",))]
    assert any("Waiver QB" in w.value for w in at_unhedged.warning)

    # Clicking Force Real-Time Sync clears both load_live_rosters_and_meta and load_league_waivers.
    remote_fetches.clear()
    _get_sync_button(at_unhedged).click().run()
    assert not at_unhedged.exception
    assert len([p for k, p, _ in remote_fetches if k == "fantasy_pipeline"]) == 1
    assert [p for k, p, _ in remote_fetches if k == "fantasy_waivers"] == [("nfl.l.1", ("QB",))]


def test_cold_start_falls_back_to_projected_csv_when_parquet_unavailable(
    remote_fetches, monkeypatch
):
    """If Parquet reads fail on cold start, schedules & stats fall back to CSV; injuries only on click."""

    def failing_read_parquet(path, *args, **kwargs):
        remote_fetches.append(("pd.read_parquet", str(path), kwargs.get("columns")))
        raise OSError("Parquet asset unavailable")

    monkeypatch.setattr(pd, "read_parquet", failing_read_parquet)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    csv_fetches = [(u, usecols) for m, u, usecols in remote_fetches if m == "pd.read_csv"]
    assert len(csv_fetches) == 1
    assert all(callable(usecols) for _, usecols in csv_fetches)

    csv_urls = [u for u, _ in csv_fetches]
    assert any("schedules/games.csv" in u for u in csv_urls)
    assert not any(f"stats_player_week_{_CURRENT_YEAR}.csv" in u for u in csv_urls)
    assert not any(f"injuries_{_CURRENT_YEAR}.csv" in u for u in csv_urls)

    # Clicking Load Team News & Injuries triggers projected CSV fallback for injuries.
    remote_fetches.clear()
    _get_tab_news_button(at).click().run()
    assert not at.exception
    injury_csv_fetches = [(u, usecols) for m, u, usecols in remote_fetches if m == "pd.read_csv"]
    assert len(injury_csv_fetches) == 1
    assert f"injuries_{_CURRENT_YEAR}.csv" in injury_csv_fetches[0][0]
    assert callable(injury_csv_fetches[0][1])

    # Switching to Fantasy Manager triggers projected CSV fallback for player stats.
    remote_fetches.clear()
    at.segmented_control(key="active_view_selector").set_value("Fantasy Manager").run()
    assert not at.exception
    stats_csv_fetches = [(u, usecols) for m, u, usecols in remote_fetches if m == "pd.read_csv"]
    assert len(stats_csv_fetches) == 1
    assert f"stats_player_week_{_CURRENT_YEAR}.csv" in stats_csv_fetches[0][0]
    assert callable(stats_csv_fetches[0][1])


def test_tab_map_renders_tab_load_news_btn_and_parallelizes_live_matchup_feeds(
    remote_fetches, monkeypatch
):
    """Cold load renders tab_load_news_btn_<abbr>, skips eager news, and fetches weather+scoreboard once."""
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    tab_news_buttons = [b for b in at.button if (b.key or "").startswith("tab_load_news_btn_")]
    assert len(tab_news_buttons) == 1, (
        f"Expected 1 tab_load_news_btn_ button in tab_map Row 3, found {len(tab_news_buttons)}"
    )

    scoreboard_fetches = [
        u for m, u, _ in remote_fetches if m == "requests.get" and "scoreboard" in u
    ]
    news_fetches = [u for m, u, _ in remote_fetches if m == "requests.get" and "/news" in u]
    injury_fetches = [u for _, u, _ in remote_fetches if isinstance(u, str) and "injuries_" in u]

    assert len(scoreboard_fetches) == 1
    assert news_fetches == []
    assert injury_fetches == []
