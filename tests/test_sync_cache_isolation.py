import datetime
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import fantasy_pipeline  # noqa: E402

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
            },
            {
                "season_type": "REG",
                "player_display_name": "Patrick Mahomes",
                "fantasy_points_ppr": 22.0,
            },
            {
                "season_type": "REG",
                "player_display_name": "Patrick Mahomes",
                "fantasy_points_ppr": 26.5,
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

    def fake_read_csv(filepath_or_buffer, *args, **kwargs):
        if isinstance(filepath_or_buffer, str) and filepath_or_buffer.startswith(
            ("http://", "https://")
        ):
            fetches.append(("pd.read_csv", filepath_or_buffer))
            if "games.csv" in filepath_or_buffer:
                return _build_mock_schedule_df()
            if "injuries_" in filepath_or_buffer:
                return _build_mock_injuries_df()
            if "stats_player_week_" in filepath_or_buffer:
                return _build_mock_stats_df()
            return pd.DataFrame()
        return real_read_csv(filepath_or_buffer, *args, **kwargs)

    def fake_requests_get(url, *args, **kwargs):
        if "games.csv" in url:
            fetches.append(("pd.read_csv", url))
            return _FakeResponse(text=_build_mock_schedule_df().to_csv(index=False))
        if "injuries_" in url:
            fetches.append(("pd.read_csv", url))
            return _FakeResponse(text=_build_mock_injuries_df().to_csv(index=False))
        if "stats_player_week_" in url:
            fetches.append(("pd.read_csv", url))
            return _FakeResponse(text=_build_mock_stats_df().to_csv(index=False))
        fetches.append(("requests.get", url))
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

    def fake_fetch_fantasy(credentials, allowed_league_ids=None):
        fetches.append(("fantasy_pipeline", credentials))
        return _build_mock_roster()

    monkeypatch.setattr(pd, "read_csv", fake_read_csv)
    monkeypatch.setattr(requests, "get", fake_requests_get)
    monkeypatch.setattr(fantasy_pipeline, "fetch_complete_fantasy_state", fake_fetch_fantasy)
    return fetches


def _get_sync_button(at: AppTest):
    buttons = [b for b in at.button if "Force Real-Time Sync" in (b.label or "")]
    assert len(buttons) == 1, f"Expected 1 Force Real-Time Sync button, found {len(buttons)}"
    return buttons[0]


def test_manual_sync_preserves_csv_caches_and_enforces_cooldown(remote_fetches, monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])

    # Session 1 cold load populates all caches.
    at_session_1 = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at_session_1.exception
    initial_csv_fetches = [u for m, u in remote_fetches if m == "pd.read_csv"]
    assert len(initial_csv_fetches) >= 3

    # Session 2 hits the shared global cache with zero remote fetches.
    remote_fetches.clear()
    at_session_2 = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at_session_2.exception
    assert len(remote_fetches) == 0

    # Click 1 on session 1: must not evict 3600s CSV caches or 900s weather cache,
    # while refreshing short-lived live endpoints (ESPN scoreboard + Yahoo rosters).
    sync_btn_1 = _get_sync_button(at_session_1)
    remote_fetches.clear()
    sync_btn_1.click().run()
    assert not at_session_1.exception

    csv_fetches_after_click_1 = [u for m, u in remote_fetches if m == "pd.read_csv"]
    weather_fetches_after_click_1 = [
        u for m, u in remote_fetches if m == "requests.get" and "open-meteo.com" in u
    ]
    news_fetches_after_click_1 = [
        u for m, u in remote_fetches if m == "requests.get" and "/news" in u
    ]
    scoreboard_fetches_after_click_1 = [
        u for m, u in remote_fetches if m == "requests.get" and "scoreboard" in u
    ]
    fantasy_fetches_after_click_1 = [u for m, u in remote_fetches if m == "fantasy_pipeline"]

    assert len(csv_fetches_after_click_1) == 0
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

    # Immediate Click 3 on session 2 (process-wide cooldown across sessions): zero remote fetches.
    clock["now"] += 5.0
    remote_fetches.clear()
    _get_sync_button(at_session_2).click().run()
    assert not at_session_2.exception
    assert len(remote_fetches) == 0
    assert any(
        "wait" in info.value.lower() and "sync" in info.value.lower() for info in at_session_2.info
    )

    # After cooldown expires: refresh is permitted again, still zero CSV reloads.
    clock["now"] += 60.0
    remote_fetches.clear()
    _get_sync_button(at_session_2).click().run()
    assert not at_session_2.exception

    csv_fetches_after_expiry = [u for m, u in remote_fetches if m == "pd.read_csv"]
    scoreboard_fetches_after_expiry = [
        u for m, u in remote_fetches if m == "requests.get" and "scoreboard" in u
    ]
    fantasy_fetches_after_expiry = [u for m, u in remote_fetches if m == "fantasy_pipeline"]
    assert len(csv_fetches_after_expiry) == 0
    assert len(scoreboard_fetches_after_expiry) == 1
    assert len(fantasy_fetches_after_expiry) == 1
