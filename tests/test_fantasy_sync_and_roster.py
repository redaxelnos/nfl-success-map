"""Unit tests for dynamic Yahoo league sync, allowlist filtering, Demo Roster, and Manual Roster Builder."""

import threading
import time
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests

import fantasy_pipeline as fp
import fantasy_roster as fr


def _make_mock_response(payload, status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.text = str(payload)
    return resp


def _build_yahoo_roster_payload(teams_spec):
    """Builds a Yahoo /users;use_login=1/games;game_keys=nfl/teams/roster JSON payload."""
    teams_dict = {"count": len(teams_spec)}
    for idx, spec in enumerate(teams_spec):
        players_dict = {"count": len(spec["players"])}
        for p_idx, p in enumerate(spec["players"]):
            players_dict[str(p_idx)] = {
                "player": [
                    [
                        {"name": {"full": p["name"]}},
                        {"player_id": p["id"]},
                        {"editorial_team_abbr": p["team"]},
                        {"primary_position": p["pos"]},
                        {"status": p.get("status", "Healthy")},
                    ],
                    {"selected_position": [{"position": p.get("slot", "BN")}]},
                ]
            }
        teams_dict[str(idx)] = {
            "team": [
                [{"team_key": spec["team_key"]}, {"name": spec["team_name"]}],
                {"roster": {"0": {"players": players_dict}}},
            ]
        }
    return {
        "fantasy_content": {
            "users": {
                "0": {
                    "user": [
                        {},
                        {"games": {"0": {"game": [{}, {"teams": teams_dict}]}}},
                    ]
                }
            }
        }
    }


def _build_league_settings_payload(name, ir_count=2, bn_count=5):
    return {
        "fantasy_content": {
            "league": [
                {"name": name},
                {
                    "settings": [
                        {
                            "roster_positions": [
                                {"roster_position": {"position": "QB", "count": 1}},
                                {"roster_position": {"position": "WR", "count": 2}},
                                {"roster_position": {"position": "IR", "count": ir_count}},
                                {"roster_position": {"position": "BN", "count": bn_count}},
                            ]
                        }
                    ]
                },
            ]
        }
    }


def test_fetch_complete_fantasy_state_fetches_arbitrary_leagues_without_hardcoded_filter():
    """Any valid Yahoo NFL league ID must be returned with real league metadata name or fallback."""
    roster_payload = _build_yahoo_roster_payload(
        [
            {
                "team_key": "449.l.111222.t.3",
                "team_name": "Gridiron Wizards",
                "players": [
                    {"name": "Joe Burrow", "id": "32671", "team": "cin", "pos": "QB", "slot": "QB"},
                ],
            },
            {
                "team_key": "449.l.999888.t.7",
                "team_name": "Sunday Legends",
                "players": [
                    {
                        "name": "CeeDee Lamb",
                        "id": "32687",
                        "team": "dal",
                        "pos": "WR",
                        "slot": "WR",
                    },
                ],
            },
        ]
    )

    def fake_get(url, timeout=10):
        if "teams/roster" in url:
            return _make_mock_response(roster_payload)
        if "449.l.111222/settings" in url:
            return _make_mock_response(
                _build_league_settings_payload("Work Dynasty League", ir_count=2, bn_count=7)
            )
        if "449.l.999888/settings" in url:
            # Missing league name -> must fall back to "League 999888"
            return _make_mock_response({"fantasy_content": {"league": [{}, {}]}})
        return _make_mock_response({"fantasy_content": {"league": [{}, {"players": {"count": 0}}]}})

    mock_oauth = MagicMock()
    mock_oauth.session.get.side_effect = fake_get

    with patch.object(fp, "get_authenticated_session", return_value=mock_oauth):
        df, meta = fp.fetch_complete_fantasy_state("oauth2.json", allowed_league_ids=[])

    assert list(df.columns) == fp.ROSTER_COLUMNS
    assert len(df) == 2
    assert set(df["League"]) == {"Work Dynasty League", "League 999888"}
    assert meta["Work Dynasty League"]["settings"]["IR"] == 2
    assert meta["Work Dynasty League"]["settings"]["BN"] == 7
    assert meta["League 999888"]["league_id"] == "999888"


def test_fetch_complete_fantasy_state_respects_optional_allowlist_env(monkeypatch):
    """When YAHOO_ALLOWED_LEAGUE_IDS is set, only allowlisted leagues are returned."""
    monkeypatch.setenv("YAHOO_ALLOWED_LEAGUE_IDS", "111222")

    roster_payload = _build_yahoo_roster_payload(
        [
            {
                "team_key": "449.l.111222.t.1",
                "team_name": "Team A",
                "players": [
                    {"name": "Joe Burrow", "id": "1", "team": "cin", "pos": "QB", "slot": "QB"}
                ],
            },
            {
                "team_key": "449.l.555666.t.2",
                "team_name": "Team B",
                "players": [
                    {"name": "Josh Allen", "id": "2", "team": "buf", "pos": "QB", "slot": "QB"}
                ],
            },
        ]
    )

    def fake_get(url, timeout=10):
        if "teams/roster" in url:
            return _make_mock_response(roster_payload)
        if "449.l.111222/settings" in url:
            return _make_mock_response(_build_league_settings_payload("Allowed League"))
        return _make_mock_response({"fantasy_content": {"league": [{}, {"players": {"count": 0}}]}})

    mock_oauth = MagicMock()
    mock_oauth.session.get.side_effect = fake_get

    with patch.object(fp, "get_authenticated_session", return_value=mock_oauth):
        df, meta = fp.fetch_complete_fantasy_state("oauth2.json")

    assert len(df) == 1
    assert df.iloc[0]["League"] == "Allowed League"
    assert list(meta.keys()) == ["Allowed League"]


def test_demo_roster_schema_and_actionable_directives():
    """Demo roster conforms to ROSTER_COLUMNS and includes starters, bench, and IR-eligible assets."""
    ppg_dict = {
        "Joe Burrow": 21.4,
        "Christian McCaffrey": 20.8,
        "Breece Hall": 16.5,
        "CeeDee Lamb": 19.2,
        "DeVonta Smith": 11.4,
        "Tee Higgins": 16.9,
        "Travis Kelce": 13.8,
        "Aaron Jones": 14.2,
        "Derrick Henry": 18.9,
        "Garrett Wilson": 15.1,
    }
    df, meta = fr.build_demo_roster(
        ppg_dict=ppg_dict, player_catalog=fr.get_fallback_player_catalog()
    )

    assert list(df.columns) == fp.ROSTER_COLUMNS
    assert not df.empty
    assert fr.DEMO_LEAGUE_NAME in meta

    starters = df[~df["Fantasy_Slot"].isin(["BN", "IR"])]
    bench = df[df["Fantasy_Slot"].isin(["BN", "IR"])]
    assert not starters.empty
    assert not bench.empty

    # Verify an IR-eligible player is on BN to trigger Open IR Slot optimization
    assert ((bench["Health_Status"].isin(["O", "IR"])) & (bench["Fantasy_Slot"] == "BN")).any()

    # Verify a bench WR outscores a starting WR by > 1.5 PPG
    wr_starters = starters[starters["Real_Pos"] == "WR"]["Player"].tolist()
    wr_bench = bench[(bench["Real_Pos"] == "WR") & (bench["Health_Status"] == "Healthy")][
        "Player"
    ].tolist()
    assert any(ppg_dict[b] > ppg_dict[s] + 1.5 for b in wr_bench for s in wr_starters)


def test_manual_roster_add_update_remove_and_normalize():
    """Manual roster builder supports adding, updating slot/health, removing, and schema normalization."""
    entries = []
    entries = fr.add_manual_player(entries, "Joe Burrow", "CIN", "QB", "QB", "Healthy")
    entries = fr.add_manual_player(entries, "Tee Higgins", "CIN", "WR", "BN", "Healthy")
    entries = fr.add_manual_player(entries, "DeVonta Smith", "PHI", "WR", "WR", "Q")
    assert len(entries) == 3

    # Updating an existing player updates slot and health in place without duplicating
    entries = fr.add_manual_player(entries, "Tee Higgins", "CIN", "WR", "WR", "O")
    assert len(entries) == 3
    higgins = next(e for e in entries if e["Player"] == "Tee Higgins")
    assert higgins["Fantasy_Slot"] == "WR"
    assert higgins["Health_Status"] == "O"

    # Remove player
    entries = fr.remove_manual_player(entries, "DeVonta Smith")
    assert len(entries) == 2

    df, meta = fr.build_manual_roster_df(entries)
    assert list(df.columns) == fp.ROSTER_COLUMNS
    assert len(df) == 2
    assert fr.MANUAL_LEAGUE_NAME in meta
    assert set(df["Player"]) == {"Joe Burrow", "Tee Higgins"}


def test_build_player_catalog_from_weekly_includes_skill_and_defenses():
    """Catalog builder extracts nflverse skill players and appends team defenses."""
    weekly_df = pd.DataFrame(
        [
            {
                "player_display_name": "Joe Burrow",
                "position": "QB",
                "team": "CIN",
                "week": 1,
                "season_type": "REG",
                "fantasy_points_ppr": 22.0,
            },
            {
                "player_display_name": "Tee Higgins",
                "position": "WR",
                "team": "CIN",
                "week": 1,
                "season_type": "REG",
                "fantasy_points_ppr": 18.5,
            },
            {
                "player_display_name": "Random Lineman",
                "position": "OL",
                "team": "CIN",
                "week": 1,
                "season_type": "REG",
                "fantasy_points_ppr": 0.0,
            },
        ]
    )
    teams_df = pd.DataFrame([{"team": "Pittsburgh Steelers", "abbr": "PIT", "Def": 1}])

    catalog = fr.build_player_catalog_from_weekly(weekly_df, lambda s: s.strip(), df_teams=teams_df)
    names = [p["Player"] for p in catalog]
    assert "Joe Burrow" in names
    assert "Tee Higgins" in names
    assert "Pittsburgh Steelers DEF" in names
    assert "Random Lineman" not in names


def _build_waiver_players_payload(players):
    players_dict = {"count": len(players)}
    for idx, p in enumerate(players):
        players_dict[str(idx)] = {
            "player": [
                [
                    {"name": {"full": p["name"]}},
                    {"editorial_team_abbr": p["team"]},
                    {"primary_position": p["pos"]},
                    {"status": p.get("status", "Healthy")},
                ]
            ]
        }
    return {"fantasy_content": {"league": [{}, {"players": players_dict}]}}


def test_fetch_complete_fantasy_state_parallelizes_and_preserves_order_and_disambiguation():
    """Bounded parallel per-league calls cut wall-clock latency while preserving deterministic output."""
    roster_payload = _build_yahoo_roster_payload(
        [
            {
                "team_key": "449.l.101.t.1",
                "team_name": "Alpha Squad",
                "players": [
                    {"name": "Joe Burrow", "id": "1", "team": "cin", "pos": "QB", "slot": "QB"}
                ],
            },
            {
                "team_key": "449.l.202.t.2",
                "team_name": "Beta Squad",
                "players": [
                    {"name": "CeeDee Lamb", "id": "2", "team": "dal", "pos": "WR", "slot": "WR"}
                ],
            },
            {
                "team_key": "449.l.303.t.3",
                "team_name": "Gamma Squad",
                "players": [
                    {"name": "Breece Hall", "id": "3", "team": "nyj", "pos": "RB", "slot": "RB"}
                ],
            },
        ]
    )

    per_request_delay = 0.04
    lock = threading.Lock()
    active = 0
    peak_active = 0
    call_count = 0

    def fake_get(url, timeout=10):
        nonlocal active, peak_active, call_count
        if "teams/roster" in url:
            with lock:
                call_count += 1
            return _make_mock_response(roster_payload)

        with lock:
            call_count += 1
            active += 1
            peak_active = max(peak_active, active)
        try:
            time.sleep(per_request_delay)
            if "449.l.101/settings" in url:
                return _make_mock_response(
                    _build_league_settings_payload("Shared Name", ir_count=2)
                )
            if "449.l.202/settings" in url:
                return _make_mock_response(
                    _build_league_settings_payload("Shared Name", ir_count=3)
                )
            if "449.l.303/settings" in url:
                return _make_mock_response(
                    _build_league_settings_payload("Third League", ir_count=1)
                )
            if "position=QB" in url:
                return _make_mock_response(
                    _build_waiver_players_payload(
                        [{"name": "Backup QB", "team": "mia", "pos": "QB"}]
                    )
                )
            return _make_mock_response(_build_waiver_players_payload([]))
        finally:
            with lock:
                active -= 1

    mock_oauth = MagicMock()
    mock_oauth.session.get.side_effect = fake_get

    start = time.monotonic()
    with patch.object(fp, "get_authenticated_session", return_value=mock_oauth) as mock_auth:
        df, meta = fp.fetch_complete_fantasy_state("oauth2.json", allowed_league_ids=[])
    elapsed = time.monotonic() - start

    # 1 roster + 3 leagues * 7 requests (1 settings + 6 waiver positions) = 22 total requests
    assert call_count == 22
    mock_auth.assert_called_once_with("oauth2.json")
    assert 2 <= peak_active <= fp.MAX_SYNC_WORKERS
    assert elapsed < 21 * per_request_delay * 0.75

    assert list(df.columns) == fp.ROSTER_COLUMNS
    assert df["League"].tolist() == ["Shared Name", "Shared Name (202)", "Third League"]
    assert list(meta.keys()) == ["Shared Name", "Shared Name (202)", "Third League"]
    assert meta["Shared Name"]["league_key"] == "449.l.101"
    assert meta["Shared Name"]["settings"]["IR"] == 2
    assert meta["Shared Name (202)"]["league_key"] == "449.l.202"
    assert meta["Shared Name (202)"]["settings"]["IR"] == 3
    assert meta["Shared Name"]["waivers"]["QB"][0]["Player"] == "Backup QB"


def test_fetch_complete_fantasy_state_include_waivers_false_issues_one_plus_l_requests():
    """Passing include_waivers=False issues 1 + L requests and leaves waivers empty."""
    roster_payload = _build_yahoo_roster_payload(
        [
            {
                "team_key": "449.l.101.t.1",
                "team_name": "Team 1",
                "players": [
                    {"name": "Joe Burrow", "id": "1", "team": "cin", "pos": "QB", "slot": "QB"}
                ],
            },
            {
                "team_key": "449.l.202.t.1",
                "team_name": "Team 2",
                "players": [
                    {"name": "Josh Allen", "id": "2", "team": "buf", "pos": "QB", "slot": "QB"}
                ],
            },
            {
                "team_key": "449.l.303.t.1",
                "team_name": "Team 3",
                "players": [
                    {"name": "Lamar Jackson", "id": "3", "team": "bal", "pos": "QB", "slot": "QB"}
                ],
            },
        ]
    )

    requested_urls = []
    lock = threading.Lock()

    def fake_get(url, timeout=10):
        with lock:
            requested_urls.append(url)
        if "teams/roster" in url:
            return _make_mock_response(roster_payload)
        return _make_mock_response(_build_league_settings_payload("Dynasty"))

    mock_oauth = MagicMock()
    mock_oauth.session.get.side_effect = fake_get

    with patch.object(fp, "get_authenticated_session", return_value=mock_oauth):
        df, meta = fp.fetch_complete_fantasy_state(
            "oauth2.json", allowed_league_ids=[], include_waivers=False
        )

    assert len(requested_urls) == 1 + 3
    assert all("players;status=A" not in u for u in requested_urls)
    assert len(df) == 3
    assert all(entry["waivers"] == {} for entry in meta.values())


def test_fetch_league_waivers_authenticates_once_and_fetches_positions_in_parallel():
    """fetch_league_waivers authenticates once, deduplicates positions, and fetches in parallel."""
    lock = threading.Lock()
    active = 0
    peak_active = 0
    urls = []

    def fake_get(url, timeout=10):
        nonlocal active, peak_active
        with lock:
            urls.append(url)
            active += 1
            peak_active = max(peak_active, active)
        try:
            time.sleep(0.03)
            if "position=QB" in url:
                return _make_mock_response(
                    _build_waiver_players_payload(
                        [{"name": "Geno Smith", "team": "sea", "pos": "QB"}]
                    )
                )
            if "position=WR" in url:
                return _make_mock_response(
                    _build_waiver_players_payload(
                        [{"name": "Rashid Shaheed", "team": "no", "pos": "WR"}]
                    )
                )
            return _make_mock_response(_build_waiver_players_payload([]))
        finally:
            with lock:
                active -= 1

    mock_oauth = MagicMock()
    mock_oauth.session.get.side_effect = fake_get

    with patch.object(fp, "get_authenticated_session", return_value=mock_oauth) as mock_auth:
        waivers = fp.fetch_league_waivers(
            "oauth2.json", "449.l.111222", ["QB", "WR", "QB"], count=3
        )

    mock_auth.assert_called_once_with("oauth2.json")
    assert len(urls) == 2
    assert peak_active == 2
    assert list(waivers.keys()) == ["QB", "WR"]
    assert waivers["QB"][0]["Player"] == "Geno Smith"
    assert waivers["WR"][0]["Player"] == "Rashid Shaheed"

    # Empty positions should short-circuit with zero auth or HTTP calls
    with patch.object(fp, "get_authenticated_session", return_value=mock_oauth) as mock_auth_empty:
        assert fp.fetch_league_waivers("oauth2.json", "449.l.111222", []) == {}
    mock_auth_empty.assert_not_called()


def test_fetch_complete_fantasy_state_worker_timeout_and_429_fallbacks():
    """Timeouts or HTTP 429 errors in worker threads fall back to DEFAULT_LEAGUE_SETTINGS and []."""
    roster_payload = _build_yahoo_roster_payload(
        [
            {
                "team_key": "449.l.111.t.1",
                "team_name": "Timeout Team",
                "players": [
                    {"name": "Joe Burrow", "id": "1", "team": "cin", "pos": "QB", "slot": "QB"}
                ],
            },
            {
                "team_key": "449.l.222.t.2",
                "team_name": "Rate Limited Team",
                "players": [
                    {"name": "CeeDee Lamb", "id": "2", "team": "dal", "pos": "WR", "slot": "WR"}
                ],
            },
        ]
    )

    def fake_get(url, timeout=10):
        if "teams/roster" in url:
            return _make_mock_response(roster_payload)
        if "449.l.111/settings" in url:
            raise TimeoutError("Read timed out")
        if "449.l.222/settings" in url:
            return _make_mock_response({"error": "rate_limited"}, status_code=429)
        if "449.l.111/players" in url:
            raise TimeoutError("Waiver timed out")
        return _make_mock_response({"error": "rate_limited"}, status_code=429)

    mock_oauth = MagicMock()
    mock_oauth.session.get.side_effect = fake_get

    with patch.object(fp, "get_authenticated_session", return_value=mock_oauth):
        df, meta = fp.fetch_complete_fantasy_state("oauth2.json", allowed_league_ids=[])

    assert len(df) == 2
    assert list(meta.keys()) == ["League 111", "League 222"]
    assert meta["League 111"]["settings"] == fp.DEFAULT_LEAGUE_SETTINGS
    assert meta["League 222"]["settings"] == fp.DEFAULT_LEAGUE_SETTINGS
    expected_empty_waivers = {pos: [] for pos in fp.DEFAULT_WAIVER_POSITIONS}
    assert meta["League 111"]["waivers"] == expected_empty_waivers
    assert meta["League 222"]["waivers"] == expected_empty_waivers


# =====================================================================
# SLEEPER PUBLIC API CLIENT & NORMALIZATION TESTS
# =====================================================================


def test_sleeper_client_fetches_user_leagues_rosters_users_and_players_with_strict_timeout():
    """Sleeper HTTP helpers parse payloads and enforce timeout <= 10s."""
    recorded_calls = []

    def fake_get(url, timeout=None):
        recorded_calls.append((url, timeout))
        if url.endswith("/user/gridiron_gm"):
            return _make_mock_response({"user_id": "u_42", "username": "gridiron_gm"})
        if url.endswith("/user/u_42/leagues/nfl/2026"):
            return _make_mock_response([{"league_id": "lg_100", "name": "Sleeper Redraft"}])
        if url.endswith("/league/lg_100/rosters"):
            return _make_mock_response([{"roster_id": 1, "owner_id": "u_42", "players": ["4046"]}])
        if url.endswith("/league/lg_100/users"):
            return _make_mock_response([{"user_id": "u_42", "display_name": "GridironGM"}])
        if url.endswith("/players/nfl"):
            return _make_mock_response({"4046": {"full_name": "Patrick Mahomes", "position": "QB"}})
        return _make_mock_response({}, status_code=404)

    with patch.object(fp.requests, "get", side_effect=fake_get):
        user = fp.fetch_sleeper_user("gridiron_gm", timeout=30)
        leagues = fp.fetch_sleeper_leagues(user["user_id"], 2026, timeout=25)
        rosters = fp.fetch_sleeper_league_rosters("lg_100")
        users = fp.fetch_sleeper_league_users("lg_100")
        players = fp.fetch_sleeper_players_directory()

    assert user["user_id"] == "u_42"
    assert leagues[0]["league_id"] == "lg_100"
    assert rosters[0]["owner_id"] == "u_42"
    assert users[0]["display_name"] == "GridironGM"
    assert "4046" in players
    assert len(recorded_calls) == 5
    assert all(t is not None and t <= 10.0 for _, t in recorded_calls)


def test_sleeper_client_error_handling_not_found_timeout_http_and_invalid_json():
    """Sleeper HTTP helpers surface structured SleeperAPIError without leaking raw exceptions."""
    with pytest.raises(fp.SleeperAPIError) as exc_empty:
        fp.fetch_sleeper_user("   ")
    assert exc_empty.value.code == "invalid_input"

    # Sleeper returns HTTP 200 with JSON null for unknown usernames
    with patch.object(fp.requests, "get", return_value=_make_mock_response(None, status_code=200)):
        with pytest.raises(fp.SleeperAPIError) as exc_null:
            fp.fetch_sleeper_user("nonexistent_user_xyz")
    assert exc_null.value.code == "not_found"

    # Timeout
    with patch.object(fp.requests, "get", side_effect=requests.Timeout("timed out")):
        with pytest.raises(fp.SleeperAPIError) as exc_timeout:
            fp.fetch_sleeper_user("slow_user")
    assert exc_timeout.value.code == "timeout"

    # HTTP 503
    with patch.object(fp.requests, "get", return_value=_make_mock_response({}, status_code=503)):
        with pytest.raises(fp.SleeperAPIError) as exc_http:
            fp.fetch_sleeper_leagues("u_42", 2026)
    assert exc_http.value.code == "http_error"

    # Malformed JSON
    bad_resp = MagicMock()
    bad_resp.status_code = 200
    bad_resp.json.side_effect = ValueError("No JSON")
    with patch.object(fp.requests, "get", return_value=bad_resp):
        with pytest.raises(fp.SleeperAPIError) as exc_json:
            fp.fetch_sleeper_players_directory()
    assert exc_json.value.code == "invalid_json"


def test_build_sleeper_roster_df_maps_flex_superflex_ir_def_and_settings():
    """Sleeper league payload maps FLEX->W/R/T, SUPER_FLEX->S-FLEX, reserve->IR, and ROSTER_COLUMNS."""
    league_payload = {
        "league_id": "998877",
        "name": "Superflex Dynasty",
        "roster_positions": [
            "QB",
            "RB",
            "WR",
            "FLEX",
            "SUPER_FLEX",
            "DEF",
            "BN",
            "BN",
            "BN",
            "BN",
            "BN",
        ],
        "settings": {"reserve_slots": 2},
    }
    rosters = [
        {
            "roster_id": 4,
            "owner_id": "user_99",
            "starters": ["1001", "1002", "1003", "1004", "1005", "BUF"],
            "reserve": ["1006"],
            "players": ["1001", "1002", "1003", "1004", "1005", "BUF", "1006", "1007"],
        }
    ]
    league_users = [
        {
            "user_id": "user_99",
            "display_name": "SleeperBoss",
            "metadata": {"team_name": "Touchdown Titans"},
        }
    ]
    players_dir = {
        "1001": {"full_name": "Joe Burrow", "team": "CIN", "position": "QB", "injury_status": None},
        "1002": {
            "full_name": "Breece Hall",
            "team": "NYJ",
            "position": "RB",
            "injury_status": "Questionable",
        },
        "1003": {
            "full_name": "Ja'Marr Chase",
            "team": "CIN",
            "position": "WR",
            "injury_status": "",
        },
        "1004": {
            "full_name": "Aaron Jones",
            "team": "MIN",
            "position": "RB",
            "injury_status": "Healthy",
        },
        "1005": {
            "full_name": "Josh Allen",
            "team": "BUF",
            "position": "QB",
            "injury_status": "Doubtful",
        },
        "BUF": {"first_name": "Buffalo", "last_name": "Bills", "team": "BUF", "position": "DEF"},
        "1006": {
            "full_name": "Garrett Wilson",
            "team": "NYJ",
            "position": "WR",
            "injury_status": "IR",
        },
        "1007": {
            "full_name": "Tee Higgins",
            "team": "CIN",
            "position": "WR",
            "injury_status": "Out",
        },
    }

    df, meta = fr.build_sleeper_roster_df(
        league_payload,
        rosters,
        league_users,
        players_dir,
        user_id="user_99",
        player_catalog=fr.get_fallback_player_catalog(),
    )

    assert list(df.columns) == fp.ROSTER_COLUMNS
    assert len(df) == 8
    assert set(df["League"]) == {"Superflex Dynasty"}
    assert set(df["Fantasy_Team"]) == {"Touchdown Titans"}

    by_player = df.set_index("Player").to_dict("index")
    assert by_player["Joe Burrow"]["Fantasy_Slot"] == "QB"
    assert by_player["Breece Hall"]["Health_Status"] == "Q"
    assert by_player["Aaron Jones"]["Fantasy_Slot"] == "W/R/T"
    assert by_player["Josh Allen"]["Fantasy_Slot"] == "S-FLEX"
    assert by_player["Josh Allen"]["Health_Status"] == "D"
    assert by_player["Buffalo Bills DEF"]["Fantasy_Slot"] == "DEF"
    assert by_player["Buffalo Bills DEF"]["Real_Pos"] == "DEF"
    assert by_player["Garrett Wilson"]["Fantasy_Slot"] == "IR"
    assert by_player["Garrett Wilson"]["Health_Status"] == "IR"
    assert by_player["Tee Higgins"]["Fantasy_Slot"] == "BN"
    assert by_player["Tee Higgins"]["Health_Status"] == "O"

    settings = meta["Superflex Dynasty"]["settings"]
    assert settings["W/R/T"] == 1
    assert settings["S-FLEX"] == 1
    assert settings["IR"] == 2
    assert settings["BN"] == 5

    waivers = meta["Superflex Dynasty"]["waivers"]
    waiver_names = {p["Player"] for pos_list in waivers.values() for p in pos_list}
    assert "Joe Burrow" not in waiver_names
    assert "Ja'Marr Chase" not in waiver_names


def test_build_sleeper_roster_df_returns_empty_when_user_not_in_league():
    """Returns empty ROSTER_COLUMNS DataFrame when user_id has no roster in league."""
    df, meta = fr.build_sleeper_roster_df(
        {"league_id": "123", "name": "Other League"},
        [{"roster_id": 1, "owner_id": "someone_else", "players": ["1001"]}],
        [],
        {},
        user_id="my_user",
    )
    assert df.empty
    assert list(df.columns) == fp.ROSTER_COLUMNS
    assert meta == {}


# =====================================================================
# BULK ROSTER PASTE & CSV IMPORT TESTS
# =====================================================================


def test_parse_bulk_roster_plain_text_punctuation_normalization_and_unmatched():
    """Plain-text bulk import normalizes case/punctuation, parses slots/health, and reports unmatched lines."""
    catalog = fr.get_fallback_player_catalog()
    raw_text = "\n".join(
        [
            "joe burrow, QB, Healthy",
            "jamarr chase, WR, Questionable",
            "amon ra st brown, FLEX, Out",
            "Steelers D/ST, DEF",
            "Derrick Henry",
            "Not A Real NFL Player",
        ]
    )
    result = fr.parse_bulk_roster_input(raw_text, player_catalog=catalog)
    matched = result["matched"]
    unmatched = result["unmatched"]

    assert unmatched == ["Not A Real NFL Player"]
    assert len(matched) == 5

    by_name = {entry["Player"]: entry for entry in matched}
    assert by_name["Joe Burrow"]["Fantasy_Slot"] == "QB"
    assert by_name["Joe Burrow"]["Health_Status"] == "Healthy"
    assert by_name["Ja'Marr Chase"]["Fantasy_Slot"] == "WR"
    assert by_name["Ja'Marr Chase"]["Health_Status"] == "Q"
    assert by_name["Amon-Ra St. Brown"]["Fantasy_Slot"] == "W/R/T"
    assert by_name["Amon-Ra St. Brown"]["Health_Status"] == "O"
    assert by_name["Pittsburgh Steelers DEF"]["Fantasy_Slot"] == "DEF"
    assert by_name["Derrick Henry"]["Fantasy_Slot"] == "BN"


def test_parse_bulk_roster_csv_with_bom_and_apply_replace_or_merge():
    """CSV bulk import supports optional columns, UTF-8 BOM, and Replace vs. Merge application."""
    catalog = fr.get_fallback_player_catalog()
    csv_text = (
        "\ufeffPlayer,Fantasy_Slot,Health_Status,NFL_Team,Real_Pos\n"
        "CeeDee Lamb,WR,Healthy,DAL,WR\n"
        "Breece Hall,RB,Q,NYJ,RB\n"
        "Ghost Player,BN,Healthy,UNK,WR\n"
    )
    parsed = fr.parse_bulk_roster_input(csv_text, player_catalog=catalog)
    assert parsed["unmatched"] == ["Ghost Player"]
    assert len(parsed["matched"]) == 2

    existing = [
        {
            "Player": "Joe Burrow",
            "NFL_Team": "CIN",
            "Real_Pos": "QB",
            "Fantasy_Slot": "QB",
            "Health_Status": "Healthy",
        },
        {
            "Player": "Breece Hall",
            "NFL_Team": "NYJ",
            "Real_Pos": "RB",
            "Fantasy_Slot": "BN",
            "Health_Status": "Healthy",
        },
    ]

    # Replace mode replaces existing entries completely
    replaced = fr.apply_bulk_roster_import(existing, parsed["matched"], mode="replace")
    assert {e["Player"] for e in replaced} == {"CeeDee Lamb", "Breece Hall"}

    # Merge mode preserves existing non-overlapping entries and updates overlapping players
    merged = fr.apply_bulk_roster_import(existing, parsed["matched"], mode="merge")
    assert {e["Player"] for e in merged} == {"Joe Burrow", "CeeDee Lamb", "Breece Hall"}
    hall = next(e for e in merged if e["Player"] == "Breece Hall")
    assert hall["Fantasy_Slot"] == "RB"
    assert hall["Health_Status"] == "Q"


def test_app_sleeper_sync_and_bulk_import_end_to_end(monkeypatch):
    """Streamlit AppTest verifies zero-auth Sleeper Sync, error recovery, and Manual Bulk Import."""
    from pathlib import Path

    import streamlit as st
    from streamlit.testing.v1 import AppTest

    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.chdir(repo_root)
    st.cache_data.clear()
    st.cache_resource.clear()

    real_read_csv = pd.read_csv

    def fake_read_csv(filepath_or_buffer, *args, **kwargs):
        if isinstance(filepath_or_buffer, str) and filepath_or_buffer.startswith(
            ("http://", "https://")
        ):
            return pd.DataFrame()
        return real_read_csv(filepath_or_buffer, *args, **kwargs)

    def fake_requests_get(url, *args, **kwargs):
        if "api.sleeper.app/v1/user/sleeper_hero" in url:
            return _make_mock_response({"user_id": "u_77", "display_name": "SleeperHero"})
        if "api.sleeper.app/v1/user/missing_user" in url:
            return _make_mock_response(None, status_code=200)
        if "api.sleeper.app/v1/user/u_77/leagues/nfl/" in url:
            return _make_mock_response(
                [
                    {
                        "league_id": "sl_500",
                        "name": "Sleeper Test League",
                        "roster_positions": ["QB", "WR", "FLEX", "BN", "BN"],
                        "settings": {"reserve_slots": 1},
                    }
                ]
            )
        if "api.sleeper.app/v1/league/sl_500/rosters" in url:
            return _make_mock_response(
                [
                    {
                        "roster_id": 1,
                        "owner_id": "u_77",
                        "starters": ["p1", "p2", "p3"],
                        "reserve": [],
                        "players": ["p1", "p2", "p3", "p4"],
                    }
                ]
            )
        if "api.sleeper.app/v1/league/sl_500/users" in url:
            return _make_mock_response(
                [{"user_id": "u_77", "display_name": "SleeperHero", "metadata": {}}]
            )
        if "api.sleeper.app/v1/players/nfl" in url:
            return _make_mock_response(
                {
                    "p1": {"full_name": "Joe Burrow", "team": "CIN", "position": "QB"},
                    "p2": {"full_name": "DeVonta Smith", "team": "PHI", "position": "WR"},
                    "p3": {"full_name": "Aaron Jones", "team": "MIN", "position": "RB"},
                    "p4": {
                        "full_name": "Ja'Marr Chase",
                        "team": "CIN",
                        "position": "WR",
                        "injury_status": "Out",
                    },
                }
            )
        return _make_mock_response({})

    with (
        patch("pandas.read_csv", side_effect=fake_read_csv),
        patch("requests.get", side_effect=fake_requests_get),
    ):
        # 1. Switch to Sleeper Sync without any Yahoo secrets and sync a live league
        at = AppTest.from_file(str(repo_root / "app.py"), default_timeout=30)
        at.session_state["active_view"] = "Fantasy Manager"
        at.session_state["fantasy_roster_mode"] = "sleeper"
        at.session_state["fantasy_mode_switcher"] = "sleeper"
        at.session_state["sleeper_active_username"] = "sleeper_hero"
        at.run()
        assert not at.exception
        assert any(sb.label == "Select Active Sleeper League:" for sb in at.selectbox)
        assert not any("League Manager Passcode" in t.label for t in at.text_input)

        # 2. Invalid Sleeper username shows inline warning and recovery buttons without crashing
        at_err = AppTest.from_file(str(repo_root / "app.py"), default_timeout=30)
        at_err.session_state["active_view"] = "Fantasy Manager"
        at_err.session_state["fantasy_roster_mode"] = "sleeper"
        at_err.session_state["fantasy_mode_switcher"] = "sleeper"
        at_err.session_state["sleeper_active_username"] = "missing_user"
        at_err.run()
        assert not at_err.exception
        assert any("No Sleeper account found" in w.value for w in at_err.warning)
        assert any(b.label == "Switch to Demo Roster" for b in at_err.button)

        # 3. Bulk paste import inside Manual Roster Builder populates manual_roster_entries
        at_bulk = AppTest.from_file(str(repo_root / "app.py"), default_timeout=30)
        at_bulk.session_state["active_view"] = "Fantasy Manager"
        at_bulk.session_state["fantasy_roster_mode"] = "manual"
        at_bulk.session_state["fantasy_mode_switcher"] = "manual"
        at_bulk.run()
        assert not at_bulk.exception

        ta = next(t for t in at_bulk.text_area if t.key == "manual_bulk_paste_text")
        ta.set_value("Joe Burrow, QB, Healthy\njamarr chase, WR, Q\nFake Player Name")
        next(b for b in at_bulk.button if b.key == "manual_bulk_import_btn").click()
        at_bulk.run()
        assert not at_bulk.exception

        imported_names = {e["Player"] for e in at_bulk.session_state["manual_roster_entries"]}
        assert imported_names == {"Joe Burrow", "Ja'Marr Chase"}
        assert any("Fake Player Name" in w.value for w in at_bulk.warning)

    st.cache_data.clear()
    st.cache_resource.clear()


def test_parse_bulk_roster_enforces_byte_and_line_limits():
    """parse_bulk_roster_input rejects oversized UTF-8 byte payloads and line counts."""
    # Exceeds MAX_BULK_IMPORT_BYTES with ASCII
    oversized_ascii = "A" * (fr.MAX_BULK_IMPORT_BYTES + 1)
    with pytest.raises(ValueError, match="maximum size"):
        fr.parse_bulk_roster_input(oversized_ascii, player_catalog=[])

    # Multi-byte UTF-8: fewer characters than MAX_BULK_IMPORT_BYTES, but more UTF-8 bytes
    multibyte_char_count = (fr.MAX_BULK_IMPORT_BYTES // 4) + 1
    oversized_utf8 = "\U0001f3c8" * multibyte_char_count
    assert len(oversized_utf8) < fr.MAX_BULK_IMPORT_BYTES
    assert len(oversized_utf8.encode("utf-8")) > fr.MAX_BULK_IMPORT_BYTES
    with pytest.raises(ValueError, match="maximum size"):
        fr.parse_bulk_roster_input(oversized_utf8, player_catalog=[])

    # Exceeds MAX_BULK_IMPORT_LINES (just over limit and large 10,000-line payload)
    over_line_limit = "\n".join(f"Player_{i:04d}" for i in range(fr.MAX_BULK_IMPORT_LINES + 1))
    with pytest.raises(ValueError, match="maximum of"):
        fr.parse_bulk_roster_input(over_line_limit, player_catalog=[])

    inert_payload = "\n".join(f"STITCH_MARKER_PLAYER_{i:05d}" for i in range(10000))
    with pytest.raises(ValueError):
        fr.parse_bulk_roster_input(inert_payload, player_catalog=[])

    # Exact MAX_BULK_IMPORT_LINES within byte limit succeeds
    at_limit = "\n".join(f"Ghost_{i:03d}" for i in range(fr.MAX_BULK_IMPORT_LINES))
    parsed = fr.parse_bulk_roster_input(at_limit, player_catalog=fr.get_fallback_player_catalog())
    assert parsed["matched"] == []
    assert len(parsed["unmatched"]) == fr.MAX_BULK_IMPORT_LINES


def test_format_unmatched_preview_truncates_beyond_limit():
    """format_unmatched_preview caps displayed names at MAX_UNMATCHED_PREVIEW with remaining count."""
    assert fr.format_unmatched_preview([]) == ""

    short_list = ["Ghost A", "Ghost B"]
    short_msg = fr.format_unmatched_preview(short_list)
    assert "`Ghost A`" in short_msg
    assert "`Ghost B`" in short_msg
    assert "more)" not in short_msg

    long_list = [f"Ghost_{i:03d}" for i in range(fr.MAX_UNMATCHED_PREVIEW + 10)]
    long_msg = fr.format_unmatched_preview(long_list)
    assert "`Ghost_000`" in long_msg
    assert f"`Ghost_{fr.MAX_UNMATCHED_PREVIEW - 1:03d}`" in long_msg
    assert f"`Ghost_{fr.MAX_UNMATCHED_PREVIEW:03d}`" not in long_msg
    assert "(+10 more)" in long_msg

    # Pre-truncated slice with explicit total_count
    pre_truncated_msg = fr.format_unmatched_preview(
        long_list[: fr.MAX_UNMATCHED_PREVIEW],
        total_count=fr.MAX_UNMATCHED_PREVIEW + 15,
    )
    assert "(+15 more)" in pre_truncated_msg


def test_sleeper_cache_decorators_specify_finite_max_entries_and_bound_eviction():
    """Sleeper @st.cache_data decorators in app.py specify finite max_entries and bound memory."""
    import ast
    from pathlib import Path

    import streamlit as st

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))

    target_funcs = {"load_sleeper_user_leagues", "load_sleeper_league_data"}
    found_max_entries = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in target_funcs:
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if kw.arg == "max_entries" and isinstance(kw.value, ast.Constant):
                            found_max_entries[node.name] = kw.value.value

    assert set(found_max_entries.keys()) == target_funcs
    for func_name, max_entries in found_max_entries.items():
        assert isinstance(max_entries, int) and 0 < max_entries <= 128, (
            f"{func_name} must declare a finite positive max_entries <= 128, got {max_entries!r}"
        )

    # Verify Streamlit cache_data enforces the configured max_entries cap under 512 distinct keys
    cap = found_max_entries["load_sleeper_user_leagues"]

    @st.cache_data(ttl=600, max_entries=cap, show_spinner=False)
    def _bounded_probe(key):
        return {"status": "error", "key": key}

    _bounded_probe.clear()
    for i in range(512):
        _bounded_probe(f"inert_user_{i:04d}")

    cache_obj = _bounded_probe._info.get_function_cache(_bounded_probe._function_key)
    assert cache_obj.max_entries == cap
    assert len(cache_obj.storage._mem_cache) <= cache_obj.max_entries
    _bounded_probe.clear()

    # Verify input widget bounds in app.py
    widget_max_chars = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
            key_node = kw_map.get("key")
            if isinstance(key_node, ast.Constant) and key_node.value in {
                "sleeper_username_input",
                "manual_bulk_paste_text",
            }:
                widget_max_chars[key_node.value] = kw_map.get("max_chars")

    assert "sleeper_username_input" in widget_max_chars
    assert isinstance(widget_max_chars["sleeper_username_input"], ast.Constant)
    assert 0 < widget_max_chars["sleeper_username_input"].value <= 64
    assert "manual_bulk_paste_text" in widget_max_chars
    assert widget_max_chars["manual_bulk_paste_text"] is not None


def test_app_bulk_import_rejects_oversized_and_truncates_unmatched_warnings(monkeypatch):
    """AppTest verifies oversized bulk paste shows a warning and unmatched preview is truncated."""
    from pathlib import Path

    import streamlit as st
    from streamlit.testing.v1 import AppTest

    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.chdir(repo_root)
    st.cache_data.clear()
    st.cache_resource.clear()

    real_read_csv = pd.read_csv

    def fake_read_csv(filepath_or_buffer, *args, **kwargs):
        if isinstance(filepath_or_buffer, str) and filepath_or_buffer.startswith(
            ("http://", "https://")
        ):
            return pd.DataFrame()
        return real_read_csv(filepath_or_buffer, *args, **kwargs)

    with patch("pandas.read_csv", side_effect=fake_read_csv):
        # 1. Oversized line count shows user-facing warning without crashing or modifying roster
        at_over = AppTest.from_file(str(repo_root / "app.py"), default_timeout=30)
        at_over.session_state["active_view"] = "Fantasy Manager"
        at_over.session_state["fantasy_roster_mode"] = "manual"
        at_over.session_state["fantasy_mode_switcher"] = "manual"
        at_over.run()
        assert not at_over.exception

        before_roster = list(at_over.session_state["manual_roster_entries"])
        ta_over = next(t for t in at_over.text_area if t.key == "manual_bulk_paste_text")
        ta_over.set_value("\n".join(f"Player_{i:03d}" for i in range(fr.MAX_BULK_IMPORT_LINES + 5)))
        next(b for b in at_over.button if b.key == "manual_bulk_import_btn").click()
        at_over.run()
        assert not at_over.exception
        assert list(at_over.session_state["manual_roster_entries"]) == before_roster
        assert any("exceeds maximum" in w.value for w in at_over.warning)

        # 2. Unmatched preview truncates to MAX_UNMATCHED_PREVIEW with (+N more) summary
        at_trunc = AppTest.from_file(str(repo_root / "app.py"), default_timeout=30)
        at_trunc.session_state["active_view"] = "Fantasy Manager"
        at_trunc.session_state["fantasy_roster_mode"] = "manual"
        at_trunc.session_state["fantasy_mode_switcher"] = "manual"
        at_trunc.run()
        assert not at_trunc.exception

        unmatched_count = fr.MAX_UNMATCHED_PREVIEW + 10
        payload_lines = ["Joe Burrow, QB, Healthy"] + [
            f"Unknown_Ghost_{i:03d}" for i in range(unmatched_count)
        ]
        ta_trunc = next(t for t in at_trunc.text_area if t.key == "manual_bulk_paste_text")
        ta_trunc.set_value("\n".join(payload_lines))
        next(b for b in at_trunc.button if b.key == "manual_bulk_import_btn").click()
        at_trunc.run()
        assert not at_trunc.exception

        assert {e["Player"] for e in at_trunc.session_state["manual_roster_entries"]} == {
            "Joe Burrow"
        }
        fb = at_trunc.session_state["bulk_import_feedback"]
        assert len(fb["unmatched"]) == fr.MAX_UNMATCHED_PREVIEW
        assert fb["unmatched_total"] == unmatched_count
        warning_texts = [w.value for w in at_trunc.warning]
        assert any("(+10 more)" in w for w in warning_texts)
        assert not any(f"Unknown_Ghost_{fr.MAX_UNMATCHED_PREVIEW:03d}" in w for w in warning_texts)

    st.cache_data.clear()
    st.cache_resource.clear()
