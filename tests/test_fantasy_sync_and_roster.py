"""Unit tests for dynamic Yahoo league sync, allowlist filtering, Demo Roster, and Manual Roster Builder."""

import threading
import time
from unittest.mock import MagicMock, patch

import pandas as pd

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

    # 1 roster + 3 leagues * 4 requests = 13 total requests; serial 12 * 0.04s = 0.48s
    assert call_count == 13
    mock_auth.assert_called_once_with("oauth2.json")
    assert 2 <= peak_active <= fp.MAX_SYNC_WORKERS
    assert elapsed < 12 * per_request_delay * 0.75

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
    assert meta["League 111"]["waivers"] == {"QB": [], "RB": [], "WR": []}
    assert meta["League 222"]["waivers"] == {"QB": [], "RB": [], "WR": []}
