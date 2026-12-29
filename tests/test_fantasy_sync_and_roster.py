"""Unit tests for dynamic Yahoo league sync, allowlist filtering, Demo Roster, and Manual Roster Builder."""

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
