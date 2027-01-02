"""Unit tests for all-position waiver pools, streaming projections, and Add/Drop delta helpers."""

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


def _build_yahoo_roster_payload_single():
    return {
        "fantasy_content": {
            "users": {
                "0": {
                    "user": [
                        {},
                        {
                            "games": {
                                "count": 1,
                                "0": {
                                    "game": [
                                        {},
                                        {
                                            "teams": {
                                                "count": 1,
                                                "0": {
                                                    "team": [
                                                        [
                                                            {"team_key": "449.l.777.t.1"},
                                                            {"name": "Gridiron Champs"},
                                                        ],
                                                        {
                                                            "roster": {
                                                                "0": {
                                                                    "players": {
                                                                        "count": 1,
                                                                        "0": {
                                                                            "player": [
                                                                                [
                                                                                    {
                                                                                        "name": {
                                                                                            "full": "Joe Burrow"
                                                                                        }
                                                                                    },
                                                                                    {
                                                                                        "player_id": "1"
                                                                                    },
                                                                                    {
                                                                                        "editorial_team_abbr": "cin"
                                                                                    },
                                                                                    {
                                                                                        "primary_position": "QB"
                                                                                    },
                                                                                    {
                                                                                        "status": "Healthy"
                                                                                    },
                                                                                ],
                                                                                {
                                                                                    "selected_position": [
                                                                                        {
                                                                                            "position": "QB"
                                                                                        }
                                                                                    ]
                                                                                },
                                                                            ]
                                                                        },
                                                                    }
                                                                }
                                                            }
                                                        },
                                                    ]
                                                },
                                            }
                                        },
                                    ]
                                },
                            }
                        },
                    ]
                }
            }
        }
    }


def _build_waiver_payload(players):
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


def test_yahoo_fetch_complete_fantasy_state_queries_all_six_positions_with_count_8():
    """fetch_complete_fantasy_state fetches QB, RB, WR, TE, K, DEF with count=8 and isolates per-position errors."""
    requested_urls = []

    def fake_get(url, timeout=10):
        requested_urls.append(url)
        if "teams/roster" in url:
            return _make_mock_response(_build_yahoo_roster_payload_single())
        if "/settings" in url:
            return _make_mock_response(
                {"fantasy_content": {"league": [{"name": "Six Pos League"}]}}
            )
        if "position=TE" in url:
            # Simulate a single-position Yahoo API error -> must return [] without failing sync
            return _make_mock_response({"error": "upstream"}, status_code=500)
        if "position=K" in url:
            return _make_mock_response(
                _build_waiver_payload([{"name": "Harrison Butker", "team": "kc", "pos": "K"}])
            )
        if "position=DEF" in url:
            return _make_mock_response(
                _build_waiver_payload(
                    [{"name": "Baltimore Ravens DEF", "team": "bal", "pos": "DEF"}]
                )
            )
        return _make_mock_response(_build_waiver_payload([]))

    mock_oauth = MagicMock()
    mock_oauth.session.get.side_effect = fake_get

    with patch.object(fp, "get_authenticated_session", return_value=mock_oauth):
        df, meta = fp.fetch_complete_fantasy_state(
            "oauth2.json", allowed_league_ids=[], include_waivers=True
        )

    assert len(df) == 1
    waivers = meta["Six Pos League"]["waivers"]
    assert set(waivers.keys()) == {"QB", "RB", "WR", "TE", "K", "DEF"}
    assert waivers["TE"] == []
    assert waivers["K"][0]["Player"] == "Harrison Butker"
    assert waivers["DEF"][0]["Player"] == "Baltimore Ravens DEF"

    waiver_urls = [u for u in requested_urls if "players;status=A" in u]
    assert len(waiver_urls) == 6
    for pos in ("QB", "RB", "WR", "TE", "K", "DEF"):
        assert any(f"position={pos};sort=AR;count=8" in u for u in waiver_urls)


def test_build_waivers_from_catalog_six_positions_cap_10_and_excludes_rostered():
    """_build_waivers_from_catalog builds all 6 positions, caps at 10 each, and excludes rostered players."""
    synthetic_catalog = [
        {
            "Player": f"{pos} Player {idx}",
            "NFL_Team": "KC",
            "Real_Pos": pos,
            "PPG": 15.0 - idx * 0.5,
        }
        for pos in ("QB", "RB", "WR", "TE", "K", "DEF")
        for idx in range(14)
    ]

    rostered = {"QB Player 0", "TE Player 1", "DEF Player 2"}
    waivers = fr._build_waivers_from_catalog(synthetic_catalog, rostered)

    assert tuple(waivers.keys()) == ("QB", "RB", "WR", "TE", "K", "DEF")
    for pos in ("QB", "RB", "WR", "TE", "K", "DEF"):
        assert len(waivers[pos]) == 10
        names = {p["Player"] for p in waivers[pos]}
        assert not (names & rostered)


def test_demo_and_manual_modes_populate_non_empty_six_position_waivers():
    """Demo and Manual builders populate non-empty waiver pools for all six positions even on sparse catalogs."""
    sparse_weekly = pd.DataFrame(
        [
            {
                "player_display_name": "Jordan Love",
                "position": "QB",
                "team": "GB",
                "week": 1,
                "season_type": "REG",
                "fantasy_points_ppr": 18.5,
            },
            {
                "player_display_name": "Kyren Williams",
                "position": "RB",
                "team": "LAR",
                "week": 1,
                "season_type": "REG",
                "fantasy_points_ppr": 16.0,
            },
            {
                "player_display_name": "Puka Nacua",
                "position": "WR",
                "team": "LAR",
                "week": 1,
                "season_type": "REG",
                "fantasy_points_ppr": 19.0,
            },
        ]
    )
    catalog = fr.build_player_catalog_from_weekly(sparse_weekly, lambda s: s.strip())

    demo_df, demo_meta = fr.build_demo_roster(player_catalog=catalog)
    demo_waivers = demo_meta[fr.DEMO_LEAGUE_NAME]["waivers"]
    assert set(demo_waivers.keys()) == {"QB", "RB", "WR", "TE", "K", "DEF"}
    for pos in ("QB", "RB", "WR", "TE", "K", "DEF"):
        assert len(demo_waivers[pos]) >= 1

    manual_entries = fr.get_demo_roster_entries(player_catalog=catalog)
    manual_df, manual_meta = fr.build_manual_roster_df(manual_entries, player_catalog=catalog)
    manual_waivers = manual_meta[fr.MANUAL_LEAGUE_NAME]["waivers"]
    assert set(manual_waivers.keys()) == {"QB", "RB", "WR", "TE", "K", "DEF"}
    for pos in ("QB", "RB", "WR", "TE", "K", "DEF"):
        assert len(manual_waivers[pos]) >= 1
    assert list(demo_df.columns) == fp.ROSTER_COLUMNS
    assert list(manual_df.columns) == fp.ROSTER_COLUMNS


def test_waiver_wire_board_scoring_deltas_filters_and_locked_teams():
    """build_waiver_wire_board scores players, computes add/drop deltas, and applies position/streaming/locked filters."""
    roster_df = pd.DataFrame(
        [
            {
                "Player": "Travis Kelce",
                "NFL_Team": "KC",
                "Real_Pos": "TE",
                "Fantasy_Slot": "TE",
                "Matchup_Proj": 13.8,
            },
            {
                "Player": "Pittsburgh Steelers DEF",
                "NFL_Team": "PIT",
                "Real_Pos": "DEF",
                "Fantasy_Slot": "DEF",
                "Matchup_Proj": 9.1,
            },
            {
                "Player": "Jason Sanders",
                "NFL_Team": "MIA",
                "Real_Pos": "K",
                "Fantasy_Slot": "K",
                "Matchup_Proj": 10.2,
            },
            {
                "Player": "Joe Burrow",
                "NFL_Team": "CIN",
                "Real_Pos": "QB",
                "Fantasy_Slot": "QB",
                "Matchup_Proj": 21.0,
            },
        ]
    )

    waiver_pool = {
        "QB": [
            {"Player": "Baker Mayfield", "NFL_Team": "TB", "Position": "QB", "Status": "Healthy"}
        ],
        "TE": [
            {"Player": "George Kittle", "NFL_Team": "SF", "Position": "TE", "Status": "Healthy"},
            {"Player": "Sam LaPorta", "NFL_Team": "DET", "Position": "TE", "Status": "Healthy"},
        ],
        "K": [
            {"Player": "Harrison Butker", "NFL_Team": "KC", "Position": "K", "Status": "Healthy"},
        ],
        "DEF": [
            {
                "Player": "Baltimore Ravens DEF",
                "NFL_Team": "BAL",
                "Position": "DEF",
                "Status": "Healthy",
            },
        ],
    }

    proj_map = {
        "Baker Mayfield": 18.5,
        "George Kittle": 15.8,
        "Sam LaPorta": 14.1,
        "Harrison Butker": 10.4,
        "Baltimore Ravens DEF": 10.9,
    }
    matchup_map = {
        "TB": {"opponent": "@ CAR", "opp_abbr": "CAR", "def_rank": 30.0, "is_bye": False},
        "SF": {"opponent": "vs ARI", "opp_abbr": "ARI", "def_rank": 28.0, "is_bye": False},
        "DET": {"opponent": "vs JAX", "opp_abbr": "JAX", "def_rank": 31.0, "is_bye": False},
        "KC": {"opponent": "vs LV", "opp_abbr": "LV", "def_rank": 27.0, "is_bye": False},
        "BAL": {"opponent": "vs CLE", "opp_abbr": "CLE", "def_rank": 29.0, "is_bye": False},
    }

    board = fr.build_waiver_wire_board(
        waiver_pool=waiver_pool,
        league_roster_df=roster_df,
        projection_fn=lambda p, t, pos, s: proj_map[p],
        matchup_fn=lambda t: matchup_map[t],
        locked_teams={"SF"},
        position_filter="All",
        hide_locked=False,
    )

    assert len(board) == 5
    kittle = board[board["Player"] == "George Kittle"].iloc[0]
    assert kittle["Opp_Def_Rank"] == 28
    assert kittle["Opponent"] == "vs ARI"
    assert kittle["Add_Drop_Delta"] == 2.0
    assert bool(kittle["Is_Locked"]) is True

    ravens = board[board["Player"] == "Baltimore Ravens DEF"].iloc[0]
    assert ravens["Add_Drop_Delta"] == 1.8

    # Streaming Focus + Hide Locked Teams excludes QB and locked SF (George Kittle)
    streaming_unlocked = fr.build_waiver_wire_board(
        waiver_pool=waiver_pool,
        league_roster_df=roster_df,
        projection_fn=lambda p, t, pos, s: proj_map[p],
        matchup_fn=lambda t: matchup_map[t],
        locked_teams={"SF"},
        position_filter="Streaming",
        hide_locked=True,
    )
    assert set(streaming_unlocked["Position"]) <= {"TE", "K", "DEF"}
    assert "Baker Mayfield" not in set(streaming_unlocked["Player"])
    assert "George Kittle" not in set(streaming_unlocked["Player"])
    assert "Baltimore Ravens DEF" in set(streaming_unlocked["Player"])


def test_projected_injury_targets_and_streaming_upgrade_directives():
    """Injury banner targets include projected points and K/DEF purge directive finds streaming upgrades."""
    targets = fr.format_projected_waiver_targets(
        [
            {"Player": "Backup A", "NFL_Team": "SEA", "Position": "QB", "Status": "Healthy"},
            {"Player": "Backup B", "NFL_Team": "TB", "Position": "QB", "Status": "Healthy"},
            {"Player": "Backup C", "NFL_Team": "LV", "Position": "QB", "Status": "Healthy"},
        ],
        projection_fn=lambda p, t, pos, s: {"Backup A": 14.2, "Backup B": 17.6, "Backup C": 11.0}[
            p
        ],
        limit=2,
    )
    assert targets == ["**Backup B** (TB, 17.6 pts)", "**Backup A** (SEA, 14.2 pts)"]

    starters = pd.DataFrame(
        [
            {
                "Player": "Pittsburgh Steelers DEF",
                "NFL_Team": "PIT",
                "Real_Pos": "DEF",
                "Fantasy_Slot": "DEF",
                "Matchup_Proj": 8.0,
            },
            {
                "Player": "Brandon Aubrey",
                "NFL_Team": "DAL",
                "Real_Pos": "K",
                "Fantasy_Slot": "K",
                "Matchup_Proj": 11.0,
            },
        ]
    )
    waiver_board = pd.DataFrame(
        [
            {
                "Player": "Baltimore Ravens DEF",
                "Position": "DEF",
                "NFL_Team": "BAL",
                "Opponent": "vs CLE",
                "Opp_Def_Rank": 29,
                "Is_Bye": False,
                "Is_Locked": False,
                "Matchup_Proj": 10.4,
                "Add_Drop_Delta": 2.4,
            },
            {
                "Player": "Harrison Butker",
                "Position": "K",
                "NFL_Team": "KC",
                "Opponent": "vs LV",
                "Opp_Def_Rank": 27,
                "Is_Bye": False,
                "Is_Locked": False,
                "Matchup_Proj": 9.5,
                "Add_Drop_Delta": -1.5,
            },
        ]
    )

    def_upgrade = fr.find_top_streaming_upgrade(waiver_board, starters, "DEF")
    assert def_upgrade is not None
    assert def_upgrade["Player"] == "Baltimore Ravens DEF"
    assert def_upgrade["Delta"] == 2.4

    # Starter K (11.0) outscores waiver K (9.5) -> no streaming upgrade
    assert fr.find_top_streaming_upgrade(waiver_board, starters, "K") is None


def test_manual_add_drop_swap_updates_roster_and_excludes_added_player_from_waivers():
    """Simulating an add/drop swap via remove_manual_player + add_manual_player excludes the added player from waivers."""
    catalog = fr.get_fallback_player_catalog()
    entries = fr.get_demo_roster_entries(player_catalog=catalog)
    _, before_meta = fr.build_manual_roster_df(entries, player_catalog=catalog)
    before_def_waivers = {p["Player"] for p in before_meta[fr.MANUAL_LEAGUE_NAME]["waivers"]["DEF"]}
    assert "Baltimore Ravens DEF" in before_def_waivers

    # Swap Baltimore Ravens DEF in for Pittsburgh Steelers DEF
    entries = fr.remove_manual_player(entries, "Pittsburgh Steelers DEF")
    entries = fr.add_manual_player(
        entries,
        player="Baltimore Ravens DEF",
        nfl_team="BAL",
        real_pos="DEF",
        fantasy_slot="DEF",
        health_status="Healthy",
    )

    after_df, after_meta = fr.build_manual_roster_df(entries, player_catalog=catalog)
    assert "Baltimore Ravens DEF" in set(after_df["Player"])
    assert "Pittsburgh Steelers DEF" not in set(after_df["Player"])
    after_def_waivers = {p["Player"] for p in after_meta[fr.MANUAL_LEAGUE_NAME]["waivers"]["DEF"]}
    assert "Baltimore Ravens DEF" not in after_def_waivers
    assert "Pittsburgh Steelers DEF" in after_def_waivers
