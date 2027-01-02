"""Unit tests for Standard/Half-PPR/Full-PPR scoring formats and schedule-driven bye-week engine."""

import ast
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests
import streamlit as st

import fantasy_pipeline as fp
import fantasy_roster as fr
from feed_status import feed_empty, feed_error, feed_ok

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "app.py"
WEEKLY_PREDICTIONS_PATH = REPO_ROOT / "weekly_predictions.csv"


def _load_app_fantasy_helpers():
    """Extracts fantasy helper functions from app.py without running top-level Streamlit UI."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    wanted_assigns = {
        "NFLVERSE_WEEKLY_STATS_PARQUET_COLUMNS",
        "NFLVERSE_WEEKLY_STATS_CSV_COLUMNS",
    }
    wanted_funcs = {
        "clean_player_name",
        "_read_nflverse_parquet_with_csv_fallback",
        "_load_nflverse_weekly_stats",
        "load_real_ppg_baselines",
        "load_nflverse_player_catalog",
        "get_opponent_def_rank",
        "get_algorithmic_projection",
    }

    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted_assigns:
                    selected.append(node)
                    break
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ns = {
        "pd": pd,
        "requests": requests,
        "st": st,
        "feed_ok": feed_ok,
        "feed_empty": feed_empty,
        "feed_error": feed_error,
        "df_teams": pd.DataFrame([{"team": "Pittsburgh Steelers", "abbr": "PIT", "Def": 1}]),
        "DEFAULT_SCORING_FORMAT": fr.DEFAULT_SCORING_FORMAT,
        "normalize_scoring_format": fr.normalize_scoring_format,
        "compute_scoring_points_series": fr.compute_scoring_points_series,
        "adjust_fallback_ppg": fr.adjust_fallback_ppg,
        "get_fallback_player_catalog": fr.get_fallback_player_catalog,
        "build_player_catalog_from_weekly": fr.build_player_catalog_from_weekly,
        "get_opponent_matchup_info": fr.get_opponent_matchup_info,
    }
    exec(compile(mod, str(APP_PATH), "exec"), ns)
    return ns


def _sample_weekly_stats_df():
    return pd.DataFrame(
        [
            # Reception-heavy WR: 10 catches/game -> Standard 10.0, Half-PPR 15.0, Full-PPR 20.0
            {
                "player_display_name": "Amon-Ra St. Brown",
                "position": "WR",
                "recent_team": "DET",
                "week": 1,
                "season_type": "REG",
                "receptions": 10,
                "fantasy_points": 10.0,
                "fantasy_points_ppr": 20.0,
            },
            {
                "player_display_name": "Amon-Ra St. Brown",
                "position": "WR",
                "recent_team": "DET",
                "week": 2,
                "season_type": "REG",
                "receptions": 10,
                "fantasy_points": 10.0,
                "fantasy_points_ppr": 20.0,
            },
            {
                "player_display_name": "Amon-Ra St. Brown",
                "position": "WR",
                "recent_team": "DET",
                "week": 3,
                "season_type": "REG",
                "receptions": 10,
                "fantasy_points": 10.0,
                "fantasy_points_ppr": 20.0,
            },
            # Rushing-heavy RB: 1 catch/game -> Standard 14.0, Half-PPR 14.5, Full-PPR 15.0
            {
                "player_display_name": "Derrick Henry",
                "position": "RB",
                "recent_team": "BAL",
                "week": 1,
                "season_type": "REG",
                "receptions": 1,
                "fantasy_points": 14.0,
                "fantasy_points_ppr": 15.0,
            },
            {
                "player_display_name": "Derrick Henry",
                "position": "RB",
                "recent_team": "BAL",
                "week": 2,
                "season_type": "REG",
                "receptions": 1,
                "fantasy_points": 14.0,
                "fantasy_points_ppr": 15.0,
            },
            {
                "player_display_name": "Derrick Henry",
                "position": "RB",
                "recent_team": "BAL",
                "week": 3,
                "season_type": "REG",
                "receptions": 1,
                "fantasy_points": 14.0,
                "fantasy_points_ppr": 15.0,
            },
            # Reception-heavy RB: 6 catches/game -> Standard 12.0, Half-PPR 15.0, Full-PPR 18.0
            {
                "player_display_name": "Christian McCaffrey",
                "position": "RB",
                "recent_team": "SF",
                "week": 1,
                "season_type": "REG",
                "receptions": 6,
                "fantasy_points": 12.0,
                "fantasy_points_ppr": 18.0,
            },
            {
                "player_display_name": "Christian McCaffrey",
                "position": "RB",
                "recent_team": "SF",
                "week": 2,
                "season_type": "REG",
                "receptions": 6,
                "fantasy_points": 12.0,
                "fantasy_points_ppr": 18.0,
            },
            {
                "player_display_name": "Christian McCaffrey",
                "position": "RB",
                "recent_team": "SF",
                "week": 3,
                "season_type": "REG",
                "receptions": 6,
                "fantasy_points": 12.0,
                "fantasy_points_ppr": 18.0,
            },
        ]
    )


def test_roster_columns_contract_unchanged():
    """ROSTER_COLUMNS must remain unchanged for Demo, Manual, and Yahoo pipeline compatibility."""
    assert fp.ROSTER_COLUMNS == [
        "League",
        "Fantasy_Team",
        "Player",
        "NFL_Team",
        "Real_Pos",
        "Fantasy_Slot",
        "Health_Status",
        "Player_ID",
    ]


def test_scoring_formats_strict_ordering_and_catalog_reranking():
    """Standard < Half-PPR < Full-PPR for reception-heavy WR/RB and catalog ranking updates."""
    weekly_df = _sample_weekly_stats_df()

    std_cat = fr.build_player_catalog_from_weekly(
        weekly_df, lambda s: s.strip(), scoring_format="Standard"
    )
    half_cat = fr.build_player_catalog_from_weekly(
        weekly_df, lambda s: s.strip(), scoring_format="Half-PPR"
    )
    ppr_cat = fr.build_player_catalog_from_weekly(
        weekly_df, lambda s: s.strip(), scoring_format="Full-PPR"
    )

    std_map = {p["Player"]: p["PPG"] for p in std_cat}
    half_map = {p["Player"]: p["PPG"] for p in half_cat}
    ppr_map = {p["Player"]: p["PPG"] for p in ppr_cat}

    # Reception-heavy WR and RB strictly increase from Standard -> Half-PPR -> Full-PPR
    assert (
        std_map["Amon-Ra St. Brown"] < half_map["Amon-Ra St. Brown"] < ppr_map["Amon-Ra St. Brown"]
    )
    assert (
        std_map["Christian McCaffrey"]
        < half_map["Christian McCaffrey"]
        < ppr_map["Christian McCaffrey"]
    )
    assert std_map["Amon-Ra St. Brown"] == pytest.approx(10.0)
    assert half_map["Amon-Ra St. Brown"] == pytest.approx(15.0)
    assert ppr_map["Amon-Ra St. Brown"] == pytest.approx(20.0)

    # Catalog ordering shifts: Full-PPR ranks St. Brown #1, Standard ranks Derrick Henry #1
    assert ppr_cat[0]["Player"] == "Amon-Ra St. Brown"
    assert std_cat[0]["Player"] == "Derrick Henry"


def test_half_ppr_receptions_fallback_without_ppr_column():
    """When fantasy_points_ppr is missing, Half-PPR computes fantasy_points + 0.5 * receptions."""
    df = pd.DataFrame(
        [
            {
                "player_display_name": "CeeDee Lamb",
                "position": "WR",
                "recent_team": "DAL",
                "week": 1,
                "season_type": "REG",
                "receptions": 8,
                "fantasy_points": 11.0,
            }
        ]
    )
    std_s = fr.compute_scoring_points_series(df, "Standard")
    half_s = fr.compute_scoring_points_series(df, "Half-PPR")
    ppr_s = fr.compute_scoring_points_series(df, "Full-PPR")

    assert float(std_s.iloc[0]) == pytest.approx(11.0)
    assert float(half_s.iloc[0]) == pytest.approx(15.0)
    assert float(ppr_s.iloc[0]) == pytest.approx(19.0)


def test_fallback_player_catalog_position_aware_scoring_adjustments():
    """Fallback catalog scales WR/RB/TE across scoring formats while leaving QB/K/DEF unchanged."""
    std_cat = {
        p["Player"]: p["PPG"] for p in fr.get_fallback_player_catalog(scoring_format="Standard")
    }
    half_cat = {
        p["Player"]: p["PPG"] for p in fr.get_fallback_player_catalog(scoring_format="Half-PPR")
    }
    ppr_cat = {
        p["Player"]: p["PPG"] for p in fr.get_fallback_player_catalog(scoring_format="Full-PPR")
    }

    # Skill pass-catchers scale strictly
    for player in ("CeeDee Lamb", "Christian McCaffrey", "Travis Kelce"):
        assert std_cat[player] < half_cat[player] < ppr_cat[player]

    # QB, K, DEF are unaffected by PPR scoring
    for player in ("Joe Burrow", "Brandon Aubrey", "Pittsburgh Steelers DEF"):
        assert std_cat[player] == half_cat[player] == ppr_cat[player]


@pytest.mark.parametrize("scoring_format", ["Standard", "Half-PPR", "Full-PPR"])
def test_demo_roster_calibration_across_all_scoring_formats(scoring_format):
    """Demo roster stays schema-valid and actionable across Standard, Half-PPR, and Full-PPR."""
    cat = fr.get_fallback_player_catalog(scoring_format=scoring_format)
    ppg_dict = {p["Player"]: p["PPG"] for p in cat}
    df, meta = fr.build_demo_roster(
        ppg_dict=ppg_dict,
        player_catalog=cat,
        scoring_format=scoring_format,
    )

    assert list(df.columns) == fp.ROSTER_COLUMNS
    assert fr.DEMO_LEAGUE_NAME in meta
    starters = df[~df["Fantasy_Slot"].isin(["BN", "IR"])]
    bench = df[df["Fantasy_Slot"].isin(["BN", "IR"])]
    wr_starters = starters[starters["Real_Pos"] == "WR"]["Player"].tolist()
    wr_bench = bench[(bench["Real_Pos"] == "WR") & (bench["Health_Status"] == "Healthy")][
        "Player"
    ].tolist()
    assert any(ppg_dict[b] > ppg_dict[s] + 1.5 for b in wr_bench for s in wr_starters)


def test_load_real_ppg_baselines_reuses_cache_without_extra_http_calls(monkeypatch):
    """Switching scoring formats reuses cached _load_nflverse_weekly_stats with zero extra HTTP fetches."""
    st.cache_data.clear()
    ns = _load_app_fantasy_helpers()
    weekly_df = _sample_weekly_stats_df()

    fetch_mock = MagicMock(return_value=weekly_df)
    csv_mock = MagicMock(side_effect=AssertionError("Unexpected CSV fallback"))
    monkeypatch.setattr(pd, "read_parquet", fetch_mock)
    monkeypatch.setattr(pd, "read_csv", csv_mock)

    std_ppg = ns["load_real_ppg_baselines"](2026, scoring_format="Standard")
    half_ppg = ns["load_real_ppg_baselines"](2026, scoring_format="Half-PPR")
    ppr_ppg = ns["load_real_ppg_baselines"](2026, scoring_format="Full-PPR")

    # Exactly one Parquet load across all three scoring formats
    assert fetch_mock.call_count == 1
    assert csv_mock.call_count == 0
    assert (
        std_ppg["Amon-Ra St. Brown"] < half_ppg["Amon-Ra St. Brown"] < ppr_ppg["Amon-Ra St. Brown"]
    )
    assert (
        std_ppg["Christian McCaffrey"]
        < half_ppg["Christian McCaffrey"]
        < ppr_ppg["Christian McCaffrey"]
    )
    st.cache_data.clear()


def test_all_32_bye_week_slots_in_weekly_predictions_weeks_5_to_14():
    """All 32 team-week bye slots in Weeks 5-14 of weekly_predictions.csv detect BYE and project 0.0."""
    ns = _load_app_fantasy_helpers()
    sched_df = pd.read_csv(WEEKLY_PREDICTIONS_PATH)
    all_teams = sorted(set(sched_df["home_team"]).union(set(sched_df["away_team"])))
    assert len(all_teams) == 32

    team_dict = {t: {"Def": 16} for t in all_teams}
    ppg_dict = {"Test Star": 18.5}

    detected_byes = 0
    for week in range(5, 15):
        wk_games = sched_df[sched_df["week"] == week]
        playing = set(wk_games["home_team"]).union(set(wk_games["away_team"]))
        for team in all_teams:
            info = ns["get_opponent_def_rank"](team, week, sched_df, team_dict)
            proj = ns["get_algorithmic_projection"](
                "Test Star", team, "WR", "Healthy", ppg_dict, week, sched_df, team_dict
            )
            if team not in playing:
                detected_byes += 1
                assert info["is_bye"] is True
                assert info["opponent"] == "BYE"
                assert proj == 0.0
            else:
                assert info["is_bye"] is False
                assert info["opponent"].startswith(("vs ", "@ "))
                assert proj > 0.0

    assert detected_byes == 32


def test_legacy_team_abbr_normalization_prevents_false_byes():
    """Legacy abbreviations like LA and WSH normalize via NFL_ABBR_MAP before schedule lookup."""
    sched_df = pd.DataFrame(
        [
            {"week": 11, "home_team": "WAS", "away_team": "PHI"},
            {"week": 10, "home_team": "LAR", "away_team": "SF"},
        ]
    )
    team_dict = {"PHI": {"Def": 8}, "SF": {"Def": 10}}

    wsh_info = fr.get_opponent_matchup_info("WSH", 11, sched_df, team_dict)
    assert wsh_info["is_bye"] is False
    assert wsh_info["opponent"] == "vs PHI"
    assert wsh_info["def_rank"] == 8.0

    la_info = fr.get_opponent_matchup_info("LA", 10, sched_df, team_dict)
    assert la_info["is_bye"] is False
    assert la_info["opponent"] == "vs SF"
    assert la_info["def_rank"] == 10.0


def test_empty_and_missing_week_schedule_fallback_behavior():
    """Falls back to weekly_predictions.csv when official_schedule is empty; missing week stays neutral."""
    fallback_df = pd.read_csv(WEEKLY_PREDICTIONS_PATH)
    team_dict = {"KC": {"Def": 5}, "CAR": {"Def": 28}}

    # Empty official_schedule falls back to weekly_predictions.csv (KC is on bye Week 5)
    kc_wk5 = fr.get_opponent_matchup_info(
        "KC", 5, pd.DataFrame(), team_dict, fallback_sched_df=fallback_df
    )
    assert kc_wk5["is_bye"] is True
    assert kc_wk5["opponent"] == "BYE"

    # Neither schedule contains Week 25 -> neutral 16.0 rank, NOT a bye
    kc_wk25 = fr.get_opponent_matchup_info(
        "KC", 25, pd.DataFrame(), team_dict, fallback_sched_df=fallback_df
    )
    assert kc_wk25["is_bye"] is False
    assert kc_wk25["def_rank"] == 16.0
    assert kc_wk25["opponent"] == "TBD"

    # Both schedules empty -> neutral 16.0 rank, NOT a bye
    kc_empty = fr.get_opponent_matchup_info(
        "KC", 5, pd.DataFrame(), team_dict, fallback_sched_df=pd.DataFrame()
    )
    assert kc_empty["is_bye"] is False
    assert kc_empty["def_rank"] == 16.0


def test_bye_week_starter_directives_and_bench_exclusion():
    """Active bye starter recommends highest-projected active bench player or active waiver target."""
    starters = pd.DataFrame(
        [
            {
                "Player": "Joe Burrow",
                "NFL_Team": "CIN",
                "Real_Pos": "QB",
                "Fantasy_Slot": "QB",
                "Health_Status": "Healthy",
                "Opponent": "BYE",
                "Is_Bye": True,
                "Matchup_Proj": 0.0,
            },
            {
                "Player": "CeeDee Lamb",
                "NFL_Team": "DAL",
                "Real_Pos": "WR",
                "Fantasy_Slot": "WR",
                "Health_Status": "Healthy",
                "Opponent": "BYE",
                "Is_Bye": True,
                "Matchup_Proj": 0.0,
            },
        ]
    )
    bench = pd.DataFrame(
        [
            # Bench WR on bye -> must NEVER be recommended
            {
                "Player": "Bye Bench WR",
                "NFL_Team": "ARI",
                "Real_Pos": "WR",
                "Fantasy_Slot": "BN",
                "Health_Status": "Healthy",
                "Opponent": "BYE",
                "Is_Bye": True,
                "Matchup_Proj": 0.0,
            },
            # Lower-projected active WR
            {
                "Player": "DeVonta Smith",
                "NFL_Team": "PHI",
                "Real_Pos": "WR",
                "Fantasy_Slot": "BN",
                "Health_Status": "Healthy",
                "Opponent": "vs NYG",
                "Is_Bye": False,
                "Matchup_Proj": 12.1,
            },
            # Higher-projected active WR -> should be picked for CeeDee Lamb
            {
                "Player": "Tee Higgins",
                "NFL_Team": "CIN",
                "Real_Pos": "WR",
                "Fantasy_Slot": "BN",
                "Health_Status": "Healthy",
                "Opponent": "@ BAL",
                "Is_Bye": False,
                "Matchup_Proj": 16.4,
            },
        ]
    )
    waiver_pool = {
        "QB": [
            {"Player": "Josh Allen", "NFL_Team": "BUF", "Position": "QB", "Status": "Healthy"},
            {"Player": "Lamar Jackson", "NFL_Team": "BAL", "Position": "QB", "Status": "Healthy"},
        ]
    }

    alerts = fr.evaluate_bye_week_starters(starters, bench, waiver_pool=waiver_pool)
    assert len(alerts) == 2

    qb_alert = next(a for a in alerts if a["Starter_Player"] == "Joe Burrow")
    assert qb_alert["Replacement"] is None
    assert any("Josh Allen" in target for target in qb_alert["Waiver_Targets"])

    wr_alert = next(a for a in alerts if a["Starter_Player"] == "CeeDee Lamb")
    assert wr_alert["Replacement"] is not None
    assert wr_alert["Replacement"]["Player"] == "Tee Higgins"
    assert wr_alert["Replacement"]["Matchup_Proj"] == pytest.approx(16.4)
