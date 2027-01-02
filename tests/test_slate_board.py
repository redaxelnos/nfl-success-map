"""Unit tests for the Weekly Slate & Spread Edge Board."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from slate_board import (
    DISPLAY_COLUMNS,
    build_weekly_slate_df,
    compute_slate_summary,
    filter_weekly_slate,
    format_team_spread,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_CSV = REPO_ROOT / "weekly_predictions.csv"


@pytest.fixture(scope="module")
def real_predictions_df() -> pd.DataFrame:
    return pd.read_csv(PREDICTIONS_CSV)


def test_format_team_spread_handles_favorite_underdog_pickem_and_missing():
    assert format_team_spread("KC", -2.5) == "KC -2.5"
    assert format_team_spread("CAR", 3.0) == "CAR +3.0"
    assert format_team_spread("BUF", 0.0) == "BUF PK"
    assert format_team_spread("BUF", -0.04) == "BUF PK"
    assert format_team_spread("KC", None) == "N/A"
    assert format_team_spread("KC", np.nan) == "N/A"


def _latest_season_predictions(df: pd.DataFrame, season: int = 2026) -> pd.DataFrame:
    season_df = df[pd.to_numeric(df["season"], errors="coerce") == season].copy()
    if "game_id" in season_df.columns:
        season_df = season_df.drop_duplicates(subset=["game_id"], keep="last")
    return season_df.reset_index(drop=True)


def test_week_1_matches_predictions_and_sidebar_spread_edge_math(real_predictions_df):
    slate = build_weekly_slate_df(real_predictions_df, official_schedule=None, season=2026)
    w1 = filter_weekly_slate(slate, week=1)
    expected_w1 = _latest_season_predictions(real_predictions_df, season=2026)
    expected_w1 = expected_w1[expected_w1["week"] == 1].set_index("game_id")

    assert len(w1) == len(expected_w1) == 16
    assert list(w1[DISPLAY_COLUMNS].columns) == DISPLAY_COLUMNS

    # Sorted descending by absolute spread edge
    edges = w1["Spread Edge (pts)"].tolist()
    assert edges == sorted(edges, reverse=True)

    # Every Week 1 row matches the positive-home-favorite convention in weekly_predictions.csv
    for _, row in w1.iterrows():
        src = expected_w1.loc[row["game_id"]]
        home_abbr = row["home_team"]
        away_abbr = row["away_team"]
        expected_market = format_team_spread(home_abbr, -float(src["market_margin"]))
        expected_model = format_team_spread(home_abbr, -float(src["model_margin"]))
        expected_signed_edge = float(src["model_margin"]) - float(src["market_margin"])
        expected_abs_edge = round(abs(expected_signed_edge), 1)
        if expected_abs_edge == 0.0:
            expected_side = "Even"
        elif expected_signed_edge > 0:
            expected_side = home_abbr
        else:
            expected_side = away_abbr

        assert row["Market Spread"] == expected_market
        assert row["Model Spread"] == expected_model
        assert row["Spread Edge (pts)"] == pytest.approx(expected_abs_edge, abs=0.05)
        assert row["Spread Edge (pts)"] == pytest.approx(
            round(abs(float(src["home_edge"])), 1), abs=0.05
        )
        assert row["Recommended Side"] == expected_side
        assert row["Home Win %"] == pytest.approx(round(float(src["home_win_prob"]) * 100.0, 1))
        assert row["Away Win %"] == pytest.approx(round(float(src["away_win_prob"]) * 100.0, 1))
        assert row["Line Status"] == "Published"

    # Top row: DEN @ KC (home favorite KC -2.5 market, KC -5.3 model, 2.8 pts edge, KC recommended)
    top = w1.iloc[0]
    assert top["Matchup"] == "DEN @ KC"
    assert top["Market Spread"] == "KC -2.5"
    assert top["Model Spread"] == "KC -5.3"
    assert top["Spread Edge (pts)"] == pytest.approx(2.8, abs=0.05)
    assert top["Recommended Side"] == "KC"
    assert top["Line Status"] == "Published"

    # Underdog home team case: CHI @ CAR (CAR +3.0 market, CAR +2.0 model -> CAR recommended)
    chi_car = w1[w1["Matchup"] == "CHI @ CAR"].iloc[0]
    assert chi_car["Market Spread"] == "CAR +3.0"
    assert chi_car["Model Spread"] == "CAR +2.0"
    assert chi_car["Spread Edge (pts)"] == pytest.approx(1.0, abs=0.05)
    assert chi_car["Recommended Side"] == "CAR"
    assert chi_car["select_team_abbr"] == "CAR"

    # Market favors home more than model: ARI @ LAC (LAC -8.5 market, LAC -6.3 model -> ARI recommended)
    ari_lac = w1[w1["Matchup"] == "ARI @ LAC"].iloc[0]
    assert ari_lac["Market Spread"] == "LAC -8.5"
    assert ari_lac["Model Spread"] == "LAC -6.3"
    assert ari_lac["Spread Edge (pts)"] == pytest.approx(2.2, abs=0.05)
    assert ari_lac["Recommended Side"] == "ARI"
    assert ari_lac["select_team_abbr"] == "ARI"


def test_unpublished_weeks_show_na_and_no_false_edges(real_predictions_df):
    slate = build_weekly_slate_df(real_predictions_df, official_schedule=None, season=2026)

    # Week 18 has unpublished lines in weekly_predictions.csv
    w18 = filter_weekly_slate(slate, week=18)
    assert len(w18) == 16
    assert (w18["Line Status"] == "Unpublished").all()
    assert (w18["Market Spread"] == "N/A").all()
    assert w18["Spread Edge (pts)"].isna().all()
    assert (w18["Recommended Side"] == "N/A").all()
    # Model Spread is still populated
    assert (w18["Model Spread"] != "N/A").all()

    summary = compute_slate_summary(w18)
    assert summary == {"total_games": 16, "published_lines": 0, "actionable_edges": 0}

    # Every row lacking a market_margin across the full season must be Unpublished with no false edge
    latest_season = _latest_season_predictions(real_predictions_df, season=2026)
    missing_ids = set(latest_season.loc[latest_season["market_margin"].isna(), "game_id"])
    assert len(missing_ids) >= 16
    unpub_rows = slate[slate["game_id"].isin(missing_ids)]
    assert (unpub_rows["Line Status"] == "Unpublished").all()
    assert (unpub_rows["Market Spread"] == "N/A").all()
    assert unpub_rows["Spread Edge (pts)"].isna().all()
    assert (unpub_rows["Recommended Side"] == "N/A").all()


def test_backfills_missing_market_margin_from_official_schedule_and_sorts_unpublished_last():
    preds = pd.DataFrame(
        [
            {
                "game_id": "2026_17_BAL_CIN",
                "season": 2026,
                "week": 17,
                "home_team": "CIN",
                "away_team": "BAL",
                "home_win_prob": 0.60,
                "away_win_prob": 0.40,
                "model_margin": 6.0,
                "market_margin": np.nan,
            },
            {
                "game_id": "2026_17_NO_ATL",
                "season": 2026,
                "week": 17,
                "home_team": "ATL",
                "away_team": "NO",
                "home_win_prob": 0.74,
                "away_win_prob": 0.26,
                "model_margin": 9.5,
                "market_margin": np.nan,
            },
            {
                "game_id": "2026_17_LA_TB",
                "season": 2026,
                "week": 17,
                "home_team": "TB",
                "away_team": "LA",
                "home_win_prob": 0.55,
                "away_win_prob": 0.45,
                "model_margin": 2.0,
                "market_margin": np.nan,
            },
        ]
    )
    # official_schedule has spread_line for 2 of the 3 games (one with small edge, one with big edge)
    sched = pd.DataFrame(
        [
            {
                "game_id": "2026_17_BAL_CIN",
                "week": 17,
                "home_team": "CIN",
                "away_team": "BAL",
                "spread_line": 2.5,
            },
            {
                "game_id": "2026_17_NO_ATL",
                "week": 17,
                "home_team": "ATL",
                "away_team": "NO",
                "spread_line": np.nan,
            },
            {
                "game_id": "2026_17_LA_TB",
                "week": 17,
                "home_team": "TB",
                "away_team": "LA",
                "spread_line": 0.0,
            },
        ]
    )

    slate = build_weekly_slate_df(preds, official_schedule=sched, season=2026)
    w17 = filter_weekly_slate(slate, week=17)

    # Published games sort above Unpublished even though ATL has a 9.5 model_margin
    assert w17["Matchup"].tolist() == ["BAL @ CIN", "LAR @ TB", "NO @ ATL"]
    assert w17["Line Status"].tolist() == ["Published", "Published", "Unpublished"]

    # BAL @ CIN: spread_line +2.5 -> CIN -2.5, model +6.0 -> CIN -6.0, edge = 3.5 pts, CIN
    assert w17.iloc[0]["Market Spread"] == "CIN -2.5"
    assert w17.iloc[0]["Model Spread"] == "CIN -6.0"
    assert w17.iloc[0]["Spread Edge (pts)"] == pytest.approx(3.5)
    assert w17.iloc[0]["Recommended Side"] == "CIN"

    # LAR @ TB: spread_line 0.0 -> TB PK (still Published!), edge = 2.0 pts
    assert w17.iloc[1]["Market Spread"] == "TB PK"
    assert w17.iloc[1]["Spread Edge (pts)"] == pytest.approx(2.0)
    assert w17.iloc[1]["Line Status"] == "Published"

    # NO @ ATL: unpublished -> N/A, NaN edge, no false 9.5 edge
    assert w17.iloc[2]["Market Spread"] == "N/A"
    assert pd.isna(w17.iloc[2]["Spread Edge (pts)"])
    assert w17.iloc[2]["Recommended Side"] == "N/A"


def test_filters_and_summary_counts_update_immediately(real_predictions_df):
    slate = build_weekly_slate_df(real_predictions_df, official_schedule=None, season=2026)
    latest_season = _latest_season_predictions(real_predictions_df, season=2026)
    team_names = {
        "KC": "Kansas City Chiefs",
        "DEN": "Denver Broncos",
        "JAX": "Jacksonville Jaguars",
    }

    w1_src = latest_season[latest_season["week"] == 1].copy()
    w1_abs_edges = (w1_src["model_margin"] - w1_src["market_margin"]).abs().round(1)
    expected_w1_ge2 = int((w1_abs_edges >= 2.0).sum())
    expected_w1_ge3 = int((w1_abs_edges >= 3.0).sum())

    # Week 1: all 16 games, 16 published, actionable count derived from CSV
    w1_all = filter_weekly_slate(slate, week=1)
    assert compute_slate_summary(w1_all) == {
        "total_games": len(w1_src),
        "published_lines": int(w1_src["market_margin"].notna().sum()),
        "actionable_edges": expected_w1_ge2,
    }

    # Filter >= 2.0 pts
    w1_edge2 = filter_weekly_slate(slate, week=1, min_edge_label=">= 2.0 pts")
    assert len(w1_edge2) == expected_w1_ge2
    assert (w1_edge2["Spread Edge (pts)"] >= 2.0).all()
    assert compute_slate_summary(w1_edge2) == {
        "total_games": expected_w1_ge2,
        "published_lines": expected_w1_ge2,
        "actionable_edges": expected_w1_ge2,
    }

    # Filter >= 3.0 pts (Week 1 derived from CSV; Week 2 includes MIA @ SF)
    w1_edge3 = filter_weekly_slate(slate, week=1, min_edge_label=">= 3.0 pts")
    assert len(w1_edge3) == expected_w1_ge3
    if expected_w1_ge3:
        assert (w1_edge3["Spread Edge (pts)"] >= 3.0).all()

    w2_edge3 = filter_weekly_slate(slate, week=2, min_edge_label=">= 3.0 pts")
    assert w2_edge3["Matchup"].tolist() == ["MIA @ SF"]

    # Team search by full name and abbreviation
    w1_chiefs = filter_weekly_slate(slate, week=1, team_query="chiefs", team_name_map=team_names)
    assert w1_chiefs["Matchup"].tolist() == ["DEN @ KC"]

    w1_den = filter_weekly_slate(slate, week=1, team_query="DEN", team_name_map=team_names)
    assert w1_den["Matchup"].tolist() == ["DEN @ KC"]

    # Week 13 summary matches current CSV
    w13_src = latest_season[latest_season["week"] == 13]
    expected_w13_pub = int(w13_src["market_margin"].notna().sum())
    w13_all = filter_weekly_slate(slate, week=13)
    w13_pub = filter_weekly_slate(slate, week=13, hide_unpublished=True)
    assert len(w13_all) == len(w13_src)
    assert len(w13_pub) == expected_w13_pub
    assert compute_slate_summary(w13_pub)["published_lines"] == expected_w13_pub
    assert compute_slate_summary(w13_pub)["total_games"] == expected_w13_pub

    # Hide unpublished lines on a mixed published/unpublished week
    mixed_preds = pd.DataFrame(
        [
            {
                "game_id": "2026_15_DEN_KC",
                "season": 2026,
                "week": 15,
                "home_team": "KC",
                "away_team": "DEN",
                "home_win_prob": 0.65,
                "away_win_prob": 0.35,
                "model_margin": 5.5,
                "market_margin": 2.5,
            },
            {
                "game_id": "2026_15_NO_ATL",
                "season": 2026,
                "week": 15,
                "home_team": "ATL",
                "away_team": "NO",
                "home_win_prob": 0.55,
                "away_win_prob": 0.45,
                "model_margin": 2.0,
                "market_margin": np.nan,
            },
        ]
    )
    mixed_slate = build_weekly_slate_df(mixed_preds, official_schedule=None, season=2026)
    mixed_pub = filter_weekly_slate(mixed_slate, week=15, hide_unpublished=True)
    assert mixed_pub["Matchup"].tolist() == ["DEN @ KC"]
    assert compute_slate_summary(mixed_pub) == {
        "total_games": 1,
        "published_lines": 1,
        "actionable_edges": 1,
    }

    # Hide unpublished lines on Week 18 -> 0 rows
    w18_pub = filter_weekly_slate(slate, week=18, hide_unpublished=True)
    assert w18_pub.empty
    assert compute_slate_summary(w18_pub) == {
        "total_games": 0,
        "published_lines": 0,
        "actionable_edges": 0,
    }


def test_full_season_parity_with_predictions_and_sidebar_math(real_predictions_df):
    slate = build_weekly_slate_df(real_predictions_df, official_schedule=None, season=2026)

    # Concrete Week 17 acceptance checks (locked completed game + live upcoming line parity)
    bal_cin = slate[slate["game_id"] == "2026_17_BAL_CIN"].iloc[0]
    assert bal_cin["Market Spread"] == "CIN -10.5"
    assert bal_cin["Model Spread"] == "CIN -11.8"
    assert bal_cin["Spread Edge (pts)"] == pytest.approx(1.3, abs=0.05)
    assert bal_cin["Recommended Side"] == "CIN"

    latest_preds = _latest_season_predictions(real_predictions_df, season=2026)
    ind_cle_src = latest_preds[latest_preds["game_id"] == "2026_17_IND_CLE"].iloc[0]
    ind_cle = slate[slate["game_id"] == "2026_17_IND_CLE"].iloc[0]
    assert ind_cle["Market Spread"] == format_team_spread(
        "CLE", -float(ind_cle_src["market_margin"])
    )
    assert ind_cle["Model Spread"] == format_team_spread("CLE", -float(ind_cle_src["model_margin"]))
    assert ind_cle["Spread Edge (pts)"] == pytest.approx(
        round(abs(float(ind_cle_src["home_edge"])), 1), abs=0.05
    )

    # Full-season parity against weekly_predictions.csv home_edge and app.py sidebar formula
    published_preds = latest_preds[latest_preds["market_margin"].notna()].copy()
    assert len(published_preds) == 256

    published_slate = slate[slate["Line Status"] == "Published"].copy()
    assert len(published_slate) == 256
    expected_actionable = int(
        (
            published_preds["home_edge"].notna()
            & (published_preds["home_edge"].abs().round(1) >= 2.0)
        ).sum()
    )
    assert compute_slate_summary(published_slate)["actionable_edges"] == expected_actionable

    merged = published_slate.merge(
        published_preds[["game_id", "model_margin", "market_margin", "home_edge"]],
        on="game_id",
        how="inner",
        validate="one_to_one",
    )
    assert len(merged) == 256

    for _, row in merged.iterrows():
        # Match weekly_predictions.csv home_edge within 0.05 pts after rounding
        assert abs(row["Spread Edge (pts)"] - abs(float(row["home_edge"]))) <= 0.05 + 1e-9

        # Match app.py sidebar spread formula (home-team perspective)
        team_model_margin = float(row["model_margin"])
        team_market_margin = float(row["market_margin"])
        team_edge = team_model_margin - team_market_margin
        team_market_spread = -team_market_margin
        team_model_spread = -team_model_margin

        assert row["Market Spread"] == format_team_spread(row["home_team"], team_market_spread)
        assert row["Model Spread"] == format_team_spread(row["home_team"], team_model_spread)
        assert row["Spread Edge (pts)"] == pytest.approx(round(abs(team_edge), 1), abs=1e-9)

        expected_side = (
            "Even"
            if round(abs(team_edge), 1) == 0.0
            else (row["home_team"] if team_edge > 0 else row["away_team"])
        )
        assert row["Recommended Side"] == expected_side


def test_csv_market_margin_matches_official_schedule_spread_line_convention():
    """CSV market_margin and official_schedule spread_line must yield identical slate rows."""
    base_games = [
        {
            "game_id": "2026_01_DEN_KC",
            "season": 2026,
            "week": 1,
            "home_team": "KC",
            "away_team": "DEN",
            "home_win_prob": 0.65,
            "away_win_prob": 0.35,
            "model_margin": 5.5,
            "line": 2.5,  # home favorite -> KC -2.5, edge +3.0 -> KC
        },
        {
            "game_id": "2026_01_CHI_CAR",
            "season": 2026,
            "week": 1,
            "home_team": "CAR",
            "away_team": "CHI",
            "home_win_prob": 0.44,
            "away_win_prob": 0.56,
            "model_margin": -2.0,
            "line": -3.0,  # home underdog -> CAR +3.0, edge +1.0 -> CAR
        },
        {
            "game_id": "2026_01_LA_TB",
            "season": 2026,
            "week": 1,
            "home_team": "TB",
            "away_team": "LA",
            "home_win_prob": 0.55,
            "away_win_prob": 0.45,
            "model_margin": 2.0,
            "line": 0.0,  # pick'em -> TB PK, edge +2.0 -> TB
        },
        {
            "game_id": "2026_01_NO_ATL",
            "season": 2026,
            "week": 1,
            "home_team": "ATL",
            "away_team": "NO",
            "home_win_prob": 0.70,
            "away_win_prob": 0.30,
            "model_margin": 7.0,
            "line": np.nan,  # unpublished -> N/A, NaN edge, sorted last
        },
    ]

    csv_preds = pd.DataFrame(
        [
            {**{k: v for k, v in g.items() if k != "line"}, "market_margin": g["line"]}
            for g in base_games
        ]
    )
    sched_preds = pd.DataFrame(
        [
            {**{k: v for k, v in g.items() if k != "line"}, "market_margin": np.nan}
            for g in base_games
        ]
    )
    official_sched = pd.DataFrame(
        [
            {
                "game_id": g["game_id"],
                "week": g["week"],
                "home_team": g["home_team"],
                "away_team": g["away_team"],
                "spread_line": g["line"],
            }
            for g in base_games
        ]
    )

    slate_from_csv = build_weekly_slate_df(csv_preds, official_schedule=None, season=2026)
    slate_from_sched = build_weekly_slate_df(
        sched_preds, official_schedule=official_sched, season=2026
    )

    pd.testing.assert_frame_equal(slate_from_csv, slate_from_sched)
    assert slate_from_csv["Matchup"].tolist() == [
        "DEN @ KC",
        "LAR @ TB",
        "CHI @ CAR",
        "NO @ ATL",
    ]
    assert slate_from_csv["Market Spread"].tolist() == ["KC -2.5", "TB PK", "CAR +3.0", "N/A"]
    assert slate_from_csv["Recommended Side"].tolist() == ["KC", "TB", "CAR", "N/A"]
    assert slate_from_csv["Line Status"].tolist() == [
        "Published",
        "Published",
        "Published",
        "Unpublished",
    ]
