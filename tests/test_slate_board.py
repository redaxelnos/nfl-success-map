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


def test_week_1_matches_predictions_and_sidebar_spread_edge_math(real_predictions_df):
    slate = build_weekly_slate_df(real_predictions_df, official_schedule=None, season=2026)
    w1 = filter_weekly_slate(slate, week=1)

    assert len(w1) == 16
    assert list(w1[DISPLAY_COLUMNS].columns) == DISPLAY_COLUMNS

    # Sorted descending by absolute spread edge
    edges = w1["Spread Edge (pts)"].tolist()
    assert edges == sorted(edges, reverse=True)

    # Top row: DEN @ KC (KC -2.5 market, KC -5.3 model, 2.8 pts edge, KC recommended)
    top = w1.iloc[0]
    assert top["Matchup"] == "DEN @ KC"
    assert top["Market Spread"] == "KC -2.5"
    assert top["Model Spread"] == "KC -5.3"
    assert top["Spread Edge (pts)"] == pytest.approx(2.8, abs=0.05)
    assert top["Recommended Side"] == "KC"
    assert top["Home Win %"] == pytest.approx(64.8, abs=0.1)
    assert top["Away Win %"] == pytest.approx(35.2, abs=0.1)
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
    latest_season_df = real_predictions_df[real_predictions_df["season"] == 2026].drop_duplicates(
        subset=["game_id"], keep="last"
    )
    missing_ids = set(latest_season_df.loc[latest_season_df["market_margin"].isna(), "game_id"])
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
    team_names = {
        "KC": "Kansas City Chiefs",
        "DEN": "Denver Broncos",
        "JAX": "Jacksonville Jaguars",
    }

    # Week 1: all 16 games, 16 published, 4 actionable (>= 2.0 pts)
    w1_all = filter_weekly_slate(slate, week=1)
    assert compute_slate_summary(w1_all) == {
        "total_games": 16,
        "published_lines": 16,
        "actionable_edges": 4,
    }

    # Filter >= 2.0 pts
    w1_edge2 = filter_weekly_slate(slate, week=1, min_edge_label=">= 2.0 pts")
    assert len(w1_edge2) == 4
    assert (w1_edge2["Spread Edge (pts)"] >= 2.0).all()
    assert compute_slate_summary(w1_edge2) == {
        "total_games": 4,
        "published_lines": 4,
        "actionable_edges": 4,
    }

    # Filter >= 3.0 pts (0 games in Week 1; 1 game in Week 2: MIA @ SF)
    w1_edge3 = filter_weekly_slate(slate, week=1, min_edge_label=">= 3.0 pts")
    assert w1_edge3.empty

    w2_edge3 = filter_weekly_slate(slate, week=2, min_edge_label=">= 3.0 pts")
    assert w2_edge3["Matchup"].tolist() == ["MIA @ SF"]

    # Team search by full name and abbreviation
    w1_chiefs = filter_weekly_slate(slate, week=1, team_query="chiefs", team_name_map=team_names)
    assert w1_chiefs["Matchup"].tolist() == ["DEN @ KC"]

    w1_den = filter_weekly_slate(slate, week=1, team_query="DEN", team_name_map=team_names)
    assert w1_den["Matchup"].tolist() == ["DEN @ KC"]

    # Hide unpublished lines on Week 13 (all 14 games published in current CSV)
    w13_all = filter_weekly_slate(slate, week=13)
    w13_pub = filter_weekly_slate(slate, week=13, hide_unpublished=True)
    assert len(w13_all) == 14
    assert len(w13_pub) == 14
    assert compute_slate_summary(w13_pub)["published_lines"] == 14
    assert compute_slate_summary(w13_pub)["total_games"] == 14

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

    # Concrete Week 17 acceptance checks
    bal_cin = slate[slate["game_id"] == "2026_17_BAL_CIN"].iloc[0]
    assert bal_cin["Market Spread"] == "CIN -10.5"
    assert bal_cin["Model Spread"] == "CIN -11.8"
    assert bal_cin["Spread Edge (pts)"] == pytest.approx(1.3, abs=0.05)
    assert bal_cin["Recommended Side"] == "CIN"

    ind_cle = slate[slate["game_id"] == "2026_17_IND_CLE"].iloc[0]
    assert ind_cle["Market Spread"] == "CLE -4.5"
    assert ind_cle["Model Spread"] == "CLE -4.0"
    assert ind_cle["Spread Edge (pts)"] == pytest.approx(0.5, abs=0.05)
    assert ind_cle["Recommended Side"] == "IND"

    # Full-season parity against weekly_predictions.csv home_edge and app.py sidebar formula
    latest_preds = real_predictions_df[real_predictions_df["season"] == 2026].drop_duplicates(
        subset=["game_id"], keep="last"
    )
    published_preds = latest_preds[latest_preds["market_margin"].notna()].copy()
    assert len(published_preds) == 256

    published_slate = slate[slate["Line Status"] == "Published"].copy()
    assert len(published_slate) == 256
    assert compute_slate_summary(published_slate)["actionable_edges"] == 54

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
