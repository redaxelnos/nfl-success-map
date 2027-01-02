"""Unit tests for the runtime ATS and edge-tier audit module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ats_audit import (
    MIN_EDGE_THRESHOLDS,
    SMALL_SAMPLE_THRESHOLD,
    WIN_PROFIT_UNITS_AT_110,
    build_edge_tier_table,
    build_weekly_ats_trend,
    deduplicate_predictions,
    format_slate_ats_badge,
    grade_predictions_ats,
    normalize_home_market_margin,
    summarize_ats_performance,
    summarize_team_ats,
)
from slate_board import build_weekly_slate_df

REPO_ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_CSV = REPO_ROOT / "weekly_predictions.csv"


@pytest.fixture(scope="module")
def real_predictions_df() -> pd.DataFrame:
    return pd.read_csv(PREDICTIONS_CSV)


def test_grades_covers_losses_pushes_zero_edge_and_missing_lines():
    df = pd.DataFrame(
        [
            # Home pick Cover: model +6.0 vs market +3.0 (edge +3.0, pick HOME KC), result +7.0 > 3.0 -> Cover
            {
                "game_id": "2026_01_DEN_KC",
                "season": 2026,
                "week": 1,
                "home_team": "KC",
                "away_team": "DEN",
                "model_margin": 6.0,
                "market_margin": 3.0,
                "result": 7.0,
            },
            # Away pick Cover: model +1.0 vs market +3.5 (edge -2.5, pick AWAY BAL), result +2.0 < 3.5 -> Cover
            {
                "game_id": "2026_01_BAL_CIN",
                "season": 2026,
                "week": 1,
                "home_team": "CIN",
                "away_team": "BAL",
                "model_margin": 1.0,
                "market_margin": 3.5,
                "result": 2.0,
            },
            # Home pick Loss: model +5.0 vs market +2.5 (edge +2.5, pick HOME BUF), result +1.0 < 2.5 -> Loss
            {
                "game_id": "2026_01_MIA_BUF",
                "season": 2026,
                "week": 1,
                "home_team": "BUF",
                "away_team": "MIA",
                "model_margin": 5.0,
                "market_margin": 2.5,
                "result": 1.0,
            },
            # Away pick Loss: model -4.0 vs market -2.0 (edge -2.0, pick AWAY CHI), result +3.0 > -2.0 -> Loss
            {
                "game_id": "2026_01_CHI_CAR",
                "season": 2026,
                "week": 1,
                "home_team": "CAR",
                "away_team": "CHI",
                "model_margin": -4.0,
                "market_margin": -2.0,
                "result": 3.0,
            },
            # Exact spread tie -> Push (excluded from ATS win % and ROI denominator)
            {
                "game_id": "2026_01_NE_SEA",
                "season": 2026,
                "week": 1,
                "home_team": "SEA",
                "away_team": "NE",
                "model_margin": 5.0,
                "market_margin": 3.0,
                "result": 3.0,
            },
            # Zero-edge game (model_margin == market_margin) -> Even, N/A, excluded from ATS
            {
                "game_id": "2026_01_NYJ_TEN",
                "season": 2026,
                "week": 1,
                "home_team": "TEN",
                "away_team": "NYJ",
                "model_margin": 2.5,
                "market_margin": 2.5,
                "result": 10.0,
            },
            # Missing market line -> N/A
            {
                "game_id": "2026_01_NO_ATL",
                "season": 2026,
                "week": 1,
                "home_team": "ATL",
                "away_team": "NO",
                "model_margin": 4.0,
                "market_margin": np.nan,
                "result": 14.0,
            },
            # Missing result (upcoming game) -> N/A
            {
                "game_id": "2026_02_SF_LA",
                "season": 2026,
                "week": 2,
                "home_team": "LA",
                "away_team": "SF",
                "model_margin": 4.5,
                "market_margin": 2.0,
                "result": np.nan,
            },
        ]
    )

    graded = grade_predictions_ats(df, season=2026)
    by_id = graded.set_index("game_id")

    assert by_id.loc["2026_01_DEN_KC", "ats_pick_team"] == "KC"
    assert by_id.loc["2026_01_DEN_KC", "ats_result"] == "Cover"
    assert by_id.loc["2026_01_DEN_KC", "ats_profit_units"] == pytest.approx(WIN_PROFIT_UNITS_AT_110)

    assert by_id.loc["2026_01_BAL_CIN", "ats_pick_team"] == "BAL"
    assert by_id.loc["2026_01_BAL_CIN", "ats_result"] == "Cover"

    assert by_id.loc["2026_01_MIA_BUF", "ats_pick_team"] == "BUF"
    assert by_id.loc["2026_01_MIA_BUF", "ats_result"] == "Loss"
    assert by_id.loc["2026_01_MIA_BUF", "ats_profit_units"] == pytest.approx(-1.0)

    assert by_id.loc["2026_01_CHI_CAR", "ats_pick_team"] == "CHI"
    assert by_id.loc["2026_01_CHI_CAR", "ats_result"] == "Loss"

    assert by_id.loc["2026_01_NE_SEA", "ats_pick_team"] == "SEA"
    assert by_id.loc["2026_01_NE_SEA", "ats_result"] == "Push"
    assert by_id.loc["2026_01_NE_SEA", "ats_profit_units"] == 0.0

    assert by_id.loc["2026_01_NYJ_TEN", "ats_pick_team"] == "Even"
    assert by_id.loc["2026_01_NYJ_TEN", "ats_result"] == "N/A"
    assert by_id.loc["2026_01_NYJ_TEN", "ats_profit_units"] == 0.0

    assert by_id.loc["2026_01_NO_ATL", "ats_pick_team"] == "N/A"
    assert by_id.loc["2026_01_NO_ATL", "ats_result"] == "N/A"

    # Team abbreviation normalization LA -> LAR on upcoming game
    assert by_id.loc["2026_02_SF_LA", "home_team"] == "LAR"
    assert by_id.loc["2026_02_SF_LA", "ats_pick_team"] == "LAR"
    assert by_id.loc["2026_02_SF_LA", "ats_result"] == "N/A"

    summary = summarize_ats_performance(graded)
    assert summary["wins"] == 2
    assert summary["losses"] == 2
    assert summary["pushes"] == 1
    assert summary["graded_games"] == 5
    assert summary["decided_games"] == 4
    assert summary["record"] == "2-2-1"
    assert summary["ats_win_pct"] == pytest.approx(50.0)
    expected_roi = ((2 * WIN_PROFIT_UNITS_AT_110 - 2) / 4) * 100.0
    assert summary["roi_pct"] == pytest.approx(expected_roi)
    assert summary["is_small_sample"] is True
    assert "Small sample" in str(summary["sample_note"])


def test_empty_and_unpublished_inputs_return_safe_empty_summaries():
    empty_graded = grade_predictions_ats(pd.DataFrame())
    assert empty_graded.empty
    empty_summary = summarize_ats_performance(empty_graded)
    assert empty_summary["graded_games"] == 0
    assert empty_summary["decided_games"] == 0
    assert empty_summary["ats_win_pct"] is None
    assert empty_summary["roi_pct"] is None
    assert empty_summary["model_mae"] is None
    assert empty_summary["market_mae"] is None
    assert format_slate_ats_badge(empty_summary) == "Season >= 2.0 pts ATS: N/A (0 graded)"
    assert build_weekly_ats_trend(empty_graded).empty

    # Games with missing market lines only -> 0 graded games
    unpub = pd.DataFrame(
        [
            {
                "game_id": "2026_18_A_B",
                "season": 2026,
                "week": 18,
                "home_team": "B",
                "away_team": "A",
                "model_margin": 3.5,
                "market_margin": np.nan,
                "result": 7.0,
            }
        ]
    )
    unpub_graded = grade_predictions_ats(unpub, season=2026)
    unpub_summary = summarize_ats_performance(unpub_graded)
    assert unpub_summary["graded_games"] == 0
    assert unpub_summary["ats_win_pct"] is None


def test_real_2026_weekly_predictions_matches_verified_ats_and_mae_benchmarks(
    real_predictions_df,
):
    graded = grade_predictions_ats(real_predictions_df, official_schedule=None, season=2026)

    # Full-season graded count advances as Week 17+ games complete
    live_overall = summarize_ats_performance(graded, min_edge=0.0)
    assert live_overall["games"] >= 240
    assert (
        live_overall["wins"] + live_overall["losses"] + live_overall["pushes"]
        == live_overall["games"]
    )

    # Immutable Weeks 1-16 ledger must continue matching the verified ATS & MAE benchmarks
    graded_w16 = graded[graded["week"] <= 16]
    overall = summarize_ats_performance(graded_w16, min_edge=0.0)
    assert overall["games"] == 240
    assert overall["wins"] == 119
    assert overall["losses"] == 112
    assert overall["pushes"] == 9
    assert overall["record"] == "119-112-9"
    assert overall["ats_win_pct"] == pytest.approx(51.5, abs=0.1)
    assert overall["roi_pct"] == pytest.approx(-1.7, abs=0.1)
    assert overall["model_mae"] == pytest.approx(9.221, abs=0.001)
    assert overall["market_mae"] == pytest.approx(9.231, abs=0.001)
    assert overall["mae_delta"] < 0
    assert overall["is_small_sample"] is False

    tier_df = build_edge_tier_table(graded_w16)
    assert list(tier_df["Edge Tier"]) == list(MIN_EDGE_THRESHOLDS.keys())
    by_tier = tier_df.set_index("Edge Tier")

    assert by_tier.loc["All", "Record (W-L-P)"] == "119-112-9"
    assert by_tier.loc["All", "ATS Win %"] == "51.5%"
    assert by_tier.loc["All", "Flat ROI (-110)"] == "-1.7%"

    assert by_tier.loc[">= 1.5 pts", "Record (W-L-P)"] == "41-30-5"
    assert by_tier.loc[">= 1.5 pts", "ATS Win %"] == "57.7%"
    assert by_tier.loc[">= 1.5 pts", "Flat ROI (-110)"] == "+10.2%"

    assert by_tier.loc[">= 2.0 pts", "Record (W-L-P)"] == "33-15-0"
    assert by_tier.loc[">= 2.0 pts", "ATS Win %"] == "68.8%"
    assert by_tier.loc[">= 2.0 pts", "Flat ROI (-110)"] == "+31.2%"

    assert by_tier.loc[">= 3.0 pts", "Record (W-L-P)"] == "12-4-0"
    assert by_tier.loc[">= 3.0 pts", "ATS Win %"] == "75.0%"
    assert by_tier.loc[">= 3.0 pts", "Flat ROI (-110)"] == "+43.2%"
    assert int(by_tier.loc[">= 3.0 pts", "decided_games"]) < SMALL_SAMPLE_THRESHOLD
    assert "Small sample" in str(by_tier.loc[">= 3.0 pts", "Sample Note"])

    badge = format_slate_ats_badge(summarize_ats_performance(graded_w16, min_edge=2.0))
    assert badge == "Season >= 2.0 pts ATS: 33-15 (68.8%, +31.2% ROI)"


def test_sign_convention_parity_between_ats_audit_and_slate_board(real_predictions_df):
    graded = grade_predictions_ats(real_predictions_df, official_schedule=None, season=2026)
    slate = build_weekly_slate_df(real_predictions_df, official_schedule=None, season=2026)

    assert len(graded) == len(slate) == 272
    merged = slate.merge(
        graded[
            [
                "game_id",
                "home_market_margin",
                "signed_home_edge",
                "abs_edge",
                "ats_pick_team",
            ]
        ],
        on="game_id",
        how="inner",
    )
    assert len(merged) == 272

    published = merged[merged["Line Status"] == "Published"]
    assert len(published) == 256

    # Verify normalized market_margin matches home_edge == model_margin - market_margin
    dedup = deduplicate_predictions(real_predictions_df)
    dedup_2026 = dedup[(dedup["season"] == 2026) & dedup["market_margin"].notna()]
    norm_mkt = normalize_home_market_margin(dedup_2026)
    assert np.allclose(
        dedup_2026["home_edge"].to_numpy(),
        (dedup_2026["model_margin"] - norm_mkt).to_numpy(),
        atol=1e-6,
    )

    # Every published game with rounded edge > 0 must have identical recommended side & edge magnitude
    non_even = published[published["Recommended Side"] != "Even"]
    assert (non_even["Recommended Side"] == non_even["ats_pick_team"]).all()
    assert np.allclose(
        published["Spread Edge (pts)"].to_numpy(),
        published["abs_edge"].round(1).to_numpy(),
        atol=1e-6,
    )


def test_weekly_ats_trend_and_team_summary(real_predictions_df):
    graded = grade_predictions_ats(real_predictions_df, official_schedule=None, season=2026)
    overall = summarize_ats_performance(graded, min_edge=0.0)
    trend = build_weekly_ats_trend(graded)

    assert len(trend) >= 16
    assert list(trend.index[:3]) == ["Wk 01", "Wk 02", "Wk 03"]
    assert trend["Wins"].sum() == overall["wins"]
    assert trend["Losses"].sum() == overall["losses"]
    assert trend["Pushes"].sum() == overall["pushes"]
    expected_final_profit = round(overall["wins"] * WIN_PROFIT_UNITS_AT_110 - overall["losses"], 2)
    assert trend["Cumulative Profit (Units)"].iloc[-1] == pytest.approx(
        expected_final_profit, abs=0.01
    )

    kc_ats = summarize_team_ats(graded, "KC")
    assert kc_ats["graded_games"] > 0
    assert kc_ats["wins"] + kc_ats["losses"] + kc_ats["pushes"] == kc_ats["graded_games"]
    assert kc_ats["ats_win_pct"] is not None

    # Alias normalization (LA -> LAR) works in team summary
    assert summarize_team_ats(graded, "LA")["record"] == summarize_team_ats(graded, "LAR")["record"]
