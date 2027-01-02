import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit

import update_model as um

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_training_data(n_games=240, seed=42):
    rng = np.random.default_rng(seed)

    # Generate realistic team efficiency features
    home_off_epa = rng.normal(0.05, 0.12, n_games)
    away_off_epa = rng.normal(0.05, 0.12, n_games)
    home_off_rush = rng.normal(-0.02, 0.08, n_games)
    away_off_rush = rng.normal(-0.02, 0.08, n_games)
    home_off_succ = rng.normal(0.45, 0.04, n_games)
    away_off_succ = rng.normal(0.45, 0.04, n_games)
    home_off_expl = rng.normal(0.11, 0.02, n_games)
    away_off_expl = rng.normal(0.11, 0.02, n_games)

    # Lower defensive EPA/success/explosive is better defense
    home_def_epa = rng.normal(0.05, 0.12, n_games)
    away_def_epa = rng.normal(0.05, 0.12, n_games)
    home_def_rush = rng.normal(-0.02, 0.08, n_games)
    away_def_rush = rng.normal(-0.02, 0.08, n_games)
    home_def_succ = rng.normal(0.45, 0.04, n_games)
    away_def_succ = rng.normal(0.45, 0.04, n_games)
    home_def_expl = rng.normal(0.11, 0.02, n_games)
    away_def_expl = rng.normal(0.11, 0.02, n_games)

    home_to = rng.normal(0.0, 0.5, n_games)
    away_to = rng.normal(0.0, 0.5, n_games)

    true_margin = (
        1.8
        + 25.0 * (home_off_epa - away_off_epa)
        - 22.0 * (home_def_epa - away_def_epa)
        + 40.0 * (home_off_succ - away_off_succ)
        - 35.0 * (home_def_succ - away_def_succ)
        + 12.0 * (home_off_rush - away_off_rush)
        - 10.0 * (home_def_rush - away_def_rush)
        + 2.5 * (home_to - away_to)
    )
    spread_line = true_margin + rng.normal(0.0, 1.5, n_games)
    total_line = rng.normal(45.5, 3.5, n_games)
    result = true_margin + rng.normal(0.0, 9.0, n_games)

    df = pd.DataFrame(
        {
            "spread_line": spread_line,
            "total_line": total_line,
            "home_off_early_pass_epa": home_off_epa,
            "home_off_rush_epa": home_off_rush,
            "home_off_success": home_off_succ,
            "home_off_explosive": home_off_expl,
            "home_def_early_pass_epa": home_def_epa,
            "home_def_rush_epa": home_def_rush,
            "home_def_success": home_def_succ,
            "home_def_explosive": home_def_expl,
            "home_exp_to_margin": home_to,
            "away_off_early_pass_epa": away_off_epa,
            "away_off_rush_epa": away_off_rush,
            "away_off_success": away_off_succ,
            "away_off_explosive": away_off_expl,
            "away_def_early_pass_epa": away_def_epa,
            "away_def_rush_epa": away_def_rush,
            "away_def_success": away_def_succ,
            "away_def_explosive": away_def_expl,
            "away_exp_to_margin": away_to,
            "result": result,
            "home_win": (result > 0).astype(int),
        }
    )
    return df


def test_impute_features_neutral_spread_and_median_total():
    train_df = _make_synthetic_training_data(120)
    medians = um.compute_feature_medians(train_df, um.MODEL_FEATURES)

    assert 40.0 <= medians["total_line"] <= 52.0
    assert medians["home_off_success"] > 0.35

    future_df = train_df[um.MODEL_FEATURES].iloc[:3].copy()
    future_df.loc[0, "spread_line"] = np.nan
    future_df.loc[0, "total_line"] = np.nan
    future_df.loc[1, "home_off_success"] = np.nan
    future_df.loc[2, "spread_line"] = 6.5

    imputed = um.impute_features(future_df, um.MODEL_FEATURES, medians, neutral_spread=True)

    assert imputed.loc[0, "spread_line"] == pytest.approx(0.0)
    assert imputed.loc[0, "total_line"] == pytest.approx(medians["total_line"])
    assert imputed.loc[1, "home_off_success"] == pytest.approx(medians["home_off_success"])
    assert imputed.loc[2, "spread_line"] == pytest.approx(6.5)
    assert not imputed.isna().any().any()


def test_spread_sign_alignment_and_null_home_edge():
    train_df = _make_synthetic_training_data(240)
    medians = um.compute_feature_medians(train_df, um.MODEL_FEATURES)
    X_train = um.impute_features(train_df, um.MODEL_FEATURES, medians, neutral_spread=True)

    tscv = TimeSeriesSplit(n_splits=5)
    prob_pipe, margin_pipe, _ = um.build_prediction_pipelines(tscv)
    prob_pipe.fit(X_train, train_df["home_win"])
    margin_pipe.fit(X_train, train_df["result"])

    eval_games = train_df[um.MODEL_FEATURES].iloc[:20].copy()
    eval_games.iloc[10:, eval_games.columns.get_loc("spread_line")] = np.nan
    eval_games.iloc[10:, eval_games.columns.get_loc("total_line")] = np.nan

    scored = um.build_season_predictions(
        eval_games, prob_pipe, margin_pipe, medians, um.MODEL_FEATURES
    )

    lined = scored.iloc[:10]
    unlined = scored.iloc[10:]

    # market_margin must match spread_line without sign inversion
    pd.testing.assert_series_equal(
        lined["market_margin"], eval_games.iloc[:10]["spread_line"], check_names=False
    )
    assert lined["model_margin"].corr(lined["market_margin"]) > 0.7
    np.testing.assert_allclose(
        lined["home_edge"].to_numpy(),
        (lined["model_margin"] - lined["market_margin"]).to_numpy(),
        atol=1e-9,
    )

    # Games without posted lines must keep market_margin and home_edge null
    assert unlined["market_margin"].isna().all()
    assert unlined["home_edge"].isna().all()


def test_balanced_future_home_win_rates_without_vegas_lines():
    train_df = _make_synthetic_training_data(300, seed=7)
    medians = um.compute_feature_medians(train_df, um.MODEL_FEATURES)
    X_train = um.impute_features(train_df, um.MODEL_FEATURES, medians, neutral_spread=True)

    tscv = TimeSeriesSplit(n_splits=5)
    prob_pipe, margin_pipe, _ = um.build_prediction_pipelines(tscv)
    prob_pipe.fit(X_train, train_df["home_win"])
    margin_pipe.fit(X_train, train_df["result"])

    future_games = _make_synthetic_training_data(60, seed=99)[um.MODEL_FEATURES].copy()
    future_games["spread_line"] = np.nan
    future_games["total_line"] = np.nan

    scored = um.build_season_predictions(
        future_games, prob_pipe, margin_pipe, medians, um.MODEL_FEATURES
    )

    home_fav_count = int((scored["home_win_prob"] > 0.5).sum())
    road_fav_count = int((scored["home_win_prob"] < 0.5).sum())
    assert home_fav_count > 0
    assert road_fav_count > 0
    assert 0.25 <= scored["home_win_prob"].mean() <= 0.75
    assert abs(scored["model_margin"].mean()) < 4.0


def test_market_free_team_ratings_monotonicity_and_feature_weights():
    train_df = _make_synthetic_training_data(300, seed=11)
    medians = um.compute_feature_medians(train_df, um.MODEL_FEATURES)
    X_team = um.impute_features(
        train_df, um.TEAM_EFFICIENCY_FEATURES, medians, neutral_spread=False
    )

    tscv = TimeSeriesSplit(n_splits=5)
    _, _, team_rating_pipe = um.build_prediction_pipelines(tscv)
    team_rating_pipe.fit(X_team, train_df["result"])

    weights_df = um.extract_feature_weights(team_rating_pipe, um.TEAM_EFFICIENCY_FEATURES)
    assert list(weights_df.columns) == ["Feature", "Importance"]
    assert "Spread Line" not in set(weights_df["Feature"])
    assert "Total Line" not in set(weights_df["Feature"])
    assert len(weights_df) == 9

    # Construct 16 synthetic teams ranging from weak to elite offense and defense
    teams = [f"T{i:02d}" for i in range(16)]
    strengths = np.linspace(-1.5, 1.5, len(teams))
    latest_metrics = {}
    for team, s in zip(teams, strengths, strict=False):
        latest_metrics[team] = {
            "off_early_pass_epa": 0.05 + 0.12 * s,
            "off_rush_epa": -0.02 + 0.06 * s,
            "off_success": 0.45 + 0.04 * s,
            "off_explosive": 0.11 + 0.015 * s,
            "def_early_pass_epa": 0.05 - 0.12 * s,
            "def_rush_epa": -0.02 - 0.06 * s,
            "def_success": 0.45 - 0.04 * s,
            "def_explosive": 0.11 - 0.015 * s,
            "exp_to_margin": 0.4 * s,
        }

    avg_team_features = X_team.mean().to_dict()
    ratings = um.compute_neutral_site_ratings(
        team_rating_pipe, teams, latest_metrics, avg_team_features, um.TEAM_EFFICIENCY_FEATURES
    )

    rank_df = pd.DataFrame(
        [
            {
                "abbr": t,
                "raw_off": latest_metrics[t]["off_early_pass_epa"],
                "raw_def": latest_metrics[t]["def_success"],
                "Rating": ratings[t],
            }
            for t in teams
        ]
    )
    rank_df["Off"] = rank_df["raw_off"].rank(ascending=False, method="min").astype(int)
    rank_df["Def"] = rank_df["raw_def"].rank(ascending=True, method="min").astype(int)

    assert ratings[teams[-1]] > ratings[teams[0]]
    assert rank_df["Rating"].corr(rank_df["Off"]) < -0.8
    assert rank_df["Rating"].corr(rank_df["Def"]) < -0.8


def test_immutable_ledger_and_backfill(tmp_path):
    pred_file = tmp_path / "weekly_predictions.csv"
    old_df = pd.DataFrame(
        [
            {
                "game_id": "2026_01_A_B",
                "model_margin": 3.5,
                "market_margin": 2.0,
                "home_edge": 1.5,
                "result": np.nan,
            },
            {
                "game_id": "2026_02_C_D",
                "model_margin": 8.0,
                "market_margin": np.nan,
                "home_edge": 8.0,
                "result": np.nan,
            },
        ]
    )
    old_df.to_csv(pred_file, index=False)

    fresh_df = pd.DataFrame(
        [
            {
                "game_id": "2026_01_A_B",
                "model_margin": 4.0,
                "market_margin": 2.5,
                "home_edge": 1.5,
                "result": 7.0,
            },
            {
                "game_id": "2026_02_C_D",
                "model_margin": -1.0,
                "market_margin": np.nan,
                "home_edge": np.nan,
                "result": np.nan,
            },
        ]
    )
    sched = pd.DataFrame(
        [
            {"game_id": "2026_01_A_B", "result": 7.0},
            {"game_id": "2026_02_C_D", "result": np.nan},
        ]
    )

    # Default immutable ledger preserves completed game prediction while updating upcoming game
    locked = um.merge_prediction_ledger(fresh_df, sched, pred_file=str(pred_file), backfill=False)
    row_completed = locked[locked["game_id"] == "2026_01_A_B"].iloc[0]
    row_upcoming = locked[locked["game_id"] == "2026_02_C_D"].iloc[0]
    assert row_completed["model_margin"] == pytest.approx(3.5)
    assert row_completed["result"] == pytest.approx(7.0)
    assert row_upcoming["model_margin"] == pytest.approx(-1.0)
    assert pd.isna(row_upcoming["home_edge"])

    # Backfill mode replaces completed rows with fresh repaired predictions
    repaired = um.merge_prediction_ledger(fresh_df, sched, pred_file=str(pred_file), backfill=True)
    row_repaired = repaired[repaired["game_id"] == "2026_01_A_B"].iloc[0]
    assert row_repaired["model_margin"] == pytest.approx(4.0)
    assert row_repaired["market_margin"] == pytest.approx(2.5)


def test_csv_artifacts_schema_and_sanity():
    wp = pd.read_csv(REPO_ROOT / "weekly_predictions.csv")
    tr = pd.read_csv(REPO_ROOT / "team_rankings.csv")
    fw = pd.read_csv(REPO_ROOT / "feature_weights.csv")
    mm = pd.read_csv(REPO_ROOT / "model_metrics.csv")

    assert list(wp.columns) == um.WEEKLY_PREDICTIONS_COLUMNS
    assert list(tr.columns) == um.TEAM_RANKINGS_COLUMNS
    assert list(fw.columns) == um.FEATURE_WEIGHTS_COLUMNS
    assert list(mm.columns) == um.MODEL_METRICS_COLUMNS

    # Feature weights must come from the market-free model
    assert "Spread Line" not in set(fw["Feature"])
    assert "Total Line" not in set(fw["Feature"])
    assert len(fw) > 0

    # Spread sign alignment and edge integrity
    with_line = wp[wp["market_margin"].notna()]
    assert len(with_line) > 0
    assert with_line["model_margin"].corr(with_line["market_margin"]) > 0.5
    np.testing.assert_allclose(
        with_line["home_edge"].to_numpy(),
        (with_line["model_margin"] - with_line["market_margin"]).to_numpy(),
        atol=1e-6,
    )

    no_line = wp[wp["market_margin"].isna()]
    if not no_line.empty:
        assert no_line["home_edge"].isna().all()

    unplayed_no_line = wp[wp["result"].isna() & wp["market_margin"].isna()]
    if len(unplayed_no_line) >= 2:
        assert (unplayed_no_line["home_win_prob"] > 0.5).any()
        assert (unplayed_no_line["home_win_prob"] < 0.5).any()
        assert abs(unplayed_no_line["model_margin"].mean()) < 4.0

    # Team power ratings align with offensive and defensive efficiency
    assert len(tr) == 32
    assert tr["Rating"].corr(tr["Off"]) < 0
    assert tr["Rating"].corr(tr["Def"]) < 0
    assert tr["BasePlayoff"].between(0.0, 100.0).all()


def _make_schedule_sample():
    return pd.DataFrame(
        [
            {
                "game_id": "2025_01_KC_BAL",
                "season": 2025,
                "game_type": "REG",
                "week": 1,
                "home_team": "BAL",
                "away_team": "KC",
                "result": -3.0,
                "spread_line": -1.5,
                "total_line": 46.5,
                "unused_extra_col": "drop_me",
            },
            {
                "game_id": "2026_01_BUF_MIA",
                "season": 2026,
                "game_type": "REG",
                "week": 1,
                "home_team": "MIA",
                "away_team": "BUF",
                "result": 7.0,
                "spread_line": 2.5,
                "total_line": 48.0,
                "unused_extra_col": "drop_me",
            },
        ]
    )


def test_load_nflverse_schedules_parquet_projection_and_custom_overrides(tmp_path, monkeypatch):
    sample = _make_schedule_sample()
    parquet_path = tmp_path / "games.parquet"
    csv_path = tmp_path / "games.csv"
    sample.to_parquet(parquet_path, index=False)
    sample.to_csv(csv_path, index=False)

    parquet_calls = []
    real_read_parquet = pd.read_parquet

    def spy_read_parquet(path, *args, **kwargs):
        parquet_calls.append((path, kwargs.get("columns")))
        return real_read_parquet(path, *args, **kwargs)

    monkeypatch.setattr(um.pd, "read_parquet", spy_read_parquet)

    df_pq = um.load_nflverse_schedules([2026], schedule_url=str(parquet_path))
    assert list(df_pq.columns) == um.SCHEDULE_COLUMNS
    assert list(df_pq["game_id"]) == ["2026_01_BUF_MIA"]
    assert parquet_calls == [(str(parquet_path), um.SCHEDULE_COLUMNS)]

    # Custom CSV override via NFLVERSE_SCHEDULE_URL should project with usecols=SCHEDULE_COLUMNS
    monkeypatch.setenv("NFLVERSE_SCHEDULE_URL", str(csv_path))
    df_csv = um.load_nflverse_schedules([2025])
    assert list(df_csv.columns) == um.SCHEDULE_COLUMNS
    assert list(df_csv["game_id"]) == ["2025_01_KC_BAL"]


def test_load_nflverse_schedules_falls_back_to_projected_csv(monkeypatch):
    monkeypatch.delenv("NFLVERSE_SCHEDULE_URL", raising=False)
    sample = _make_schedule_sample()
    attempted = []

    def fake_read_parquet(url, columns=None, **_kwargs):
        attempted.append(("parquet", url, columns))
        raise OSError("simulated parquet outage")

    def fake_read_csv(url, usecols=None, **_kwargs):
        attempted.append(("csv", url, usecols))
        return sample[usecols].copy()

    monkeypatch.setattr(um.pd, "read_parquet", fake_read_parquet)
    monkeypatch.setattr(um.pd, "read_csv", fake_read_csv)

    result = um.load_nflverse_schedules([2025, 2026])
    assert list(result.columns) == um.SCHEDULE_COLUMNS
    assert len(result) == 2
    assert attempted == [
        ("parquet", um.DEFAULT_NFLVERSE_SCHEDULE_URL, um.SCHEDULE_COLUMNS),
        ("csv", um.FALLBACK_NFLVERSE_SCHEDULE_CSV_URL, um.SCHEDULE_COLUMNS),
    ]


def test_load_nflverse_pbp_concurrent_preserves_year_order_and_csv_fallback(monkeypatch):
    import time

    monkeypatch.delenv("NFLVERSE_PBP_URL_TEMPLATE", raising=False)
    years = [2023, 2024, 2025, 2026]
    delays = {2023: 0.08, 2024: 0.05, 2025: 0.02, 2026: 0.0}

    def _season_row(year):
        row = dict.fromkeys(um.PBP_COLUMNS, 0)
        row.update(
            {
                "game_id": f"{year}_01_KC_BUF",
                "season": year,
                "week": 1,
                "posteam": "KC",
                "defteam": "BUF",
            }
        )
        return pd.DataFrame([row])

    def fake_read_parquet(url, columns=None, **_kwargs):
        assert columns == um.PBP_COLUMNS
        year = next(y for y in years if str(y) in url)
        time.sleep(delays[year])
        if year == 2024:
            raise OSError("simulated 2024 parquet failure")
        return _season_row(year)

    def fake_read_csv(url, usecols=None, **_kwargs):
        assert usecols == um.PBP_COLUMNS
        assert "2024" in url
        return _season_row(2024)

    monkeypatch.setattr(um.pd, "read_parquet", fake_read_parquet)
    monkeypatch.setattr(um.pd, "read_csv", fake_read_csv)

    pbp_df = um.load_nflverse_pbp(years)
    assert list(pbp_df["season"]) == years
    assert list(pbp_df["game_id"]) == [f"{y}_01_KC_BUF" for y in years]


def test_load_nflverse_pbp_worker_error_propagates_failing_season(monkeypatch):
    monkeypatch.delenv("NFLVERSE_PBP_URL_TEMPLATE", raising=False)

    def fake_read_parquet(url, columns=None, **_kwargs):
        if "2025" in url:
            raise OSError("connection reset for 2025")
        row = dict.fromkeys(um.PBP_COLUMNS, 0)
        row["season"] = 2024
        return pd.DataFrame([row])

    def fake_read_csv(url, usecols=None, **_kwargs):
        raise OSError("csv fallback unavailable for 2025")

    monkeypatch.setattr(um.pd, "read_parquet", fake_read_parquet)
    monkeypatch.setattr(um.pd, "read_csv", fake_read_csv)

    with pytest.raises(RuntimeError, match="Failed to load nflverse play-by-play data for 2025"):
        um.load_nflverse_pbp([2024, 2025])


def test_compute_ranking_year_turnover_margin_filters_single_season_and_cleans_abbr():
    raw_pbp = pd.DataFrame(
        [
            # Earlier season rows must be ignored completely
            {
                "season": 2025,
                "posteam": "KC",
                "defteam": "OAK",
                "interception": 5.0,
                "fumble_lost": 3.0,
            },
            # ranking_year rows with legacy abbreviations (OAK -> LV, STL -> LAR)
            {
                "season": 2026,
                "posteam": "OAK",
                "defteam": "STL",
                "interception": 1.0,
                "fumble_lost": 1.0,
            },
            {
                "season": 2026,
                "posteam": "STL",
                "defteam": "OAK",
                "interception": 1.0,
                "fumble_lost": 0.0,
            },
        ]
    )

    margins = um.compute_ranking_year_turnover_margin(raw_pbp, ranking_year=2026)
    # In 2026: LAR (STL) took 2 and gave 1 => +1; LV (OAK) took 1 and gave 2 => -1
    assert margins == {"LAR": pytest.approx(1.0), "LV": pytest.approx(-1.0)}
    assert "KC" not in margins
    assert "OAK" not in margins
    assert "STL" not in margins
    # Input raw_pbp must not be mutated in place
    assert list(raw_pbp["posteam"]) == ["KC", "OAK", "STL"]


def _make_team_game_row(season, week, team, off_epa, def_succ, to_margin=0.0):
    row = {
        "game_id": f"{season}_{week:02d}_{team}",
        "season": season,
        "week": week,
        "team": team,
    }
    for col in um.EXPANDED_TEAM_METRICS:
        row[col] = 0.0
    row["off_early_pass_epa"] = off_epa
    row["def_success"] = def_succ
    row["exp_to_margin"] = to_margin
    row["actual_to_margin"] = to_margin
    return row


def test_latest_metrics_reflects_final_game_while_training_features_stay_shifted():
    base_rows = [
        # Prior season (2025) games for KC and BUF
        _make_team_game_row(2025, 1, "KC", off_epa=0.10, def_succ=0.40, to_margin=1.0),
        _make_team_game_row(2025, 2, "KC", off_epa=0.20, def_succ=0.44, to_margin=-1.0),
        _make_team_game_row(2025, 1, "BUF", off_epa=0.05, def_succ=0.48, to_margin=0.5),
        _make_team_game_row(2025, 2, "BUF", off_epa=0.15, def_succ=0.42, to_margin=1.5),
        # Current season (2026) games for KC only (BUF has none -> falls back to 2025)
        _make_team_game_row(2026, 1, "KC", off_epa=0.12, def_succ=0.46, to_margin=0.0),
        _make_team_game_row(2026, 2, "KC", off_epa=0.18, def_succ=0.42, to_margin=1.0),
        _make_team_game_row(2026, 3, "KC", off_epa=0.30, def_succ=0.38, to_margin=2.0),
    ]
    team_games_before = pd.DataFrame(base_rows)
    expanded_before = um.add_pregame_cumulative_features(team_games_before)
    latest_before = um.build_latest_team_metrics(
        expanded_before, ["KC", "BUF", "NEW"], ranking_year=2026
    )

    # KC latest_metrics must be exact unshifted 2026 mean across all 3 games
    assert latest_before["KC"]["off_early_pass_epa"] == pytest.approx((0.12 + 0.18 + 0.30) / 3)
    assert latest_before["KC"]["def_success"] == pytest.approx((0.46 + 0.42 + 0.38) / 3)
    assert latest_before["KC"]["exp_to_margin"] == pytest.approx((0.0 + 1.0 + 2.0) / 3)

    # BUF has no 2026 games -> falls back to exact unshifted 2025 mean across both games
    assert latest_before["BUF"]["off_early_pass_epa"] == pytest.approx((0.05 + 0.15) / 2)
    assert latest_before["BUF"]["def_success"] == pytest.approx((0.48 + 0.42) / 2)

    # Team with neither current nor prior season games falls back to 0.0
    assert latest_before["NEW"]["off_early_pass_epa"] == pytest.approx(0.0)
    assert latest_before["NEW"]["def_success"] == pytest.approx(0.0)

    # Historical training features for KC 2026 must remain strictly pre-game shifted
    kc_2026_before = expanded_before[
        (expanded_before["season"] == 2026) & (expanded_before["team"] == "KC")
    ].sort_values("week")
    assert kc_2026_before.iloc[0]["cum_off_early_pass_epa"] == pytest.approx((0.10 + 0.20) / 2)
    assert kc_2026_before.iloc[1]["cum_off_early_pass_epa"] == pytest.approx(0.12)
    assert kc_2026_before.iloc[2]["cum_off_early_pass_epa"] == pytest.approx((0.12 + 0.18) / 2)

    # Alter KC's final completed game (2026 week 3) and recompute
    team_games_after = team_games_before.copy()
    final_mask = (
        (team_games_after["season"] == 2026)
        & (team_games_after["week"] == 3)
        & (team_games_after["team"] == "KC")
    )
    team_games_after.loc[final_mask, "off_early_pass_epa"] = 0.90
    team_games_after.loc[final_mask, "def_success"] = 0.20

    expanded_after = um.add_pregame_cumulative_features(team_games_after)
    latest_after = um.build_latest_team_metrics(
        expanded_after, ["KC", "BUF", "NEW"], ranking_year=2026
    )

    # Live latest_metrics updates immediately to the exact new 3-game unshifted mean
    assert latest_after["KC"]["off_early_pass_epa"] == pytest.approx((0.12 + 0.18 + 0.90) / 3)
    assert latest_after["KC"]["def_success"] == pytest.approx((0.46 + 0.42 + 0.20) / 3)
    assert latest_after["KC"]["off_early_pass_epa"] != pytest.approx(
        latest_before["KC"]["off_early_pass_epa"]
    )

    # Pre-game shifted training features for all 2026 games (including week 3) are unchanged
    kc_2026_after = expanded_after[
        (expanded_after["season"] == 2026) & (expanded_after["team"] == "KC")
    ].sort_values("week")
    for col in ("cum_off_early_pass_epa", "cum_def_success"):
        pd.testing.assert_series_equal(
            kc_2026_before[col].reset_index(drop=True),
            kc_2026_after[col].reset_index(drop=True),
        )


def test_aggregate_team_side_computes_overall_off_and_def_epa_without_altering_model_features():
    pbp = pd.DataFrame(
        [
            # Early-down pass (epa = +1.0, success = 1)
            {
                "game_id": "2026_01_KC_BUF",
                "season": 2026,
                "week": 1,
                "posteam": "KC",
                "defteam": "BUF",
                "epa": 1.0,
                "early_pass_epa": 1.0,
                "rush_epa": np.nan,
                "success": 1,
                "is_explosive": 1,
                "interception": 0,
                "fumble": 0,
                "fumble_lost": 0,
            },
            # Late-down pass (epa = -0.5, success = 0; excluded from early_pass_epa)
            {
                "game_id": "2026_01_KC_BUF",
                "season": 2026,
                "week": 1,
                "posteam": "KC",
                "defteam": "BUF",
                "epa": -0.5,
                "early_pass_epa": np.nan,
                "rush_epa": np.nan,
                "success": 0,
                "is_explosive": 0,
                "interception": 0,
                "fumble": 0,
                "fumble_lost": 0,
            },
            # Rush play (epa = +0.1, success = 1; excluded from early_pass_epa)
            {
                "game_id": "2026_01_KC_BUF",
                "season": 2026,
                "week": 1,
                "posteam": "KC",
                "defteam": "BUF",
                "epa": 0.1,
                "early_pass_epa": np.nan,
                "rush_epa": 0.1,
                "success": 1,
                "is_explosive": 0,
                "interception": 0,
                "fumble": 0,
                "fumble_lost": 0,
            },
        ]
    )

    game_off = um._aggregate_team_side(pbp, "posteam", "off")
    game_def = um._aggregate_team_side(pbp, "defteam", "def")

    expected_mean_epa = (1.0 - 0.5 + 0.1) / 3.0
    assert game_off.loc[0, "off_epa"] == pytest.approx(expected_mean_epa)
    assert game_off.loc[0, "off_early_pass_epa"] == pytest.approx(1.0)
    assert game_def.loc[0, "def_epa"] == pytest.approx(expected_mean_epa)
    assert game_def.loc[0, "def_success"] == pytest.approx(2.0 / 3.0)

    # TEAM_MODEL_FEATURES and MODEL_FEATURES must remain unchanged
    assert "off_epa" not in um.TEAM_MODEL_FEATURES
    assert "def_epa" not in um.TEAM_MODEL_FEATURES
    assert len(um.TEAM_MODEL_FEATURES) == 9
    assert len(um.MODEL_FEATURES) == 20


def _build_completed_season_from_win_targets(win_targets, pt_diff_targets=None):
    """Build synthetic completed games whose win totals and point diffs match targets."""
    pt_diff_targets = pt_diff_targets or {}
    rows = []
    game_idx = 0
    for team, wins in sorted(win_targets.items()):
        extra_diff = pt_diff_targets.get(team, 0.0)
        for w in range(wins):
            margin = 7.0 + (extra_diff if w == 0 else 0.0)
            rows.append(
                {
                    "game_id": f"2026_W{game_idx:03d}_{team}_OPP",
                    "home_team": team,
                    "away_team": "NON_LEAGUE_OPP",
                    "result": margin,
                    "home_win_prob": 0.5,
                }
            )
            game_idx += 1
        if wins == 0 and extra_diff != 0.0:
            rows.append(
                {
                    "game_id": f"2026_W{game_idx:03d}_{team}_OPP",
                    "home_team": team,
                    "away_team": "NON_LEAGUE_OPP",
                    "result": -abs(extra_diff) if extra_diff < 0 else -1.0,
                    "home_win_prob": 0.5,
                }
            )
            game_idx += 1
    return pd.DataFrame(rows)


def test_simulate_playoff_probabilities_division_winner_seeding_and_week18_resolution():
    all_teams = sorted(um.TEAM_CONF.keys())
    # AFC:
    # - AFC East: BUF (13), MIA (11), NE (9), NYJ (4)
    # - AFC North: BAL (12), CIN (10), PIT (9), CLE (3)
    # - AFC West: KC (12), LAC (10), DEN (5), LV (2)
    # - AFC South (weak division): HOU (8), IND (6), JAX (5), TEN (3)
    # Without division bids, 9-win NE or PIT would beat 8-win HOU.
    # With NFL seeding, HOU wins AFC South (automatic bid) and MIA (11), CIN (10), LAC (10)
    # claim the 3 AFC wild-card bids, leaving 9-win NE and PIT out.
    win_targets = {
        # AFC
        "BUF": 13,
        "MIA": 11,
        "NE": 9,
        "NYJ": 4,
        "BAL": 12,
        "CIN": 10,
        "PIT": 9,
        "CLE": 3,
        "KC": 12,
        "LAC": 10,
        "DEN": 5,
        "LV": 2,
        "HOU": 8,
        "IND": 6,
        "JAX": 5,
        "TEN": 3,
        # NFC
        "PHI": 14,
        "DAL": 11,
        "WAS": 9,
        "NYG": 4,
        "DET": 13,
        "GB": 10,
        "MIN": 10,
        "CHI": 5,
        "SF": 12,
        "LAR": 9,
        "SEA": 6,
        "ARI": 3,
        "TB": 7,  # Weak NFC South winner
        "ATL": 6,
        "NO": 5,
        "CAR": 2,
    }
    completed_df = _build_completed_season_from_win_targets(win_targets)

    # Post-Week 18 (no upcoming games): resolves to binary 100.0% / 0.0%
    final_probs = um.simulate_playoff_probabilities(completed_df, all_teams, seed=42)
    assert set(final_probs.values()) == {0.0, 100.0}

    expected_afc = {"BUF", "BAL", "KC", "HOU", "MIA", "CIN", "LAC"}
    expected_nfc = {"PHI", "DET", "SF", "TB", "DAL", "GB", "MIN"}
    actual_afc = {t for t in um.AFC_TEAMS if final_probs[t] == 100.0}
    actual_nfc = {t for t in um.NFC_TEAMS if final_probs[t] == 100.0}
    assert actual_afc == expected_afc
    assert actual_nfc == expected_nfc
    assert final_probs["HOU"] == 100.0
    assert final_probs["NE"] == 0.0
    assert final_probs["PIT"] == 0.0
    assert final_probs["TB"] == 100.0
    assert final_probs["WAS"] == 0.0

    # Mid-season Monte Carlo path with deterministic upcoming game must also honor division bids
    upcoming_row = pd.DataFrame(
        [
            {
                "game_id": "2026_18_NYJ_CLE",
                "home_team": "NYJ",
                "away_team": "CLE",
                "result": np.nan,
                "home_win_prob": 1.0,
            }
        ]
    )
    mid_season_df = pd.concat([completed_df, upcoming_row], ignore_index=True)
    sim_probs = um.simulate_playoff_probabilities(mid_season_df, all_teams, n_sims=500, seed=42)
    assert sim_probs["HOU"] == pytest.approx(100.0)
    assert sim_probs["NE"] == pytest.approx(0.0)
    assert sim_probs["TB"] == pytest.approx(100.0)
    assert sum(sim_probs[t] for t in um.AFC_TEAMS) == pytest.approx(700.0)
    assert sum(sim_probs[t] for t in um.NFC_TEAMS) == pytest.approx(700.0)


def test_simulate_playoff_probabilities_tiebreaks_and_empty_season_fallback():
    all_teams = sorted(um.TEAM_CONF.keys())

    # Empty season keeps 50.0% fallback for all 32 teams
    empty_df = pd.DataFrame(
        columns=["game_id", "home_team", "away_team", "result", "home_win_prob"]
    )
    fallback_probs = um.simulate_playoff_probabilities(empty_df, all_teams)
    assert all(prob == pytest.approx(50.0) for prob in fallback_probs.values())

    # Point differential breaks win ties in post-Week 18 resolution
    win_targets = dict.fromkeys(all_teams, 8)
    # Give BUF, BAL, HOU, KC clear division leads; tie MIA and NE at 9 wins for a wild card
    win_targets.update({"BUF": 12, "BAL": 12, "HOU": 12, "KC": 12, "CIN": 11, "LAC": 11})
    win_targets.update({"MIA": 9, "NE": 9})
    pt_diffs = {"MIA": 30.0, "NE": 5.0}
    tied_df = _build_completed_season_from_win_targets(win_targets, pt_diffs)

    probs_run1 = um.simulate_playoff_probabilities(tied_df, all_teams, seed=42)
    probs_run2 = um.simulate_playoff_probabilities(tied_df, all_teams, seed=42)
    assert probs_run1 == probs_run2
    assert probs_run1["MIA"] == 100.0
    assert probs_run1["NE"] == 0.0


def test_evaluate_out_of_sample_prob_model_parity_with_production_prob_pipe():
    df = _make_synthetic_training_data(200, seed=19)
    # Inject missing spread_line and an extreme test-only total_line to verify train-only medians
    df.loc[5, "spread_line"] = np.nan
    df.loc[170, "spread_line"] = np.nan
    df.loc[175, "total_line"] = np.nan
    df.loc[180:, "total_line"] = 999.0

    tscv = TimeSeriesSplit(n_splits=5)
    eval_res = um.evaluate_out_of_sample_prob_model(df, tscv, um.MODEL_FEATURES)

    eval_pipe = eval_res["eval_pipe"]
    prod_prob_pipe = um.build_prediction_pipelines(tscv)[0]
    assert eval_pipe.named_steps["model"].scoring == prod_prob_pipe.named_steps["model"].scoring
    assert eval_pipe.named_steps["model"].scoring == "neg_log_loss"
    assert (
        eval_pipe.named_steps["model"].random_state
        == prod_prob_pipe.named_steps["model"].random_state
    )
    assert eval_pipe.named_steps["model"].random_state == 42

    # neutral_spread=True imputes missing spread_line to 0.0 in both train and test
    assert eval_res["X_train"].loc[5, "spread_line"] == pytest.approx(0.0)
    assert eval_res["X_test"].loc[170, "spread_line"] == pytest.approx(0.0)

    # Medians must be computed strictly on the 80% training slice (not polluted by 999.0 in test)
    train_expected_total_med = float(df.iloc[:160]["total_line"].median())
    assert eval_res["eval_medians"]["total_line"] == pytest.approx(train_expected_total_med)
    assert eval_res["X_test"].loc[175, "total_line"] == pytest.approx(train_expected_total_med)

    # Predictions match production prob_pipe fit on the identical train-imputed features
    prod_prob_pipe.fit(eval_res["X_train"], df.iloc[:160]["home_win"])
    expected_probs = prod_prob_pipe.predict_proba(eval_res["X_test"])[:, 1]
    actual_probs = eval_pipe.predict_proba(eval_res["X_test"])[:, 1]
    np.testing.assert_allclose(actual_probs, expected_probs, atol=1e-12)
    assert 0.0 <= eval_res["accuracy"] <= 1.0
    assert 0.0 <= eval_res["brier_score"] <= 1.0
    assert eval_res["log_loss"] >= 0.0


def test_data_manifest_has_no_duplicate_keys():
    def _reject_duplicate_keys(pairs):
        obj = {}
        for key, value in pairs:
            assert key not in obj, f"Duplicate JSON key in data_manifest.json: {key!r}"
            obj[key] = value
        return obj

    manifest_text = (REPO_ROOT / "data_manifest.json").read_text(encoding="utf-8")
    manifest = json.loads(manifest_text, object_pairs_hook=_reject_duplicate_keys)
    assert manifest["schema_version"] == 2
    assert "last_run_utc" in manifest


def test_main_does_not_duplicate_pregame_cumulative_prev_merge():
    source = (REPO_ROOT / "update_model.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    main_func = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    main_source = ast.get_source_segment(source, main_func)
    assert main_source is not None

    helper_calls = [
        node
        for node in ast.walk(main_func)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "add_pregame_cumulative_features"
    ]
    assert len(helper_calls) == 1
    assert "season_means" not in main_source
    assert "prev_" not in main_source

    # Verify EXPANDED_TEAM_METRICS includes overall off_epa/def_epa and produces clean prev_* columns
    assert "off_epa" in um.EXPANDED_TEAM_METRICS
    assert "def_epa" in um.EXPANDED_TEAM_METRICS
    sample = pd.DataFrame(
        [
            _make_team_game_row(2025, 1, "KC", off_epa=0.10, def_succ=0.40),
            _make_team_game_row(2026, 1, "KC", off_epa=0.20, def_succ=0.42),
        ]
    )
    expanded = um.add_pregame_cumulative_features(sample, list(um.EXPANDED_TEAM_METRICS))
    assert not any(col.endswith(("_x", "_y")) for col in expanded.columns)
    for metric in um.EXPANDED_TEAM_METRICS:
        assert f"cum_{metric}" in expanded.columns
        assert f"prev_{metric}" in expanded.columns
