import argparse
import concurrent.futures
import datetime
import json
import os
import sys
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nfl_utils import (
    AFC_TEAMS as AFC_TEAMS,
)
from nfl_utils import (
    NFC_TEAMS as NFC_TEAMS,
)
from nfl_utils import (
    TEAM_CONF as TEAM_CONF,
)
from nfl_utils import (
    TEAM_DIV as TEAM_DIV,
)
from nfl_utils import (
    clean_abbr,
)

DEFAULT_NFLVERSE_SCHEDULE_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.parquet"
)
FALLBACK_NFLVERSE_SCHEDULE_CSV_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"
)
FALLBACK_NFLVERSE_SCHEDULE_URL = (
    "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
)
SCHEDULE_COLUMNS = [
    "game_id",
    "season",
    "game_type",
    "week",
    "home_team",
    "away_team",
    "result",
    "spread_line",
    "total_line",
]
DEFAULT_NFLVERSE_PBP_URL_TEMPLATE = (
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.parquet"
)
FALLBACK_NFLVERSE_PBP_CSV_GZ_URL_TEMPLATE = (
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.csv.gz"
)
PBP_DOWNLOAD_MAX_WORKERS = 4
PBP_COLUMNS = [
    "game_id",
    "season",
    "week",
    "posteam",
    "defteam",
    "pass",
    "rush",
    "qtr",
    "wp",
    "down",
    "epa",
    "yards_gained",
    "interception",
    "fumble",
    "fumble_lost",
]
MANIFEST_FILE = "data_manifest.json"

WEEKLY_PREDICTIONS_COLUMNS = [
    "game_id",
    "season",
    "week",
    "home_team",
    "away_team",
    "home_win_prob",
    "away_win_prob",
    "model_margin",
    "market_margin",
    "home_edge",
    "result",
]
TEAM_RANKINGS_COLUMNS = [
    "abbr",
    "Off",
    "Def",
    "TO",
    "SOS",
    "Rating",
    "BasePlayoff",
    "OffEPA",
    "DefEPA",
    "Conf",
    "Div",
]
MODEL_METRICS_COLUMNS = ["accuracy", "brier_score", "log_loss", "date"]
FEATURE_WEIGHTS_COLUMNS = ["Feature", "Importance"]
OUTPUT_CSV_SCHEMAS = {
    "weekly_predictions.csv": WEEKLY_PREDICTIONS_COLUMNS,
    "team_rankings.csv": TEAM_RANKINGS_COLUMNS,
    "model_metrics.csv": MODEL_METRICS_COLUMNS,
    "feature_weights.csv": FEATURE_WEIGHTS_COLUMNS,
}

TEAM_MODEL_FEATURES = (
    "off_early_pass_epa",
    "off_rush_epa",
    "off_success",
    "off_explosive",
    "def_early_pass_epa",
    "def_rush_epa",
    "def_success",
    "def_explosive",
    "exp_to_margin",
)
EXPANDED_TEAM_METRICS = (
    *TEAM_MODEL_FEATURES,
    "actual_to_margin",
)


def _aggregate_team_side(pbp_df, team_col, prefix):
    return (
        pbp_df.groupby(["game_id", "season", "week", team_col])
        .agg(
            **{
                f"{prefix}_epa": ("epa", "mean"),
                f"{prefix}_early_pass_epa": ("early_pass_epa", "mean"),
                f"{prefix}_rush_epa": ("rush_epa", "mean"),
                f"{prefix}_success": ("success", "mean"),
                f"{prefix}_explosive": ("is_explosive", "mean"),
                f"{prefix}_ints": ("interception", "sum"),
                f"{prefix}_fumbles": ("fumble", "sum"),
                f"{prefix}_fumbles_lost": ("fumble_lost", "sum"),
            }
        )
        .reset_index()
        .rename(columns={team_col: "team"})
    )


DEFAULT_TOTAL_LINE = 45.0

MARKET_FEATURES = ["spread_line", "total_line"]
TEAM_EFFICIENCY_FEATURES = [
    "home_off_early_pass_epa",
    "home_off_rush_epa",
    "home_off_success",
    "home_off_explosive",
    "home_def_early_pass_epa",
    "home_def_rush_epa",
    "home_def_success",
    "home_def_explosive",
    "home_exp_to_margin",
    "away_off_early_pass_epa",
    "away_off_rush_epa",
    "away_off_success",
    "away_off_explosive",
    "away_def_early_pass_epa",
    "away_def_rush_epa",
    "away_def_success",
    "away_def_explosive",
    "away_exp_to_margin",
]
MODEL_FEATURES = MARKET_FEATURES + TEAM_EFFICIENCY_FEATURES


def get_active_nfl_season(now=None):
    """Apply the August season boundary so Jan/Feb runs query the active NFL season."""
    if now is None:
        now = datetime.datetime.now(datetime.UTC)
    return now.year if now.month >= 8 else now.year - 1


def _is_parquet_source(url):
    return urlparse(str(url)).path.lower().endswith(".parquet")


def load_nflverse_schedules(years, schedule_url=None):
    custom_url = schedule_url or os.environ.get("NFLVERSE_SCHEDULE_URL")
    candidate_urls = (
        [custom_url]
        if custom_url
        else [
            DEFAULT_NFLVERSE_SCHEDULE_URL,
            FALLBACK_NFLVERSE_SCHEDULE_CSV_URL,
            FALLBACK_NFLVERSE_SCHEDULE_URL,
        ]
    )
    errors = []
    for url in candidate_urls:
        try:
            if _is_parquet_source(url):
                sched_df = pd.read_parquet(url, columns=SCHEDULE_COLUMNS)
            else:
                sched_df = pd.read_csv(url, usecols=SCHEDULE_COLUMNS, low_memory=False)
            filtered = sched_df[sched_df["season"].isin(years)].copy()
            if not filtered.empty:
                return filtered
            errors.append(f"{url}: returned 0 rows for seasons {years}")
        except (OSError, ValueError, KeyError, RuntimeError, pd.errors.EmptyDataError) as e:
            errors.append(f"{url}: {e}")
    raise RuntimeError("Failed to load nflverse schedules: " + "; ".join(errors))


def _load_single_season_pbp(year, custom_template=None):
    season_df = None
    errors = []
    parquet_url = (custom_template or DEFAULT_NFLVERSE_PBP_URL_TEMPLATE).format(year=year)
    try:
        season_df = pd.read_parquet(parquet_url, columns=PBP_COLUMNS)
    except (OSError, ValueError, KeyError, RuntimeError, pd.errors.EmptyDataError) as e:
        errors.append(f"{parquet_url}: {e}")
        if not custom_template:
            csv_url = FALLBACK_NFLVERSE_PBP_CSV_GZ_URL_TEMPLATE.format(year=year)
            try:
                season_df = pd.read_csv(csv_url, usecols=PBP_COLUMNS, low_memory=False)
            except (
                OSError,
                ValueError,
                KeyError,
                RuntimeError,
                pd.errors.EmptyDataError,
            ) as csv_err:
                errors.append(f"{csv_url}: {csv_err}")

    if season_df is None or season_df.empty:
        detail = "; ".join(errors) if errors else "returned 0 rows"
        raise RuntimeError(f"Failed to load nflverse play-by-play data for {year}: {detail}")
    return season_df


def load_nflverse_pbp(years, pbp_url_template=None):
    custom_template = pbp_url_template or os.environ.get("NFLVERSE_PBP_URL_TEMPLATE")
    year_list = list(years)
    if not year_list:
        raise RuntimeError(f"No play-by-play datasets loaded for seasons {years}")

    max_workers = min(PBP_DOWNLOAD_MAX_WORKERS, len(year_list))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_load_single_season_pbp, year, custom_template) for year in year_list
        ]
        frames = [future.result() for future in futures]

    pbp_df = pd.concat(frames, ignore_index=True)
    if pbp_df.empty:
        raise RuntimeError(f"Concatenated play-by-play dataset is empty for seasons {years}")
    return pbp_df


def add_pregame_cumulative_features(team_games, cols=EXPANDED_TEAM_METRICS):
    """Compute strictly pre-game shifted expanding means for historical training rows."""
    expanded = team_games.sort_values(["season", "week"]).reset_index(drop=True).copy()
    cols_list = list(cols)

    for c in cols_list:
        expanded[f"cum_{c}"] = expanded.groupby(["season", "team"])[c].transform(
            lambda x: x.expanding().mean().shift(1)
        )

    season_means = expanded.groupby(["season", "team"])[cols_list].mean().reset_index()
    season_means["season"] += 1
    season_means = season_means.rename(columns={c: f"prev_{c}" for c in cols_list})

    expanded = pd.merge(expanded, season_means, on=["season", "team"], how="left")
    for c in cols_list:
        expanded[f"cum_{c}"] = expanded[f"cum_{c}"].fillna(expanded[f"prev_{c}"]).fillna(0)
    return expanded


def build_latest_team_metrics(team_games, all_teams, ranking_year, cols=EXPANDED_TEAM_METRICS):
    """Build live team metrics from unshifted completed-game season means.

    Uses ``curr[c].mean()`` across all completed games in ``ranking_year`` so every
    team's most recent completed game is reflected immediately, falling back to
    ``prev[c].mean()`` from ``ranking_year - 1`` when ``curr`` is empty (or ``0.0``
    if neither season has data).
    """
    cols_list = list(cols)
    latest_metrics = {}
    for t in all_teams:
        curr = team_games[(team_games["season"] == ranking_year) & (team_games["team"] == t)]
        if not curr.empty:
            source = curr
        else:
            source = team_games[
                (team_games["season"] == ranking_year - 1) & (team_games["team"] == t)
            ]

        if not source.empty:
            means = source[cols_list].mean()
            latest_metrics[t] = {
                c: float(means[c]) if pd.notna(means[c]) else 0.0 for c in cols_list
            }
        else:
            latest_metrics[t] = dict.fromkeys(cols_list, 0.0)
    return latest_metrics


def compute_ranking_year_turnover_margin(raw_pbp, ranking_year):
    """Compute per-team turnover margin for ranking_year without copying unused seasons."""
    to_pbp = raw_pbp[raw_pbp["season"] == ranking_year].copy()
    to_pbp = clean_abbr(to_pbp, ["posteam", "defteam"])
    to_take = (
        to_pbp.groupby("defteam")["interception"].sum()
        + to_pbp.groupby("defteam")["fumble_lost"].sum()
    )
    to_give = (
        to_pbp.groupby("posteam")["interception"].sum()
        + to_pbp.groupby("posteam")["fumble_lost"].sum()
    )
    return to_take.fillna(0).sub(to_give.fillna(0), fill_value=0).to_dict()


def compute_feature_medians(train_df, features=MODEL_FEATURES):
    medians = {}
    for col in features:
        if col in train_df.columns:
            med = train_df[col].median()
        else:
            med = np.nan
        if pd.isna(med):
            medians[col] = DEFAULT_TOTAL_LINE if col == "total_line" else 0.0
        else:
            medians[col] = float(med)
    return medians


def impute_features(df, features, feature_medians, neutral_spread=False):
    imputed = df[features].copy()
    for col in features:
        if neutral_spread and col == "spread_line":
            fill_val = 0.0
        elif col == "total_line":
            fill_val = feature_medians.get("total_line", DEFAULT_TOTAL_LINE)
        else:
            fill_val = feature_medians.get(col, 0.0)
        imputed[col] = imputed[col].fillna(fill_val)
    return imputed


def build_prediction_pipelines(tscv):
    prob_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegressionCV(
                    Cs=10, cv=tscv, scoring="neg_log_loss", max_iter=1000, random_state=42
                ),
            ),
        ]
    )
    margin_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", RidgeCV(cv=tscv)),
        ]
    )
    team_rating_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", RidgeCV(cv=tscv)),
        ]
    )
    return prob_pipe, margin_pipe, team_rating_pipe


def extract_feature_weights(team_rating_pipe, team_features=TEAM_EFFICIENCY_FEATURES):
    coefs = team_rating_pipe.named_steps["model"].coef_
    imp_dict = {}
    for feat, w in zip(team_features, coefs, strict=False):
        base_name = feat.replace("home_", "").replace("away_", "").replace("_", " ").title()
        imp_dict[base_name] = imp_dict.get(base_name, 0.0) + abs(float(w))
    return (
        pd.DataFrame(list(imp_dict.items()), columns=FEATURE_WEIGHTS_COLUMNS)
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )


def compute_neutral_site_ratings(
    team_rating_pipe,
    all_teams,
    latest_metrics,
    avg_team_features,
    team_features=TEAM_EFFICIENCY_FEATURES,
):
    metric_keys = [
        "off_early_pass_epa",
        "off_rush_epa",
        "off_success",
        "off_explosive",
        "def_early_pass_epa",
        "def_rush_epa",
        "def_success",
        "def_explosive",
        "exp_to_margin",
    ]
    ratings = {}
    for t in all_teams:
        mock_home = avg_team_features.copy()
        mock_away = avg_team_features.copy()
        for key in metric_keys:
            mock_home[f"home_{key}"] = latest_metrics[t][key]
            mock_away[f"away_{key}"] = latest_metrics[t][key]

        mock_df = pd.DataFrame([mock_home, mock_away])[team_features]
        preds = team_rating_pipe.predict(mock_df)
        # Average home and away perspectives vs league-average opponent to cancel home-field advantage
        expected_pt_diff = 0.5 * (float(preds[0]) - float(preds[1]))
        ratings[t] = 1500.0 + (expected_pt_diff * (400.0 / 14.0))
    return ratings


def build_season_predictions(
    season_games, prob_pipe, margin_pipe, feature_medians, features=MODEL_FEATURES
):
    scored = season_games.copy()
    X_season = impute_features(scored, features, feature_medians, neutral_spread=True)

    probs = prob_pipe.predict_proba(X_season)
    scored["home_win_prob"] = probs[:, 1]
    scored["away_win_prob"] = probs[:, 0]
    scored["model_margin"] = margin_pipe.predict(X_season)
    # nflverse spread_line is positive when the home team is favored (matching app.py)
    scored["market_margin"] = scored["spread_line"]
    scored["home_edge"] = np.where(
        scored["market_margin"].notna(),
        scored["model_margin"] - scored["market_margin"],
        np.nan,
    )
    return scored


def evaluate_out_of_sample_prob_model(completed, tscv, features=MODEL_FEATURES):
    """Evaluate production prob_pipe out-of-sample on an 80/20 chronological split."""
    split_idx = int(len(completed) * 0.8)
    train_df = completed.iloc[:split_idx]
    test_df = completed.iloc[split_idx:]

    eval_medians = compute_feature_medians(train_df, features)
    X_train = impute_features(train_df, features, eval_medians, neutral_spread=True)
    X_test = impute_features(test_df, features, eval_medians, neutral_spread=True)
    y_train = train_df["home_win"]
    y_test = test_df["home_win"]

    eval_pipe = build_prediction_pipelines(tscv)[0]
    eval_pipe.fit(X_train, y_train)
    preds = eval_pipe.predict(X_test)
    probs = eval_pipe.predict_proba(X_test)[:, 1]
    return {
        "eval_pipe": eval_pipe,
        "eval_medians": eval_medians,
        "X_train": X_train,
        "X_test": X_test,
        "accuracy": float(accuracy_score(y_test, preds)),
        "brier_score": float(brier_score_loss(y_test, probs)),
        "log_loss": float(log_loss(y_test, probs)),
    }


def _select_conference_playoff_mask(conf_teams, scores_2d, team_div):
    """Select 4 division winners + 3 wild-card bids per simulation for one conference."""
    n_teams, n_sims = scores_2d.shape
    made_playoffs = np.zeros((n_teams, n_sims), dtype=bool)
    sim_cols = np.arange(n_sims)

    div_groups = {}
    for idx, team in enumerate(conf_teams):
        div = team_div.get(team)
        if div:
            div_groups.setdefault(div, []).append(idx)

    for div in sorted(div_groups):
        div_idx = np.asarray(div_groups[div], dtype=int)
        winner_pos = np.argmax(scores_2d[div_idx, :], axis=0)
        made_playoffs[div_idx[winner_pos], sim_cols] = True

    n_wildcards = min(3, max(0, n_teams - len(div_groups)))
    if n_wildcards > 0:
        remaining_scores = np.where(made_playoffs, -np.inf, scores_2d)
        wc_idx = np.argsort(-remaining_scores, axis=0)[:n_wildcards, :]
        for k in range(n_wildcards):
            valid = np.isfinite(remaining_scores[wc_idx[k], sim_cols])
            made_playoffs[wc_idx[k, valid], sim_cols[valid]] = True

    return made_playoffs


def simulate_playoff_probabilities(
    season_games,
    all_teams,
    *,
    n_sims=10000,
    seed=42,
    team_conf=None,
    team_div=None,
):
    """Simulate NFL playoff probabilities with 4 division winners + 3 wild cards per conference.

    Resolves completed seasons (no upcoming games, >= 1 completed game) to binary 100.0% / 0.0%
    standings using wins, point differential, and deterministic seeded tiebreaks. Falls back to
    50.0% when no season games exist.
    """
    conf_map = TEAM_CONF if team_conf is None else team_conf
    div_map = TEAM_DIV if team_div is None else team_div
    ordered_teams = sorted(all_teams)
    playoff_probs = dict.fromkeys(all_teams, 50.0)

    if season_games is None or season_games.empty:
        return playoff_probs

    completed = season_games[season_games["result"].notna()]
    upcoming = season_games[season_games["result"].isna()]
    if completed.empty and upcoming.empty:
        return playoff_probs

    base_wins = dict.fromkeys(ordered_teams, 0.0)
    base_pt_diff = dict.fromkeys(ordered_teams, 0.0)
    for _, g in completed.iterrows():
        h, a, res = g["home_team"], g["away_team"], float(g["result"])
        if h in base_pt_diff:
            base_pt_diff[h] += res
        if a in base_pt_diff:
            base_pt_diff[a] -= res
        if res > 0:
            if h in base_wins:
                base_wins[h] += 1.0
        elif res < 0:
            if a in base_wins:
                base_wins[a] += 1.0
        else:
            if h in base_wins:
                base_wins[h] += 0.5
            if a in base_wins:
                base_wins[a] += 0.5

    rng = np.random.default_rng(seed)

    if upcoming.empty:
        tie_noise = {t: float(rng.random()) for t in ordered_teams}
        for conf in ("AFC", "NFC"):
            conf_teams = [t for t in ordered_teams if conf_map.get(t) == conf]
            if not conf_teams:
                continue
            ranked = sorted(
                conf_teams,
                key=lambda t: (base_wins[t], base_pt_diff[t], tie_noise[t]),
                reverse=True,
            )
            selected = set()
            seen_divs = set()
            for t in ranked:
                div = div_map.get(t)
                if div and div not in seen_divs:
                    seen_divs.add(div)
                    selected.add(t)
            wildcards = [t for t in ranked if t not in selected][:3]
            selected.update(wildcards)
            for t in conf_teams:
                playoff_probs[t] = 100.0 if t in selected else 0.0
        return playoff_probs

    sim_draws = rng.random((n_sims, len(upcoming)))
    home_probs = upcoming["home_win_prob"].fillna(0.5).to_numpy(dtype=float)
    sim_hw = (sim_draws < home_probs).astype(float)
    sim_aw = 1.0 - sim_hw

    sim_st = {t: np.full(n_sims, base_wins.get(t, 0.0), dtype=float) for t in ordered_teams}
    for i, (h, a) in enumerate(
        zip(
            upcoming["home_team"].to_numpy(),
            upcoming["away_team"].to_numpy(),
            strict=False,
        )
    ):
        if h in sim_st:
            sim_st[h] += sim_hw[:, i]
        if a in sim_st:
            sim_st[a] += sim_aw[:, i]
    for t in ordered_teams:
        sim_st[t] += rng.random(n_sims) * 0.1

    for conf in ("AFC", "NFC"):
        conf_teams = [t for t in ordered_teams if conf_map.get(t) == conf]
        if not conf_teams:
            continue
        conf_scores = np.array([sim_st[t] for t in conf_teams], dtype=float)
        made_playoffs = _select_conference_playoff_mask(conf_teams, conf_scores, div_map)
        for i, t in enumerate(conf_teams):
            playoff_probs[t] = float(np.sum(made_playoffs[i, :]) / n_sims * 100.0)

    return playoff_probs


def merge_prediction_ledger(fresh_preds, sched, pred_file="weekly_predictions.csv", backfill=False):
    if not backfill and os.path.exists(pred_file):
        old_preds = pd.read_csv(pred_file).dropna(subset=["model_margin"])

        # Identify games that have already kicked off (result is not null in our master schedule)
        completed_games = sched[sched["result"].notna()]["game_id"].tolist()

        # Lock in the historical predictions for completed games
        locked_preds = old_preds[old_preds["game_id"].isin(completed_games)].copy()

        # Use fresh predictions ONLY for games that haven't happened yet
        upcoming_preds = fresh_preds[~fresh_preds["game_id"].isin(locked_preds["game_id"])]

        # Combine locked past predictions with fresh future predictions
        final_preds = pd.concat([locked_preds, upcoming_preds]).drop_duplicates(
            subset=["game_id"], keep="last"
        )

        # Sync the actual final results back into the ledger so the app can chart them
        final_preds = final_preds.drop(columns=["result"], errors="ignore")
        final_preds = pd.merge(final_preds, sched[["game_id", "result"]], on="game_id", how="left")
    else:
        final_preds = fresh_preds.copy()
    return final_preds


def main(backfill=False):
    run_ts = datetime.datetime.now(datetime.UTC)
    current_year = get_active_nfl_season(run_ts)
    years_to_pull = [current_year - 3, current_year - 2, current_year - 1, current_year]
    print(
        f"[{run_ts.strftime('%Y-%m-%dT%H:%M:%SZ')}] Ingesting data for seasons {years_to_pull}..."
    )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            sched_future = executor.submit(load_nflverse_schedules, years_to_pull)
            pbp_future = executor.submit(load_nflverse_pbp, years_to_pull)
            raw_sched = sched_future.result()
            raw_pbp = pbp_future.result()
    except (OSError, ValueError, KeyError, RuntimeError, pd.errors.EmptyDataError) as e:
        print(f"ERROR pulling nflverse data: {e}", file=sys.stderr)
        sys.exit(1)

    if raw_sched.empty or raw_pbp.empty:
        print(
            "ERROR: Ingested nflverse schedule or play-by-play dataset is empty.", file=sys.stderr
        )
        sys.exit(1)

    sched = raw_sched[raw_sched["game_type"] == "REG"].copy()
    sched = clean_abbr(sched, ["home_team", "away_team"])

    current_completed = sched[(sched["season"] == current_year) & (sched["result"].notna())]
    ranking_year = current_year if len(current_completed) >= 10 else current_year - 1
    all_teams = sorted(set(sched["home_team"].unique()) | set(sched["away_team"].unique()))

    pbp = raw_pbp[(raw_pbp["pass"] == 1) | (raw_pbp["rush"] == 1)].copy()
    pbp = clean_abbr(pbp, ["posteam", "defteam"])

    # -------------------------------------------------------------------------
    # PART A: FEATURE ENGINEERING
    # -------------------------------------------------------------------------
    pbp["is_garbage"] = (pbp["qtr"] == 4) & ((pbp["wp"] > 0.98) | (pbp["wp"] < 0.02))
    pbp = pbp[~pbp["is_garbage"]].copy()

    pbp["is_early_pass"] = ((pbp["pass"] == 1) & (pbp["down"].isin([1.0, 2.0]))).astype(int)
    pbp["is_rush"] = (pbp["rush"] == 1).astype(int)
    pbp["success"] = (pbp["epa"] > 0).astype(int)
    pbp["is_explosive"] = (
        ((pbp["pass"] == 1) & (pbp["yards_gained"] >= 20))
        | ((pbp["rush"] == 1) & (pbp["yards_gained"] >= 12))
    ).astype(int)

    pbp["early_pass_epa"] = np.where(pbp["is_early_pass"] == 1, pbp["epa"], np.nan)
    pbp["rush_epa"] = np.where(pbp["is_rush"] == 1, pbp["epa"], np.nan)

    game_off = _aggregate_team_side(pbp, "posteam", "off")
    game_def = _aggregate_team_side(pbp, "defteam", "def")

    team_games = pd.merge(
        game_off, game_def, on=["game_id", "season", "week", "team"], how="outer"
    ).fillna(0)

    team_games["exp_giveaways"] = team_games["off_ints"] + 0.5 * team_games["off_fumbles"]
    team_games["exp_takeaways"] = team_games["def_ints"] + 0.5 * team_games["def_fumbles"]
    team_games["exp_to_margin"] = team_games["exp_takeaways"] - team_games["exp_giveaways"]
    team_games["actual_to_margin"] = (team_games["def_ints"] + team_games["def_fumbles_lost"]) - (
        team_games["off_ints"] + team_games["off_fumbles_lost"]
    )

    cols_to_expand = list(EXPANDED_TEAM_METRICS)
    team_games = add_pregame_cumulative_features(team_games, cols_to_expand)
    team_games = team_games.sort_values(["season", "week"]).reset_index(drop=True)

    cols_to_expand = [
        "off_epa",
        "off_early_pass_epa",
        "off_rush_epa",
        "off_success",
        "off_explosive",
        "def_epa",
        "def_early_pass_epa",
        "def_rush_epa",
        "def_success",
        "def_explosive",
        "exp_to_margin",
        "actual_to_margin",
    ]

    for c in cols_to_expand:
        team_games[f"cum_{c}"] = team_games.groupby(["season", "team"])[c].transform(
            lambda x: x.expanding().mean().shift(1)
        )

    season_means = team_games.groupby(["season", "team"])[cols_to_expand].mean().reset_index()
    season_means["season"] += 1
    season_means = season_means.rename(columns={c: f"prev_{c}" for c in cols_to_expand})

    team_games = pd.merge(team_games, season_means, on=["season", "team"], how="left")
    for c in cols_to_expand:
        team_games[f"cum_{c}"] = team_games[f"cum_{c}"].fillna(team_games[f"prev_{c}"]).fillna(0)

    home_features = team_games[["game_id", "team"] + [f"cum_{c}" for c in cols_to_expand]].rename(
        columns={"team": "home_team", **{f"cum_{c}": f"home_{c}" for c in cols_to_expand}}
    )
    away_features = team_games[["game_id", "team"] + [f"cum_{c}" for c in cols_to_expand]].rename(
        columns={"team": "away_team", **{f"cum_{c}": f"away_{c}" for c in cols_to_expand}}
    )

    sched = pd.merge(sched, home_features, on=["game_id", "home_team"], how="left")
    sched = pd.merge(sched, away_features, on=["game_id", "away_team"], how="left")

    # -------------------------------------------------------------------------
    # PART B: MODEL TRAINING & LIVE WEIGHT EXTRACTION
    # -------------------------------------------------------------------------
    print("Training Pipelines & Extracting AI Brain Weights...")
    completed = sched[sched["result"].notna()].copy()
    completed = completed.sort_values(by=["season", "week"]).reset_index(drop=True)
    completed = completed.dropna(subset=["home_off_success", "away_off_success"])
    completed["home_win"] = (completed["result"] > 0).astype(int)

    features = (
        ["spread_line", "total_line"]
        + [f"home_{feat}" for feat in TEAM_MODEL_FEATURES]
        + [f"away_{feat}" for feat in TEAM_MODEL_FEATURES]
    )

    X = completed[features].fillna(0)
    features = MODEL_FEATURES
    team_features = TEAM_EFFICIENCY_FEATURES

    feature_medians = compute_feature_medians(completed, features)
    X = impute_features(completed, features, feature_medians, neutral_spread=True)
    X_team = impute_features(completed, team_features, feature_medians, neutral_spread=False)
    y_prob = completed["home_win"]
    y_margin = completed["result"]

    tscv = TimeSeriesSplit(n_splits=5)

    prob_pipe, margin_pipe, team_rating_pipe = build_prediction_pipelines(tscv)
    prob_pipe.fit(X, y_prob)
    margin_pipe.fit(X, y_margin)
    team_rating_pipe.fit(X_team, y_margin)

    # Extract feature weights from the market-free team efficiency model
    try:
        w_df = extract_feature_weights(team_rating_pipe, team_features)
        w_df[FEATURE_WEIGHTS_COLUMNS].to_csv("feature_weights.csv", index=False)
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as e:
        print(f"Could not export feature weights: {e}")

    # Out-of-Sample Logging
    if len(completed) > 50:
        eval_res = evaluate_out_of_sample_prob_model(completed, tscv, features)

        new_metric = pd.DataFrame(
            [
                {
                    "date": run_ts.strftime("%Y-%m-%d"),
                    "accuracy": eval_res["accuracy"],
                    "brier_score": eval_res["brier_score"],
                    "log_loss": eval_res["log_loss"],
                }
            ]
        )

        metrics_file = "model_metrics.csv"
        if os.path.exists(metrics_file):
            try:
                old_m = pd.read_csv(metrics_file)
                if "date" not in old_m.columns:
                    old_m["date"] = run_ts.strftime("%Y-%m-%d")
                m_df = pd.concat([old_m, new_metric]).drop_duplicates(subset=["date"], keep="last")
            except (OSError, ValueError, KeyError, pd.errors.EmptyDataError):
                m_df = new_metric
        else:
            m_df = new_metric
        m_df[MODEL_METRICS_COLUMNS].to_csv(metrics_file, index=False)

    # -------------------------------------------------------------------------
    # PART C: POWER RATINGS (MARKET-FREE NEUTRAL-SITE)
    # -------------------------------------------------------------------------
    latest_metrics = build_latest_team_metrics(team_games, all_teams, ranking_year, cols_to_expand)

    avg_features = X.mean().to_dict()
    ratings = {}
    for t in all_teams:
        mock_game = avg_features.copy()
        mock_game["spread_line"] = 0.0
        mock_game["total_line"] = 45.0
        for feat in TEAM_MODEL_FEATURES:
            mock_game[f"home_{feat}"] = latest_metrics[t][feat]

        mock_df = pd.DataFrame([mock_game])[features]
        expected_pt_diff = margin_pipe.predict(mock_df)[0]
        ratings[t] = 1500.0 + (expected_pt_diff * (400.0 / 14.0))
    avg_team_features = X_team.mean().to_dict()
    ratings = compute_neutral_site_ratings(
        team_rating_pipe, all_teams, latest_metrics, avg_team_features, team_features
    )

    # -------------------------------------------------------------------------
    # PART D: PREDICTIONS & IMMUTABLE LEDGER
    # -------------------------------------------------------------------------
    print("Generating Season Predictions & Saving Immutable Ledger...")
    season_games = sched[sched["season"] == current_year].copy()
    playoff_probs = dict.fromkeys(all_teams, 50.0)

    if not season_games.empty:
        for t in all_teams:
            season_games[f"home_{t}"] = season_games["home_team"] == t
            for prefix, col in [("home", "home_team"), ("away", "away_team")]:
                for feat in TEAM_MODEL_FEATURES:
                    season_games.loc[season_games[col] == t, f"{prefix}_{feat}"] = latest_metrics[
                        t
                    ][feat]

        season_games = build_season_predictions(
            season_games, prob_pipe, margin_pipe, feature_medians, features
        )

        fresh_preds = season_games[
            [c for c in WEEKLY_PREDICTIONS_COLUMNS if c in season_games.columns]
        ]

        # IMMUTABLE LEDGER LOGIC: Never overwrite past predictions unless --backfill is passed.
        pred_file = "weekly_predictions.csv"
        final_preds = merge_prediction_ledger(
            fresh_preds, sched, pred_file=pred_file, backfill=backfill
        )

        final_preds[[c for c in WEEKLY_PREDICTIONS_COLUMNS if c in final_preds.columns]].to_csv(
            pred_file, index=False
        )
        print("Exported Immutable Prediction Ledger to weekly_predictions.csv.")

        # Playoff Seeding & Monte Carlo Simulation
        playoff_probs = simulate_playoff_probabilities(season_games, all_teams)

    # -------------------------------------------------------------------------
    # PART E: EXPORT RANKINGS
    # -------------------------------------------------------------------------
    rank_games_hist = sched[(sched["season"] == ranking_year) & (sched["result"].notna())]
    hist_wins = dict.fromkeys(all_teams, 0.0)
    hist_gms = dict.fromkeys(all_teams, 0)
    for _, g in rank_games_hist.iterrows():
        h, a, res = g["home_team"], g["away_team"], g["result"]
        hist_gms[h] += 1
        hist_gms[a] += 1
        if res > 0:
            hist_wins[h] += 1.0
        elif res < 0:
            hist_wins[a] += 1.0
        else:
            hist_wins[h] += 0.5
            hist_wins[a] += 0.5

    team_sos = {}
    for t in all_teams:
        opps = sched[
            (sched["season"] == ranking_year)
            & ((sched["home_team"] == t) | (sched["away_team"] == t))
        ]
        opp_list = [
            r["away_team"] if r["home_team"] == t else r["home_team"] for _, r in opps.iterrows()
        ]
        o_pts = sum([hist_wins.get(o, 0.0) for o in opp_list])
        o_gms = sum([hist_gms.get(o, 0) for o in opp_list])
        team_sos[t] = f".{round((o_pts / o_gms) * 1000):03d}" if o_gms > 0 else ".500"

    to_margin = compute_ranking_year_turnover_margin(raw_pbp, ranking_year)

    ranking_rows = [
        {
            "abbr": t,
            "raw_off": latest_metrics[t]["off_epa"],
            "raw_def": latest_metrics[t]["def_epa"],
            "OffEPA": (
                round(float(latest_metrics[t]["off_epa"]), 4)
                if pd.notna(latest_metrics[t]["off_epa"])
                else np.nan
            ),
            "DefEPA": (
                round(float(latest_metrics[t]["def_epa"]), 4)
                if pd.notna(latest_metrics[t]["def_epa"])
                else np.nan
            ),
            "Conf": TEAM_CONF.get(t, ""),
            "Div": TEAM_DIV.get(t, ""),
            "TO": int(to_margin.get(t, 0)),
            "SOS": team_sos.get(t, ".500"),
            "Rating": round(ratings[t], 1),
            "BasePlayoff": round(playoff_probs[t], 1),
        }
        for t in all_teams
    ]

    rank_df = pd.DataFrame(ranking_rows)
    if not rank_df.empty:
        rank_df["Off"] = rank_df["raw_off"].rank(ascending=False, method="min").astype(int)
        rank_df["Def"] = rank_df["raw_def"].rank(ascending=True, method="min").astype(int)
        rank_df[TEAM_RANKINGS_COLUMNS].to_csv("team_rankings.csv", index=False)

    # -------------------------------------------------------------------------
    # PART F: WRITE DATA FRESHNESS MANIFEST (portfolio-data-contract v2)
    # -------------------------------------------------------------------------
    import hashlib

    dataset_specs = [
        (
            "weekly_predictions",
            "weekly_predictions.csv",
            "nflverse Play-by-Play & Schedule Walk-Forward Predictions",
        ),
        ("team_rankings", "team_rankings.csv", "nflverse EPA Team Power Rankings"),
        (
            "model_metrics",
            "model_metrics.csv",
            "Out-of-Time Walk-Forward Model Calibration Metrics",
        ),
        (
            "feature_weights",
            "feature_weights.csv",
            "Logistic Win-Probability Model Feature Weights",
        ),
    ]
    run_ts_iso = run_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    output_files = list(OUTPUT_CSV_SCHEMAS.keys())
    row_counts = {}
    for _, filename, _ in dataset_specs:
        if os.path.exists(filename):
            row_counts[filename] = len(pd.read_csv(filename))
        else:
            row_counts[filename] = 0

    latest_completed_week = 0
    if os.path.exists("weekly_predictions.csv"):
        preds_check = pd.read_csv("weekly_predictions.csv")
        completed_season = preds_check[
            (preds_check["season"] == current_year) & (preds_check["result"].notna())
        ]
        if not completed_season.empty:
            latest_completed_week = int(completed_season["week"].max())

    vintage_label = f"{int(current_year)} Season (Week {latest_completed_week})"
    datasets_v2 = []
    for dataset_id, filename, source_name in dataset_specs:
        sha256_hex = None
        if os.path.exists(filename):
            with open(filename, "rb") as fh:
                sha256_hex = hashlib.sha256(fh.read()).hexdigest()
        datasets_v2.append(
            {
                "dataset_id": dataset_id,
                "file": filename,
                "source_name": source_name,
                "upstream_url": "https://github.com/nflverse/nflverse-data/releases",
                "vintage": vintage_label,
                "record_count": row_counts[filename],
                "refreshed_at_utc": run_ts_iso if sha256_hex else None,
                "max_age_days": 14,
                "sha256": sha256_hex,
                "provenance_status": "verified"
                if sha256_hex and row_counts[filename] > 0
                else "missing",
            }
        )

    manifest = {
        "schema_version": 2,
        "contract_version": "2.0",
        "repository": "redaxelnos/nfl-success-map",
        "generated_at_utc": run_ts_iso,
        "last_run_utc": run_ts_iso,
        "season": int(current_year),
        "seasons_ingested": [int(y) for y in years_to_pull],
        "latest_completed_week": latest_completed_week,
        "row_counts": row_counts,
        "datasets": datasets_v2,
    }
    with open(MANIFEST_FILE, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
        mf.write("\n")
    print(
        f"Exported pipeline manifest to {MANIFEST_FILE} (season={current_year}, latest_completed_week={latest_completed_week})."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Update NFL prediction model, power ratings, and weekly odds."
    )
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="Recompute and overwrite historical completed rows in weekly_predictions.csv (one-time repair).",
    )
    args = parser.parse_args()
    main(backfill=args.backfill)
