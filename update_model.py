import datetime
import json
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nfl_utils import clean_abbr

DEFAULT_NFLVERSE_SCHEDULE_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"
)
FALLBACK_NFLVERSE_SCHEDULE_URL = (
    "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
)
DEFAULT_NFLVERSE_PBP_URL_TEMPLATE = (
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.parquet"
)
FALLBACK_NFLVERSE_PBP_CSV_GZ_URL_TEMPLATE = (
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.csv.gz"
)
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

NFL_ABBR_MAP = {"LA": "LAR", "OAK": "LV", "SD": "LAC", "WSH": "WAS", "STL": "LAR"}
AFC_TEAMS = {
    "BAL",
    "BUF",
    "CIN",
    "CLE",
    "DEN",
    "HOU",
    "IND",
    "JAX",
    "KC",
    "LAC",
    "LV",
    "MIA",
    "NE",
    "NYJ",
    "PIT",
    "TEN",
}
NFC_TEAMS = {
    "ARI",
    "ATL",
    "CAR",
    "CHI",
    "DAL",
    "DET",
    "GB",
    "LAR",
    "MIN",
    "NO",
    "NYG",
    "PHI",
    "SEA",
    "SF",
    "TB",
    "WAS",
}
TEAM_CONF = dict.fromkeys(AFC_TEAMS, "AFC")
TEAM_CONF.update(dict.fromkeys(NFC_TEAMS, "NFC"))

AFC_TEAMS = {'BAL', 'BUF', 'CIN', 'CLE', 'DEN', 'HOU', 'IND', 'JAX', 'KC', 'LAC', 'LV', 'MIA', 'NE', 'NYJ', 'PIT', 'TEN'}
NFC_TEAMS = {'ARI', 'ATL', 'CAR', 'CHI', 'DAL', 'DET', 'GB', 'LAR', 'MIN', 'NO', 'NYG', 'PHI', 'SEA', 'SF', 'TB', 'WAS'}
TEAM_CONF = {t: 'AFC' for t in AFC_TEAMS}
TEAM_CONF.update({t: 'NFC' for t in NFC_TEAMS})

TEAM_MODEL_FEATURES = (
    'off_early_pass_epa',
    'off_rush_epa',
    'off_success',
    'off_explosive',
    'def_early_pass_epa',
    'def_rush_epa',
    'def_success',
    'def_explosive',
    'exp_to_margin',
)


def _aggregate_team_side(pbp_df, team_col, prefix):
    return pbp_df.groupby(['game_id', 'season', 'week', team_col]).agg(**{
        f'{prefix}_early_pass_epa': ('early_pass_epa', 'mean'),
        f'{prefix}_rush_epa': ('rush_epa', 'mean'),
        f'{prefix}_success': ('success', 'mean'),
        f'{prefix}_explosive': ('is_explosive', 'mean'),
        f'{prefix}_ints': ('interception', 'sum'),
        f'{prefix}_fumbles': ('fumble', 'sum'),
        f'{prefix}_fumbles_lost': ('fumble_lost', 'sum'),
    }).reset_index().rename(columns={team_col: 'team'})
DEFAULT_TOTAL_LINE = 45.0

MARKET_FEATURES = ['spread_line', 'total_line']
TEAM_EFFICIENCY_FEATURES = [
    'home_off_early_pass_epa', 'home_off_rush_epa', 'home_off_success', 'home_off_explosive',
    'home_def_early_pass_epa', 'home_def_rush_epa', 'home_def_success', 'home_def_explosive', 'home_exp_to_margin',
    'away_off_early_pass_epa', 'away_off_rush_epa', 'away_off_success', 'away_off_explosive',
    'away_def_early_pass_epa', 'away_def_rush_epa', 'away_def_success', 'away_def_explosive', 'away_exp_to_margin',
]
MODEL_FEATURES = MARKET_FEATURES + TEAM_EFFICIENCY_FEATURES


def clean_abbr(df, cols):
    for col in cols:
        if col in df.columns:
            df[col] = df[col].replace(NFL_ABBR_MAP)
    return df


def get_active_nfl_season(now=None):
    """Apply the August season boundary so Jan/Feb runs query the active NFL season."""
    if now is None:
        now = datetime.datetime.now(datetime.timezone.utc)
    return now.year if now.month >= 8 else now.year - 1


def _fetch_schedule_csv(url, years):
    try:
        sched_df = pd.read_csv(url, low_memory=False)
        filtered = sched_df[sched_df["season"].isin(years)].copy()
        if not filtered.empty:
            return filtered, None
        return None, f"{url}: returned 0 rows for seasons {years}"
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ) as e:
        return None, f"{url}: {e}"


def load_nflverse_schedules(years, schedule_url=None):
    custom_url = schedule_url or os.environ.get("NFLVERSE_SCHEDULE_URL")
    candidate_urls = (
        [custom_url]
        if custom_url
        else [DEFAULT_NFLVERSE_SCHEDULE_URL, FALLBACK_NFLVERSE_SCHEDULE_URL]
    )
    errors = []
    for url in candidate_urls:
        filtered, err = _fetch_schedule_csv(url, years)
        if filtered is not None:
            return filtered
        if err:
            errors.append(err)
    raise RuntimeError("Failed to load nflverse schedules: " + "; ".join(errors))


def load_nflverse_pbp(years, pbp_url_template=None):
    custom_template = pbp_url_template or os.environ.get("NFLVERSE_PBP_URL_TEMPLATE")
    frames = []
    for year in years:
        season_df = None
        errors = []
        parquet_url = (custom_template or DEFAULT_NFLVERSE_PBP_URL_TEMPLATE).format(year=year)
        try:
            season_df = pd.read_parquet(parquet_url, columns=PBP_COLUMNS)
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            ImportError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as e:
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
                    pd.errors.ParserError,
                    pd.errors.EmptyDataError,
                ) as csv_err:
                    errors.append(f"{csv_url}: {csv_err}")

        if season_df is None or season_df.empty:
            detail = "; ".join(errors) if errors else "returned 0 rows"
            raise RuntimeError(f"Failed to load nflverse play-by-play data for {year}: {detail}")
        frames.append(season_df)

    if not frames:
        raise RuntimeError(f"No play-by-play datasets loaded for seasons {years}")

    pbp_df = pd.concat(frames, ignore_index=True)
    if pbp_df.empty:
        raise RuntimeError(f"Concatenated play-by-play dataset is empty for seasons {years}")
    return pbp_df


def main():
def compute_feature_medians(train_df, features=MODEL_FEATURES):
    medians = {}
    for col in features:
        if col in train_df.columns:
            med = train_df[col].median()
        else:
            med = np.nan
        if pd.isna(med):
            medians[col] = DEFAULT_TOTAL_LINE if col == 'total_line' else 0.0
        else:
            medians[col] = float(med)
    return medians


def impute_features(df, features, feature_medians, neutral_spread=False):
    imputed = df[features].copy()
    for col in features:
        if neutral_spread and col == 'spread_line':
            fill_val = 0.0
        elif col == 'total_line':
            fill_val = feature_medians.get('total_line', DEFAULT_TOTAL_LINE)
        else:
            fill_val = feature_medians.get(col, 0.0)
        imputed[col] = imputed[col].fillna(fill_val)
    return imputed


def build_prediction_pipelines(tscv):
    prob_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', LogisticRegressionCV(Cs=10, cv=tscv, scoring='neg_log_loss', max_iter=1000, random_state=42)),
    ])
    margin_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', RidgeCV(cv=tscv)),
    ])
    team_rating_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', RidgeCV(cv=tscv)),
    ])
    return prob_pipe, margin_pipe, team_rating_pipe


def extract_feature_weights(team_rating_pipe, team_features=TEAM_EFFICIENCY_FEATURES):
    coefs = team_rating_pipe.named_steps['model'].coef_
    imp_dict = {}
    for feat, w in zip(team_features, coefs):
        base_name = feat.replace('home_', '').replace('away_', '').replace('_', ' ').title()
        imp_dict[base_name] = imp_dict.get(base_name, 0.0) + abs(float(w))
    return pd.DataFrame(
        list(imp_dict.items()), columns=['Feature', 'Importance']
    ).sort_values('Importance', ascending=False).reset_index(drop=True)


def compute_neutral_site_ratings(team_rating_pipe, all_teams, latest_metrics, avg_team_features, team_features=TEAM_EFFICIENCY_FEATURES):
    metric_keys = [
        'off_early_pass_epa', 'off_rush_epa', 'off_success', 'off_explosive',
        'def_early_pass_epa', 'def_rush_epa', 'def_success', 'def_explosive', 'exp_to_margin',
    ]
    ratings = {}
    for t in all_teams:
        mock_home = avg_team_features.copy()
        mock_away = avg_team_features.copy()
        for key in metric_keys:
            mock_home[f'home_{key}'] = latest_metrics[t][key]
            mock_away[f'away_{key}'] = latest_metrics[t][key]

        mock_df = pd.DataFrame([mock_home, mock_away])[team_features]
        preds = team_rating_pipe.predict(mock_df)
        # Average home and away perspectives vs league-average opponent to cancel home-field advantage
        expected_pt_diff = 0.5 * (float(preds[0]) - float(preds[1]))
        ratings[t] = 1500.0 + (expected_pt_diff * (400.0 / 14.0))
    return ratings


def build_season_predictions(season_games, prob_pipe, margin_pipe, feature_medians, features=MODEL_FEATURES):
    scored = season_games.copy()
    X_season = impute_features(scored, features, feature_medians, neutral_spread=True)

    probs = prob_pipe.predict_proba(X_season)
    scored['home_win_prob'] = probs[:, 1]
    scored['away_win_prob'] = probs[:, 0]
    scored['model_margin'] = margin_pipe.predict(X_season)
    # nflverse spread_line is positive when the home team is favored (matching app.py)
    scored['market_margin'] = scored['spread_line']
    scored['home_edge'] = np.where(
        scored['market_margin'].notna(),
        scored['model_margin'] - scored['market_margin'],
        np.nan,
    )
    return scored


def merge_prediction_ledger(fresh_preds, sched, pred_file="weekly_predictions.csv", backfill=False):
    if not backfill and os.path.exists(pred_file):
        old_preds = pd.read_csv(pred_file).dropna(subset=['model_margin'])

        # Identify games that have already kicked off (result is not null in our master schedule)
        completed_games = sched[sched['result'].notna()]['game_id'].tolist()

        # Lock in the historical predictions for completed games
        locked_preds = old_preds[old_preds['game_id'].isin(completed_games)].copy()

        # Use fresh predictions ONLY for games that haven't happened yet
        upcoming_preds = fresh_preds[~fresh_preds['game_id'].isin(locked_preds['game_id'])]

        # Combine locked past predictions with fresh future predictions
        final_preds = pd.concat([locked_preds, upcoming_preds]).drop_duplicates(subset=['game_id'], keep='last')

        # Sync the actual final results back into the ledger so the app can chart them
        final_preds = final_preds.drop(columns=['result'], errors='ignore')
        final_preds = pd.merge(final_preds, sched[['game_id', 'result']], on='game_id', how='left')
    else:
        final_preds = fresh_preds.copy()
    return final_preds


def main(backfill=False):
    run_ts = datetime.datetime.now(datetime.timezone.utc)
    current_year = get_active_nfl_season(run_ts)
    years_to_pull = [current_year - 3, current_year - 2, current_year - 1, current_year]
    print(
        f"[{run_ts.strftime('%Y-%m-%dT%H:%M:%SZ')}] Ingesting data for seasons {years_to_pull}..."
    )

    try:
        raw_sched = load_nflverse_schedules(years_to_pull)
        raw_pbp = load_nflverse_pbp(years_to_pull)
    except (RuntimeError, OSError, ValueError) as e:
        print(f"ERROR pulling nflverse data: {e}", file=sys.stderr)
        sys.exit(1)

    if raw_sched.empty or raw_pbp.empty:
        print(
            "ERROR: Ingested nflverse schedule or play-by-play dataset is empty.", file=sys.stderr
        )
        sys.exit(1)

    sched = raw_sched[raw_sched["game_type"] == "REG"].copy()
    sched = clean_abbr(sched, ["home_team", "away_team"])

    pbp = raw_pbp[(raw_pbp["pass"] == 1) | (raw_pbp["rush"] == 1)].copy()
    pbp = clean_abbr(pbp, ["posteam", "defteam"])
    raw_pbp_clean = clean_abbr(raw_pbp.copy(), ["posteam", "defteam"])

    current_completed = sched[(sched["season"] == current_year) & (sched["result"].notna())]
    ranking_year = current_year if len(current_completed) >= 10 else current_year - 1
    all_teams = sorted(set(sched["home_team"].unique()) | set(sched["away_team"].unique()))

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

    game_off = (
        pbp.groupby(["game_id", "season", "week", "posteam"])
        .agg(
            off_early_pass_epa=("early_pass_epa", "mean"),
            off_rush_epa=("rush_epa", "mean"),
            off_success=("success", "mean"),
            off_explosive=("is_explosive", "mean"),
            off_ints=("interception", "sum"),
            off_fumbles=("fumble", "sum"),
            off_fumbles_lost=("fumble_lost", "sum"),
        )
        .reset_index()
        .rename(columns={"posteam": "team"})
    )

    game_def = (
        pbp.groupby(["game_id", "season", "week", "defteam"])
        .agg(
            def_early_pass_epa=("early_pass_epa", "mean"),
            def_rush_epa=("rush_epa", "mean"),
            def_success=("success", "mean"),
            def_explosive=("is_explosive", "mean"),
            def_ints=("interception", "sum"),
            def_fumbles=("fumble", "sum"),
            def_fumbles_lost=("fumble_lost", "sum"),
        )
        .reset_index()
        .rename(columns={"defteam": "team"})
    )

    team_games = pd.merge(
        game_off, game_def, on=["game_id", "season", "week", "team"], how="outer"
    ).fillna(0)

    team_games["exp_giveaways"] = team_games["off_ints"] + 0.5 * team_games["off_fumbles"]
    team_games["exp_takeaways"] = team_games["def_ints"] + 0.5 * team_games["def_fumbles"]
    team_games["exp_to_margin"] = team_games["exp_takeaways"] - team_games["exp_giveaways"]
    team_games["actual_to_margin"] = (team_games["def_ints"] + team_games["def_fumbles_lost"]) - (
        team_games["off_ints"] + team_games["off_fumbles_lost"]
    )

    team_games = team_games.sort_values(["season", "week"]).reset_index(drop=True)

    cols_to_expand = [
        "off_early_pass_epa",
        "off_rush_epa",
        "off_success",
        "off_explosive",
        "def_early_pass_epa",
        "def_rush_epa",
        "def_success",
        "def_explosive",
        "exp_to_margin",
        "actual_to_margin",
    ]
    pbp['is_garbage'] = ((pbp['qtr'] == 4) & ((pbp['wp'] > 0.98) | (pbp['wp'] < 0.02)))
    pbp = pbp[~pbp['is_garbage']].copy()
    
    pbp['is_early_pass'] = ((pbp['pass'] == 1) & (pbp['down'].isin([1.0, 2.0]))).astype(int)
    pbp['is_rush'] = (pbp['rush'] == 1).astype(int)
    pbp['success'] = (pbp['epa'] > 0).astype(int)
    pbp['is_explosive'] = (((pbp['pass'] == 1) & (pbp['yards_gained'] >= 20)) | ((pbp['rush'] == 1) & (pbp['yards_gained'] >= 12))).astype(int)
    
    pbp['early_pass_epa'] = np.where(pbp['is_early_pass'] == 1, pbp['epa'], np.nan)
    pbp['rush_epa'] = np.where(pbp['is_rush'] == 1, pbp['epa'], np.nan)

    game_off = _aggregate_team_side(pbp, 'posteam', 'off')
    game_def = _aggregate_team_side(pbp, 'defteam', 'def')
    
    team_games = pd.merge(game_off, game_def, on=['game_id', 'season', 'week', 'team'], how='outer').fillna(0)
    
    team_games['exp_giveaways'] = team_games['off_ints'] + 0.5 * team_games['off_fumbles']
    team_games['exp_takeaways'] = team_games['def_ints'] + 0.5 * team_games['def_fumbles']
    team_games['exp_to_margin'] = team_games['exp_takeaways'] - team_games['exp_giveaways']
    team_games['actual_to_margin'] = (team_games['def_ints'] + team_games['def_fumbles_lost']) - (team_games['off_ints'] + team_games['off_fumbles_lost'])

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

    features = [
        "spread_line",
        "total_line",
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

    X = completed[features].fillna(0)
    y_prob = completed["home_win"]
    y_margin = completed["result"]

    tscv = TimeSeriesSplit(n_splits=5)

    prob_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegressionCV(
                    Cs=10, cv=tscv, scoring="neg_log_loss", max_iter=1000, random_state=42
                ),
            ),
        ]
    )
    prob_pipe.fit(X, y_prob)

    margin_pipe = Pipeline([("scaler", StandardScaler()), ("model", RidgeCV(cv=tscv))])
    completed = sched[sched['result'].notna()].copy()
    completed = completed.sort_values(by=['season', 'week']).reset_index(drop=True)
    completed = completed.dropna(subset=['home_off_success', 'away_off_success'])
    completed['home_win'] = (completed['result'] > 0).astype(int)
    
    features = (
        ['spread_line', 'total_line']
        + [f'home_{feat}' for feat in TEAM_MODEL_FEATURES]
        + [f'away_{feat}' for feat in TEAM_MODEL_FEATURES]
    )
    
    X = completed[features].fillna(0)
    features = MODEL_FEATURES
    team_features = TEAM_EFFICIENCY_FEATURES

    feature_medians = compute_feature_medians(completed, features)
    X = impute_features(completed, features, feature_medians, neutral_spread=True)
    X_team = impute_features(completed, team_features, feature_medians, neutral_spread=False)
    y_prob = completed['home_win']
    y_margin = completed['result']

    tscv = TimeSeriesSplit(n_splits=5)

    prob_pipe, margin_pipe, team_rating_pipe = build_prediction_pipelines(tscv)
    prob_pipe.fit(X, y_prob)
    margin_pipe.fit(X, y_margin)
    team_rating_pipe.fit(X_team, y_margin)

    # Extract feature weights from the market-free team efficiency model
    try:
        coefs = margin_pipe.named_steps["model"].coef_
        imp_dict = {}
        for feat, w in zip(features, coefs, strict=False):
            base_name = feat.replace("home_", "").replace("away_", "").replace("_", " ").title()
            if base_name not in imp_dict:
                imp_dict[base_name] = 0.0
            imp_dict[base_name] += abs(w)

        w_df = pd.DataFrame(list(imp_dict.items()), columns=["Feature", "Importance"]).sort_values(
            "Importance", ascending=False
        )
        w_df = extract_feature_weights(team_rating_pipe, team_features)
        w_df.to_csv("feature_weights.csv", index=False)
    except (AttributeError, KeyError, ValueError, TypeError, OSError) as e:
        print(f"Could not export feature weights: {e}")

    # Out-of-Sample Logging
    if len(completed) > 50:
        split_idx = int(len(completed) * 0.8)
        X_raw = completed[features]
        X_train, X_test = X_raw.iloc[:split_idx], X_raw.iloc[split_idx:]
        y_train, y_test = y_prob.iloc[:split_idx], y_prob.iloc[split_idx:]

        eval_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegressionCV(Cs=10, cv=tscv, max_iter=1000)),
            ]
        )
        
        eval_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('model', LogisticRegressionCV(Cs=10, cv=tscv, max_iter=1000)),
        ])
        eval_pipe.fit(X_train, y_train)
        preds = eval_pipe.predict(X_test)
        probs = eval_pipe.predict_proba(X_test)[:, 1]

        new_metric = pd.DataFrame(
            [
                {
                    "date": run_ts.strftime("%Y-%m-%d"),
                    "accuracy": float(accuracy_score(y_test, preds)),
                    "brier_score": float(brier_score_loss(y_test, probs)),
                    "log_loss": float(log_loss(y_test, probs)),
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
            except (OSError, ValueError, KeyError, pd.errors.ParserError, pd.errors.EmptyDataError):
                m_df = new_metric
        else:
            m_df = new_metric
        m_df.to_csv(metrics_file, index=False)

    # -------------------------------------------------------------------------
    # PART C: POWER RATINGS (MARKET-FREE NEUTRAL-SITE)
    # -------------------------------------------------------------------------
    latest_metrics = {}
    for t in all_teams:
        curr = team_games[(team_games["season"] == ranking_year) & (team_games["team"] == t)]
        if not curr.empty:
            latest_metrics[t] = {c: curr[f"cum_{c}"].iloc[-1] for c in cols_to_expand}
        else:
            prev = team_games[
                (team_games["season"] == ranking_year - 1) & (team_games["team"] == t)
            ]
            latest_metrics[t] = {
                c: prev[f"cum_{c}"].iloc[-1] if not prev.empty else 0.0 for c in cols_to_expand
            }
            prev = team_games[(team_games['season'] == ranking_year - 1) & (team_games['team'] == t)]
            latest_metrics[t] = {c: prev[f'cum_{c}'].iloc[-1] if not prev.empty else 0.0 for c in cols_to_expand}

    avg_features = X.mean().to_dict()
    ratings = {}
    for t in all_teams:
        mock_game = avg_features.copy()
        mock_game["spread_line"] = 0.0
        mock_game["total_line"] = 45.0
        mock_game["home_off_early_pass_epa"] = latest_metrics[t]["off_early_pass_epa"]
        mock_game["home_off_rush_epa"] = latest_metrics[t]["off_rush_epa"]
        mock_game["home_off_success"] = latest_metrics[t]["off_success"]
        mock_game["home_off_explosive"] = latest_metrics[t]["off_explosive"]
        mock_game["home_def_early_pass_epa"] = latest_metrics[t]["def_early_pass_epa"]
        mock_game["home_def_rush_epa"] = latest_metrics[t]["def_rush_epa"]
        mock_game["home_def_success"] = latest_metrics[t]["def_success"]
        mock_game["home_def_explosive"] = latest_metrics[t]["def_explosive"]
        mock_game["home_exp_to_margin"] = latest_metrics[t]["exp_to_margin"]

        mock_game['spread_line'] = 0.0 
        mock_game['total_line'] = 45.0 
        for feat in TEAM_MODEL_FEATURES:
            mock_game[f'home_{feat}'] = latest_metrics[t][feat]
        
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
                season_games.loc[season_games[col] == t, f"{prefix}_off_early_pass_epa"] = (
                    latest_metrics[t]["off_early_pass_epa"]
                )
                season_games.loc[season_games[col] == t, f"{prefix}_off_rush_epa"] = latest_metrics[
                    t
                ]["off_rush_epa"]
                season_games.loc[season_games[col] == t, f"{prefix}_off_success"] = latest_metrics[
                    t
                ]["off_success"]
                season_games.loc[season_games[col] == t, f"{prefix}_off_explosive"] = (
                    latest_metrics[t]["off_explosive"]
                )
                season_games.loc[season_games[col] == t, f"{prefix}_def_early_pass_epa"] = (
                    latest_metrics[t]["def_early_pass_epa"]
                )
                season_games.loc[season_games[col] == t, f"{prefix}_def_rush_epa"] = latest_metrics[
                    t
                ]["def_rush_epa"]
                season_games.loc[season_games[col] == t, f"{prefix}_def_success"] = latest_metrics[
                    t
                ]["def_success"]
                season_games.loc[season_games[col] == t, f"{prefix}_def_explosive"] = (
                    latest_metrics[t]["def_explosive"]
                )
                season_games.loc[season_games[col] == t, f"{prefix}_exp_to_margin"] = (
                    latest_metrics[t]["exp_to_margin"]
                )

        X_season = season_games[features].fillna(0)

        probs = prob_pipe.predict_proba(X_season)
        season_games["home_win_prob"] = probs[:, 1]
        season_games["away_win_prob"] = probs[:, 0]
        season_games["model_margin"] = margin_pipe.predict(X_season)
        season_games["market_margin"] = -season_games["spread_line"]
        season_games["home_edge"] = season_games["model_margin"] - season_games[
            "market_margin"
        ].fillna(0)

        out_cols = [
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
            season_games[f'home_{t}'] = season_games['home_team'] == t
            for prefix, col in [('home', 'home_team'), ('away', 'away_team')]:
                for feat in TEAM_MODEL_FEATURES:
                    season_games.loc[season_games[col] == t, f'{prefix}_{feat}'] = latest_metrics[t][feat]

        season_games = build_season_predictions(
            season_games, prob_pipe, margin_pipe, feature_medians, features
        )
        
        out_cols = ['game_id', 'season', 'week', 'home_team', 'away_team', 'home_win_prob', 'away_win_prob', 'model_margin', 'market_margin', 'home_edge', 'result']
        fresh_preds = season_games[[c for c in out_cols if c in season_games.columns]]

        # IMMUTABLE LEDGER LOGIC: Never overwrite past predictions unless --backfill is passed.
        pred_file = "weekly_predictions.csv"
        if os.path.exists(pred_file):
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
            final_preds = pd.merge(
                final_preds, sched[["game_id", "result"]], on="game_id", how="left"
            )
        else:
            final_preds = fresh_preds
        final_preds = merge_prediction_ledger(fresh_preds, sched, pred_file=pred_file, backfill=backfill)

        final_preds.to_csv(pred_file, index=False)
        print("Exported Immutable Prediction Ledger to weekly_predictions.csv.")

        # Monte Carlo Simulation
        upcoming = season_games[season_games["result"].isna()]
        if not upcoming.empty:
            base_wins = dict.fromkeys(all_teams, 0.0)
            for _, g in season_games[season_games["result"].notna()].iterrows():
                if g["result"] > 0:
                    base_wins[g["home_team"]] += 1.0
                elif g["result"] < 0:
                    base_wins[g["away_team"]] += 1.0
                else:
                    base_wins[g["home_team"]] += 0.5
                    base_wins[g["away_team"]] += 0.5

            n_sims = 10000
            sim_draws = np.random.rand(n_sims, len(upcoming))
            sim_hw = (sim_draws < upcoming["home_win_prob"].values).astype(float)
            sim_aw = 1.0 - sim_hw

            sim_st = {t: np.full(n_sims, base_wins.get(t, 0.0)) for t in all_teams}
            for i, (h, a) in enumerate(
                zip(upcoming["home_team"].values, upcoming["away_team"].values, strict=False)
            ):
                sim_st[h] += sim_hw[:, i]
                sim_st[a] += sim_aw[:, i]
            for t in all_teams:
                sim_st[t] += np.random.rand(n_sims) * 0.1

            afc_m = np.array(
                [sim_st[t] for t in [x for x in all_teams if TEAM_CONF.get(x) == "AFC"]]
            )
            nfc_m = np.array(
                [sim_st[t] for t in [x for x in all_teams if TEAM_CONF.get(x) == "NFC"]]
            )
            afc_p = afc_m >= np.partition(afc_m, -7, axis=0)[-7, :]
            nfc_p = nfc_m >= np.partition(nfc_m, -7, axis=0)[-7, :]

            for i, t in enumerate([x for x in all_teams if TEAM_CONF.get(x) == "AFC"]):
                playoff_probs[t] = (np.sum(afc_p[i, :]) / n_sims) * 100.0
            for i, t in enumerate([x for x in all_teams if TEAM_CONF.get(x) == "NFC"]):
                playoff_probs[t] = (np.sum(nfc_p[i, :]) / n_sims) * 100.0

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

    to_pbp = raw_pbp_clean[raw_pbp_clean["season"] == ranking_year]
    to_take = (
        to_pbp.groupby("defteam")["interception"].sum()
        + to_pbp.groupby("defteam")["fumble_lost"].sum()
    )
    to_give = (
        to_pbp.groupby("posteam")["interception"].sum()
        + to_pbp.groupby("posteam")["fumble_lost"].sum()
    )
    to_margin = (to_take.fillna(0) - to_give.fillna(0)).to_dict()

    ranking_rows = [
        {
            "abbr": t,
            "raw_off": latest_metrics[t]["off_early_pass_epa"],
            "raw_def": latest_metrics[t]["def_success"],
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
        rank_df[["abbr", "Off", "Def", "TO", "SOS", "Rating", "BasePlayoff"]].to_csv(
            "team_rankings.csv", index=False
        )

    # -------------------------------------------------------------------------
    # PART F: WRITE DATA FRESHNESS MANIFEST
    # -------------------------------------------------------------------------
    output_files = [
        "weekly_predictions.csv",
        "team_rankings.csv",
        "model_metrics.csv",
        "feature_weights.csv",
    ]
    row_counts = {}
    for filename in output_files:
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

    manifest = {
        "last_run_utc": run_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "season": int(current_year),
        "seasons_ingested": [int(y) for y in years_to_pull],
        "latest_completed_week": latest_completed_week,
        "row_counts": row_counts,
    }
    with open(MANIFEST_FILE, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
        mf.write("\n")
    print(
        f"Exported pipeline manifest to {MANIFEST_FILE} (season={current_year}, latest_completed_week={latest_completed_week})."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Update NFL prediction model, power ratings, and weekly odds.")
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="Recompute and overwrite historical completed rows in weekly_predictions.csv (one-time repair).",
    )
    args = parser.parse_args()
    main(backfill=args.backfill)
