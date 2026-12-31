"""Runtime against-the-spread (ATS) and edge-tier audit module over weekly predictions.

This standalone pure-Python module provides:
- Shared ``market_margin`` sign-convention normalization and ``game_id`` deduplication
  so ``slate_board.py`` and ATS grading always agree with ``update_model.py``
  (positive ``market_margin`` favors the home team, matching ``model_margin``,
  ``result``, and nflverse ``spread_line``).
- Per-game ATS grading (``Cover``, ``Loss``, ``Push``, or ``N/A``) with flat-bet
  profit/loss at standard ``-110`` odds.
- League-wide and team-level ATS summaries (W-L-P record, ATS win rate excluding
  pushes and zero-edge games, flat-bet ROI, Model MAE vs. Market MAE).
- Edge-tier breakdowns aligned with the Weekly Slate Board thresholds
  (``All``, ``>= 1.5 pts``, ``>= 2.0 pts``, ``>= 3.0 pts``) with small-sample labels.
- Weekly cumulative ATS trend series for accessible charting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NFL_ABBR_MAP: dict[str, str] = {
    "LA": "LAR",
    "OAK": "LV",
    "SD": "LAC",
    "WSH": "WAS",
    "STL": "LAR",
}

MIN_EDGE_OPTIONS: list[str] = [
    "All",
    ">= 1.5 pts",
    ">= 2.0 pts",
    ">= 3.0 pts",
]

MIN_EDGE_THRESHOLDS: dict[str, float] = {
    "All": 0.0,
    ">= 1.5 pts": 1.5,
    ">= 2.0 pts": 2.0,
    ">= 3.0 pts": 3.0,
}

STANDARD_JUICE_ODDS: int = -110
WIN_PROFIT_UNITS_AT_110: float = 100.0 / 110.0
SMALL_SAMPLE_THRESHOLD: int = 30

GRADED_COLUMNS: list[str] = [
    "game_id",
    "season",
    "week",
    "home_team",
    "away_team",
    "model_margin",
    "home_market_margin",
    "result",
    "signed_home_edge",
    "abs_edge",
    "ats_pick_side",
    "ats_pick_team",
    "ats_result",
    "ats_profit_units",
]


def deduplicate_predictions(predictions_df: pd.DataFrame | None) -> pd.DataFrame:
    """Normalize team abbreviations and deduplicate prediction rows by ``game_id``.

    When ``weekly_predictions.csv`` contains multiple rows for the same ``game_id``,
    keeps the latest (last) entry so runtime grading and the Weekly Slate Board never
    double-count games or mix legacy rows with current-convention rows.
    """
    if predictions_df is None or predictions_df.empty:
        return pd.DataFrame() if predictions_df is None else predictions_df.copy()

    df = predictions_df.copy()
    if "home_team" in df.columns:
        df["home_team"] = df["home_team"].astype(str).replace(NFL_ABBR_MAP)
    if "away_team" in df.columns:
        df["away_team"] = df["away_team"].astype(str).replace(NFL_ABBR_MAP)

    if "game_id" in df.columns:
        if {"week", "away_team", "home_team"}.issubset(df.columns):
            dedup_key = df["game_id"].where(
                df["game_id"].notna(),
                df["week"].astype(str) + "_" + df["away_team"] + "_" + df["home_team"],
            )
            df = (
                df.assign(_dedup_key=dedup_key)
                .drop_duplicates(subset=["_dedup_key"], keep="last")
                .drop(columns=["_dedup_key"])
            )
        else:
            has_gid = df["game_id"].notna()
            if has_gid.any():
                deduped_with_gid = df[has_gid].drop_duplicates(subset=["game_id"], keep="last")
                without_gid = df[~has_gid]
                df = (
                    pd.concat([deduped_with_gid, without_gid], ignore_index=False)
                    .sort_index()
                    .copy()
                )
    return df


def normalize_home_market_margin(
    predictions_df: pd.DataFrame,
    official_schedule: pd.DataFrame | None = None,
) -> pd.Series:
    """Return expected home market margin (positive = home team favored).

    Sign convention (shared with ``update_model.py``, ``model_margin``, ``result``,
    and nflverse ``spread_line``):
    - ``+3.0`` means the home team is favored by 3.0 points (betting spread ``HOME -3.0``).
    - ``-3.0`` means the home team is a 3.0-point underdog (betting spread ``HOME +3.0``).
    - ``0.0`` means pick'em (``HOME PK``).

    Missing ``market_margin`` entries are optionally backfilled from
    ``official_schedule["spread_line"]`` by ``game_id``, then by
    ``(week, home_team, away_team)``.
    """
    if predictions_df is None or predictions_df.empty:
        return pd.Series(dtype="float64")

    if "market_margin" in predictions_df.columns:
        csv_home_market_margin = pd.to_numeric(
            predictions_df["market_margin"], errors="coerce"
        ).astype("float64")
    else:
        csv_home_market_margin = pd.Series(np.nan, index=predictions_df.index, dtype="float64")

    sched_spread_line = pd.Series(np.nan, index=predictions_df.index, dtype="float64")
    if (
        official_schedule is not None
        and not official_schedule.empty
        and "spread_line" in official_schedule.columns
    ):
        sched = official_schedule.copy()
        if "home_team" in sched.columns:
            sched["home_team"] = sched["home_team"].astype(str).replace(NFL_ABBR_MAP)
        if "away_team" in sched.columns:
            sched["away_team"] = sched["away_team"].astype(str).replace(NFL_ABBR_MAP)
        sched["spread_line"] = pd.to_numeric(sched["spread_line"], errors="coerce")

        if "game_id" in predictions_df.columns and "game_id" in sched.columns:
            gid_map = (
                sched.dropna(subset=["game_id"])
                .drop_duplicates(subset=["game_id"], keep="last")
                .set_index("game_id")["spread_line"]
            )
            sched_spread_line = predictions_df["game_id"].map(gid_map).astype("float64")

        if (
            sched_spread_line.isna().any()
            and {"week", "home_team", "away_team"}.issubset(sched.columns)
            and {"week", "home_team", "away_team"}.issubset(predictions_df.columns)
        ):
            sched["week"] = pd.to_numeric(sched["week"], errors="coerce")
            pred_weeks = pd.to_numeric(predictions_df["week"], errors="coerce")
            valid_week_mask = pred_weeks.notna()
            if valid_week_mask.any():
                key_sched = (
                    sched.dropna(subset=["week"])
                    .assign(week=lambda x: x["week"].astype(int))
                    .drop_duplicates(subset=["week", "home_team", "away_team"], keep="last")
                    .set_index(["week", "home_team", "away_team"])["spread_line"]
                )
                pred_keys = pd.DataFrame(
                    {
                        "week": pred_weeks[valid_week_mask].astype(int),
                        "home_team": predictions_df.loc[valid_week_mask, "home_team"]
                        .astype(str)
                        .replace(NFL_ABBR_MAP),
                        "away_team": predictions_df.loc[valid_week_mask, "away_team"]
                        .astype(str)
                        .replace(NFL_ABBR_MAP),
                    },
                    index=predictions_df.index[valid_week_mask],
                )
                fallback_vals = pd.MultiIndex.from_frame(pred_keys).map(key_sched)
                fallback_series = pd.Series(
                    fallback_vals, index=pred_keys.index, dtype="float64"
                ).reindex(predictions_df.index)
                sched_spread_line = sched_spread_line.combine_first(fallback_series)

    return csv_home_market_margin.combine_first(sched_spread_line)


def grade_predictions_ats(
    predictions_df: pd.DataFrame | None,
    official_schedule: pd.DataFrame | None = None,
    season: int | None = None,
) -> pd.DataFrame:
    """Grade weekly predictions against the spread at standard ``-110`` odds.

    Rules:
    - ``home_market_margin`` is expected home margin (positive = home favored).
    - ``signed_home_edge = model_margin - home_market_margin``.
    - If ``signed_home_edge > 0``, the model picks ``home_team``; if ``< 0``,
      the model picks ``away_team``; if ``== 0``, the game is zero-edge (``Even``)
      and excluded from ATS win/loss/push counts (``ats_result = "N/A"``).
    - Games missing ``result``, ``model_margin``, or ``home_market_margin`` receive
      ``ats_result = "N/A"`` and are excluded from ATS denominators.
    - Exact spread ties (``result == home_market_margin``) on non-zero-edge games
      receive ``ats_result = "Push"`` and ``ats_profit_units = 0.0``.
    - Covers receive ``+100/110`` units; losses receive ``-1.0`` units.
    """
    if predictions_df is None or predictions_df.empty:
        return pd.DataFrame(columns=GRADED_COLUMNS)

    df = deduplicate_predictions(predictions_df)
    if season is not None and "season" in df.columns:
        df["season"] = pd.to_numeric(df["season"], errors="coerce")
        df = df[df["season"] == int(season)].copy()
    if df.empty:
        return pd.DataFrame(columns=GRADED_COLUMNS)

    if "week" in df.columns:
        df["week"] = pd.to_numeric(df["week"], errors="coerce")
        df = df[df["week"].notna()].copy()
        df["week"] = df["week"].astype(int)
    if df.empty:
        return pd.DataFrame(columns=GRADED_COLUMNS)

    # Backfill completed results from official_schedule when missing in predictions_df
    if (
        official_schedule is not None
        and not official_schedule.empty
        and "game_id" in official_schedule.columns
        and "result" in official_schedule.columns
        and "game_id" in df.columns
    ):
        sched_res = (
            official_schedule.dropna(subset=["game_id"])
            .drop_duplicates(subset=["game_id"], keep="last")
            .set_index("game_id")["result"]
        )
        mapped_res = pd.to_numeric(df["game_id"].map(sched_res), errors="coerce")
        if "result" in df.columns:
            df["result"] = pd.to_numeric(df["result"], errors="coerce").combine_first(mapped_res)
        else:
            df["result"] = mapped_res
    elif "result" in df.columns:
        df["result"] = pd.to_numeric(df["result"], errors="coerce")
    else:
        df["result"] = np.nan

    df["model_margin"] = pd.to_numeric(df.get("model_margin"), errors="coerce")
    df["home_market_margin"] = normalize_home_market_margin(df, official_schedule)
    df["signed_home_edge"] = df["model_margin"] - df["home_market_margin"]
    df["abs_edge"] = df["signed_home_edge"].abs()

    pick_sides: list[str] = []
    pick_teams: list[str] = []
    ats_results: list[str] = []
    profit_units: list[float] = []

    for _, row in df.iterrows():
        home_team = str(row["home_team"]) if "home_team" in df.columns else ""
        away_team = str(row["away_team"]) if "away_team" in df.columns else ""
        m_margin = row["model_margin"]
        mkt_margin = row["home_market_margin"]
        actual = row["result"]
        edge = row["signed_home_edge"]

        if pd.isna(m_margin) or pd.isna(mkt_margin) or pd.isna(edge):
            pick_sides.append("N/A")
            pick_teams.append("N/A")
            ats_results.append("N/A")
            profit_units.append(0.0)
            continue

        edge_f = float(edge)
        if edge_f == 0.0:
            pick_sides.append("EVEN")
            pick_teams.append("Even")
            ats_results.append("N/A")
            profit_units.append(0.0)
            continue

        if edge_f > 0.0:
            pick_sides.append("HOME")
            pick_teams.append(home_team)
        else:
            pick_sides.append("AWAY")
            pick_teams.append(away_team)

        if pd.isna(actual):
            ats_results.append("N/A")
            profit_units.append(0.0)
            continue

        ats_diff = float(actual) - float(mkt_margin)
        if ats_diff == 0.0:
            ats_results.append("Push")
            profit_units.append(0.0)
        elif (edge_f > 0.0 and ats_diff > 0.0) or (edge_f < 0.0 and ats_diff < 0.0):
            ats_results.append("Cover")
            profit_units.append(WIN_PROFIT_UNITS_AT_110)
        else:
            ats_results.append("Loss")
            profit_units.append(-1.0)

    df["ats_pick_side"] = pick_sides
    df["ats_pick_team"] = pick_teams
    df["ats_result"] = ats_results
    df["ats_profit_units"] = profit_units

    return df.reset_index(drop=True)


def _format_sample_note(decided_games: int) -> str:
    if decided_games == 0:
        return "No graded games"
    if decided_games < SMALL_SAMPLE_THRESHOLD:
        return f"Small sample (n={decided_games} < {SMALL_SAMPLE_THRESHOLD})"
    return f"n={decided_games} decided"


def summarize_ats_performance(
    graded_df: pd.DataFrame | None,
    min_edge: float = 0.0,
) -> dict[str, object]:
    """Compute aggregate ATS, ROI (-110), and Model vs. Market MAE statistics.

    Pushes and zero-edge games are excluded from ``ats_win_pct`` and ``roi_pct``
    denominators. MAE metrics are computed over completed games with both
    ``model_margin`` and ``home_market_margin`` present for an apples-to-apples
    model-versus-market comparison.
    """
    empty_summary: dict[str, object] = {
        "games": 0,
        "graded_games": 0,
        "decided_games": 0,
        "wins": 0,
        "losses": 0,
        "pushes": 0,
        "record": "0-0-0",
        "ats_win_pct": None,
        "roi_pct": None,
        "profit_units": 0.0,
        "model_mae": None,
        "market_mae": None,
        "mae_delta": None,
        "is_small_sample": True,
        "sample_note": _format_sample_note(0),
    }
    if graded_df is None or graded_df.empty:
        return empty_summary

    completed = graded_df[
        graded_df["result"].notna()
        & graded_df["model_margin"].notna()
        & graded_df["home_market_margin"].notna()
    ].copy()

    if min_edge > 0.0:
        completed = completed[
            completed["abs_edge"].notna() & (completed["abs_edge"] >= float(min_edge))
        ].copy()

    if completed.empty:
        return empty_summary

    wins = int((completed["ats_result"] == "Cover").sum())
    losses = int((completed["ats_result"] == "Loss").sum())
    pushes = int((completed["ats_result"] == "Push").sum())
    graded_games = wins + losses + pushes
    decided_games = wins + losses

    profit_units = wins * WIN_PROFIT_UNITS_AT_110 - losses
    if decided_games > 0:
        ats_win_pct: float | None = (wins / decided_games) * 100.0
        roi_pct: float | None = (profit_units / decided_games) * 100.0
    else:
        ats_win_pct = None
        roi_pct = None

    model_mae = float((completed["result"] - completed["model_margin"]).abs().mean())
    market_mae = float((completed["result"] - completed["home_market_margin"]).abs().mean())
    mae_delta = model_mae - market_mae

    return {
        "games": len(completed),
        "graded_games": graded_games,
        "decided_games": decided_games,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "record": f"{wins}-{losses}-{pushes}",
        "ats_win_pct": ats_win_pct,
        "roi_pct": roi_pct,
        "profit_units": float(profit_units),
        "model_mae": model_mae,
        "market_mae": market_mae,
        "mae_delta": mae_delta,
        "is_small_sample": decided_games < SMALL_SAMPLE_THRESHOLD,
        "sample_note": _format_sample_note(decided_games),
    }


def build_edge_tier_table(
    graded_df: pd.DataFrame | None,
    thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Build the edge-tier ATS performance summary table for all slate thresholds."""
    tier_map = thresholds or MIN_EDGE_THRESHOLDS
    rows: list[dict[str, object]] = []
    for label, threshold in tier_map.items():
        stats = summarize_ats_performance(graded_df, min_edge=threshold)
        win_pct = stats["ats_win_pct"]
        roi_pct = stats["roi_pct"]
        rows.append(
            {
                "Edge Tier": label,
                "Threshold": float(threshold),
                "Games": int(stats["graded_games"]),
                "Wins": int(stats["wins"]),
                "Losses": int(stats["losses"]),
                "Pushes": int(stats["pushes"]),
                "Record (W-L-P)": str(stats["record"]),
                "ATS Win %": f"{win_pct:.1f}%" if win_pct is not None else "N/A",
                "Flat ROI (-110)": f"{roi_pct:+.1f}%" if roi_pct is not None else "N/A",
                "Profit (u)": round(float(stats["profit_units"]), 2),
                "Sample Note": str(stats["sample_note"]),
                "ats_win_pct": win_pct,
                "roi_pct": roi_pct,
                "decided_games": int(stats["decided_games"]),
            }
        )
    return pd.DataFrame(rows)


def build_weekly_ats_trend(graded_df: pd.DataFrame | None) -> pd.DataFrame:
    """Aggregate weekly and cumulative ATS performance indexed by week label."""
    empty_cols = [
        "Week Num",
        "Wins",
        "Losses",
        "Pushes",
        "Weekly Profit (Units)",
        "Cumulative Profit (Units)",
        "Cumulative ATS Win %",
    ]
    if graded_df is None or graded_df.empty:
        return pd.DataFrame(columns=empty_cols)

    valid = graded_df[graded_df["ats_result"].isin(["Cover", "Loss", "Push"])].copy()
    if valid.empty:
        return pd.DataFrame(columns=empty_cols)

    rows: list[dict[str, object]] = []
    cum_wins = 0
    cum_losses = 0
    cum_profit = 0.0

    for week_num, grp in valid.groupby("week", sort=True):
        wins = int((grp["ats_result"] == "Cover").sum())
        losses = int((grp["ats_result"] == "Loss").sum())
        pushes = int((grp["ats_result"] == "Push").sum())
        wk_profit = wins * WIN_PROFIT_UNITS_AT_110 - losses
        cum_wins += wins
        cum_losses += losses
        cum_profit += wk_profit
        cum_decided = cum_wins + cum_losses
        cum_win_pct = (cum_wins / cum_decided) * 100.0 if cum_decided > 0 else np.nan

        rows.append(
            {
                "Week": f"Wk {int(week_num):02d}",
                "Week Num": int(week_num),
                "Wins": wins,
                "Losses": losses,
                "Pushes": pushes,
                "Weekly Profit (Units)": round(wk_profit, 2),
                "Cumulative Profit (Units)": round(cum_profit, 2),
                "Cumulative ATS Win %": round(cum_win_pct, 1) if pd.notna(cum_win_pct) else np.nan,
            }
        )

    return pd.DataFrame(rows).set_index("Week")


def summarize_team_ats(
    graded_df: pd.DataFrame | None,
    team_abbr: str,
) -> dict[str, object]:
    """Summarize completed-game ATS performance for a single NFL team."""
    if graded_df is None or graded_df.empty or not team_abbr:
        return summarize_ats_performance(None)

    normalized_abbr = NFL_ABBR_MAP.get(
        str(team_abbr).strip().upper(), str(team_abbr).strip().upper()
    )
    team_rows = graded_df[
        (graded_df["home_team"] == normalized_abbr) | (graded_df["away_team"] == normalized_abbr)
    ]
    return summarize_ats_performance(team_rows, min_edge=0.0)


def format_slate_ats_badge(actionable_summary: dict[str, object]) -> str:
    """Format a compact season-to-date ``>= 2.0 pts`` ATS record badge for the slate strip."""
    decided = int(actionable_summary.get("decided_games") or 0)
    if decided == 0:
        return "Season >= 2.0 pts ATS: N/A (0 graded)"
    wins = int(actionable_summary.get("wins") or 0)
    losses = int(actionable_summary.get("losses") or 0)
    pushes = int(actionable_summary.get("pushes") or 0)
    win_pct = actionable_summary.get("ats_win_pct")
    roi_pct = actionable_summary.get("roi_pct")
    record = f"{wins}-{losses}-{pushes}" if pushes > 0 else f"{wins}-{losses}"
    pct_str = f"{float(win_pct):.1f}%" if win_pct is not None else "N/A"
    roi_str = f"{float(roi_pct):+.1f}% ROI" if roi_pct is not None else "N/A"
    return f"Season >= 2.0 pts ATS: {record} ({pct_str}, {roi_str})"
