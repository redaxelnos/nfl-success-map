"""Weekly Slate & Spread Edge Board data helpers."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ats_audit import (
    MIN_EDGE_OPTIONS as MIN_EDGE_OPTIONS,
)
from ats_audit import (
    MIN_EDGE_THRESHOLDS as MIN_EDGE_THRESHOLDS,
)
from ats_audit import (
    NFL_ABBR_MAP as NFL_ABBR_MAP,
)
from ats_audit import (
    deduplicate_predictions,
    normalize_home_market_margin,
)

DISPLAY_COLUMNS: list[str] = [
    "Matchup",
    "Market Spread",
    "Model Spread",
    "Spread Edge (pts)",
    "Recommended Side",
    "Home Win %",
    "Away Win %",
    "Line Status",
]


def format_team_spread(home_team: str, home_spread: float | None) -> str:
    """Format a home-perspective betting spread (negative = home favored)."""
    if home_spread is None or pd.isna(home_spread):
        return "N/A"
    val = float(home_spread)
    if round(val, 1) == 0.0:
        return f"{home_team} PK"
    return f"{home_team} {val:+.1f}"


def build_weekly_slate_df(
    predictions_df: pd.DataFrame,
    official_schedule: pd.DataFrame | None,
    season: int,
) -> pd.DataFrame:
    """Build the normalized, edge-ranked regular-season slate DataFrame.

    Sign conventions (shared with ``update_model.py`` and ``ats_audit.py``):
    - ``model_margin`` in ``weekly_predictions.csv`` is expected home margin
      (positive = home team favored, e.g. +7.0 -> ``HOME -7.0``).
    - ``market_margin`` in ``weekly_predictions.csv`` is stored by
      ``update_model.py`` as ``spread_line`` (expected home margin, positive =
      home team favored, e.g. +2.5 -> ``HOME -2.5``).
    - ``spread_line`` in ``official_schedule`` (nflverse) is expected home
      margin (positive = home team favored, e.g. +2.5 -> ``HOME -2.5``).

    Missing ``market_margin`` values are backfilled from ``official_schedule``
    ``spread_line``. Games that still have no published line are marked
    ``Unpublished`` with ``NaN`` edge and ``"N/A"`` market spread, and sort
    below games with live lines.
    """
    empty_cols = [
        *DISPLAY_COLUMNS,
        "game_id",
        "week",
        "home_team",
        "away_team",
        "select_team_abbr",
    ]
    if predictions_df is None or predictions_df.empty:
        return pd.DataFrame(columns=empty_cols)

    df = deduplicate_predictions(predictions_df)
    if "season" in df.columns:
        df["season"] = pd.to_numeric(df["season"], errors="coerce")
        df = df[df["season"] == season].copy()
    if df.empty:
        return pd.DataFrame(columns=empty_cols)

    df["week"] = pd.to_numeric(df["week"], errors="coerce")
    df = df[df["week"].notna()].copy()
    if df.empty:
        return pd.DataFrame(columns=empty_cols)

    df["week"] = df["week"].astype(int)

    home_market_margin = normalize_home_market_margin(df, official_schedule)
    model_margin = pd.to_numeric(df.get("model_margin"), errors="coerce")
    home_win_prob = pd.to_numeric(df.get("home_win_prob"), errors="coerce")
    away_win_prob = pd.to_numeric(df.get("away_win_prob"), errors="coerce")

    records: list[dict] = []
    for idx, row in df.iterrows():
        home_abbr = str(row["home_team"])
        away_abbr = str(row["away_team"])
        m_margin = model_margin.loc[idx]
        mkt_margin = home_market_margin.loc[idx]
        h_wp = home_win_prob.loc[idx]
        a_wp = away_win_prob.loc[idx]

        has_market = pd.notna(mkt_margin)
        has_model = pd.notna(m_margin)

        market_spread_str = (
            format_team_spread(home_abbr, -float(mkt_margin)) if has_market else "N/A"
        )
        model_spread_str = format_team_spread(home_abbr, -float(m_margin)) if has_model else "N/A"

        if has_market and has_model:
            signed_home_edge = float(m_margin) - float(mkt_margin)
            abs_edge = round(abs(signed_home_edge), 1)
            if abs_edge == 0.0:
                rec_side = "Even"
                select_abbr = home_abbr
            elif signed_home_edge > 0:
                rec_side = home_abbr
                select_abbr = home_abbr
            else:
                rec_side = away_abbr
                select_abbr = away_abbr
            line_status = "Published"
            edge_numeric = abs_edge
        else:
            rec_side = "N/A"
            if has_model:
                select_abbr = home_abbr if float(m_margin) >= 0 else away_abbr
            else:
                select_abbr = home_abbr
            line_status = "Published" if has_market else "Unpublished"
            edge_numeric = np.nan

        game_id = (
            str(row["game_id"])
            if "game_id" in df.columns and pd.notna(row["game_id"])
            else f"{season}_{int(row['week']):02d}_{away_abbr}_{home_abbr}"
        )

        records.append(
            {
                "game_id": game_id,
                "week": int(row["week"]),
                "home_team": home_abbr,
                "away_team": away_abbr,
                "select_team_abbr": select_abbr,
                "Matchup": f"{away_abbr} @ {home_abbr}",
                "Market Spread": market_spread_str,
                "Model Spread": model_spread_str,
                "Spread Edge (pts)": edge_numeric,
                "Recommended Side": rec_side,
                "Home Win %": round(float(h_wp) * 100.0, 1) if pd.notna(h_wp) else np.nan,
                "Away Win %": round(float(a_wp) * 100.0, 1) if pd.notna(a_wp) else np.nan,
                "Line Status": line_status,
            }
        )

    out = pd.DataFrame(records)
    out["_status_rank"] = np.where(out["Line Status"] == "Published", 0, 1)
    out = (
        out.sort_values(
            by=["week", "_status_rank", "Spread Edge (pts)", "Matchup"],
            ascending=[True, True, False, True],
            na_position="last",
        )
        .drop(columns=["_status_rank"])
        .reset_index(drop=True)
    )
    return out


def filter_weekly_slate(
    slate_df: pd.DataFrame,
    week: int,
    min_edge_label: str = "All",
    hide_unpublished: bool = False,
    team_query: str = "",
    team_name_map: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Filter the prebuilt slate DataFrame by week, edge threshold, status, and team."""
    if slate_df is None or slate_df.empty:
        return slate_df.copy() if slate_df is not None else pd.DataFrame(columns=DISPLAY_COLUMNS)

    filtered = slate_df[slate_df["week"] == int(week)].copy()

    if hide_unpublished:
        filtered = filtered[filtered["Line Status"] == "Published"]

    threshold = MIN_EDGE_THRESHOLDS.get(min_edge_label, 0.0)
    if threshold > 0.0:
        filtered = filtered[
            filtered["Spread Edge (pts)"].notna() & (filtered["Spread Edge (pts)"] >= threshold)
        ]

    query = (team_query or "").strip().lower()
    if query:
        name_lookup = team_name_map or {}

        def _matches(row: pd.Series) -> bool:
            home_abbr = str(row["home_team"])
            away_abbr = str(row["away_team"])
            haystack = " ".join(
                [
                    home_abbr,
                    away_abbr,
                    str(name_lookup.get(home_abbr, "")),
                    str(name_lookup.get(away_abbr, "")),
                ]
            ).lower()
            return query in haystack

        filtered = filtered[filtered.apply(_matches, axis=1)]

    return filtered.reset_index(drop=True)


def compute_slate_summary(filtered_df: pd.DataFrame) -> dict[str, int]:
    """Compute summary counts for the active (filtered) slate."""
    if filtered_df is None or filtered_df.empty:
        return {
            "total_games": 0,
            "published_lines": 0,
            "actionable_edges": 0,
        }

    total_games = len(filtered_df)
    published_lines = int((filtered_df["Line Status"] == "Published").sum())
    actionable_edges = int(
        (filtered_df["Spread Edge (pts)"].notna() & (filtered_df["Spread Edge (pts)"] >= 2.0)).sum()
    )
    return {
        "total_games": total_games,
        "published_lines": published_lines,
        "actionable_edges": actionable_edges,
    }
