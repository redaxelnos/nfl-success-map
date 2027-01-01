"""Typed live feed status wrappers and multi-view export payload builders."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

from slate_board import DISPLAY_COLUMNS

FeedStatus = Literal["ok", "empty", "error"]

ADJUSTED_RANKINGS_COLUMNS: list[str] = [
    "abbr",
    "team",
    "Off",
    "Def",
    "TO",
    "SOS",
    "Rating",
    "BasePlayoff",
    "adjusted_playoff",
]


@dataclass(frozen=True)
class FeedResult:
    """Typed, cache-serializable envelope for external live feed loaders."""

    data: Any
    status: FeedStatus
    error_message: str | None = None
    source: str = ""

    @property
    def is_ok(self) -> bool:
        return self.status == "ok"

    @property
    def is_empty(self) -> bool:
        return self.status == "empty"

    @property
    def is_error(self) -> bool:
        return self.status == "error"


def feed_ok(data: Any, source: str = "") -> FeedResult:
    """Construct a successful FeedResult."""
    return FeedResult(data=data, status="ok", error_message=None, source=source)


def feed_empty(data: Any, source: str = "") -> FeedResult:
    """Construct an empty-but-healthy FeedResult."""
    return FeedResult(data=data, status="empty", error_message=None, source=source)


def feed_error(data: Any, error_message: str, source: str = "") -> FeedResult:
    """Construct a degraded/error FeedResult with a plain user-friendly message."""
    return FeedResult(data=data, status="error", error_message=error_message, source=source)


def build_weekly_slate_csv(filtered_slate: pd.DataFrame) -> bytes:
    """Serialize the filtered weekly slate DataFrame to UTF-8 CSV using DISPLAY_COLUMNS."""
    if filtered_slate is None or filtered_slate.empty:
        export_df = pd.DataFrame(columns=DISPLAY_COLUMNS)
    else:
        available_cols = [col for col in DISPLAY_COLUMNS if col in filtered_slate.columns]
        export_df = filtered_slate[available_cols].copy()
        for col in DISPLAY_COLUMNS:
            if col not in export_df.columns:
                export_df[col] = pd.NA
        export_df = export_df[DISPLAY_COLUMNS]
    return export_df.to_csv(index=False).encode("utf-8")


def build_adjusted_rankings_csv(df_teams: pd.DataFrame) -> bytes:
    """Serialize the 32-team rankings table including adjusted_playoff to UTF-8 CSV."""
    if df_teams is None or df_teams.empty:
        export_df = pd.DataFrame(columns=ADJUSTED_RANKINGS_COLUMNS)
    else:
        ordered_cols = [col for col in ADJUSTED_RANKINGS_COLUMNS if col in df_teams.columns]
        export_df = df_teams[ordered_cols].copy()
    return export_df.to_csv(index=False).encode("utf-8")


def build_scenario_payload(
    *,
    team: str,
    team_abbr: str,
    week: int,
    opponent: str,
    opponent_abbr: str | None,
    inj_val: float | int,
    wea_val: float | int,
    trv_val: float | int,
    apply_live_weather: bool,
    active_weather_penalty: float | int,
    adjusted_playoff_odds: float,
    adjusted_matchup_win_prob: float,
    weather_available: bool = True,
) -> dict[str, Any]:
    """Build a structured dict representing the active manual forecast & matchup scenario."""
    return {
        "team": str(team),
        "team_abbr": str(team_abbr),
        "week": int(week),
        "opponent": str(opponent),
        "opponent_abbr": str(opponent_abbr) if opponent_abbr is not None else None,
        "sliders": {
            "inj_val": int(inj_val),
            "wea_val": int(wea_val),
            "trv_val": int(trv_val),
        },
        "apply_live_weather": bool(apply_live_weather),
        "weather_available": bool(weather_available),
        "active_weather_penalty": round(float(active_weather_penalty), 2),
        "adjusted_playoff_odds": round(float(adjusted_playoff_odds), 1),
        "adjusted_matchup_win_prob": round(float(adjusted_matchup_win_prob), 1),
    }


def build_scenario_json(**kwargs: Any) -> bytes:
    """Serialize the active manual forecast & matchup scenario to UTF-8 JSON bytes."""
    payload = build_scenario_payload(**kwargs)
    return json.dumps(payload, indent=2).encode("utf-8")
