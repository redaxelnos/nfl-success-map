"""Shared NFL team abbreviation normalization and audit scoring helpers."""

NFL_ABBR_MAP = {
    "LA": "LAR",
    "OAK": "LV",
    "SD": "LAC",
    "WSH": "WAS",
    "STL": "LAR",
}

LOCKED_ABBR_ALIASES = {
    "WSH": "WAS",
    "LAR": "LA",
    "LV": "OAK",
}


def clean_abbr(df, cols):
    """Normalize legacy NFL team abbreviations across the given DataFrame columns."""
    for col in cols:
        if col in df.columns:
            df[col] = df[col].replace(NFL_ABBR_MAP)
    return df


def to_espn_abbr(team_abbr):
    """Convert standard NFL abbreviation to the code expected by ESPN endpoints."""
    return "WSH" if team_abbr == "WAS" else team_abbr


def is_directional_win(actual_margin, projected_margin):
    """Return True when the projected margin matches the actual outcome direction."""
    return (
        (actual_margin > 0 and projected_margin > 0)
        or (actual_margin < 0 and projected_margin < 0)
        or (actual_margin == 0 and round(projected_margin) == 0)
    )
