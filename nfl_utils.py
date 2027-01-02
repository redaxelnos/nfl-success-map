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

TEAM_CONF = {**dict.fromkeys(AFC_TEAMS, "AFC"), **dict.fromkeys(NFC_TEAMS, "NFC")}

NFL_DIVISIONS = (
    "AFC East",
    "AFC North",
    "AFC South",
    "AFC West",
    "NFC East",
    "NFC North",
    "NFC South",
    "NFC West",
)

TEAM_DIV = {
    # AFC East
    "BUF": "AFC East",
    "MIA": "AFC East",
    "NE": "AFC East",
    "NYJ": "AFC East",
    # AFC North
    "BAL": "AFC North",
    "CIN": "AFC North",
    "CLE": "AFC North",
    "PIT": "AFC North",
    # AFC South
    "HOU": "AFC South",
    "IND": "AFC South",
    "JAX": "AFC South",
    "TEN": "AFC South",
    # AFC West
    "DEN": "AFC West",
    "KC": "AFC West",
    "LAC": "AFC West",
    "LV": "AFC West",
    # NFC East
    "DAL": "NFC East",
    "NYG": "NFC East",
    "PHI": "NFC East",
    "WAS": "NFC East",
    # NFC North
    "CHI": "NFC North",
    "DET": "NFC North",
    "GB": "NFC North",
    "MIN": "NFC North",
    # NFC South
    "ATL": "NFC South",
    "CAR": "NFC South",
    "NO": "NFC South",
    "TB": "NFC South",
    # NFC West
    "ARI": "NFC West",
    "LAR": "NFC West",
    "SEA": "NFC West",
    "SF": "NFC West",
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
