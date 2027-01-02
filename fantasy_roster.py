"""Roster normalization, Demo Roster, and Manual Roster Builder helpers.

Provides zero-auth fantasy roster state normalized to the exact DataFrame schema
consumed by the Prescriptive Managerial Audit in ``app.py``.
"""

import csv
import io
import re

import pandas as pd

from fantasy_pipeline import (
    DEFAULT_LEAGUE_SETTINGS,
    ROSTER_COLUMNS,
    SLEEPER_SLOT_MAP,
    extract_sleeper_league_settings,
    normalize_sleeper_injury_status,
)

VALID_SLOTS = ["QB", "RB", "WR", "TE", "W/R/T", "S-FLEX", "K", "DEF", "BN", "IR"]
VALID_HEALTH_STATUSES = ["Healthy", "Q", "D", "O", "IR"]

DEMO_LEAGUE_NAME = "Demo League (NFLverse Sample)"
DEMO_TEAM_NAME = "Demo Roster"
MANUAL_LEAGUE_NAME = "Manual Roster"
MANUAL_TEAM_NAME = "My Custom Roster"

NFL_ABBR_MAP = {"LA": "LAR", "OAK": "LV", "SD": "LAC", "WSH": "WAS", "STL": "LAR"}

SKILL_POSITIONS = {"QB", "RB", "WR", "TE", "K"}
WAIVER_POSITIONS = ("QB", "RB", "WR", "TE", "K", "DEF")
STREAMING_POSITIONS = ("TE", "K", "DEF")
DEFAULT_CATALOG_WAIVER_LIMIT = 10

SCORING_FORMATS = ("Standard", "Half-PPR", "Full-PPR")
DEFAULT_SCORING_FORMAT = "Full-PPR"

# Position-aware multipliers to scale Full-PPR fallback baselines to Half-PPR / Standard
# when live nflverse weekly stats are unavailable.
_FALLBACK_SCORING_FACTORS = {
    "Full-PPR": {"QB": 1.0, "RB": 1.0, "WR": 1.0, "TE": 1.0, "K": 1.0, "DEF": 1.0},
    "Half-PPR": {"QB": 1.0, "RB": 0.91, "WR": 0.86, "TE": 0.85, "K": 1.0, "DEF": 1.0},
    "Standard": {"QB": 1.0, "RB": 0.82, "WR": 0.72, "TE": 0.70, "K": 1.0, "DEF": 1.0},
}

_SLOT_ELIGIBILITY_BY_POS = {
    "QB": ["QB", "S-FLEX"],
    "RB": ["RB", "W/R/T", "W/R", "FLEX"],
    "WR": ["WR", "W/R/T", "W/R", "FLEX"],
    "TE": ["TE", "W/R/T", "FLEX"],
    "K": ["K"],
    "DEF": ["DEF"],
}


def normalize_scoring_format(scoring_format=DEFAULT_SCORING_FORMAT):
    """Normalizes scoring format input to one of Standard, Half-PPR, or Full-PPR."""
    raw = str(scoring_format or DEFAULT_SCORING_FORMAT).strip().lower()
    if raw in {"standard", "std", "non-ppr", "non_ppr"}:
        return "Standard"
    if raw in {"half-ppr", "half_ppr", "half ppr", "0.5 ppr", "0.5ppr"}:
        return "Half-PPR"
    return "Full-PPR"


def normalize_team_abbr(team_abbr):
    """Normalizes an NFL team abbreviation through NFL_ABBR_MAP."""
    raw = str(team_abbr or "").strip().upper()
    if not raw:
        return ""
    return NFL_ABBR_MAP.get(raw, raw)


def adjust_fallback_ppg(ppg, pos, scoring_format=DEFAULT_SCORING_FORMAT):
    """Scales a Full-PPR fallback PPG baseline to the requested scoring format by position."""
    fmt = normalize_scoring_format(scoring_format)
    pos_key = str(pos or "").strip().upper()
    factor = _FALLBACK_SCORING_FACTORS.get(fmt, {}).get(pos_key, 1.0)
    return round(max(0.0, float(ppg) * factor), 1)


def compute_scoring_points_series(df, scoring_format=DEFAULT_SCORING_FORMAT):
    """Computes a per-row fantasy points Series for Standard, Half-PPR, or Full-PPR."""
    fmt = normalize_scoring_format(scoring_format)
    has_std = "fantasy_points" in df.columns
    has_ppr = "fantasy_points_ppr" in df.columns
    has_rec = "receptions" in df.columns

    std_s = pd.to_numeric(df["fantasy_points"], errors="coerce") if has_std else None
    ppr_s = pd.to_numeric(df["fantasy_points_ppr"], errors="coerce") if has_ppr else None
    rec_s = pd.to_numeric(df["receptions"], errors="coerce").fillna(0.0) if has_rec else None

    if fmt == "Full-PPR":
        if ppr_s is not None:
            return ppr_s
        if std_s is not None and rec_s is not None:
            return std_s + rec_s
        return std_s

    if fmt == "Half-PPR":
        if std_s is not None and ppr_s is not None:
            return (std_s + ppr_s) * 0.5
        if std_s is not None and rec_s is not None:
            return std_s + (0.5 * rec_s)
        if ppr_s is not None and rec_s is not None:
            return ppr_s - (0.5 * rec_s)
        return ppr_s if ppr_s is not None else std_s

    # Standard scoring
    if std_s is not None:
        return std_s
    if ppr_s is not None and rec_s is not None:
        return ppr_s - rec_s
    return ppr_s


def get_eligible_slots_for_pos(pos):
    """Returns active starting slots eligible for a player's NFL position."""
    return list(_SLOT_ELIGIBILITY_BY_POS.get(str(pos or "").strip().upper(), []))


def get_opponent_matchup_info(team_abbr, week, sched_df, team_data_dict, fallback_sched_df=None):
    """Resolves opponent label, defensive rank, and explicit bye-week flag for a team and week.

    Checks ``sched_df`` first and falls back to ``fallback_sched_df`` (e.g. ``weekly_predictions.csv``)
    when ``sched_df`` is empty or lacks the selected week. Marks ``is_bye=True`` only when the
    selected week exists in the schedule DataFrame and the normalized team has no scheduled game.
    """
    neutral = {"opponent": "TBD", "opp_abbr": None, "def_rank": 16.0, "is_bye": False}
    norm_team = normalize_team_abbr(team_abbr)
    if not norm_team or norm_team == "UNK":
        return {"opponent": "—", "opp_abbr": None, "def_rank": 16.0, "is_bye": False}

    try:
        target_week = int(week)
    except (TypeError, ValueError):
        return neutral

    team_lookup = team_data_dict or {}

    def _extract_week_games(candidate_df):
        if candidate_df is None or not isinstance(candidate_df, pd.DataFrame) or candidate_df.empty:
            return pd.DataFrame()
        required = {"week", "home_team", "away_team"}
        if not required.issubset(candidate_df.columns):
            return pd.DataFrame()
        week_nums = pd.to_numeric(candidate_df["week"], errors="coerce")
        wk_df = candidate_df[week_nums == target_week].copy()
        if wk_df.empty:
            return pd.DataFrame()
        wk_df["home_team"] = (
            wk_df["home_team"].astype(str).str.strip().str.upper().replace(NFL_ABBR_MAP)
        )
        wk_df["away_team"] = (
            wk_df["away_team"].astype(str).str.strip().str.upper().replace(NFL_ABBR_MAP)
        )
        return wk_df

    week_games = _extract_week_games(sched_df)
    if week_games.empty:
        week_games = _extract_week_games(fallback_sched_df)

    # Neither schedule source contains the selected week -> neutral difficulty, not a bye
    if week_games.empty:
        return neutral

    game = week_games[
        (week_games["home_team"] == norm_team) | (week_games["away_team"] == norm_team)
    ]
    if game.empty:
        return {"opponent": "BYE", "opp_abbr": None, "def_rank": 16.0, "is_bye": True}

    row = game.iloc[0]
    if row["home_team"] == norm_team:
        opp = row["away_team"]
        opp_label = f"vs {opp}"
    else:
        opp = row["home_team"]
        opp_label = f"@ {opp}"

    def_rank = float(team_lookup.get(opp, {}).get("Def", 16))
    return {"opponent": opp_label, "opp_abbr": opp, "def_rank": def_rank, "is_bye": False}


def evaluate_bye_week_starters(
    starters_df,
    bench_df,
    waiver_pool=None,
    locked_teams=None,
    week=None,
    sched_df=None,
    team_data_dict=None,
    fallback_sched_df=None,
):
    """Evaluates active starters on bye and selects the best active bench or waiver replacement."""
    if starters_df is None or starters_df.empty or "Is_Bye" not in starters_df.columns:
        return []

    locked = {normalize_team_abbr(t) for t in (locked_teams or set())}
    waivers = waiver_pool or {}
    bye_starters = starters_df[starters_df["Is_Bye"].astype(bool)]
    if bye_starters.empty:
        return []

    active_bench = pd.DataFrame()
    if bench_df is not None and not bench_df.empty:
        bench_is_bye = (
            bench_df["Is_Bye"].astype(bool)
            if "Is_Bye" in bench_df.columns
            else pd.Series(False, index=bench_df.index)
        )
        bench_proj = (
            pd.to_numeric(bench_df["Matchup_Proj"], errors="coerce").fillna(0.0)
            if "Matchup_Proj" in bench_df.columns
            else pd.Series(0.0, index=bench_df.index)
        )
        bench_teams = bench_df["NFL_Team"].apply(normalize_team_abbr)
        active_bench = bench_df[
            (~bench_is_bye) & (bench_proj > 0.0) & (~bench_teams.isin(locked))
        ].copy()

    alerts = []
    for _, starter in bye_starters.iterrows():
        slot = str(starter.get("Fantasy_Slot", "")).strip().upper()
        pos = str(starter.get("Real_Pos", "")).strip().upper()

        replacement = None
        if not active_bench.empty:
            eligible_mask = active_bench["Real_Pos"].apply(
                lambda p, target_slot=slot, target_pos=pos: (
                    target_slot in get_eligible_slots_for_pos(p) or str(p).upper() == target_pos
                )
            )
            candidates = active_bench[eligible_mask]
            if not candidates.empty:
                best = candidates.sort_values("Matchup_Proj", ascending=False).iloc[0]
                replacement = {
                    "Player": best["Player"],
                    "NFL_Team": best["NFL_Team"],
                    "Real_Pos": best["Real_Pos"],
                    "Matchup_Proj": float(best["Matchup_Proj"]),
                    "Opponent": best.get("Opponent", ""),
                }

        waiver_targets = []
        if replacement is None:
            for wp in waivers.get(pos, []):
                wp_team = normalize_team_abbr(wp.get("NFL_Team", ""))
                if week is not None and (sched_df is not None or fallback_sched_df is not None):
                    wp_info = get_opponent_matchup_info(
                        wp_team,
                        week,
                        sched_df,
                        team_data_dict,
                        fallback_sched_df=fallback_sched_df,
                    )
                    if wp_info["is_bye"]:
                        continue
                waiver_targets.append(f"**{wp['Player']}** ({wp_team or wp.get('NFL_Team', '')})")
                if len(waiver_targets) >= 2:
                    break
            if not waiver_targets:
                waiver_targets = ["Top Projected Waiver Option"]

        alerts.append(
            {
                "Starter_Player": starter["Player"],
                "NFL_Team": starter["NFL_Team"],
                "Real_Pos": pos,
                "Fantasy_Slot": slot,
                "Replacement": replacement,
                "Waiver_Targets": waiver_targets,
            }
        )
    return alerts


# Curated fallback catalog used only if nflverse CSV cannot be reached.
_FALLBACK_PLAYERS = [
    {"Player": "Joe Burrow", "NFL_Team": "CIN", "Real_Pos": "QB", "PPG": 21.4},
    {"Player": "Josh Allen", "NFL_Team": "BUF", "Real_Pos": "QB", "PPG": 22.8},
    {"Player": "Lamar Jackson", "NFL_Team": "BAL", "Real_Pos": "QB", "PPG": 23.1},
    {"Player": "Patrick Mahomes", "NFL_Team": "KC", "Real_Pos": "QB", "PPG": 19.6},
    {"Player": "Christian McCaffrey", "NFL_Team": "SF", "Real_Pos": "RB", "PPG": 20.8},
    {"Player": "Bijan Robinson", "NFL_Team": "ATL", "Real_Pos": "RB", "PPG": 18.4},
    {"Player": "Derrick Henry", "NFL_Team": "BAL", "Real_Pos": "RB", "PPG": 18.9},
    {"Player": "Breece Hall", "NFL_Team": "NYJ", "Real_Pos": "RB", "PPG": 16.5},
    {"Player": "Aaron Jones", "NFL_Team": "MIN", "Real_Pos": "RB", "PPG": 14.2},
    {"Player": "CeeDee Lamb", "NFL_Team": "DAL", "Real_Pos": "WR", "PPG": 19.2},
    {"Player": "Ja'Marr Chase", "NFL_Team": "CIN", "Real_Pos": "WR", "PPG": 21.1},
    {"Player": "Justin Jefferson", "NFL_Team": "MIN", "Real_Pos": "WR", "PPG": 20.3},
    {"Player": "Amon-Ra St. Brown", "NFL_Team": "DET", "Real_Pos": "WR", "PPG": 19.4},
    {"Player": "Tee Higgins", "NFL_Team": "CIN", "Real_Pos": "WR", "PPG": 16.9},
    {"Player": "DeVonta Smith", "NFL_Team": "PHI", "Real_Pos": "WR", "PPG": 11.4},
    {"Player": "Garrett Wilson", "NFL_Team": "NYJ", "Real_Pos": "WR", "PPG": 15.1},
    {"Player": "Travis Kelce", "NFL_Team": "KC", "Real_Pos": "TE", "PPG": 13.8},
    {"Player": "George Kittle", "NFL_Team": "SF", "Real_Pos": "TE", "PPG": 14.6},
    {"Player": "Sam LaPorta", "NFL_Team": "DET", "Real_Pos": "TE", "PPG": 12.1},
    {"Player": "Trey McBride", "NFL_Team": "ARI", "Real_Pos": "TE", "PPG": 14.9},
    {"Player": "Brock Bowers", "NFL_Team": "LV", "Real_Pos": "TE", "PPG": 14.3},
    {"Player": "Brandon Aubrey", "NFL_Team": "DAL", "Real_Pos": "K", "PPG": 10.2},
    {"Player": "Harrison Butker", "NFL_Team": "KC", "Real_Pos": "K", "PPG": 9.4},
    {"Player": "Ka'imi Fairbairn", "NFL_Team": "HOU", "Real_Pos": "K", "PPG": 9.8},
    {"Player": "Jake Bates", "NFL_Team": "DET", "Real_Pos": "K", "PPG": 9.6},
    {"Player": "Pittsburgh Steelers DEF", "NFL_Team": "PIT", "Real_Pos": "DEF", "PPG": 9.1},
    {"Player": "Baltimore Ravens DEF", "NFL_Team": "BAL", "Real_Pos": "DEF", "PPG": 8.6},
    {"Player": "Kansas City Chiefs DEF", "NFL_Team": "KC", "Real_Pos": "DEF", "PPG": 8.2},
    {"Player": "Buffalo Bills DEF", "NFL_Team": "BUF", "Real_Pos": "DEF", "PPG": 8.8},
    {"Player": "Denver Broncos DEF", "NFL_Team": "DEN", "Real_Pos": "DEF", "PPG": 8.9},
]


def _make_player_id(player_name, nfl_team):
    slug = re.sub(r"[^a-z0-9]+", "_", f"{player_name}_{nfl_team}".lower()).strip("_")
    return slug or "custom_player"


def normalize_roster_df(records, league_name=MANUAL_LEAGUE_NAME, fantasy_team=MANUAL_TEAM_NAME):
    """Normalizes a list of roster dicts or DataFrame to the exact ROSTER_COLUMNS schema."""
    if isinstance(records, pd.DataFrame):
        rows = records.to_dict("records")
    else:
        rows = list(records or [])

    normalized = []
    for row in rows:
        player = str(row.get("Player", "")).strip()
        if not player:
            continue
        raw_team = str(row.get("NFL_Team", "UNK")).strip().upper()
        nfl_team = NFL_ABBR_MAP.get(raw_team, raw_team or "UNK")
        real_pos = str(row.get("Real_Pos", "WR")).strip().upper() or "WR"
        fantasy_slot = str(row.get("Fantasy_Slot", "BN")).strip().upper() or "BN"
        health_status = str(row.get("Health_Status", "Healthy")).strip() or "Healthy"
        player_id = str(row.get("Player_ID") or _make_player_id(player, nfl_team))

        normalized.append(
            {
                "League": str(row.get("League") or league_name),
                "Fantasy_Team": str(row.get("Fantasy_Team") or fantasy_team),
                "Player": player,
                "NFL_Team": nfl_team,
                "Real_Pos": real_pos,
                "Fantasy_Slot": fantasy_slot,
                "Health_Status": health_status,
                "Player_ID": player_id,
            }
        )

    return pd.DataFrame(normalized, columns=ROSTER_COLUMNS)


def get_fallback_player_catalog(df_teams=None, scoring_format=DEFAULT_SCORING_FORMAT):
    """Returns a built-in NFL player + team DEF catalog when nflverse is unreachable.

    Every entry is explicitly tagged with ``provenance_status="degraded"`` and
    ``is_fallback=True`` so callers and UI layers never mistake static baselines
    for live nflverse projections.
    """
    fmt = normalize_scoring_format(scoring_format)
    catalog = [
        {
            **p,
            "PPG": adjust_fallback_ppg(p["PPG"], p["Real_Pos"], fmt),
            "provenance_status": "degraded",
            "is_fallback": True,
        }
        for p in _FALLBACK_PLAYERS
    ]
    if df_teams is not None and not df_teams.empty:
        existing_defs = {p["Player"] for p in catalog if p["Real_Pos"] == "DEF"}
        for _, row in df_teams.iterrows():
            def_name = f"{row['team']} DEF"
            if def_name not in existing_defs:
                catalog.append(
                    {
                        "Player": def_name,
                        "NFL_Team": normalize_team_abbr(row["abbr"]),
                        "Real_Pos": "DEF",
                        "PPG": 7.0,
                        "provenance_status": "degraded",
                        "is_fallback": True,
                    }
                )
    return catalog


def build_player_catalog_from_weekly(
    weekly_df, clean_name_fn, df_teams=None, scoring_format=DEFAULT_SCORING_FORMAT
):
    """Builds a searchable player catalog (Player, NFL_Team, Real_Pos, PPG) from nflverse weekly stats."""
    fmt = normalize_scoring_format(scoring_format)
    if weekly_df is None or weekly_df.empty:
        return get_fallback_player_catalog(df_teams, scoring_format=fmt)

    df = weekly_df.copy()
    if "season_type" in df.columns:
        reg_df = df[df["season_type"] == "REG"]
        if not reg_df.empty:
            df = reg_df

    name_col = "player_display_name" if "player_display_name" in df.columns else "player_name"
    pts_series = compute_scoring_points_series(df, scoring_format=fmt)
    team_col = (
        "recent_team" if "recent_team" in df.columns else ("team" if "team" in df.columns else None)
    )
    pos_col = "position" if "position" in df.columns else None

    if name_col not in df.columns or pts_series is None:
        return get_fallback_player_catalog(df_teams, scoring_format=fmt)

    df["_scored_pts"] = pts_series
    df = df.dropna(subset=["_scored_pts"])
    if df.empty:
        return get_fallback_player_catalog(df_teams, scoring_format=fmt)

    df["clean_name"] = df[name_col].apply(clean_name_fn)
    if pos_col:
        df[pos_col] = df[pos_col].astype(str).str.upper()
        df = df[df[pos_col].isin(SKILL_POSITIONS)]

    if df.empty:
        return get_fallback_player_catalog(df_teams, scoring_format=fmt)

    if "week" in df.columns:
        df = df.sort_values("week")

    agg_spec = {"_scored_pts": "mean"}
    if team_col:
        agg_spec[team_col] = "last"
    if pos_col:
        agg_spec[pos_col] = "last"

    grouped = df.groupby("clean_name", as_index=False).agg(agg_spec)
    grouped = grouped.sort_values("_scored_pts", ascending=False)

    catalog = []
    for _, row in grouped.iterrows():
        raw_team = str(row[team_col]).upper() if team_col and pd.notna(row[team_col]) else "UNK"
        nfl_team = NFL_ABBR_MAP.get(raw_team, raw_team)
        pos = str(row[pos_col]).upper() if pos_col and pd.notna(row[pos_col]) else "WR"
        ppg = round(float(row["_scored_pts"]), 1) if pd.notna(row["_scored_pts"]) else 0.0
        catalog.append(
            {
                "Player": row["clean_name"],
                "NFL_Team": nfl_team,
                "Real_Pos": pos,
                "PPG": ppg,
            }
        )

    if df_teams is not None and not df_teams.empty:
        for _, row in df_teams.iterrows():
            def_rank = float(row.get("Def", 16))
            est_ppg = round(max(4.0, 10.5 - (def_rank * 0.15)), 1)
            catalog.append(
                {
                    "Player": f"{row['team']} DEF",
                    "NFL_Team": normalize_team_abbr(row["abbr"]),
                    "Real_Pos": "DEF",
                    "PPG": est_ppg,
                }
            )

    return catalog


def _lookup_player(catalog_by_name, name, fallback_team, fallback_pos):
    entry = catalog_by_name.get(name)
    if entry:
        return entry["Player"], entry["NFL_Team"], entry["Real_Pos"]
    return name, fallback_team, fallback_pos


def get_demo_roster_entries(
    ppg_dict=None, player_catalog=None, scoring_format=DEFAULT_SCORING_FORMAT
):
    """Returns curated Demo Roster entries calibrated to guarantee an actionable Start/Sit & IR audit."""
    fmt = normalize_scoring_format(scoring_format)
    effective_catalog = (
        player_catalog
        if player_catalog is not None
        else get_fallback_player_catalog(scoring_format=fmt)
    )
    catalog_by_name = {p["Player"]: p for p in effective_catalog}
    ppg_lookup = ppg_dict or {p["Player"]: p["PPG"] for p in effective_catalog}

    # Select a WR starter vs WR bench pair where the bench WR outscores the starter by > 2.0 PPG
    # so the Start/Sit directive triggers reliably across any NFL season and scoring format.
    starter_wr2_name = "DeVonta Smith"
    bench_wr_name = "Tee Higgins"

    s_ppg = ppg_lookup.get(starter_wr2_name)
    b_ppg = ppg_lookup.get(bench_wr_name)
    if s_ppg is None and starter_wr2_name in catalog_by_name:
        s_ppg = catalog_by_name[starter_wr2_name]["PPG"]
    if b_ppg is None and bench_wr_name in catalog_by_name:
        b_ppg = catalog_by_name[bench_wr_name]["PPG"]

    if s_ppg is not None and b_ppg is not None and b_ppg <= s_ppg + 2.0:
        # Swap or pick a higher-PPG bench WR from format-calibrated baselines
        if s_ppg > b_ppg + 2.0:
            starter_wr2_name, bench_wr_name = bench_wr_name, starter_wr2_name
        elif effective_catalog:
            wrs = sorted(
                [
                    p
                    for p in effective_catalog
                    if p["Real_Pos"] == "WR"
                    and p["Player"] not in {"CeeDee Lamb", starter_wr2_name}
                ],
                key=lambda item: item["PPG"],
                reverse=True,
            )
            if len(wrs) >= 2:
                bench_wr_name = wrs[0]["Player"]
                # Pick a mid-tier WR2 starter at least 3.0 PPG below bench_wr
                lower_wrs = [p for p in wrs if p["PPG"] <= wrs[0]["PPG"] - 3.0 and p["PPG"] >= 6.0]
                if lower_wrs:
                    starter_wr2_name = lower_wrs[0]["Player"]

    seed_specs = [
        ("Joe Burrow", "CIN", "QB", "QB", "Healthy"),
        ("Christian McCaffrey", "SF", "RB", "RB", "Healthy"),
        ("Breece Hall", "NYJ", "RB", "RB", "Q"),
        ("CeeDee Lamb", "DAL", "WR", "WR", "Healthy"),
        (starter_wr2_name, "PHI", "WR", "WR", "Healthy"),
        ("Travis Kelce", "KC", "TE", "TE", "Healthy"),
        ("Aaron Jones", "MIN", "RB", "W/R/T", "Healthy"),
        ("Brandon Aubrey", "DAL", "K", "K", "Healthy"),
        ("Pittsburgh Steelers DEF", "PIT", "DEF", "DEF", "Healthy"),
        (bench_wr_name, "CIN", "WR", "BN", "Healthy"),
        ("Derrick Henry", "BAL", "RB", "BN", "Healthy"),
        ("Garrett Wilson", "NYJ", "WR", "BN", "O"),
    ]

    entries = []
    for name, fb_team, fb_pos, slot, health in seed_specs:
        p_name, p_team, p_pos = _lookup_player(catalog_by_name, name, fb_team, fb_pos)
        entries.append(
            {
                "Player": p_name,
                "NFL_Team": p_team,
                "Real_Pos": p_pos,
                "Fantasy_Slot": slot,
                "Health_Status": health,
            }
        )
    return entries


def _build_waivers_from_catalog(
    player_catalog, rostered_names, max_per_position=DEFAULT_CATALOG_WAIVER_LIMIT
):
    """Builds a six-position waiver pool (up to max_per_position non-rostered players per position)."""
    waivers = {pos: [] for pos in WAIVER_POSITIONS}
    rostered_lower = {str(name).strip().lower() for name in (rostered_names or set())}
    seen_by_pos = {pos: set() for pos in WAIVER_POSITIONS}
    limit = max(1, int(max_per_position))

    def _consume(source_catalog, allowed_positions=None):
        for p in source_catalog:
            if not isinstance(p, dict):
                continue
            pos = str(p.get("Real_Pos") or "").strip().upper()
            player_name = str(p.get("Player") or "").strip()
            if not player_name or pos not in waivers:
                continue
            if allowed_positions is not None and pos not in allowed_positions:
                continue
            name_key = player_name.lower()
            if (
                name_key not in rostered_lower
                and name_key not in seen_by_pos[pos]
                and len(waivers[pos]) < limit
            ):
                seen_by_pos[pos].add(name_key)
                waivers[pos].append(
                    {
                        "Player": player_name,
                        "NFL_Team": normalize_team_abbr(p.get("NFL_Team", "UNK")) or "UNK",
                        "Position": pos,
                        "Status": str(p.get("Status") or "Healthy").strip() or "Healthy",
                    }
                )

    _consume(player_catalog or _FALLBACK_PLAYERS)

    # Top up any position that had zero entries in a sparse catalog (e.g. weekly stats without K/DEF)
    empty_positions = {pos for pos in WAIVER_POSITIONS if not waivers[pos]}
    if empty_positions:
        _consume(get_fallback_player_catalog(), allowed_positions=empty_positions)

    return waivers


def compute_add_drop_delta(waiver_proj, drop_proj):
    """Computes net projected weekly point gain from adding a waiver player and dropping a rostered player."""
    return round(float(waiver_proj or 0.0) - float(drop_proj or 0.0), 1)


def find_weakest_rostered_for_position(league_roster_df, position):
    """Finds the weakest eligible rostered player for a given position based on Matchup_Proj.

    Prefers active/bench players over IR-stashed players when non-IR options exist at the position.
    Returns a dict with Player, Fantasy_Slot, Real_Pos, and Matchup_Proj, or None if none rostered.
    """
    if league_roster_df is None or league_roster_df.empty:
        return None
    pos_key = str(position or "").strip().upper()
    if not pos_key or "Real_Pos" not in league_roster_df.columns:
        return None

    pos_mask = league_roster_df["Real_Pos"].astype(str).str.strip().str.upper() == pos_key
    pos_df = league_roster_df[pos_mask].copy()
    if pos_df.empty:
        return None

    if "Fantasy_Slot" in pos_df.columns:
        non_ir = pos_df[
            ~pos_df["Fantasy_Slot"].astype(str).str.strip().str.upper().isin({"IR", "IR-R"})
        ]
        if not non_ir.empty:
            pos_df = non_ir

    if "Matchup_Proj" in pos_df.columns:
        pos_df["_proj_num"] = pd.to_numeric(pos_df["Matchup_Proj"], errors="coerce").fillna(0.0)
    else:
        pos_df["_proj_num"] = 0.0

    weakest = pos_df.sort_values(["_proj_num", "Player"], ascending=[True, True]).iloc[0]
    return {
        "Player": str(weakest.get("Player", "")),
        "Fantasy_Slot": str(weakest.get("Fantasy_Slot", "BN")),
        "Real_Pos": pos_key,
        "Matchup_Proj": round(float(weakest["_proj_num"]), 1),
    }


def build_waiver_wire_board(
    waiver_pool,
    league_roster_df,
    projection_fn,
    matchup_fn,
    locked_teams=None,
    position_filter="All",
    hide_locked=False,
):
    """Scores available waiver players for the selected week and computes add/drop deltas."""
    columns = [
        "Player",
        "Position",
        "NFL_Team",
        "Status",
        "Opponent",
        "Opp_Abbr",
        "Opp_Def_Rank",
        "Is_Bye",
        "Is_Locked",
        "Matchup_Proj",
        "Weakest_Rostered",
        "Weakest_Rostered_Player",
        "Weakest_Rostered_Proj",
        "Add_Drop_Delta",
    ]
    if not waiver_pool:
        return pd.DataFrame(columns=columns)

    locked = {normalize_team_abbr(t) for t in (locked_teams or set()) if str(t or "").strip()}
    rostered_lower = set()
    if (
        league_roster_df is not None
        and not league_roster_df.empty
        and "Player" in league_roster_df.columns
    ):
        rostered_lower = {
            str(name).strip().lower() for name in league_roster_df["Player"].dropna().tolist()
        }

    filter_key = str(position_filter or "All").strip()
    filter_upper = filter_key.upper()
    if filter_upper == "STREAMING":
        allowed_positions = set(STREAMING_POSITIONS)
    elif filter_upper in WAIVER_POSITIONS:
        allowed_positions = {filter_upper}
    else:
        allowed_positions = set(WAIVER_POSITIONS)

    weakest_by_pos = {
        pos: find_weakest_rostered_for_position(league_roster_df, pos) for pos in WAIVER_POSITIONS
    }

    rows = []
    seen_players = set()
    for pos_key, candidates in waiver_pool.items():
        norm_pos = str(pos_key or "").strip().upper()
        if norm_pos not in allowed_positions:
            continue
        for cand in candidates or []:
            if not isinstance(cand, dict):
                continue
            player = str(cand.get("Player") or "").strip()
            if not player:
                continue
            player_key = player.lower()
            if player_key in rostered_lower or player_key in seen_players:
                continue
            seen_players.add(player_key)

            nfl_team = normalize_team_abbr(cand.get("NFL_Team", "UNK")) or "UNK"
            status = str(cand.get("Status") or "Healthy").strip() or "Healthy"
            is_locked = bool(nfl_team in locked)
            if hide_locked and is_locked:
                continue

            matchup = matchup_fn(nfl_team) or {}
            opponent = str(matchup.get("opponent") or "TBD")
            opp_abbr = str(matchup.get("opp_abbr") or "")
            def_rank_raw = matchup.get("def_rank", 16.0)
            try:
                def_rank = round(float(def_rank_raw))
            except (TypeError, ValueError):
                def_rank = 16
            is_bye = bool(matchup.get("is_bye", False))

            proj = round(float(projection_fn(player, nfl_team, norm_pos, status) or 0.0), 1)
            weakest = weakest_by_pos.get(norm_pos)
            if weakest is not None:
                weakest_proj = float(weakest["Matchup_Proj"])
                weakest_label = f"{weakest['Player']} ({weakest_proj:.1f} pts)"
                weakest_player = weakest["Player"]
            else:
                weakest_proj = 0.0
                weakest_label = "— (Open)"
                weakest_player = ""

            delta = compute_add_drop_delta(proj, weakest_proj)
            rows.append(
                {
                    "Player": player,
                    "Position": norm_pos,
                    "NFL_Team": nfl_team,
                    "Status": status,
                    "Opponent": opponent,
                    "Opp_Abbr": opp_abbr,
                    "Opp_Def_Rank": def_rank,
                    "Is_Bye": is_bye,
                    "Is_Locked": is_locked,
                    "Matchup_Proj": proj,
                    "Weakest_Rostered": weakest_label,
                    "Weakest_Rostered_Player": weakest_player,
                    "Weakest_Rostered_Proj": weakest_proj,
                    "Add_Drop_Delta": delta,
                }
            )

    if not rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(rows, columns=columns)
    return df.sort_values(
        ["Matchup_Proj", "Add_Drop_Delta", "Player"], ascending=[False, False, True]
    ).reset_index(drop=True)


def format_projected_waiver_targets(waiver_candidates, projection_fn, limit=2):
    """Scores waiver candidates and formats top replacements with projected points."""
    scored = []
    for cand in waiver_candidates or []:
        if not isinstance(cand, dict) or not cand.get("Player"):
            continue
        player = str(cand["Player"]).strip()
        nfl_team = normalize_team_abbr(cand.get("NFL_Team", "UNK")) or "UNK"
        pos = str(cand.get("Position") or cand.get("Real_Pos") or "").strip().upper()
        status = str(cand.get("Status") or "Healthy").strip() or "Healthy"
        proj = round(float(projection_fn(player, nfl_team, pos, status) or 0.0), 1)
        scored.append((proj, player, nfl_team))

    if not scored:
        return ["Top Projected Waiver Option"]

    scored.sort(key=lambda item: (-item[0], item[1]))
    top = scored[: max(1, int(limit))]
    return [f"**{player}** ({team}, {proj:.1f} pts)" for proj, player, team in top]


def find_top_streaming_upgrade(waiver_board_df, starters_df, position):
    """Returns the top unlocked waiver streaming upgrade for K/DEF if it outscores the starter."""
    if waiver_board_df is None or waiver_board_df.empty:
        return None
    pos_key = str(position or "").strip().upper()
    pos_waivers = waiver_board_df[
        (waiver_board_df["Position"] == pos_key)
        & (~waiver_board_df["Is_Bye"])
        & (~waiver_board_df["Is_Locked"])
        & (waiver_board_df["Matchup_Proj"] > 0.0)
    ]
    if pos_waivers.empty:
        return None

    best_waiver = pos_waivers.sort_values(
        ["Matchup_Proj", "Add_Drop_Delta"], ascending=[False, False]
    ).iloc[0]

    starter_proj = 0.0
    starter_name = None
    if starters_df is not None and not starters_df.empty and "Real_Pos" in starters_df.columns:
        pos_starters = starters_df[
            starters_df["Real_Pos"].astype(str).str.strip().str.upper() == pos_key
        ]
        if not pos_starters.empty:
            proj_series = pd.to_numeric(pos_starters["Matchup_Proj"], errors="coerce").fillna(0.0)
            min_idx = proj_series.idxmin()
            starter_proj = round(float(proj_series.loc[min_idx]), 1)
            starter_name = str(pos_starters.loc[min_idx, "Player"])

    waiver_proj = round(float(best_waiver["Matchup_Proj"]), 1)
    delta = compute_add_drop_delta(waiver_proj, starter_proj)
    if starter_name is not None and delta <= 0.0:
        return None

    return {
        "Player": str(best_waiver["Player"]),
        "NFL_Team": str(best_waiver["NFL_Team"]),
        "Opponent": str(best_waiver["Opponent"]),
        "Opp_Def_Rank": int(best_waiver["Opp_Def_Rank"]),
        "Matchup_Proj": waiver_proj,
        "Starter_Player": starter_name,
        "Starter_Proj": starter_proj,
        "Delta": delta,
    }


def build_demo_roster(ppg_dict=None, player_catalog=None, scoring_format=DEFAULT_SCORING_FORMAT):
    """Builds the normalized Demo Roster DataFrame and metadata dict."""
    fmt = normalize_scoring_format(scoring_format)
    effective_catalog = (
        player_catalog
        if player_catalog is not None
        else get_fallback_player_catalog(scoring_format=fmt)
    )
    entries = get_demo_roster_entries(
        ppg_dict=ppg_dict,
        player_catalog=effective_catalog,
        scoring_format=fmt,
    )
    df = normalize_roster_df(entries, league_name=DEMO_LEAGUE_NAME, fantasy_team=DEMO_TEAM_NAME)
    rostered = set(df["Player"].tolist())
    meta = {
        DEMO_LEAGUE_NAME: {
            "league_key": "demo.l.0",
            "settings": dict(DEFAULT_LEAGUE_SETTINGS),
            "waivers": _build_waivers_from_catalog(effective_catalog, rostered),
        }
    }
    return df, meta


def add_manual_player(
    entries, player, nfl_team, real_pos, fantasy_slot="BN", health_status="Healthy"
):
    """Adds a player to manual roster entries (or updates slot/health if already present)."""
    updated = [dict(item) for item in (entries or [])]
    clean_name = str(player).strip()
    if not clean_name:
        return updated

    slot = fantasy_slot if fantasy_slot in VALID_SLOTS else "BN"
    health = health_status if health_status in VALID_HEALTH_STATUSES else "Healthy"
    team = NFL_ABBR_MAP.get(str(nfl_team).strip().upper(), str(nfl_team).strip().upper() or "UNK")
    pos = str(real_pos).strip().upper() or "WR"

    for item in updated:
        if item["Player"].lower() == clean_name.lower():
            item["NFL_Team"] = team
            item["Real_Pos"] = pos
            item["Fantasy_Slot"] = slot
            item["Health_Status"] = health
            return updated

    updated.append(
        {
            "Player": clean_name,
            "NFL_Team": team,
            "Real_Pos": pos,
            "Fantasy_Slot": slot,
            "Health_Status": health,
        }
    )
    return updated


def remove_manual_player(entries, player_name):
    """Removes a player from manual roster entries by name (case-insensitive)."""
    target = str(player_name).strip().lower()
    return [dict(item) for item in (entries or []) if item["Player"].strip().lower() != target]


def build_manual_roster_df(
    entries, player_catalog=None, league_name=MANUAL_LEAGUE_NAME, fantasy_team=MANUAL_TEAM_NAME
):
    """Builds the normalized Manual Roster DataFrame and metadata dict."""
    df = normalize_roster_df(entries, league_name=league_name, fantasy_team=fantasy_team)
    rostered = set(df["Player"].tolist())
    meta = {
        league_name: {
            "league_key": "manual.l.0",
            "settings": dict(DEFAULT_LEAGUE_SETTINGS),
            "waivers": _build_waivers_from_catalog(player_catalog, rostered),
        }
    }
    return df, meta


# =====================================================================
# SLEEPER ROSTER NORMALIZATION
# =====================================================================


def _resolve_sleeper_player_fields(player_id, players_directory):
    """Extracts (Player, NFL_Team, Real_Pos, Health_Status) from Sleeper's NFL players directory."""
    pid = str(player_id).strip()
    info = (players_directory or {}).get(pid)
    if not isinstance(info, dict):
        if pid.isalpha() and len(pid) <= 3:
            abbr = NFL_ABBR_MAP.get(pid.upper(), pid.upper())
            return f"{abbr} DEF", abbr, "DEF", "Healthy"
        return f"Player {pid}", "UNK", "WR", "Healthy"

    raw_pos = str(info.get("position") or "").strip().upper()
    if not raw_pos:
        fantasy_positions = info.get("fantasy_positions") or []
        raw_pos = str(fantasy_positions[0]).strip().upper() if fantasy_positions else "WR"
    real_pos = "DEF" if raw_pos in {"DEF", "DST", "D/ST"} else raw_pos

    raw_team = str(info.get("team") or (pid if real_pos == "DEF" else "UNK")).strip().upper()
    nfl_team = NFL_ABBR_MAP.get(raw_team, raw_team or "UNK")

    full_name = str(info.get("full_name") or "").strip()
    if not full_name:
        first_name = str(info.get("first_name") or "").strip()
        last_name = str(info.get("last_name") or "").strip()
        full_name = f"{first_name} {last_name}".strip()

    if real_pos == "DEF":
        base_name = full_name or nfl_team
        if not base_name.upper().endswith("DEF"):
            full_name = f"{base_name} DEF"
        else:
            full_name = base_name
    elif not full_name:
        full_name = f"Player {pid}"

    health_status = normalize_sleeper_injury_status(info.get("injury_status"))
    return full_name, nfl_team, real_pos, health_status


def build_sleeper_roster_df(
    league_payload,
    rosters,
    league_users,
    players_directory,
    user_id,
    player_catalog=None,
    league_name_override=None,
):
    """Maps a Sleeper league + user roster into the exact ROSTER_COLUMNS DataFrame and league_meta contract."""
    target_uid = str(user_id or "").strip()
    matched_roster = None
    for roster in rosters or []:
        if not isinstance(roster, dict):
            continue
        owner_id = str(roster.get("owner_id") or "").strip()
        co_owners = {str(c).strip() for c in (roster.get("co_owners") or []) if c is not None}
        if target_uid and (owner_id == target_uid or target_uid in co_owners):
            matched_roster = roster
            break

    if matched_roster is None:
        return pd.DataFrame(columns=ROSTER_COLUMNS), {}

    league_id = str((league_payload or {}).get("league_id") or "0").strip()
    league_name = (
        str(league_name_override).strip()
        if league_name_override
        else str((league_payload or {}).get("name") or f"Sleeper League {league_id}").strip()
    )

    owner_uid = str(matched_roster.get("owner_id") or target_uid).strip()
    users_by_id = {
        str(u.get("user_id") or "").strip(): u
        for u in (league_users or [])
        if isinstance(u, dict) and u.get("user_id") is not None
    }
    user_info = users_by_id.get(owner_uid) or users_by_id.get(target_uid) or {}
    user_meta = user_info.get("metadata") if isinstance(user_info.get("metadata"), dict) else {}
    team_name = (
        str(user_meta.get("team_name") or "").strip()
        or str(user_info.get("display_name") or "").strip()
        or f"Team {matched_roster.get('roster_id', 1)}"
    )

    raw_positions = (league_payload or {}).get("roster_positions") or []
    starter_slots = [
        SLEEPER_SLOT_MAP.get(str(p).strip().upper(), str(p).strip().upper())
        for p in raw_positions
        if str(p or "").strip().upper() not in {"", "BN", "IR"}
    ]

    rows = []
    seen_ids = set()

    for idx, raw_pid in enumerate(matched_roster.get("starters") or []):
        pid = str(raw_pid or "").strip()
        if not pid or pid == "0" or pid in seen_ids:
            continue
        seen_ids.add(pid)
        p_name, nfl_team, real_pos, health_status = _resolve_sleeper_player_fields(
            pid, players_directory
        )
        slot = starter_slots[idx] if idx < len(starter_slots) else real_pos
        rows.append(
            {
                "League": league_name,
                "Fantasy_Team": team_name,
                "Player": p_name,
                "NFL_Team": nfl_team,
                "Real_Pos": real_pos,
                "Fantasy_Slot": slot,
                "Health_Status": health_status,
                "Player_ID": pid,
            }
        )

    for raw_pid in matched_roster.get("reserve") or []:
        pid = str(raw_pid or "").strip()
        if not pid or pid == "0" or pid in seen_ids:
            continue
        seen_ids.add(pid)
        p_name, nfl_team, real_pos, health_status = _resolve_sleeper_player_fields(
            pid, players_directory
        )
        rows.append(
            {
                "League": league_name,
                "Fantasy_Team": team_name,
                "Player": p_name,
                "NFL_Team": nfl_team,
                "Real_Pos": real_pos,
                "Fantasy_Slot": "IR",
                "Health_Status": health_status,
                "Player_ID": pid,
            }
        )

    bench_pool = list(matched_roster.get("players") or []) + list(matched_roster.get("taxi") or [])
    for raw_pid in bench_pool:
        pid = str(raw_pid or "").strip()
        if not pid or pid == "0" or pid in seen_ids:
            continue
        seen_ids.add(pid)
        p_name, nfl_team, real_pos, health_status = _resolve_sleeper_player_fields(
            pid, players_directory
        )
        rows.append(
            {
                "League": league_name,
                "Fantasy_Team": team_name,
                "Player": p_name,
                "NFL_Team": nfl_team,
                "Real_Pos": real_pos,
                "Fantasy_Slot": "BN",
                "Health_Status": health_status,
                "Player_ID": pid,
            }
        )

    df = normalize_roster_df(rows, league_name=league_name, fantasy_team=team_name)
    rostered = set(df["Player"].tolist())
    meta = {
        league_name: {
            "league_key": f"sleeper.l.{league_id}",
            "league_id": league_id,
            "settings": extract_sleeper_league_settings(league_payload),
            "waivers": _build_waivers_from_catalog(player_catalog, rostered),
        }
    }
    return df, meta


# =====================================================================
# BULK ROSTER PASTE & CSV IMPORT HELPERS
# =====================================================================

MAX_BULK_IMPORT_BYTES = 65_536
MAX_BULK_IMPORT_LINES = 200
MAX_UNMATCHED_PREVIEW = 25

_BULK_SLOT_ALIASES = {
    "FLEX": "W/R/T",
    "W/R/T": "W/R/T",
    "WRT": "W/R/T",
    "SUPER_FLEX": "S-FLEX",
    "SUPERFLEX": "S-FLEX",
    "SFLEX": "S-FLEX",
    "S-FLEX": "S-FLEX",
    "SF": "S-FLEX",
    "BENCH": "BN",
    "BN": "BN",
    "BE": "BN",
    "IR": "IR",
    "RES": "IR",
    "RESERVE": "IR",
    "DST": "DEF",
    "D/ST": "DEF",
    "DEF": "DEF",
    "QB": "QB",
    "RB": "RB",
    "WR": "WR",
    "TE": "TE",
    "K": "K",
}

_BULK_HEALTH_ALIASES = {
    "": "Healthy",
    "HEALTHY": "Healthy",
    "ACTIVE": "Healthy",
    "H": "Healthy",
    "Q": "Q",
    "QUESTIONABLE": "Q",
    "D": "D",
    "DOUBTFUL": "D",
    "O": "O",
    "OUT": "O",
    "SUS": "O",
    "SUSPENDED": "O",
    "IR": "IR",
    "PUP": "IR",
    "RESERVE": "IR",
}

_NAME_SUFFIX_RE = re.compile(r"\b(?:jr|sr|ii|iii|iv|v)\b", re.IGNORECASE)
_DEF_TOKEN_RE = re.compile(r"\b(?:d/st|dst|def|defense)\b", re.IGNORECASE)


def _normalize_player_match_key(name):
    """Normalizes a player name for case-insensitive and punctuation-insensitive catalog matching."""
    text = str(name or "").strip().lower()
    text = _DEF_TOKEN_RE.sub(" def ", text)
    text = re.sub(r"['\u2019`.]", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = _NAME_SUFFIX_RE.sub("", text)
    return " ".join(text.split())


def _normalize_bulk_slot(raw_slot):
    cleaned = str(raw_slot or "").strip().upper()
    mapped = _BULK_SLOT_ALIASES.get(cleaned, cleaned)
    return mapped if mapped in VALID_SLOTS else "BN"


def _normalize_bulk_health(raw_health):
    cleaned = str(raw_health or "").strip().upper()
    mapped = _BULK_HEALTH_ALIASES.get(cleaned, "Healthy")
    return mapped if mapped in VALID_HEALTH_STATUSES else "Healthy"


def _build_catalog_lookup_index(player_catalog):
    """Indexes player_catalog by normalized name keys (including defense aliases)."""
    index = {}
    for entry in player_catalog or _FALLBACK_PLAYERS:
        if not isinstance(entry, dict) or not entry.get("Player"):
            continue
        keys = {_normalize_player_match_key(entry["Player"])}
        if str(entry.get("Real_Pos", "")).upper() == "DEF":
            base_no_def = re.sub(r"\s+def$", "", _normalize_player_match_key(entry["Player"]))
            team_abbr = str(entry.get("NFL_Team", "")).strip().lower()
            if base_no_def:
                keys.add(base_no_def)
                parts = base_no_def.split()
                if parts:
                    keys.add(f"{parts[-1]} def")
            if team_abbr:
                keys.add(f"{team_abbr} def")
        for key in keys:
            if key:
                index.setdefault(key, []).append(entry)
    return index


def _match_catalog_entry(raw_name, catalog_index, hint_team="", hint_pos=""):
    key = _normalize_player_match_key(raw_name)
    if not key:
        return None
    candidates = catalog_index.get(key)
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    norm_team = NFL_ABBR_MAP.get(hint_team.strip().upper(), hint_team.strip().upper())
    norm_pos = hint_pos.strip().upper()
    for cand in candidates:
        if norm_team and str(cand.get("NFL_Team", "")).upper() == norm_team:
            if not norm_pos or str(cand.get("Real_Pos", "")).upper() == norm_pos:
                return cand
    for cand in candidates:
        if norm_pos and str(cand.get("Real_Pos", "")).upper() == norm_pos:
            return cand
    return candidates[0]


def format_unmatched_preview(unmatched, max_entries=MAX_UNMATCHED_PREVIEW, total_count=None):
    """Formats unmatched player names for UI warnings, truncating beyond max_entries."""
    items = list(unmatched or [])
    if not items:
        return ""
    limit = max(1, int(max_entries))
    shown = items[:limit]
    effective_total = max(len(items), int(total_count)) if total_count is not None else len(items)
    remaining = max(0, effective_total - len(shown))
    preview = "Unmatched entries (not imported): " + ", ".join(f"`{name}`" for name in shown)
    if remaining > 0:
        preview += f" (+{remaining} more)"
    return preview


def parse_bulk_roster_input(raw_text, player_catalog=None):
    """Parses plain-text lines or CSV roster text and matches players against player_catalog.

    Plain-text format (one player per line):
        Player Name[, Fantasy_Slot[, Health_Status]]
    CSV format (with header row):
        Player and optional Fantasy_Slot, Health_Status, NFL_Team, Real_Pos columns.

    Raises:
        ValueError: If raw_text exceeds MAX_BULK_IMPORT_BYTES (UTF-8 encoded) or
            MAX_BULK_IMPORT_LINES non-empty lines.

    Returns:
        dict with keys:
            - "matched": list of normalized manual roster entry dicts
            - "unmatched": list of raw player names that could not be matched
    """
    if not raw_text:
        return {"matched": [], "unmatched": []}

    text = str(raw_text)
    encoded_bytes = len(text.encode("utf-8"))
    if encoded_bytes > MAX_BULK_IMPORT_BYTES:
        raise ValueError(
            f"Bulk roster input exceeds maximum size of {MAX_BULK_IMPORT_BYTES:,} bytes "
            f"({encoded_bytes:,} bytes provided)."
        )

    cleaned_text = text.lstrip("\ufeff").strip()
    if not cleaned_text:
        return {"matched": [], "unmatched": []}

    non_empty_lines = [line for line in cleaned_text.splitlines() if line.strip()]
    if not non_empty_lines:
        return {"matched": [], "unmatched": []}
    if len(non_empty_lines) > MAX_BULK_IMPORT_LINES:
        raise ValueError(
            f"Bulk roster input exceeds maximum of {MAX_BULK_IMPORT_LINES} lines "
            f"({len(non_empty_lines):,} non-empty lines provided)."
        )

    first_row = next(csv.reader([non_empty_lines[0]]), [])
    header_tokens = {cell.strip().lower().replace(" ", "_") for cell in first_row}
    is_csv_with_header = bool(header_tokens & {"player", "player_name", "name"})

    parsed_rows = []
    if is_csv_with_header:
        reader = csv.DictReader(io.StringIO("\n".join(non_empty_lines)))
        for row in reader:
            if not isinstance(row, dict):
                continue
            norm_row = {
                str(k).strip().lower().replace(" ", "_"): (v or "").strip()
                for k, v in row.items()
                if k is not None
            }
            raw_player = (
                norm_row.get("player") or norm_row.get("player_name") or norm_row.get("name") or ""
            )
            if not raw_player:
                continue
            parsed_rows.append(
                {
                    "raw_player": raw_player,
                    "slot": norm_row.get("fantasy_slot")
                    or norm_row.get("slot")
                    or norm_row.get("lineup_slot")
                    or "",
                    "health": norm_row.get("health_status")
                    or norm_row.get("health")
                    or norm_row.get("status")
                    or norm_row.get("injury_status")
                    or "",
                    "team": norm_row.get("nfl_team") or norm_row.get("team") or "",
                    "pos": norm_row.get("real_pos")
                    or norm_row.get("pos")
                    or norm_row.get("position")
                    or "",
                }
            )
    else:
        for line in non_empty_lines:
            cells = [cell.strip() for cell in next(csv.reader([line]), [])]
            if not cells or not cells[0]:
                continue
            parsed_rows.append(
                {
                    "raw_player": cells[0],
                    "slot": cells[1] if len(cells) > 1 else "",
                    "health": cells[2] if len(cells) > 2 else "",
                    "team": "",
                    "pos": "",
                }
            )

    catalog_index = _build_catalog_lookup_index(player_catalog)
    matched = []
    unmatched = []
    seen_players = set()

    for item in parsed_rows:
        cand = _match_catalog_entry(
            item["raw_player"],
            catalog_index,
            hint_team=item["team"],
            hint_pos=item["pos"],
        )
        if cand is None:
            unmatched.append(item["raw_player"])
            continue

        canonical_name = cand["Player"]
        norm_key = canonical_name.lower()
        slot = _normalize_bulk_slot(item["slot"])
        health = _normalize_bulk_health(item["health"])
        entry = {
            "Player": canonical_name,
            "NFL_Team": cand["NFL_Team"],
            "Real_Pos": cand["Real_Pos"],
            "Fantasy_Slot": slot,
            "Health_Status": health,
        }
        if norm_key in seen_players:
            for existing in matched:
                if existing["Player"].lower() == norm_key:
                    existing.update(entry)
                    break
        else:
            seen_players.add(norm_key)
            matched.append(entry)

    return {"matched": matched, "unmatched": unmatched}


def apply_bulk_roster_import(existing_entries, matched_entries, mode="replace"):
    """Applies bulk-parsed roster entries by replacing or merging into existing manual roster entries."""
    updated = [] if mode == "replace" else [dict(item) for item in (existing_entries or [])]
    for entry in matched_entries or []:
        updated = add_manual_player(
            updated,
            player=entry.get("Player", ""),
            nfl_team=entry.get("NFL_Team", "UNK"),
            real_pos=entry.get("Real_Pos", "WR"),
            fantasy_slot=entry.get("Fantasy_Slot", "BN"),
            health_status=entry.get("Health_Status", "Healthy"),
        )
    return updated
