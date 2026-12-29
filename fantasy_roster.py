"""Roster normalization, Demo Roster, and Manual Roster Builder helpers.

Provides zero-auth fantasy roster state normalized to the exact DataFrame schema
consumed by the Prescriptive Managerial Audit in ``app.py``.
"""

import re

import pandas as pd

from fantasy_pipeline import DEFAULT_LEAGUE_SETTINGS, ROSTER_COLUMNS

VALID_SLOTS = ["QB", "RB", "WR", "TE", "W/R/T", "K", "DEF", "BN", "IR"]
VALID_HEALTH_STATUSES = ["Healthy", "Q", "D", "O", "IR"]

DEMO_LEAGUE_NAME = "Demo League (NFLverse Sample)"
DEMO_TEAM_NAME = "Demo Roster"
MANUAL_LEAGUE_NAME = "Manual Roster"
MANUAL_TEAM_NAME = "My Custom Roster"

NFL_ABBR_MAP = {"LA": "LAR", "OAK": "LV", "SD": "LAC", "WSH": "WAS", "STL": "LAR"}

SKILL_POSITIONS = {"QB", "RB", "WR", "TE", "K"}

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
    {"Player": "Brandon Aubrey", "NFL_Team": "DAL", "Real_Pos": "K", "PPG": 10.2},
    {"Player": "Harrison Butker", "NFL_Team": "KC", "Real_Pos": "K", "PPG": 9.4},
    {"Player": "Pittsburgh Steelers DEF", "NFL_Team": "PIT", "Real_Pos": "DEF", "PPG": 9.1},
    {"Player": "Baltimore Ravens DEF", "NFL_Team": "BAL", "Real_Pos": "DEF", "PPG": 8.6},
    {"Player": "Kansas City Chiefs DEF", "NFL_Team": "KC", "Real_Pos": "DEF", "PPG": 8.2},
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


def get_fallback_player_catalog(df_teams=None):
    """Returns a built-in NFL player + team DEF catalog when nflverse is unreachable."""
    catalog = [dict(p) for p in _FALLBACK_PLAYERS]
    if df_teams is not None and not df_teams.empty:
        existing_defs = {p["Player"] for p in catalog if p["Real_Pos"] == "DEF"}
        for _, row in df_teams.iterrows():
            def_name = f"{row['team']} DEF"
            if def_name not in existing_defs:
                catalog.append(
                    {
                        "Player": def_name,
                        "NFL_Team": str(row["abbr"]).upper(),
                        "Real_Pos": "DEF",
                        "PPG": 7.0,
                    }
                )
    return catalog


def build_player_catalog_from_weekly(weekly_df, clean_name_fn, df_teams=None):
    """Builds a searchable player catalog (Player, NFL_Team, Real_Pos, PPG) from nflverse weekly stats."""
    if weekly_df is None or weekly_df.empty:
        return get_fallback_player_catalog(df_teams)

    df = weekly_df.copy()
    if "season_type" in df.columns:
        reg_df = df[df["season_type"] == "REG"]
        if not reg_df.empty:
            df = reg_df

    name_col = "player_display_name" if "player_display_name" in df.columns else "player_name"
    pts_col = "fantasy_points_ppr" if "fantasy_points_ppr" in df.columns else "fantasy_points"
    team_col = (
        "recent_team" if "recent_team" in df.columns else ("team" if "team" in df.columns else None)
    )
    pos_col = "position" if "position" in df.columns else None

    if name_col not in df.columns or pts_col not in df.columns:
        return get_fallback_player_catalog(df_teams)

    df["clean_name"] = df[name_col].apply(clean_name_fn)
    if pos_col:
        df[pos_col] = df[pos_col].astype(str).str.upper()
        df = df[df[pos_col].isin(SKILL_POSITIONS)]

    if df.empty:
        return get_fallback_player_catalog(df_teams)

    if "week" in df.columns:
        df = df.sort_values("week")

    agg_spec = {pts_col: "mean"}
    if team_col:
        agg_spec[team_col] = "last"
    if pos_col:
        agg_spec[pos_col] = "last"

    grouped = df.groupby("clean_name", as_index=False).agg(agg_spec)
    grouped = grouped.sort_values(pts_col, ascending=False)

    catalog = []
    for _, row in grouped.iterrows():
        raw_team = str(row[team_col]).upper() if team_col and pd.notna(row[team_col]) else "UNK"
        nfl_team = NFL_ABBR_MAP.get(raw_team, raw_team)
        pos = str(row[pos_col]).upper() if pos_col and pd.notna(row[pos_col]) else "WR"
        ppg = round(float(row[pts_col]), 1) if pd.notna(row[pts_col]) else 0.0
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
                    "NFL_Team": str(row["abbr"]).upper(),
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


def get_demo_roster_entries(ppg_dict=None, player_catalog=None):
    """Returns curated Demo Roster entries calibrated to guarantee an actionable Start/Sit & IR audit."""
    ppg_lookup = ppg_dict or {}
    catalog_by_name = {p["Player"]: p for p in (player_catalog or [])}

    # Select a WR starter vs WR bench pair where the bench WR outscores the starter by > 2.0 PPG
    # so the Start/Sit directive triggers reliably across any NFL season.
    starter_wr2_name = "DeVonta Smith"
    bench_wr_name = "Tee Higgins"

    s_ppg = ppg_lookup.get(starter_wr2_name)
    b_ppg = ppg_lookup.get(bench_wr_name)
    if s_ppg is not None and b_ppg is not None and b_ppg <= s_ppg + 2.0:
        # Swap or pick a higher-PPG bench WR from nflverse baselines
        if s_ppg > b_ppg + 2.0:
            starter_wr2_name, bench_wr_name = bench_wr_name, starter_wr2_name
        elif player_catalog:
            wrs = [
                p
                for p in player_catalog
                if p["Real_Pos"] == "WR" and p["Player"] not in {"CeeDee Lamb", starter_wr2_name}
            ]
            if len(wrs) >= 2:
                bench_wr_name = wrs[0]["Player"]
                # Pick a mid-tier WR2 starter at least 3.0 PPG below bench_wr
                lower_wrs = [p for p in wrs if p["PPG"] <= wrs[0]["PPG"] - 3.0 and p["PPG"] >= 8.0]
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


def _build_waivers_from_catalog(player_catalog, rostered_names):
    waivers = {"QB": [], "RB": [], "WR": []}
    for p in player_catalog or _FALLBACK_PLAYERS:
        pos = p.get("Real_Pos")
        if pos in waivers and p["Player"] not in rostered_names and len(waivers[pos]) < 3:
            waivers[pos].append(
                {
                    "Player": p["Player"],
                    "NFL_Team": p["NFL_Team"],
                    "Position": pos,
                    "Status": "Healthy",
                }
            )
    return waivers


def build_demo_roster(ppg_dict=None, player_catalog=None):
    """Builds the normalized Demo Roster DataFrame and metadata dict."""
    entries = get_demo_roster_entries(ppg_dict=ppg_dict, player_catalog=player_catalog)
    df = normalize_roster_df(entries, league_name=DEMO_LEAGUE_NAME, fantasy_team=DEMO_TEAM_NAME)
    rostered = set(df["Player"].tolist())
    meta = {
        DEMO_LEAGUE_NAME: {
            "league_key": "demo.l.0",
            "settings": dict(DEFAULT_LEAGUE_SETTINGS),
            "waivers": _build_waivers_from_catalog(player_catalog, rostered),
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
