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


def parse_bulk_roster_input(raw_text, player_catalog=None):
    """Parses plain-text lines or CSV roster text and matches players against player_catalog.

    Plain-text format (one player per line):
        Player Name[, Fantasy_Slot[, Health_Status]]
    CSV format (with header row):
        Player and optional Fantasy_Slot, Health_Status, NFL_Team, Real_Pos columns.

    Returns:
        dict with keys:
            - "matched": list of normalized manual roster entry dicts
            - "unmatched": list of raw player names that could not be matched
    """
    if not raw_text or not str(raw_text).strip():
        return {"matched": [], "unmatched": []}

    cleaned_text = str(raw_text).lstrip("\ufeff").strip()
    non_empty_lines = [line for line in cleaned_text.splitlines() if line.strip()]
    if not non_empty_lines:
        return {"matched": [], "unmatched": []}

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
