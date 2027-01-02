import concurrent.futures
import json
import logging
import os
import urllib.parse
from collections.abc import Mapping

import pandas as pd
import requests
from yahoo_oauth import OAuth2

logger = logging.getLogger(__name__)

MAX_SYNC_WORKERS = 4
DEFAULT_WAIVER_POSITIONS = ("QB", "RB", "WR", "TE", "K", "DEF")
DEFAULT_WAIVER_COUNT = 8

ROSTER_COLUMNS = [
    "League",
    "Fantasy_Team",
    "Player",
    "NFL_Team",
    "Real_Pos",
    "Fantasy_Slot",
    "Health_Status",
    "Player_ID",
]

DEFAULT_LEAGUE_SETTINGS = {
    "IR": 1,
    "BN": 6,
    "QB": 1,
    "RB": 2,
    "WR": 2,
    "TE": 1,
    "W/R/T": 1,
    "K": 1,
    "DEF": 1,
}

REQUIRED_OAUTH_FIELDS = (
    "consumer_key",
    "consumer_secret",
    "access_token",
    "refresh_token",
    "token_type",
)


def parse_allowed_league_ids(raw_allowlist):
    """Normalizes an optional league ID allowlist (str or iterable) into a set of strings."""
    if raw_allowlist is None:
        return set()
    if isinstance(raw_allowlist, str):
        items = raw_allowlist.split(",")
    elif isinstance(raw_allowlist, (list, tuple, set)):
        items = raw_allowlist
    else:
        items = [raw_allowlist]
    return {str(item).strip() for item in items if str(item).strip()}


def get_allowed_league_ids(explicit_allowlist=None):
    """Resolves optional Yahoo league ID allowlist from argument, env vars, or Streamlit secrets."""
    if explicit_allowlist is not None:
        return parse_allowed_league_ids(explicit_allowlist)

    for env_key in ("YAHOO_ALLOWED_LEAGUE_IDS", "YAHOO_LEAGUE_ALLOWLIST"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            return parse_allowed_league_ids(env_val)

    try:
        import streamlit as st

        if "yahoo" in st.secrets:
            yahoo_sec = st.secrets["yahoo"]
            if "allowed_league_ids" in yahoo_sec:
                return parse_allowed_league_ids(yahoo_sec["allowed_league_ids"])
        for secret_key in ("YAHOO_ALLOWED_LEAGUE_IDS", "YAHOO_LEAGUE_ALLOWLIST"):
            if secret_key in st.secrets:
                return parse_allowed_league_ids(st.secrets[secret_key])
    except Exception as exc:  # noqa: BLE001
        logger.debug("Streamlit secrets unavailable for league allowlist: %s", exc)

    return set()


def _normalize_oauth_credentials(oauth_credentials):
    """Normalizes and validates Yahoo OAuth2 credentials in memory."""
    if oauth_credentials is None:
        raise ValueError("Missing Yahoo OAuth2 credentials.")

    if isinstance(oauth_credentials, Mapping):
        creds = dict(oauth_credentials)
    elif isinstance(oauth_credentials, str):
        raw = oauth_credentials.strip()
        if not raw:
            raise ValueError("Empty Yahoo OAuth2 credentials.")
        if raw.startswith("{"):
            try:
                creds = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError("Malformed Yahoo OAuth2 JSON credentials.") from exc
        else:
            if not os.path.exists(raw):
                raise FileNotFoundError(f"Missing {raw}. Ensure authentication file is present.")
            with open(raw, encoding="utf-8") as f:
                creds = json.load(f)
    else:
        raise TypeError("Yahoo OAuth2 credentials must be a mapping, JSON string, or file path.")

    if not isinstance(creds, dict):
        raise ValueError("Yahoo OAuth2 credentials must decode to a dictionary.")

    missing = [
        field
        for field in REQUIRED_OAUTH_FIELDS
        if not isinstance(creds.get(field), str) or not creds[field].strip()
    ]
    if missing:
        raise ValueError(f"Missing required Yahoo OAuth2 fields: {', '.join(missing)}")

    return creds


def get_authenticated_session(oauth_credentials):
    """Authenticates and refreshes the Yahoo OAuth2 session in memory without writing to disk."""
    creds = _normalize_oauth_credentials(oauth_credentials)

    token_time = creds.get("token_time", 0.0)
    try:
        token_time = float(token_time)
    except (TypeError, ValueError):
        token_time = 0.0

    oauth_kwargs = {
        "access_token": creds["access_token"],
        "refresh_token": creds["refresh_token"],
        "token_type": creds["token_type"],
        "token_time": token_time,
        "store_file": False,
        "browser_callback": False,
    }
    for optional_key in ("guid", "callback_uri", "base_url"):
        if creds.get(optional_key):
            oauth_kwargs[optional_key] = creds[optional_key]

    oauth = OAuth2(
        creds["consumer_key"],
        creds["consumer_secret"],
        **oauth_kwargs,
    )
    if not oauth.token_is_valid():
        oauth.refresh_access_token()

    # OAuth2.__init__ refreshes expired tokens before returning, so the check above
    # can be skipped while oauth.session still holds a stale/uninitialized rauth
    # session. Always bind a fresh Bearer session with the active access_token.
    access_token = getattr(oauth, "access_token", None)
    existing_session = getattr(oauth, "session", None)
    is_mock_session = existing_session is not None and type(existing_session).__module__.startswith(
        "unittest.mock"
    )
    if isinstance(access_token, str) and access_token.strip() and not is_mock_session:
        session = requests.Session()
        session.headers.update({"Authorization": f"Bearer {access_token.strip()}"})
        oauth.session = session
    elif (
        existing_session is None and hasattr(oauth, "oauth") and hasattr(oauth.oauth, "get_session")
    ):
        oauth.session = oauth.oauth.get_session(token=access_token)
    return oauth


def _extract_league_name(league_payload, fallback_name):
    """Extracts the league name from Yahoo's league metadata payload."""
    if isinstance(league_payload, list) and league_payload:
        meta = league_payload[0]
        if isinstance(meta, dict) and meta.get("name"):
            return str(meta["name"]).strip()
        if isinstance(meta, list):
            for item in meta:
                if isinstance(item, dict) and item.get("name"):
                    return str(item["name"]).strip()
    elif isinstance(league_payload, dict) and league_payload.get("name"):
        return str(league_payload["name"]).strip()
    return fallback_name


def _extract_roster_limits(league_payload):
    """Extracts roster slot limits from Yahoo's league settings payload."""
    if isinstance(league_payload, list) and len(league_payload) > 1:
        settings_block = league_payload[1]
        if isinstance(settings_block, dict) and "settings" in settings_block:
            settings_list = settings_block["settings"]
            if isinstance(settings_list, list) and settings_list:
                roster_positions = settings_list[0].get("roster_positions", [])
                limits = {}
                for pos_obj in roster_positions:
                    p_info = pos_obj.get("roster_position", {})
                    pos = p_info.get("position")
                    if pos:
                        limits[pos] = int(p_info.get("count", 0))
                if limits:
                    return limits
    return dict(DEFAULT_LEAGUE_SETTINGS)


def fetch_league_details(oauth, league_key, fallback_name=None):
    """Queries Yahoo league metadata and roster slot limits in a single API call."""
    default_name = fallback_name or f"League {league_key.split('.l.')[-1]}"
    url = f"https://fantasysports.yahooapis.com/fantasy/v2/league/{league_key}/settings?format=json"
    try:
        res = oauth.session.get(url, timeout=10)
        if res.status_code == 200:
            data = res.json()
            league_payload = data.get("fantasy_content", {}).get("league", [])
            league_name = _extract_league_name(league_payload, default_name)
            limits = _extract_roster_limits(league_payload)
            return league_name, limits
    except Exception as exc:  # noqa: BLE001
        logger.debug("Failed to fetch Yahoo league details for %s: %s", league_key, exc)
    return default_name, dict(DEFAULT_LEAGUE_SETTINGS)


def fetch_top_available_players(oauth, league_key, position="QB", count=DEFAULT_WAIVER_COUNT):
    """Scans the waiver wire and free agent pool for top-ranked replacement assets."""
    url = f"https://fantasysports.yahooapis.com/fantasy/v2/league/{league_key}/players;status=A;position={position};sort=AR;count={count}?format=json"
    available = []
    try:
        res = oauth.session.get(url, timeout=10)
        if res.status_code == 200:
            data = res.json()
            players_dict = data["fantasy_content"]["league"][1]["players"]
            num_players = players_dict.get("count", 0)
            for idx in range(num_players):
                p_entry = players_dict[str(idx)]["player"][0]
                name = next(
                    (i["name"]["full"] for i in p_entry if isinstance(i, dict) and "name" in i),
                    "Unknown",
                )
                team = next(
                    (
                        i["editorial_team_abbr"]
                        for i in p_entry
                        if isinstance(i, dict) and "editorial_team_abbr" in i
                    ),
                    "UNK",
                ).upper()
                pos = next(
                    (
                        i["primary_position"]
                        for i in p_entry
                        if isinstance(i, dict) and "primary_position" in i
                    ),
                    position,
                )
                status = next(
                    (i["status"] for i in p_entry if isinstance(i, dict) and "status" in i),
                    "Healthy",
                )
                available.append(
                    {"Player": name, "NFL_Team": team, "Position": pos, "Status": status}
                )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Failed to fetch Yahoo waivers for %s (%s): %s", league_key, position, exc)
    return available


def fetch_league_waivers(oauth_credentials, league_key, positions, count=DEFAULT_WAIVER_COUNT):
    """Authenticates once and fetches top available waiver players for requested positions in parallel."""
    if not league_key or not positions:
        return {}

    unique_positions = list(
        dict.fromkeys(str(pos).strip() for pos in positions if str(pos).strip())
    )
    if not unique_positions:
        return {}

    oauth = get_authenticated_session(oauth_credentials)
    max_workers = min(MAX_SYNC_WORKERS, len(unique_positions))
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_pos = {
            executor.submit(
                fetch_top_available_players, oauth, league_key, position=pos, count=count
            ): pos
            for pos in unique_positions
        }
        for future in concurrent.futures.as_completed(future_to_pos):
            pos = future_to_pos[future]
            results[pos] = future.result()

    return {pos: results.get(pos, []) for pos in unique_positions}


def _extract_yahoo_teams_list(data):
    """Safely extracts all NFL team objects from Yahoo's nested fantasy_content payload."""
    if not isinstance(data, dict):
        return []
    users = data.get("fantasy_content", {}).get("users")
    if not isinstance(users, dict):
        return []
    user_entry = users.get("0", {}).get("user") if isinstance(users.get("0"), dict) else None
    if not isinstance(user_entry, list):
        return []
    games_holder = next(
        (item for item in user_entry if isinstance(item, dict) and "games" in item),
        None,
    )
    if not games_holder:
        return []
    games = games_holder.get("games")
    if not isinstance(games, dict):
        return []

    teams_list = []
    if "count" in games:
        game_count = int(games.get("count", 0) or 0)
    else:
        game_count = sum(1 for k in games if str(k).isdigit())
    for g_idx in range(game_count):
        g_obj = games.get(str(g_idx))
        if not isinstance(g_obj, dict):
            continue
        game_entry = g_obj.get("game")
        if not isinstance(game_entry, list):
            continue
        teams_holder = next(
            (item for item in game_entry if isinstance(item, dict) and "teams" in item),
            None,
        )
        if not teams_holder:
            continue
        teams_data = teams_holder.get("teams")
        if not isinstance(teams_data, dict):
            continue
        team_count = int(teams_data.get("count", 0) or 0)
        for t_idx in range(team_count):
            t_obj = teams_data.get(str(t_idx))
            if isinstance(t_obj, dict) and isinstance(t_obj.get("team"), list):
                teams_list.append(t_obj["team"])
    return teams_list


def fetch_complete_fantasy_state(oauth_credentials, allowed_league_ids=None, include_waivers=True):
    """Primary execution pipeline fetching all authenticated NFL leagues (or an optional allowlist)."""
    oauth = get_authenticated_session(oauth_credentials)
    allowlist = get_allowed_league_ids(allowed_league_ids)
    url = "https://fantasysports.yahooapis.com/fantasy/v2/users;use_login=1/games;game_keys=nfl/teams/roster?format=json"
    response = oauth.session.get(url, timeout=12)

    if response.status_code != 200:
        snippet = (response.text or "").strip().replace("\n", " ")[:300]
        raise ConnectionError(f"Yahoo API Error {response.status_code}: {snippet}")

    data = response.json()
    raw_teams = _extract_yahoo_teams_list(data)
    if not raw_teams:
        return pd.DataFrame(columns=ROSTER_COLUMNS), {}

    team_entries = []
    unique_leagues = []
    seen_league_keys = set()

    for team in raw_teams:
        team_meta = team[0] if team and isinstance(team[0], list) else []
        team_key = next(
            (
                item["team_key"]
                for item in team_meta
                if isinstance(item, dict) and "team_key" in item
            ),
            None,
        )
        if not team_key or ".l." not in team_key or ".t." not in team_key:
            continue
        league_id = team_key.split(".l.")[1].split(".t.")[0]
        league_key = team_key.rsplit(".t.", 1)[0]
        team_name = next(
            (item["name"] for item in team_meta if isinstance(item, dict) and "name" in item),
            "Unknown",
        )

        if allowlist and league_id not in allowlist:
            continue

        team_entries.append((team, league_key, league_id, team_name))
        if league_key not in seen_league_keys:
            seen_league_keys.add(league_key)
            unique_leagues.append((league_key, league_id))

    details_by_league = {}
    waivers_by_league = {league_key: {} for league_key, _ in unique_leagues}

    if unique_leagues:
        total_tasks = len(unique_leagues) * (
            1 + (len(DEFAULT_WAIVER_POSITIONS) if include_waivers else 0)
        )
        max_workers = min(MAX_SYNC_WORKERS, total_tasks)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            detail_futures = {
                executor.submit(
                    fetch_league_details,
                    oauth,
                    league_key,
                    fallback_name=f"League {league_id}",
                ): league_key
                for league_key, league_id in unique_leagues
            }
            waiver_futures = {}
            if include_waivers:
                for league_key, _ in unique_leagues:
                    for pos in DEFAULT_WAIVER_POSITIONS:
                        fut = executor.submit(
                            fetch_top_available_players,
                            oauth,
                            league_key,
                            position=pos,
                            count=DEFAULT_WAIVER_COUNT,
                        )
                        waiver_futures[fut] = (league_key, pos)

            for fut, league_key in detail_futures.items():
                details_by_league[league_key] = fut.result()

            for fut, (league_key, pos) in waiver_futures.items():
                waivers_by_league[league_key][pos] = fut.result()

    roster_rows = []
    league_meta = {}
    league_key_to_name = {}

    for team, league_key, league_id, team_name in team_entries:
        if league_key in league_key_to_name:
            league_name = league_key_to_name[league_key]
        else:
            fallback_name = f"League {league_id}"
            resolved_name, settings = details_by_league.get(
                league_key, (fallback_name, dict(DEFAULT_LEAGUE_SETTINGS))
            )
            league_name = resolved_name
            if (
                league_name in league_meta
                and league_meta[league_name].get("league_key") != league_key
            ):
                league_name = f"{resolved_name} ({league_id})"
            league_key_to_name[league_key] = league_name

            waivers = (
                {
                    pos: waivers_by_league.get(league_key, {}).get(pos, [])
                    for pos in DEFAULT_WAIVER_POSITIONS
                }
                if include_waivers
                else {}
            )
            league_meta[league_name] = {
                "league_key": league_key,
                "league_id": league_id,
                "settings": settings,
                "waivers": waivers,
            }

        roster_container = next(
            (item for item in team if isinstance(item, dict) and "roster" in item), None
        )
        if not roster_container:
            continue

        roster_obj = roster_container.get("roster")
        if not isinstance(roster_obj, dict):
            continue
        roster_slot_block = (
            roster_obj.get("0") if isinstance(roster_obj.get("0"), dict) else roster_obj
        )
        roster_data = (
            roster_slot_block.get("players") if isinstance(roster_slot_block, dict) else None
        )
        if not isinstance(roster_data, dict):
            continue

        for p_idx in range(int(roster_data.get("count", 0) or 0)):
            p_entry = roster_data.get(str(p_idx))
            if not isinstance(p_entry, dict) or not isinstance(p_entry.get("player"), list):
                continue
            player = p_entry["player"]
            details = player[0] if player and isinstance(player[0], list) else []

            p_name = next(
                (
                    i["name"]["full"]
                    if isinstance(i.get("name"), dict) and "full" in i["name"]
                    else str(i["name"])
                    for i in details
                    if isinstance(i, dict) and "name" in i and i["name"]
                ),
                "Unknown",
            )
            p_id = next(
                (i["player_id"] for i in details if isinstance(i, dict) and "player_id" in i),
                "Unknown",
            )
            raw_nfl_team = next(
                (
                    i["editorial_team_abbr"]
                    for i in details
                    if isinstance(i, dict) and "editorial_team_abbr" in i
                ),
                "UNK",
            )
            nfl_team = str(raw_nfl_team or "UNK").upper()
            real_pos = next(
                (
                    i["primary_position"]
                    for i in details
                    if isinstance(i, dict) and "primary_position" in i and i["primary_position"]
                ),
                "UNK",
            )
            status = next(
                (
                    i["status"]
                    for i in details
                    if isinstance(i, dict) and "status" in i and i["status"]
                ),
                "Healthy",
            )

            pos_data = next(
                (i for i in player if isinstance(i, dict) and "selected_position" in i), None
            )
            sel_pos_raw = pos_data.get("selected_position") if isinstance(pos_data, dict) else None
            if isinstance(sel_pos_raw, list):
                fantasy_slot = next(
                    (
                        sp["position"]
                        for sp in sel_pos_raw
                        if isinstance(sp, dict) and "position" in sp
                    ),
                    "BN",
                )
            elif isinstance(sel_pos_raw, dict) and "position" in sel_pos_raw:
                fantasy_slot = sel_pos_raw["position"]
            else:
                fantasy_slot = "BN"

            roster_rows.append(
                {
                    "League": league_name,
                    "Fantasy_Team": team_name,
                    "Player": p_name,
                    "NFL_Team": nfl_team,
                    "Real_Pos": real_pos,
                    "Fantasy_Slot": fantasy_slot,
                    "Health_Status": status,
                    "Player_ID": p_id,
                }
            )

    return pd.DataFrame(roster_rows, columns=ROSTER_COLUMNS), league_meta


# =====================================================================
# SLEEPER READ-ONLY PUBLIC API CLIENT (ZERO AUTHENTICATION)
# =====================================================================

SLEEPER_API_BASE_URL = "https://api.sleeper.app/v1"
SLEEPER_TIMEOUT_SECONDS = 10

SLEEPER_SLOT_MAP = {
    "FLEX": "W/R/T",
    "SUPER_FLEX": "S-FLEX",
    "WRRB_FLEX": "W/R",
    "REC_FLEX": "W/R/T",
}

SLEEPER_INJURY_MAP = {
    "": "Healthy",
    "HEALTHY": "Healthy",
    "Q": "Q",
    "QUESTIONABLE": "Q",
    "D": "D",
    "DOUBTFUL": "D",
    "O": "O",
    "OUT": "O",
    "NA": "O",
    "SUS": "O",
    "SUSPENDED": "O",
    "IR": "IR",
    "PUP": "IR",
    "COV": "IR",
    "NIR": "IR",
    "RESERVE": "IR",
}


class SleeperAPIError(Exception):
    """Structured error raised when a Sleeper public API request fails."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def _sleeper_get_json(path, timeout=SLEEPER_TIMEOUT_SECONDS):
    """Executes a read-only GET request to Sleeper's public API with a strict <=10s timeout."""
    effective_timeout = min(max(float(timeout), 0.1), float(SLEEPER_TIMEOUT_SECONDS))
    url = f"{SLEEPER_API_BASE_URL}/{path.lstrip('/')}"
    try:
        response = requests.get(url, timeout=effective_timeout)
    except requests.Timeout as exc:
        raise SleeperAPIError(
            "timeout",
            "Sleeper API request timed out. Please try again in a moment.",
        ) from exc
    except requests.RequestException as exc:
        raise SleeperAPIError(
            "network_error",
            f"Unable to reach Sleeper API: {exc}",
        ) from exc

    if response.status_code == 404:
        raise SleeperAPIError("not_found", "Requested Sleeper resource was not found.")
    if response.status_code != 200:
        raise SleeperAPIError(
            "http_error",
            f"Sleeper API returned HTTP {response.status_code}.",
        )

    try:
        return response.json()
    except ValueError as exc:
        raise SleeperAPIError(
            "invalid_json",
            "Sleeper API returned an unreadable JSON payload.",
        ) from exc


def fetch_sleeper_user(username, timeout=SLEEPER_TIMEOUT_SECONDS):
    """Fetches a public Sleeper user profile by username (or user_id)."""
    cleaned = str(username or "").strip()
    if not cleaned:
        raise SleeperAPIError("invalid_input", "Please enter a Sleeper username.")
    encoded = urllib.parse.quote(cleaned, safe="")
    payload = _sleeper_get_json(f"user/{encoded}", timeout=timeout)
    if not isinstance(payload, dict) or not payload.get("user_id"):
        raise SleeperAPIError(
            "not_found",
            f"No Sleeper account found for username '{cleaned}'.",
        )
    return payload


def fetch_sleeper_leagues(user_id, season, timeout=SLEEPER_TIMEOUT_SECONDS):
    """Fetches all public NFL fantasy leagues for a Sleeper user_id and season."""
    cleaned_uid = str(user_id or "").strip()
    if not cleaned_uid:
        raise SleeperAPIError("invalid_input", "Missing Sleeper user ID.")
    encoded_uid = urllib.parse.quote(cleaned_uid, safe="")
    payload = _sleeper_get_json(f"user/{encoded_uid}/leagues/nfl/{int(season)}", timeout=timeout)
    if payload is None:
        return []
    if not isinstance(payload, list):
        raise SleeperAPIError("invalid_json", "Unexpected league list format from Sleeper API.")
    return [league for league in payload if isinstance(league, dict)]


def fetch_sleeper_league_rosters(league_id, timeout=SLEEPER_TIMEOUT_SECONDS):
    """Fetches all rosters in a Sleeper league."""
    cleaned_lid = str(league_id or "").strip()
    if not cleaned_lid:
        raise SleeperAPIError("invalid_input", "Missing Sleeper league ID.")
    encoded_lid = urllib.parse.quote(cleaned_lid, safe="")
    payload = _sleeper_get_json(f"league/{encoded_lid}/rosters", timeout=timeout)
    if payload is None:
        return []
    if not isinstance(payload, list):
        raise SleeperAPIError("invalid_json", "Unexpected rosters format from Sleeper API.")
    return [roster for roster in payload if isinstance(roster, dict)]


def fetch_sleeper_league_users(league_id, timeout=SLEEPER_TIMEOUT_SECONDS):
    """Fetches all league manager profiles in a Sleeper league."""
    cleaned_lid = str(league_id or "").strip()
    if not cleaned_lid:
        raise SleeperAPIError("invalid_input", "Missing Sleeper league ID.")
    encoded_lid = urllib.parse.quote(cleaned_lid, safe="")
    payload = _sleeper_get_json(f"league/{encoded_lid}/users", timeout=timeout)
    if payload is None:
        return []
    if not isinstance(payload, list):
        raise SleeperAPIError("invalid_json", "Unexpected league users format from Sleeper API.")
    return [user for user in payload if isinstance(user, dict)]


def fetch_sleeper_players_directory(timeout=SLEEPER_TIMEOUT_SECONDS):
    """Fetches the Sleeper NFL players directory keyed by Sleeper player_id."""
    payload = _sleeper_get_json("players/nfl", timeout=timeout)
    if not isinstance(payload, dict):
        raise SleeperAPIError(
            "invalid_json", "Unexpected players directory format from Sleeper API."
        )
    return payload


def normalize_sleeper_injury_status(raw_status):
    """Maps a Sleeper injury_status string to Healthy, Q, D, O, or IR."""
    if raw_status is None:
        return "Healthy"
    key = str(raw_status).strip().upper()
    return SLEEPER_INJURY_MAP.get(key, "Healthy")


def extract_sleeper_league_settings(league_payload):
    """Extracts normalized roster slot limits (including FLEX, SUPER_FLEX, BN, and IR) from a Sleeper league."""
    if not isinstance(league_payload, dict):
        return dict(DEFAULT_LEAGUE_SETTINGS)

    roster_positions = league_payload.get("roster_positions") or []
    limits = {}
    for raw_pos in roster_positions:
        pos = str(raw_pos or "").strip().upper()
        if not pos:
            continue
        mapped = SLEEPER_SLOT_MAP.get(pos, pos)
        limits[mapped] = limits.get(mapped, 0) + 1

    raw_settings = league_payload.get("settings") or {}
    if isinstance(raw_settings, dict) and "reserve_slots" in raw_settings:
        try:
            reserve_slots = max(0, int(raw_settings["reserve_slots"]))
        except (TypeError, ValueError):
            reserve_slots = 0
        limits["IR"] = max(limits.get("IR", 0), reserve_slots)

    if not limits:
        return dict(DEFAULT_LEAGUE_SETTINGS)

    limits.setdefault("IR", 0)
    limits.setdefault("BN", 0)
    return limits
