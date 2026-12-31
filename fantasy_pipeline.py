import concurrent.futures
import json
import logging
import os
from collections.abc import Mapping

import pandas as pd
from yahoo_oauth import OAuth2

logger = logging.getLogger(__name__)

MAX_SYNC_WORKERS = 4
DEFAULT_WAIVER_POSITIONS = ("QB", "RB", "WR")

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
        oauth.session = oauth.oauth.get_session(token=oauth.access_token)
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


def fetch_top_available_players(oauth, league_key, position="QB", count=4):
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


def fetch_league_waivers(oauth_credentials, league_key, positions, count=3):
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


def fetch_complete_fantasy_state(oauth_credentials, allowed_league_ids=None, include_waivers=True):
    """Primary execution pipeline fetching all authenticated NFL leagues (or an optional allowlist)."""
    oauth = get_authenticated_session(oauth_credentials)
    allowlist = get_allowed_league_ids(allowed_league_ids)
    url = "https://fantasysports.yahooapis.com/fantasy/v2/users;use_login=1/games;game_keys=nfl/teams/roster?format=json"
    response = oauth.session.get(url, timeout=12)

    if response.status_code != 200:
        raise ConnectionError(f"Yahoo API Error {response.status_code}: {response.text}")

    data = response.json()
    teams_data = data["fantasy_content"]["users"]["0"]["user"][1]["games"]["0"]["game"][1]["teams"]

    team_entries = []
    unique_leagues = []
    seen_league_keys = set()

    for team_idx in range(teams_data.get("count", 0)):
        team = teams_data[str(team_idx)]["team"]
        team_key = team[0][0]["team_key"]
        league_id = team_key.split(".l.")[1].split(".t.")[0]
        league_key = team_key.rsplit(".t.", 1)[0]
        team_name = next(
            (item["name"] for item in team[0] if isinstance(item, dict) and "name" in item),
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
                            count=3,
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

        roster_data = roster_container["roster"]["0"]["players"]

        for p_idx in range(roster_data.get("count", 0)):
            player = roster_data[str(p_idx)]["player"]
            details = player[0]

            p_name = next(
                (i["name"]["full"] for i in details if isinstance(i, dict) and "name" in i),
                "Unknown",
            )
            p_id = next(
                (i["player_id"] for i in details if isinstance(i, dict) and "player_id" in i),
                "Unknown",
            )
            nfl_team = next(
                (
                    i["editorial_team_abbr"]
                    for i in details
                    if isinstance(i, dict) and "editorial_team_abbr" in i
                ),
                "UNK",
            ).upper()
            real_pos = next(
                (
                    i["primary_position"]
                    for i in details
                    if isinstance(i, dict) and "primary_position" in i
                ),
                "UNK",
            )
            status = next(
                (i["status"] for i in details if isinstance(i, dict) and "status" in i), "Healthy"
            )

            pos_data = next(
                (i for i in player if isinstance(i, dict) and "selected_position" in i), None
            )
            fantasy_slot = (
                next(
                    (sp["position"] for sp in pos_data["selected_position"] if "position" in sp),
                    "BN",
                )
                if pos_data
                else "BN"
            )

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
