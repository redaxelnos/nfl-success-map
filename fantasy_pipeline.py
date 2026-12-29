import json
import os
from collections.abc import Mapping

import pandas as pd
from yahoo_oauth import OAuth2

REQUIRED_OAUTH_FIELDS = (
    "consumer_key",
    "consumer_secret",
    "access_token",
    "refresh_token",
    "token_type",
)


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
            with open(raw, "r", encoding="utf-8") as f:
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

def fetch_league_settings(oauth, league_key):
    """Dynamically queries roster slot constraints (e.g., exact IR and BN limits)."""
    url = f"https://fantasysports.yahooapis.com/fantasy/v2/league/{league_key}/settings?format=json"
    try:
        res = oauth.session.get(url, timeout=10)
        if res.status_code == 200:
            data = res.json()
            roster_positions = data['fantasy_content']['league'][1]['settings'][0]['roster_positions']
            limits = {}
            for pos_obj in roster_positions:
                p_info = pos_obj.get('roster_position', {})
                pos = p_info.get('position')
                count = int(p_info.get('count', 0))
                limits[pos] = count
            return limits
    except Exception:
        pass
    return {"IR": 1, "BN": 6, "QB": 1, "RB": 2, "WR": 2, "TE": 1, "W/R/T": 1, "K": 1, "DEF": 1}

def fetch_top_available_players(oauth, league_key, position="QB", count=4):
    """Scans the waiver wire and free agent pool for top-ranked replacement assets."""
    url = f"https://fantasysports.yahooapis.com/fantasy/v2/league/{league_key}/players;status=A;position={position};sort=AR;count={count}?format=json"
    available = []
    try:
        res = oauth.session.get(url, timeout=10)
        if res.status_code == 200:
            data = res.json()
            players_dict = data['fantasy_content']['league'][1]['players']
            num_players = players_dict.get('count', 0)
            for idx in range(num_players):
                p_entry = players_dict[str(idx)]['player'][0]
                name = next((i['name']['full'] for i in p_entry if isinstance(i, dict) and 'name' in i), "Unknown")
                team = next((i['editorial_team_abbr'] for i in p_entry if isinstance(i, dict) and 'editorial_team_abbr' in i), "UNK").upper()
                pos = next((i['primary_position'] for i in p_entry if isinstance(i, dict) and 'primary_position' in i), position)
                status = next((i['status'] for i in p_entry if isinstance(i, dict) and 'status' in i), "Healthy")
                available.append({"Player": name, "NFL_Team": team, "Position": pos, "Status": status})
    except Exception:
        pass
    return available

def fetch_complete_fantasy_state(oauth_credentials):
    """Primary execution pipeline using the safe /roster endpoint."""
    oauth = get_authenticated_session(oauth_credentials)
    
    url = "https://fantasysports.yahooapis.com/fantasy/v2/users;use_login=1/games;game_keys=nfl/teams/roster?format=json"
    response = oauth.session.get(url, timeout=12)
    
    if response.status_code != 200:
        raise ConnectionError(f"Yahoo API Error {response.status_code}: {response.text}")
        
    data = response.json()
    teams_data = data['fantasy_content']['users']['0']['user'][1]['games']['0']['game'][1]['teams']
    
    roster_rows = []
    league_meta = {}

    for team_idx in range(teams_data['count']):
        team = teams_data[str(team_idx)]['team']
        team_key = team[0][0]['team_key']
        league_id = team_key.split('.l.')[1].split('.t.')[0]
        league_key = team_key.rsplit('.t.', 1)[0]
        team_name = next((item['name'] for item in team[0] if isinstance(item, dict) and 'name' in item), "Unknown")

        if league_id == "859017":
            league_name = "KP league"
        elif league_id == "341689":
            league_name = "League ICT 2.0"
        else:
            continue

        if league_name not in league_meta:
            settings = fetch_league_settings(oauth, league_key)
            waiver_qbs = fetch_top_available_players(oauth, league_key, position="QB", count=3)
            waiver_rbs = fetch_top_available_players(oauth, league_key, position="RB", count=3)
            waiver_wrs = fetch_top_available_players(oauth, league_key, position="WR", count=3)
            league_meta[league_name] = {
                "league_key": league_key,
                "settings": settings,
                "waivers": {"QB": waiver_qbs, "RB": waiver_rbs, "WR": waiver_wrs}
            }

        roster_container = next((item for item in team if isinstance(item, dict) and 'roster' in item), None)
        if not roster_container:
            continue
            
        roster_data = roster_container['roster']['0']['players']
        
        for p_idx in range(roster_data['count']):
            player = roster_data[str(p_idx)]['player']
            details = player[0]

            p_name = next((i['name']['full'] for i in details if isinstance(i, dict) and 'name' in i), "Unknown")
            p_id = next((i['player_id'] for i in details if isinstance(i, dict) and 'player_id' in i), "Unknown")
            nfl_team = next((i['editorial_team_abbr'] for i in details if isinstance(i, dict) and 'editorial_team_abbr' in i), "UNK").upper()
            real_pos = next((i['primary_position'] for i in details if isinstance(i, dict) and 'primary_position' in i), "UNK")
            status = next((i['status'] for i in details if isinstance(i, dict) and 'status' in i), "Healthy")

            pos_data = next((i for i in player if isinstance(i, dict) and 'selected_position' in i), None)
            fantasy_slot = next((sp['position'] for sp in pos_data['selected_position'] if 'position' in sp), "BN") if pos_data else "BN"

            roster_rows.append({
                "League": league_name,
                "Fantasy_Team": team_name,
                "Player": p_name,
                "NFL_Team": nfl_team,
                "Real_Pos": real_pos,
                "Fantasy_Slot": fantasy_slot,
                "Health_Status": status,
                "Player_ID": p_id
            })

    return pd.DataFrame(roster_rows), league_meta
