import datetime
import hmac
import inspect
import io
import json
import math
import os
import time
import urllib.parse
from html import escape as html_escape

import folium
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

from a11y_helpers import (
    DEFAULT_ANALYTICS_IFRAME_TITLE,
    DEFAULT_MAP_ACCESSIBLE_TITLE,
    add_map_a11y_attributes,
    build_audit_chart_caption,
    build_map_legend_html,
    build_slate_summary_html,
    create_accessible_team_marker,
    detect_streamlit_theme,
    get_audit_bar_palette,
    render_accessible_chart,
    render_accessible_map,
    render_accessible_vega_lite_chart,
    render_bulleted_alert,
    render_hidden_analytics_iframe,
    render_labeled_progress,
    render_labeled_segmented_control,
    render_section_heading,
    style_slate_edge_cell,
)
from ats_audit import (
    build_edge_tier_table,
    build_weekly_ats_trend,
    deduplicate_predictions,
    format_slate_ats_badge,
    grade_predictions_ats,
    summarize_ats_performance,
    summarize_team_ats,
)
from fantasy_roster import (
    DEFAULT_SCORING_FORMAT,
    DEMO_LEAGUE_NAME,
    MANUAL_LEAGUE_NAME,
    MAX_BULK_IMPORT_BYTES,
    MAX_UNMATCHED_PREVIEW,
    SCORING_FORMATS,
    STREAMING_POSITIONS,
    VALID_HEALTH_STATUSES,
    VALID_SLOTS,
    WAIVER_POSITIONS,
    add_manual_player,
    adjust_fallback_ppg,
    apply_bulk_roster_import,
    build_demo_roster,
    build_manual_roster_df,
    build_player_catalog_from_weekly,
    build_sleeper_roster_df,
    build_waiver_wire_board,
    compute_add_drop_delta,
    compute_scoring_points_series,
    evaluate_bye_week_starters,
    find_top_streaming_upgrade,
    format_projected_waiver_targets,
    format_unmatched_preview,
    get_demo_roster_entries,
    get_eligible_slots_for_pos,
    get_fallback_player_catalog,
    get_opponent_matchup_info,
    normalize_scoring_format,
    parse_bulk_roster_input,
    remove_manual_player,
)
from feed_status import (
    FeedResult,
    build_adjusted_rankings_csv,
    build_scenario_json,
    build_weekly_slate_csv,
    feed_empty,
    feed_error,
    feed_ok,
)
from forecast_state import (
    clamp_selected_week_for_bye,
    handle_sidebar_team_change,
    init_forecast_session_state,
    queue_map_team_selection,
    queue_power_rankings_selection,
    reset_forecast_controls_state,
    resolve_live_weather_state,
    sync_pending_team_and_forecast_state,
    sync_week_from_sidebar,
    sync_week_from_slate,
)
from nfl_utils import (
    TEAM_CONF,
    TEAM_DIV,
    clean_abbr,
    to_espn_abbr,
)
from power_rankings import (
    ALL_DIVISIONS_LABEL,
    CONFERENCE_OPTIONS,
    build_epa_tiers_chart_spec,
    build_leaderboard_display_df,
    filter_power_rankings,
    get_division_options,
    prepare_power_rankings_df,
)
from slate_board import (
    DISPLAY_COLUMNS,
    MIN_EDGE_OPTIONS,
    build_weekly_slate_df,
    compute_slate_summary,
    filter_weekly_slate,
)

try:
    from fantasy_pipeline import (
        SleeperAPIError,
        fetch_complete_fantasy_state,
        fetch_league_waivers,
        fetch_sleeper_league_rosters,
        fetch_sleeper_league_users,
        fetch_sleeper_leagues,
        fetch_sleeper_players_directory,
        fetch_sleeper_user,
        get_allowed_league_ids,
    )
except ImportError:
    SleeperAPIError = Exception
    fetch_complete_fantasy_state = None
    fetch_league_waivers = None
    fetch_sleeper_user = None
    fetch_sleeper_leagues = None
    fetch_sleeper_league_rosters = None
    fetch_sleeper_league_users = None
    fetch_sleeper_players_directory = None

    def get_allowed_league_ids():
        return []


HTTP_TIMEOUT_SECONDS = 8
HTTP_FALLBACK_TIMEOUT_SECONDS = 5
STALE_METRICS_DAYS = 14


def get_secret_safe(key, default=None):
    """Safely reads a key from st.secrets without crashing when secrets.toml is absent."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except (KeyError, TypeError, AttributeError, FileNotFoundError, RuntimeError):
        return default
    return default


def fetch_csv_from_url(url, timeout=HTTP_TIMEOUT_SECONDS):
    """Downloads a remote CSV with an explicit HTTP timeout and parses it from memory."""
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return pd.read_csv(io.StringIO(resp.text), low_memory=False)


# =====================================================================
# IN-MEMORY YAHOO OAUTH2 CREDENTIALS & PRIVATE LEAGUE AUTH HELPERS
# =====================================================================
def get_yahoo_oauth_credentials():
    """Loads Yahoo OAuth2 credentials in memory from Streamlit secrets without writing to disk."""
    yahoo_section = get_secret_safe("yahoo")
    if yahoo_section is not None:
        try:
            creds = dict(yahoo_section)
            if isinstance(creds, dict) and creds:
                return creds
        except (TypeError, ValueError):
            return None

    raw_keys = get_secret_safe("YAHOO_KEYS")
    if isinstance(raw_keys, str) and raw_keys.strip():
        try:
            parsed = json.loads(raw_keys)
            if isinstance(parsed, dict) and parsed:
                return parsed
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
    elif raw_keys is not None:
        try:
            creds = dict(raw_keys)
            if isinstance(creds, dict) and creds:
                return creds
        except (TypeError, ValueError):
            return None

    return None


def has_yahoo_credentials():
    """Safely checks whether valid Yahoo OAuth2 credentials exist in Streamlit secrets."""
    return get_yahoo_oauth_credentials() is not None


def _parse_allowed_emails(raw_value):
    """Normalizes an allowlist of owner emails from a string or iterable."""
    if isinstance(raw_value, str):
        candidates = raw_value.split(",")
    elif isinstance(raw_value, (list, tuple, set)):
        candidates = raw_value
    else:
        return []
    return [item.strip().lower() for item in candidates if isinstance(item, str) and item.strip()]


def get_fantasy_auth_config():
    """Reads optional OIDC email allowlist and/or admin passcode from Streamlit secrets."""
    fantasy_section = get_secret_safe("fantasy")
    section_dict = {}
    if fantasy_section is not None:
        try:
            section_dict = dict(fantasy_section)
        except (TypeError, ValueError):
            section_dict = {}

    raw_passcode = get_secret_safe("FANTASY_ADMIN_PASSCODE")
    if raw_passcode is None:
        raw_passcode = section_dict.get("admin_passcode")
    passcode = raw_passcode if isinstance(raw_passcode, str) and raw_passcode.strip() else None

    allowed_emails = []
    for raw_source in (
        get_secret_safe("FANTASY_ALLOWED_EMAILS"),
        get_secret_safe("FANTASY_OWNER_EMAIL"),
        section_dict.get("allowed_emails"),
        section_dict.get("owner_email"),
    ):
        allowed_emails.extend(_parse_allowed_emails(raw_source))
    allowed_emails = sorted(set(allowed_emails))

    return {"passcode": passcode, "allowed_emails": allowed_emails}


def _is_oidc_owner_authorized(allowed_emails):
    """Checks Streamlit OIDC login state against the configured owner email allowlist."""
    if not allowed_emails:
        return False
    try:
        user = getattr(st, "user", None)
        if user is None or not getattr(user, "is_logged_in", False):
            return False
        email = user.get("email") if hasattr(user, "get") else getattr(user, "email", None)
        if not isinstance(email, str) or not email.strip():
            return False
        normalized_email = email.strip().lower()
        return any(hmac.compare_digest(normalized_email, allowed) for allowed in allowed_emails)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return False


def is_fantasy_authorized():
    """Returns True only when an owner has authenticated via OIDC allowlist or admin passcode."""
    auth_config = get_fantasy_auth_config()
    if _is_oidc_owner_authorized(auth_config["allowed_emails"]):
        return True
    if auth_config["passcode"] and st.session_state.get("fantasy_authenticated", False):
        return True
    return False


def render_fantasy_auth_gate():
    """Renders authentication controls for private Yahoo Fantasy league views and returns auth status."""
    auth_config = get_fantasy_auth_config()
    passcode = auth_config["passcode"]
    allowed_emails = auth_config["allowed_emails"]

    if _is_oidc_owner_authorized(allowed_emails):
        return True

    if passcode and st.session_state.get("fantasy_authenticated", False):
        return True

    if not passcode and not allowed_emails:
        st.info(
            "Private Yahoo Fantasy league views are locked. Configure owner authentication "
            "(`FANTASY_ADMIN_PASSCODE` or `FANTASY_ALLOWED_EMAILS`) in Streamlit Secrets to enable access."
        )
        return False

    if allowed_emails and not passcode:
        st.info(
            "Private Yahoo Fantasy league views require signing in with an authorized owner account."
        )
        return False

    st.info("Private Yahoo Fantasy league views require league manager authentication.")
    with st.form("fantasy_auth_form", clear_on_submit=True):
        entered_passcode = st.text_input("League Manager Passcode", type="password")
        submitted = st.form_submit_button("Unlock Private League Data")

    if submitted:
        if isinstance(entered_passcode, str) and hmac.compare_digest(entered_passcode, passcode):
            st.session_state["fantasy_authenticated"] = True
            return True
        st.session_state["fantasy_authenticated"] = False
        st.error("Invalid passcode. Private fantasy league access denied.")

    return False


_initial_fantasy_auth_config = get_fantasy_auth_config()
HAS_YAHOO_OAUTH = has_yahoo_credentials() or bool(
    _initial_fantasy_auth_config["passcode"] or _initial_fantasy_auth_config["allowed_emails"]
)

# Keeps NFL season year accurate through January/February playoffs
_now = datetime.datetime.now()
CURRENT_YEAR = _now.year if _now.month >= 8 else _now.year - 1

st.set_page_config(
    page_title=f"NFL Matchup, Travel & Intelligence Hub ({CURRENT_YEAR})", layout="wide"
)

st.title(f"Official NFL Schedule, Distance Travel & Intelligence Hub ({CURRENT_YEAR})")
st.markdown(
    "**Click any team logo on the map** to select that franchise and inspect its matchup vitals, travel route, "
    "and live playoff probability adjustments, or use the sidebar Team & Week selectors."
)

# =====================================================================
# VERCEL WEB ANALYTICS
# =====================================================================
# Inject Vercel Web Analytics & Speed Insights in one non-visual, screen-reader-hidden iframe
vercel_analytics_script = """
<script>
  window.va = window.va || function () { (window.vaq = window.vaq || []).push(arguments); };
</script>
<script defer src="/_vercel/insights/script.js"></script>
"""

speed_insights_script = """
<script>
  window.si = window.si || function () { (window.siq = window.siq || []).push(arguments); };
</script>
<script defer src="/_vercel/speed-insights/script.js"></script>
"""

render_hidden_analytics_iframe(
    [vercel_analytics_script, speed_insights_script],
    title=DEFAULT_ANALYTICS_IFRAME_TITLE,
)

_NFL_RUNTIME_PROVENANCE_ISSUES: list[str] = []


def _record_provenance_issue(message: str) -> None:
    if message and message not in _NFL_RUNTIME_PROVENANCE_ISSUES:
        _NFL_RUNTIME_PROVENANCE_ISSUES.append(message)


def _render_contract_provenance_banner() -> None:
    from pathlib import Path

    manifest_path = Path(__file__).resolve().parent / "data_manifest.json"
    try:
        from portfolio_data_contract.runtime import render_streamlit_provenance_banner
    except ImportError:
        if _NFL_RUNTIME_PROVENANCE_ISSUES:
            st.warning(
                "**Degraded Data Provenance Warning**\n\n"
                + "\n".join(f"- {issue}" for issue in _NFL_RUNTIME_PROVENANCE_ISSUES)
            )
        return
    render_streamlit_provenance_banner(
        st,
        manifest_path,
        runtime_issues=list(_NFL_RUNTIME_PROVENANCE_ISSUES),
    )


_render_contract_provenance_banner()


def safe_int(val, default=0):
    try:
        f = float(val)
        return default if math.isnan(f) else int(f)
    except (TypeError, ValueError):
        return default


def _get_file_mtime_ns(path):
    """Return file mtime in nanoseconds, or None if the file does not exist."""
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


def load_team_data():
    rank_file = "team_rankings.csv"
    file_mtime = _get_file_mtime_ns(rank_file)

    cached_loader = getattr(load_team_data, "_cached_loader", None)
    if cached_loader is None:

        @st.cache_data(show_spinner=False)
        def _load_team_data_cached(rank_file, file_mtime):
            base_data = [
                {
                    "team": "Arizona Cardinals",
                    "abbr": "ARI",
                    "lat": 33.5276,
                    "lon": -112.2626,
                    "stadium": "State Farm Stadium",
                    "surface": "Bermuda Grass",
                    "roof": "Retractable Roof",
                    "capacity": 63400,
                    "Off": 18,
                    "Def": 22,
                    "SOS": ".536",
                    "TO": -2,
                    "BasePlayoff": 32.0,
                    "Rating": 1500,
                },
                {
                    "team": "Atlanta Falcons",
                    "abbr": "ATL",
                    "lat": 33.7554,
                    "lon": -84.4010,
                    "stadium": "Mercedes-Benz Stadium",
                    "surface": "FieldTurf CORE",
                    "roof": "Retractable Roof",
                    "capacity": 71000,
                    "Off": 14,
                    "Def": 16,
                    "SOS": ".519",
                    "TO": +1,
                    "BasePlayoff": 45.0,
                    "Rating": 1520,
                },
                {
                    "team": "Baltimore Ravens",
                    "abbr": "BAL",
                    "lat": 39.2779,
                    "lon": -76.6227,
                    "stadium": "M&T Bank Stadium",
                    "surface": "Bermuda Grass",
                    "roof": "Open / Outdoor",
                    "capacity": 71008,
                    "Off": 2,
                    "Def": 3,
                    "SOS": ".529",
                    "TO": +7,
                    "BasePlayoff": 82.0,
                    "Rating": 1620,
                },
                {
                    "team": "Buffalo Bills",
                    "abbr": "BUF",
                    "lat": 42.7731,
                    "lon": -78.7922,
                    "stadium": "Highmark Stadium",
                    "surface": "Kentucky Bluegrass",
                    "roof": "Open / Canopy",
                    "capacity": 60108,
                    "Off": 3,
                    "Def": 8,
                    "SOS": ".467",
                    "TO": +5,
                    "BasePlayoff": 78.0,
                    "Rating": 1610,
                },
                {
                    "team": "Carolina Panthers",
                    "abbr": "CAR",
                    "lat": 35.2258,
                    "lon": -80.8528,
                    "stadium": "Bank of America Stadium",
                    "surface": "FieldTurf Vertex CORE",
                    "roof": "Open / Outdoor",
                    "capacity": 74867,
                    "Off": 30,
                    "Def": 31,
                    "SOS": ".498",
                    "TO": -9,
                    "BasePlayoff": 18.0,
                    "Rating": 1470,
                },
                {
                    "team": "Chicago Bears",
                    "abbr": "CHI",
                    "lat": 41.8623,
                    "lon": -87.6167,
                    "stadium": "Soldier Field",
                    "surface": "Bermuda Grass",
                    "roof": "Open / Outdoor",
                    "capacity": 61500,
                    "Off": 20,
                    "Def": 12,
                    "SOS": ".554",
                    "TO": 0,
                    "BasePlayoff": 40.0,
                    "Rating": 1510,
                },
                {
                    "team": "Cincinnati Bengals",
                    "abbr": "CIN",
                    "lat": 39.0955,
                    "lon": -84.5160,
                    "stadium": "Paycor Stadium",
                    "surface": "FieldTurf CORE",
                    "roof": "Open / Outdoor",
                    "capacity": 65515,
                    "Off": 6,
                    "Def": 19,
                    "SOS": ".478",
                    "TO": +3,
                    "BasePlayoff": 68.0,
                    "Rating": 1580,
                },
                {
                    "team": "Cleveland Browns",
                    "abbr": "CLE",
                    "lat": 41.5061,
                    "lon": -81.6995,
                    "stadium": "Huntington Bank Field",
                    "surface": "Kentucky Bluegrass",
                    "roof": "Open / Outdoor",
                    "capacity": 67431,
                    "Off": 22,
                    "Def": 4,
                    "SOS": ".536",
                    "TO": -4,
                    "BasePlayoff": 48.0,
                    "Rating": 1530,
                },
                {
                    "team": "Dallas Cowboys",
                    "abbr": "DAL",
                    "lat": 32.7473,
                    "lon": -97.0945,
                    "stadium": "AT&T Stadium",
                    "surface": "Matrix Helix Turf",
                    "roof": "Retractable Roof",
                    "capacity": 80000,
                    "Off": 5,
                    "Def": 11,
                    "SOS": ".522",
                    "TO": +4,
                    "BasePlayoff": 72.0,
                    "Rating": 1590,
                },
                {
                    "team": "Denver Broncos",
                    "abbr": "DEN",
                    "lat": 39.7439,
                    "lon": -105.0201,
                    "stadium": "Empower Field at Mile High",
                    "surface": "Kentucky Bluegrass",
                    "roof": "Open / Outdoor",
                    "capacity": 76125,
                    "Off": 24,
                    "Def": 15,
                    "SOS": ".502",
                    "TO": -1,
                    "BasePlayoff": 35.0,
                    "Rating": 1505,
                },
                {
                    "team": "Detroit Lions",
                    "abbr": "DET",
                    "lat": 42.3400,
                    "lon": -83.0456,
                    "stadium": "Ford Field",
                    "surface": "FieldTurf CORE",
                    "roof": "Fixed Dome",
                    "capacity": 65000,
                    "Off": 1,
                    "Def": 10,
                    "SOS": ".510",
                    "TO": +6,
                    "BasePlayoff": 75.0,
                    "Rating": 1600,
                },
                {
                    "team": "Green Bay Packers",
                    "abbr": "GB",
                    "lat": 44.5013,
                    "lon": -88.0622,
                    "stadium": "Lambeau Field",
                    "surface": "SISGrass Hybrid",
                    "roof": "Open / Outdoor",
                    "capacity": 81441,
                    "Off": 8,
                    "Def": 13,
                    "SOS": ".533",
                    "TO": +3,
                    "BasePlayoff": 70.0,
                    "Rating": 1585,
                },
                {
                    "team": "Houston Texans",
                    "abbr": "HOU",
                    "lat": 29.6847,
                    "lon": -95.4107,
                    "stadium": "NRG Stadium",
                    "surface": "Matrix Helix Turf",
                    "roof": "Retractable Roof",
                    "capacity": 72220,
                    "Off": 9,
                    "Def": 9,
                    "SOS": ".481",
                    "TO": +5,
                    "BasePlayoff": 65.0,
                    "Rating": 1575,
                },
                {
                    "team": "Indianapolis Colts",
                    "abbr": "IND",
                    "lat": 39.7601,
                    "lon": -86.1639,
                    "stadium": "Lucas Oil Stadium",
                    "surface": "Shaw Sports Turf",
                    "roof": "Retractable Roof",
                    "capacity": 67000,
                    "Off": 17,
                    "Def": 21,
                    "SOS": ".457",
                    "TO": -1,
                    "BasePlayoff": 42.0,
                    "Rating": 1515,
                },
                {
                    "team": "Jacksonville Jaguars",
                    "abbr": "JAX",
                    "lat": 30.3239,
                    "lon": -81.6373,
                    "stadium": "EverBank Stadium",
                    "surface": "Bermuda Grass",
                    "roof": "Open / Outdoor",
                    "capacity": 67814,
                    "Off": 16,
                    "Def": 20,
                    "SOS": ".478",
                    "TO": 0,
                    "BasePlayoff": 46.0,
                    "Rating": 1525,
                },
                {
                    "team": "Kansas City Chiefs",
                    "abbr": "KC",
                    "lat": 39.0489,
                    "lon": -94.4839,
                    "stadium": "GEHA Field at Arrowhead",
                    "surface": "Bermuda Grass",
                    "roof": "Open / Outdoor",
                    "capacity": 76416,
                    "Off": 4,
                    "Def": 2,
                    "SOS": ".488",
                    "TO": +8,
                    "BasePlayoff": 92.0,
                    "Rating": 1650,
                },
                {
                    "team": "Las Vegas Raiders",
                    "abbr": "LV",
                    "lat": 36.0909,
                    "lon": -115.1833,
                    "stadium": "Allegiant Stadium",
                    "surface": "Bermuda Grass",
                    "roof": "Fixed Dome",
                    "capacity": 65000,
                    "Off": 27,
                    "Def": 14,
                    "SOS": ".540",
                    "TO": -3,
                    "BasePlayoff": 28.0,
                    "Rating": 1495,
                },
                {
                    "team": "Los Angeles Chargers",
                    "abbr": "LAC",
                    "lat": 33.9250,
                    "lon": -118.2850,
                    "stadium": "SoFi Stadium",
                    "surface": "Matrix Helix Turf",
                    "roof": "Fixed Translucent Canopy",
                    "capacity": 70240,
                    "Off": 15,
                    "Def": 7,
                    "SOS": ".467",
                    "TO": +2,
                    "BasePlayoff": 55.0,
                    "Rating": 1550,
                },
                {
                    "team": "Los Angeles Rams",
                    "abbr": "LAR",
                    "lat": 33.9800,
                    "lon": -118.3900,
                    "stadium": "SoFi Stadium",
                    "surface": "Matrix Helix Turf",
                    "roof": "Fixed Translucent Canopy",
                    "capacity": 70240,
                    "Off": 7,
                    "Def": 18,
                    "SOS": ".505",
                    "TO": +1,
                    "BasePlayoff": 62.0,
                    "Rating": 1565,
                },
                {
                    "team": "Miami Dolphins",
                    "abbr": "MIA",
                    "lat": 25.9580,
                    "lon": -80.2389,
                    "stadium": "Hard Rock Stadium",
                    "surface": "Bermuda Grass",
                    "roof": "Open / Canopy",
                    "capacity": 65326,
                    "Off": 10,
                    "Def": 17,
                    "SOS": ".419",
                    "TO": +2,
                    "BasePlayoff": 64.0,
                    "Rating": 1570,
                },
                {
                    "team": "Minnesota Vikings",
                    "abbr": "MIN",
                    "lat": 44.9738,
                    "lon": -93.2575,
                    "stadium": "U.S. Bank Stadium",
                    "surface": "Act Global Turf",
                    "roof": "Fixed Translucent Roof",
                    "capacity": 66860,
                    "Off": 19,
                    "Def": 16,
                    "SOS": ".474",
                    "TO": 0,
                    "BasePlayoff": 48.0,
                    "Rating": 1535,
                },
                {
                    "team": "New England Patriots",
                    "abbr": "NE",
                    "lat": 42.0909,
                    "lon": -71.2643,
                    "stadium": "Gillette Stadium",
                    "surface": "FieldTurf CORE",
                    "roof": "Open / Outdoor",
                    "capacity": 65878,
                    "Off": 31,
                    "Def": 25,
                    "SOS": ".471",
                    "TO": -6,
                    "BasePlayoff": 22.0,
                    "Rating": 1480,
                },
                {
                    "team": "New Orleans Saints",
                    "abbr": "NO",
                    "lat": 29.9511,
                    "lon": -90.0812,
                    "stadium": "Caesars Superdome",
                    "surface": "FieldTurf Revolution",
                    "roof": "Fixed Dome",
                    "capacity": 73208,
                    "Off": 13,
                    "Def": 23,
                    "SOS": ".505",
                    "TO": +1,
                    "BasePlayoff": 44.0,
                    "Rating": 1520,
                },
                {
                    "team": "New York Giants",
                    "abbr": "NYG",
                    "lat": 40.8350,
                    "lon": -74.1200,
                    "stadium": "MetLife Stadium",
                    "surface": "FieldTurf CORE",
                    "roof": "Open / Outdoor",
                    "capacity": 82500,
                    "Off": 28,
                    "Def": 26,
                    "SOS": ".554",
                    "TO": -5,
                    "BasePlayoff": 25.0,
                    "Rating": 1485,
                },
                {
                    "team": "New York Jets",
                    "abbr": "NYJ",
                    "lat": 40.7920,
                    "lon": -74.0300,
                    "stadium": "MetLife Stadium",
                    "surface": "FieldTurf CORE",
                    "roof": "Open / Outdoor",
                    "capacity": 82500,
                    "Off": 21,
                    "Def": 5,
                    "SOS": ".495",
                    "TO": +2,
                    "BasePlayoff": 52.0,
                    "Rating": 1540,
                },
                {
                    "team": "Philadelphia Eagles",
                    "abbr": "PHI",
                    "lat": 39.9008,
                    "lon": -75.1675,
                    "stadium": "Lincoln Financial Field",
                    "surface": "GrassMaster Hybrid",
                    "roof": "Open / Outdoor",
                    "capacity": 69796,
                    "Off": 11,
                    "Def": 6,
                    "SOS": ".453",
                    "TO": +4,
                    "BasePlayoff": 73.0,
                    "Rating": 1590,
                },
                {
                    "team": "Pittsburgh Steelers",
                    "abbr": "PIT",
                    "lat": 40.4468,
                    "lon": -80.0158,
                    "stadium": "Acrisure Stadium",
                    "surface": "Kentucky Bluegrass",
                    "roof": "Open / Outdoor",
                    "capacity": 68400,
                    "Off": 23,
                    "Def": 1,
                    "SOS": ".502",
                    "TO": +6,
                    "BasePlayoff": 58.0,
                    "Rating": 1555,
                },
                {
                    "team": "San Francisco 49ers",
                    "abbr": "SF",
                    "lat": 37.4033,
                    "lon": -121.9694,
                    "stadium": "Levi's Stadium",
                    "surface": "Bermuda Grass",
                    "roof": "Open / Outdoor",
                    "capacity": 68500,
                    "Off": 2,
                    "Def": 5,
                    "SOS": ".564",
                    "TO": +7,
                    "BasePlayoff": 85.0,
                    "Rating": 1630,
                },
                {
                    "team": "Seattle Seahawks",
                    "abbr": "SEA",
                    "lat": 47.5952,
                    "lon": -122.3316,
                    "stadium": "Lumen Field",
                    "surface": "FieldTurf CORE",
                    "roof": "Open / Outdoor",
                    "capacity": 68740,
                    "Off": 12,
                    "Def": 24,
                    "SOS": ".498",
                    "TO": 0,
                    "BasePlayoff": 53.0,
                    "Rating": 1545,
                },
                {
                    "team": "Tampa Bay Buccaneers",
                    "abbr": "TB",
                    "lat": 27.9759,
                    "lon": -82.5033,
                    "stadium": "Raymond James Stadium",
                    "surface": "Bermuda Grass",
                    "roof": "Open / Outdoor",
                    "capacity": 69218,
                    "Off": 17,
                    "Def": 22,
                    "SOS": ".502",
                    "TO": +2,
                    "BasePlayoff": 47.0,
                    "Rating": 1530,
                },
                {
                    "team": "Tennessee Titans",
                    "abbr": "TEN",
                    "lat": 36.1665,
                    "lon": -86.7713,
                    "stadium": "Nissan Stadium",
                    "surface": "Matrix Helix Turf",
                    "roof": "Open / Outdoor",
                    "capacity": 69143,
                    "Off": 29,
                    "Def": 27,
                    "SOS": ".522",
                    "TO": -4,
                    "BasePlayoff": 26.0,
                    "Rating": 1490,
                },
                {
                    "team": "Washington Commanders",
                    "abbr": "WAS",
                    "lat": 38.9076,
                    "lon": -76.8645,
                    "stadium": "Northwest Stadium",
                    "surface": "Bermuda Grass",
                    "roof": "Open / Outdoor",
                    "capacity": 67617,
                    "Off": 25,
                    "Def": 28,
                    "SOS": ".436",
                    "TO": -2,
                    "BasePlayoff": 38.0,
                    "Rating": 1510,
                },
            ]
            df = pd.DataFrame(base_data)
            df["Conf"] = df["abbr"].map(TEAM_CONF).fillna("Unknown")
            df["Div"] = df["abbr"].map(TEAM_DIV).fillna("Unknown")
            df["OffEPA"] = float("nan")
            df["DefEPA"] = float("nan")

            if file_mtime is not None and os.path.exists(rank_file):
                try:
                    rank_df = pd.read_csv(rank_file)
                    if "abbr" in rank_df.columns:
                        rank_df = clean_abbr(rank_df, ["abbr"]).drop_duplicates(
                            subset=["abbr"], keep="last"
                        )
                        update_cols = [
                            c
                            for c in [
                                "Off",
                                "Def",
                                "TO",
                                "SOS",
                                "Rating",
                                "BasePlayoff",
                                "OffEPA",
                                "DefEPA",
                                "Conf",
                                "Div",
                            ]
                            if c in rank_df.columns
                        ]
                        merged = pd.merge(
                            df,
                            rank_df[["abbr", *update_cols]],
                            on="abbr",
                            how="left",
                            suffixes=("", "_new"),
                        )
                        for col in update_cols:
                            new_col = f"{col}_new"
                            if new_col in merged.columns:
                                merged[col] = merged[new_col].combine_first(merged[col])
                                merged = merged.drop(columns=[new_col])
                        df = merged
                        df.attrs["provenance_status"] = "verified"
                        df.attrs["degraded_reason"] = None
                    else:
                        df.attrs["provenance_status"] = "degraded"
                        df.attrs["degraded_reason"] = (
                            "team_rankings.csv is empty; using static built-in 32-team fallback ratings."
                        )
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    KeyError,
                    AttributeError,
                    RuntimeError,
                    LookupError,
                ) as exc:
                    df.attrs["provenance_status"] = "degraded"
                    df.attrs["degraded_reason"] = (
                        f"Failed to load team_rankings.csv ({type(exc).__name__}); "
                        "using static built-in 32-team fallback ratings."
                    )
            else:
                df.attrs["provenance_status"] = "degraded"
                df.attrs["degraded_reason"] = (
                    "team_rankings.csv is missing; using static built-in 32-team fallback ratings."
                )

            df["logo_url"] = df["abbr"].apply(
                lambda x: f"https://a.espncdn.com/i/teamlogos/nfl/500/{x.lower()}.png"
            )
            df["ticket_link"] = df["team"].apply(
                lambda x: f"https://www.ticketmaster.com/search?q={x.replace(' ', '+')}+tickets"
            )
            return df

        load_team_data._cached_loader = _load_team_data_cached
        cached_loader = _load_team_data_cached

    result_df = cached_loader(rank_file, file_mtime)
    if result_df.attrs.get("provenance_status") == "degraded":
        _record_provenance_issue(
            result_df.attrs.get("degraded_reason")
            or "team_rankings.csv unavailable; using static built-in fallback ratings."
        )
    return result_df


df_teams = load_team_data()
team_dict = df_teams.set_index("abbr").to_dict("index")


# =====================================================================
# DIRECT NFLVERSE LOADERS (Projected Parquet with CSV usecols fallback)
# =====================================================================
NFLVERSE_SCHEDULE_COLUMNS = (
    "game_id",
    "season",
    "game_type",
    "week",
    "home_team",
    "away_team",
    "result",
    "spread_line",
)
NFLVERSE_INJURY_COLUMNS = (
    "team",
    "week",
    "full_name",
    "position",
    "report_status",
    "practice_status",
    "report_primary_injury",
    "practice_primary_injury",
)
NFLVERSE_WEEKLY_STATS_PARQUET_COLUMNS = (
    "season_type",
    "player_display_name",
    "fantasy_points_ppr",
    "fantasy_points",
    "receptions",
    "team",
    "position",
    "week",
)
NFLVERSE_WEEKLY_STATS_CSV_COLUMNS = frozenset(
    {
        "season_type",
        "player_display_name",
        "player_name",
        "fantasy_points_ppr",
        "fantasy_points",
        "receptions",
        "recent_team",
        "team",
        "position",
        "week",
    }
)


def _read_nflverse_parquet_with_csv_fallback(
    parquet_url,
    csv_url,
    parquet_cols,
    csv_allowed_cols=None,
):
    """Loads a projected nflverse Parquet asset first, falling back to filtered CSV on error."""
    allowed_csv = frozenset(parquet_cols if csv_allowed_cols is None else csv_allowed_cols)
    try:
        return pd.read_parquet(parquet_url, columns=list(parquet_cols))
    except Exception:  # noqa: BLE001
        resp = requests.get(csv_url, timeout=HTTP_TIMEOUT_SECONDS)
        resp.raise_for_status()
        return pd.read_csv(
            io.StringIO(resp.text),
            usecols=lambda c: c in allowed_csv,
            low_memory=False,
        )


@st.cache_data(ttl=3600, show_spinner=False)
def load_official_schedules(year):
    source = "nflverse Official Schedule"
    allowed_cols = frozenset(NFLVERSE_SCHEDULE_COLUMNS)
    sources = [
        (
            "parquet",
            "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.parquet",
        ),
        (
            "csv",
            "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv",
        ),
        (
            "csv",
            "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv",
        ),
    ]
    any_fetch_succeeded = False
    for fmt, url in sources:
        try:
            if fmt == "parquet":
                sched_df = pd.read_parquet(url, columns=list(NFLVERSE_SCHEDULE_COLUMNS))
            else:
                resp = requests.get(url, timeout=HTTP_TIMEOUT_SECONDS)
                resp.raise_for_status()
                sched_df = pd.read_csv(
                    io.StringIO(resp.text),
                    usecols=lambda c: c in allowed_cols,
                    low_memory=False,
                )
            any_fetch_succeeded = True
            reg_df = sched_df[
                (sched_df["season"] == year) & (sched_df["game_type"] == "REG")
            ].copy()
            if not reg_df.empty:
                reg_df = clean_abbr(reg_df, ["home_team", "away_team"])
                return feed_ok(reg_df, source=source)
        except Exception:  # noqa: BLE001, S112
            continue
    if any_fetch_succeeded:
        return feed_empty(pd.DataFrame(), source=source)
    return feed_error(
        pd.DataFrame(),
        error_message="Official schedule feed is temporarily unavailable.",
        source=source,
    )


with st.spinner("Loading official NFL schedule..."):
    schedule_result = load_official_schedules(CURRENT_YEAR)
official_schedule = schedule_result.data


def get_default_nfl_week(sched_df):
    """Auto-detects the current live NFL week instead of hardcoding a stale week."""
    if sched_df.empty or "week" not in sched_df.columns:
        return 1
    if "result" in sched_df.columns:
        unplayed = sched_df[sched_df["result"].isna()]
        if not unplayed.empty:
            return int(unplayed["week"].min())
    return int(sched_df["week"].max())


DEFAULT_WEEK = get_default_nfl_week(official_schedule)


@st.cache_data(ttl=3600, show_spinner=False)
def load_weekly_predictions_csv(csv_path, file_mtime):
    """Load weekly_predictions.csv once per file modification time with normalized abbreviations."""
    if file_mtime is None or not os.path.exists(csv_path):
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    return clean_abbr(df, ["home_team", "away_team"])


@st.cache_data(show_spinner=False)
def load_model_metrics_csv(csv_path, file_mtime):
    """Load model_metrics.csv once per file modification time."""
    if file_mtime is None or not os.path.exists(csv_path):
        return pd.DataFrame()
    return pd.read_csv(csv_path)


@st.cache_data(show_spinner=False)
def load_feature_weights_csv(csv_path, file_mtime):
    """Load feature_weights.csv once per file modification time."""
    if file_mtime is None or not os.path.exists(csv_path):
        return pd.DataFrame()
    return pd.read_csv(csv_path)


@st.cache_data(ttl=3600, show_spinner=False)
def load_cached_weekly_slate(csv_path, file_mtime, sched_df, season):
    """Build and cache the full-season weekly slate DataFrame."""
    preds_df = load_weekly_predictions_csv(csv_path, file_mtime)
    return build_weekly_slate_df(preds_df, sched_df, season)


@st.cache_data(ttl=3600)
def load_cached_ats_audit(csv_path, file_mtime, sched_df, season):
    """Build and cache the normalized, ATS-graded prediction DataFrame."""
    preds_df = load_weekly_predictions_csv(csv_path, file_mtime)
    return grade_predictions_ats(preds_df, sched_df, season=season)


@st.cache_data(ttl=3600, show_spinner=False)
def load_league_injuries(year):
    """League-level cached injuries loader with projected Parquet, CSV fallback, and FeedResult."""
    source = "nflverse Injury Report"
    try:
        parquet_url = f"https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{year}.parquet"
        csv_url = f"https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{year}.csv"
        injuries = _read_nflverse_parquet_with_csv_fallback(
            parquet_url,
            csv_url,
            NFLVERSE_INJURY_COLUMNS,
        )
        injuries = clean_abbr(injuries, ["team"])
        if injuries.empty:
            return feed_empty(pd.DataFrame(), source=source)
        return feed_ok(injuries, source=source)
    except (
        requests.RequestException,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ):
        return feed_error(
            pd.DataFrame(),
            error_message="Injury report feed is currently unavailable.",
            source=source,
        )


@st.cache_data(ttl=3600, show_spinner=False)
def load_team_headlines(team_abbr):
    """Per-team ESPN headlines loader with raise_for_status() and FeedResult."""
    source = "ESPN Team Headlines"
    try:
        espn_abbr = to_espn_abbr(team_abbr)
        url = f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{espn_abbr}/news"
        resp = requests.get(url, timeout=HTTP_FALLBACK_TIMEOUT_SECONDS)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError("Invalid headlines payload")
        articles = data.get("articles", [])
        news_items = []
        for art in articles[:6]:
            headline = art.get("headline", "")
            link = art.get("links", {}).get("web", {}).get("href", "#")
            if headline:
                news_items.append(f"📰 [{headline}]({link})")
        if news_items:
            return feed_ok(news_items, source=source)
        return feed_empty([], source=source)
    except (requests.RequestException, OSError, ValueError, KeyError, TypeError):
        return feed_error(
            [],
            error_message="Team headlines feed is currently unavailable.",
            source=source,
        )


def load_team_news(team_abbr, year):
    """In-memory team filter over cached league injuries plus structured ESPN headlines.

    Fetches league injuries and team headlines concurrently via a bounded two-worker
    ThreadPoolExecutor with Streamlit ScriptRunContext attached when available.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
    except ImportError:
        add_script_run_ctx = None
        get_script_run_ctx = None

    ctx = get_script_run_ctx() if get_script_run_ctx is not None else None

    def _run_with_ctx(fn, *args):
        if ctx is not None and add_script_run_ctx is not None:
            add_script_run_ctx(threading.current_thread(), ctx)
        return fn(*args)

    with ThreadPoolExecutor(max_workers=2) as executor:
        inj_future = executor.submit(_run_with_ctx, load_league_injuries, year)
        news_future = executor.submit(_run_with_ctx, load_team_headlines, team_abbr)
        inj_res = inj_future.result()
        news_res = news_future.result()

    if inj_res.is_error:
        injuries_payload = feed_error(
            [],
            error_message=inj_res.error_message or "Injury report feed is currently unavailable.",
            source=inj_res.source,
        )
    else:
        injuries = inj_res.data
        team_injuries = (
            injuries[injuries["team"] == team_abbr]
            if not injuries.empty and "team" in injuries.columns
            else pd.DataFrame()
        )
        injury_items = []
        if not team_injuries.empty:
            latest_week = team_injuries["week"].max()
            current_inj = team_injuries[team_injuries["week"] == latest_week].copy()

            def status_rank(row):
                stat = str(row.get("report_status", "")).upper()
                prac = str(row.get("practice_status", "")).upper()
                if "OUT" in stat or "IR" in stat:
                    return 1
                if "DOUBTFUL" in stat:
                    return 2
                if "QUESTIONABLE" in stat:
                    return 3
                if "DNP" in prac or "DID NOT PARTICIPATE" in prac:
                    return 4
                if "LP" in prac or "LIMITED" in prac:
                    return 5
                return 6

            current_inj["rank"] = current_inj.apply(status_rank, axis=1)
            current_inj = current_inj.sort_values("rank")
            for _, row in current_inj.iterrows():
                player = row.get("full_name", "Unknown")
                position = row.get("position", "")
                r_stat = row.get("report_status")
                p_stat = row.get("practice_status")
                if pd.notna(r_stat) and str(r_stat).strip() != "":
                    status = str(r_stat).title()
                elif pd.notna(p_stat) and str(p_stat).strip() != "":
                    status = f"Practice: {p_stat!s}"
                else:
                    status = "Injured Reserve / Out"
                injury = row.get("report_primary_injury")
                if pd.isna(injury) or str(injury).strip() == "":
                    injury = row.get("practice_primary_injury", "Undisclosed")
                if "Full" not in status and "FP" not in status:
                    injury_items.append(f"**{position} {player}:** {status} ({injury})")
        if injury_items:
            injuries_payload = feed_ok(injury_items, source=inj_res.source)
        else:
            injuries_payload = feed_empty([], source=inj_res.source)

    news_payload = FeedResult(
        data=list(news_res.data) if news_res.data else [],
        status=news_res.status,
        error_message=news_res.error_message,
        source=news_res.source,
    )
    return {"injuries": injuries_payload, "news": news_payload}


def _build_weather_metrics(temp, wind, precip=0.0, condition_override=None):
    """Normalizes temperature (F), wind (mph), precipitation (in), and weather odds penalty."""
    temp_f = round(float(temp), 1)
    wind_mph = round(float(wind), 1)
    precip_in = round(float(precip or 0.0), 2)
    penalty = 0.0
    if temp_f < 32:
        penalty += 3.0
    elif temp_f < 40:
        penalty += 1.0
    if wind_mph > 20:
        penalty += 4.0
    elif wind_mph > 15:
        penalty += 2.0
    if precip_in > 0.05:
        penalty += 3.0
    condition = condition_override or "Clear / Fair"
    if precip_in > 0.05:
        condition = "Active Precipitation"
    elif wind_mph > 15:
        condition = "High Winds"
    elif temp_f < 32:
        condition = "Freezing Conditions"
    return {
        "temp": temp_f,
        "wind": wind_mph,
        "precip": precip_in,
        "condition": condition,
        "penalty": min(10.0, penalty),
    }


def _parse_nws_wind_mph(wind_str):
    """Parses NWS wind speed strings such as '12 mph' or '5 to 15 mph' into a float mph value."""
    if not wind_str:
        return 0.0
    parts = []
    token = ""
    for ch in str(wind_str):
        if ch.isdigit() or ch == ".":
            token += ch
        elif token:
            try:
                parts.append(float(token))
            except ValueError:
                pass
            token = ""
    if token:
        try:
            parts.append(float(token))
        except ValueError:
            pass
    if not parts:
        return 0.0
    return sum(parts) / len(parts)


@st.cache_data(ttl=86400, show_spinner=False)
def _resolve_nws_hourly_url(lat_round, lon_round):
    """Resolves and caches (24h) the NOAA/NWS hourly forecast URL for a U.S. coordinate."""
    headers = {
        "User-Agent": "nfl-success-map/1.0 (streamlit-weather-fallback)",
        "Accept": "application/geo+json",
    }
    pts_url = f"https://api.weather.gov/points/{lat_round},{lon_round}"
    resp = requests.get(pts_url, headers=headers, timeout=HTTP_TIMEOUT_SECONDS)
    resp.raise_for_status()
    props = resp.json().get("properties")
    if not isinstance(props, dict) or not props.get("forecastHourly"):
        raise ValueError("NWS points response missing forecastHourly URL")
    return str(props["forecastHourly"])


def _fetch_open_meteo_current(lat, lon):
    """Fetches current outdoor stadium weather from Open-Meteo with a single brief retry on 429."""
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        f"&current=temperature_2m,wind_speed_10m,precipitation"
        f"&temperature_unit=fahrenheit&wind_speed_unit=mph&precipitation_unit=inch"
    )
    last_exc = None
    for attempt in range(2):
        try:
            resp = requests.get(url, timeout=HTTP_TIMEOUT_SECONDS)
            if resp.status_code == 429 and attempt == 0:
                time.sleep(0.6)
                continue
            resp.raise_for_status()
            data = resp.json().get("current")
            if (
                not isinstance(data, dict)
                or data.get("temperature_2m") is None
                or data.get("wind_speed_10m") is None
            ):
                raise ValueError("Incomplete Open-Meteo weather payload")
            return _build_weather_metrics(
                data["temperature_2m"],
                data["wind_speed_10m"],
                data.get("precipitation") or 0.0,
            )
        except (requests.RequestException, OSError, ValueError, KeyError, TypeError) as exc:
            last_exc = exc
            if attempt == 0:
                continue
    raise last_exc if last_exc is not None else RuntimeError("Open-Meteo request failed")


def _fetch_nws_current(lat, lon):
    """Fetches current hourly weather from NOAA National Weather Service (free, no key, U.S. stadiums)."""
    lat_round = round(float(lat), 4)
    lon_round = round(float(lon), 4)
    hourly_url = _resolve_nws_hourly_url(lat_round, lon_round)
    headers = {
        "User-Agent": "nfl-success-map/1.0 (streamlit-weather-fallback)",
        "Accept": "application/geo+json",
    }
    resp = requests.get(hourly_url, headers=headers, timeout=HTTP_TIMEOUT_SECONDS)
    resp.raise_for_status()
    periods = resp.json().get("properties", {}).get("periods", [])
    if not isinstance(periods, list) or not periods or not isinstance(periods[0], dict):
        raise ValueError("Incomplete NWS hourly forecast payload")
    current = periods[0]
    raw_temp = current.get("temperature")
    if raw_temp is None:
        raise ValueError("NWS hourly period missing temperature")
    temp_f = float(raw_temp)
    if str(current.get("temperatureUnit", "F")).upper() == "C":
        temp_f = (temp_f * 9.0 / 5.0) + 32.0
    wind_mph = _parse_nws_wind_mph(current.get("windSpeed", ""))
    short_fc = str(current.get("shortForecast") or "Clear / Fair").strip()
    short_lower = short_fc.lower()
    pop_obj = current.get("probabilityOfPrecipitation")
    pop_val = float(pop_obj.get("value") or 0.0) if isinstance(pop_obj, dict) else 0.0
    precip_keywords = ("rain", "snow", "sleet", "shower", "storm", "drizzle", "freezing", "wintry")
    is_precip = any(k in short_lower for k in precip_keywords) and (
        pop_val >= 50.0 or pop_val == 0.0
    )
    precip_in = 0.1 if is_precip else 0.0
    return _build_weather_metrics(temp_f, wind_mph, precip_in, condition_override=short_fc)


@st.cache_data(ttl=900, show_spinner=False)
def _fetch_live_stadium_weather_cached(lat_round, lon_round):
    """Caches successful outdoor weather lookups for 15 minutes; raises on total failure so errors are never cached."""
    errors = []
    try:
        return _fetch_open_meteo_current(lat_round, lon_round), "Open-Meteo Stadium Weather"
    except (
        requests.RequestException,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
    ) as exc:
        errors.append(f"Open-Meteo: {type(exc).__name__}: {exc}")

    # Fallback to NOAA National Weather Service for U.S. stadiums
    if 18.0 <= lat_round <= 72.0 and -180.0 <= lon_round <= -65.0:
        try:
            return _fetch_nws_current(lat_round, lon_round), "NOAA / NWS Stadium Weather"
        except (
            requests.RequestException,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
        ) as exc:
            errors.append(f"NWS: {type(exc).__name__}: {exc}")

    raise RuntimeError(" | ".join(errors) if errors else "Weather feeds unavailable")


def get_live_stadium_weather(lat, lon, roof_type):
    source = "Open-Meteo Stadium Weather"
    if "Dome" in str(roof_type) or "Retractable" in str(roof_type):
        return feed_ok(
            {
                "temp": 72.0,
                "wind": 0.0,
                "precip": 0.0,
                "condition": "Controlled (Indoor)",
                "penalty": 0.0,
            },
            source=source,
        )
    try:
        lat_round = round(float(lat), 4)
        lon_round = round(float(lon), 4)
        weather_data, active_source = _fetch_live_stadium_weather_cached(lat_round, lon_round)
        return feed_ok(weather_data, source=active_source)
    except (
        requests.RequestException,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
    ) as exc:
        detail = str(exc).strip().replace("\n", " ")[:220]
        print(f"[weather] Live stadium weather fetch failed ({lat}, {lon}): {detail}")
        return feed_error(
            None,
            error_message=f"Live stadium weather feeds temporarily unavailable ({detail})."
            if detail
            else "Live stadium weather feed is temporarily unavailable.",
            source=source,
        )


@st.cache_data(ttl=30, show_spinner=False)
def fetch_espn_scoreboard(year, week_num):
    source = "ESPN Live Scoreboard"
    try:
        url = f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?dates={year}&seasontype=2&week={week_num}"
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError("Invalid scoreboard payload")
        if data.get("events"):
            return feed_ok(data, source=source)
        return feed_empty(data, source=source)
    except (requests.RequestException, OSError, ValueError, TypeError):
        return feed_error(
            {},
            error_message="ESPN live scoreboard feed is temporarily unavailable.",
            source=source,
        )


def get_live_game_data(team_abbr, week_num):
    source = "ESPN Live Scoreboard"
    espn_abbr = to_espn_abbr(team_abbr)
    sb_res = fetch_espn_scoreboard(CURRENT_YEAR, week_num)
    if sb_res.is_error:
        return feed_error(
            None,
            error_message=sb_res.error_message
            or "ESPN live scoreboard feed is temporarily unavailable.",
            source=sb_res.source or source,
        )
    try:
        data = sb_res.data if isinstance(sb_res.data, dict) else {}
        for event in data.get("events", []):
            competition = event["competitions"][0]
            competitors = competition["competitors"]
            team_abbrs = [c["team"]["abbreviation"] for c in competitors]
            if espn_abbr in team_abbrs:
                status = event["status"]["type"]["state"]
                short_detail = event["status"]["type"]["shortDetail"]
                home_team = (
                    competitors[0] if competitors[0]["homeAway"] == "home" else competitors[1]
                )
                away_team = (
                    competitors[1] if competitors[0]["homeAway"] == "home" else competitors[0]
                )
                game_info = {
                    "status": status,
                    "clock": short_detail,
                    "home_abbr": home_team["team"]["abbreviation"],
                    "home_score": home_team.get("score", "0"),
                    "away_abbr": away_team["team"]["abbreviation"],
                    "away_score": away_team.get("score", "0"),
                    "wp": None,
                    "possession": None,
                }
                if status == "in":
                    situation = competition.get("situation", {})
                    game_info["possession"] = situation.get("lastPlay", {}).get(
                        "text", "Live in action"
                    )
                    prob = situation.get("lastPlay", {}).get("probability", {})
                    if prob:
                        home_wp = prob.get("homeWinPercentage", 0.5)
                        away_wp = prob.get("awayWinPercentage", 0.5)
                        game_info["wp"] = round(
                            (home_wp if espn_abbr == home_team["team"]["abbreviation"] else away_wp)
                            * 100,
                            1,
                        )
                return feed_ok(game_info, source=source)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return feed_error(
            None,
            error_message="ESPN live scoreboard data could not be parsed.",
            source=source,
        )
    return feed_empty(None, source=source)


def fetch_live_matchup_feeds(lat, lon, roof_type, team_abbr, week_num):
    """Fetch live stadium weather and ESPN live game data concurrently.

    Uses a bounded two-worker ThreadPoolExecutor with Streamlit ScriptRunContext
    attached to worker threads when available.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
    except ImportError:
        add_script_run_ctx = None
        get_script_run_ctx = None

    ctx = get_script_run_ctx() if get_script_run_ctx is not None else None

    def _fetch_weather():
        if ctx is not None and add_script_run_ctx is not None:
            add_script_run_ctx(threading.current_thread(), ctx)
        return get_live_stadium_weather(lat, lon, roof_type)

    def _fetch_live_game():
        if ctx is not None and add_script_run_ctx is not None:
            add_script_run_ctx(threading.current_thread(), ctx)
        return get_live_game_data(team_abbr, week_num)

    with ThreadPoolExecutor(max_workers=2) as executor:
        weather_future = executor.submit(_fetch_weather)
        live_future = executor.submit(_fetch_live_game)
        return weather_future.result(), live_future.result()


def safe_progress_val(prob_pct):
    try:
        val = float(prob_pct) / 100.0
        return 0.5 if math.isnan(val) else max(0.0, min(1.0, val))
    except (TypeError, ValueError):
        return 0.5


def calculate_travel_distance(lat1, lon1, lat2, lon2):
    R = 3958.8
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return round(R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 1)


@st.cache_data(ttl=600, show_spinner=False)
def load_live_rosters_and_meta():
    source = "Yahoo Fantasy Rosters"
    if fetch_complete_fantasy_state is None:
        return feed_empty((pd.DataFrame(), {}), source=source)
    credentials = get_yahoo_oauth_credentials()
    if not credentials:
        return feed_empty((pd.DataFrame(), {}), source=source)
    try:
        allowlist = get_allowed_league_ids()
        fetch_kwargs = {"allowed_league_ids": allowlist or None}
        if "include_waivers" in inspect.signature(fetch_complete_fantasy_state).parameters:
            fetch_kwargs["include_waivers"] = False
        roster_df, meta = fetch_complete_fantasy_state(credentials, **fetch_kwargs)
        if isinstance(roster_df, pd.DataFrame) and not roster_df.empty:
            return feed_ok((roster_df, meta), source=source)
        return feed_empty((pd.DataFrame(), meta if isinstance(meta, dict) else {}), source=source)
    except (
        requests.RequestException,
        OSError,
        ValueError,
        KeyError,
        AttributeError,
        RuntimeError,
        LookupError,
        TypeError,
    ) as exc:
        return feed_error(
            (pd.DataFrame(), {}),
            error_message=(
                f"Yahoo Fantasy roster feed is temporarily unavailable ({type(exc).__name__})."
            ),
            source=source,
        )


@st.cache_data(ttl=600, show_spinner=False)
def load_league_waivers(league_key, positions):
    if fetch_league_waivers is None or not league_key or not positions:
        return {}
    credentials = get_yahoo_oauth_credentials()
    if not credentials:
        return {}
    try:
        return fetch_league_waivers(credentials, league_key, list(positions), count=8)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        RuntimeError,
        LookupError,
        requests.RequestException,
    ):
        return {}


@st.cache_data(ttl=86400, show_spinner=False)
def load_sleeper_players_directory():
    """Caches Sleeper's public NFL players directory for 24 hours."""
    if fetch_sleeper_players_directory is None:
        return {
            "status": "error",
            "data": {},
            "error_code": "unavailable",
            "error": "Sleeper client unavailable.",
        }
    try:
        return {
            "status": "ok",
            "data": fetch_sleeper_players_directory(),
            "error_code": None,
            "error": None,
        }
    except SleeperAPIError as exc:
        return {"status": "error", "data": {}, "error_code": exc.code, "error": exc.message}
    except (
        requests.RequestException,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
    ) as exc:
        return {
            "status": "error",
            "data": {},
            "error_code": "unexpected",
            "error": f"Sleeper players error: {exc}",
        }


@st.cache_data(ttl=600, max_entries=128, show_spinner=False)
def load_sleeper_user_leagues(normalized_username, season):
    """Caches a Sleeper user profile and NFL leagues for 10 minutes, keyed by normalized username and season."""
    if fetch_sleeper_user is None or fetch_sleeper_leagues is None:
        return {
            "status": "error",
            "user": None,
            "leagues": [],
            "error_code": "unavailable",
            "error": "Sleeper client unavailable.",
        }
    try:
        user = fetch_sleeper_user(normalized_username)
        leagues = fetch_sleeper_leagues(user["user_id"], season)
        return {"status": "ok", "user": user, "leagues": leagues, "error_code": None, "error": None}
    except SleeperAPIError as exc:
        return {
            "status": "error",
            "user": None,
            "leagues": [],
            "error_code": exc.code,
            "error": exc.message,
        }
    except (
        requests.RequestException,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
    ) as exc:
        return {
            "status": "error",
            "user": None,
            "leagues": [],
            "error_code": "unexpected",
            "error": f"Unable to sync Sleeper leagues: {exc}",
        }


@st.cache_data(ttl=600, max_entries=128, show_spinner=False)
def load_sleeper_league_data(league_id):
    """Caches rosters and manager profiles for a Sleeper league for 10 minutes.

    Fetches league rosters and league users concurrently via a bounded two-worker
    ThreadPoolExecutor with Streamlit ScriptRunContext attached when available.
    """
    if fetch_sleeper_league_rosters is None or fetch_sleeper_league_users is None:
        return {
            "status": "error",
            "rosters": [],
            "users": [],
            "error_code": "unavailable",
            "error": "Sleeper client unavailable.",
        }
    import threading
    from concurrent.futures import ThreadPoolExecutor

    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
    except ImportError:
        add_script_run_ctx = None
        get_script_run_ctx = None

    ctx = get_script_run_ctx() if get_script_run_ctx is not None else None

    def _run_with_ctx(fn, *args):
        if ctx is not None and add_script_run_ctx is not None:
            add_script_run_ctx(threading.current_thread(), ctx)
        return fn(*args)

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            rosters_future = executor.submit(_run_with_ctx, fetch_sleeper_league_rosters, league_id)
            users_future = executor.submit(_run_with_ctx, fetch_sleeper_league_users, league_id)
            rosters = rosters_future.result()
            users = users_future.result()
        return {
            "status": "ok",
            "rosters": rosters,
            "users": users,
            "error_code": None,
            "error": None,
        }
    except SleeperAPIError as exc:
        return {
            "status": "error",
            "rosters": [],
            "users": [],
            "error_code": exc.code,
            "error": exc.message,
        }
    except (
        requests.RequestException,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
    ) as exc:
        return {
            "status": "error",
            "rosters": [],
            "users": [],
            "error_code": "unexpected",
            "error": f"Unable to load Sleeper league rosters: {exc}",
        }


def fetch_sleeper_league_and_players(league_id):
    """Fetch Sleeper league data (rosters + users) and NFL players directory concurrently.

    Uses a bounded two-worker ThreadPoolExecutor with Streamlit ScriptRunContext
    attached to worker threads when available so @st.cache_data works safely.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
    except ImportError:
        add_script_run_ctx = None
        get_script_run_ctx = None

    ctx = get_script_run_ctx() if get_script_run_ctx is not None else None

    def _run_with_ctx(fn, *args):
        if ctx is not None and add_script_run_ctx is not None:
            add_script_run_ctx(threading.current_thread(), ctx)
        return fn(*args)

    with ThreadPoolExecutor(max_workers=2) as executor:
        league_future = executor.submit(_run_with_ctx, load_sleeper_league_data, league_id)
        players_future = executor.submit(_run_with_ctx, load_sleeper_players_directory)
        return league_future.result(), players_future.result()


def clean_player_name(name):
    if not isinstance(name, str):
        return name
    for suffix in [" Sr.", " Jr.", " III", " II"]:
        name = name.replace(suffix, "")
    return name.strip()


def get_locked_nfl_teams(year, week):
    """Pings ESPN live scoreboard to flag teams whose games have already started/finished."""
    locked = set()
    sb_res = fetch_espn_scoreboard(year, week)
    if sb_res.is_error or not isinstance(sb_res.data, dict):
        return locked
    try:
        for event in sb_res.data.get("events", []):
            state = event["status"]["type"]["state"]
            if state in ["in", "post"]:
                for comp in event["competitions"][0]["competitors"]:
                    team_abbr = comp["team"]["abbreviation"].upper()
                    locked.add(team_abbr)
                    if team_abbr == "WSH":
                        locked.add("WAS")
                    elif team_abbr == "LAR":
                        locked.add("LA")
                    elif team_abbr == "LV":
                        locked.add("OAK")
    except (KeyError, IndexError, TypeError, AttributeError):
        return locked
    return locked


@st.cache_data(ttl=3600, show_spinner=False)
def _load_nflverse_weekly_stats(year):
    """Loads projected nflverse weekly player stats Parquet (with CSV fallback) for the requested season.

    Does not silently substitute prior-season (``year - 1``) stats as ``feed_ok`` when the
    requested season is unavailable.
    """
    source = "nflverse Player Stats"
    any_fetch_succeeded = False
    try:
        parquet_url = f"https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{year}.parquet"
        csv_url = f"https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{year}.csv"
        weekly_df = _read_nflverse_parquet_with_csv_fallback(
            parquet_url,
            csv_url,
            NFLVERSE_WEEKLY_STATS_PARQUET_COLUMNS,
            csv_allowed_cols=NFLVERSE_WEEKLY_STATS_CSV_COLUMNS,
        )
        any_fetch_succeeded = True
        if not weekly_df.empty:
            return feed_ok(weekly_df, source=source)
    except (
        requests.RequestException,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ):
        pass
    if any_fetch_succeeded:
        return feed_empty(pd.DataFrame(), source=source)
    return feed_error(
        pd.DataFrame(),
        error_message=f"nflverse player PPG feed for season {year} is temporarily unavailable.",
        source=source,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def load_real_ppg_baselines(year, scoring_format=DEFAULT_SCORING_FORMAT):
    """Extracts live Fantasy PPG directly from nflverse's cached stats_player release."""
    fmt = normalize_scoring_format(scoring_format)
    stats_res = _load_nflverse_weekly_stats(year)
    weekly_df = stats_res.data
    if stats_res.is_error or not isinstance(weekly_df, pd.DataFrame) or weekly_df.empty:
        return {}
    df = weekly_df.copy()
    if "season_type" in df.columns:
        df = df[df["season_type"] == "REG"]
    name_col = "player_display_name" if "player_display_name" in df.columns else "player_name"
    pts_series = compute_scoring_points_series(df, scoring_format=fmt)
    if name_col in df.columns and pts_series is not None:
        df["_scored_pts"] = pts_series
        df = df.dropna(subset=["_scored_pts"])
        if df.empty:
            return {}
        df["clean_name"] = df[name_col].apply(clean_player_name)
        counts = df.groupby("clean_name").size()
        min_games = 3 if (counts >= 3).any() else 1
        valid = counts[counts >= min_games].index
        filtered = df[df["clean_name"].isin(valid)]
        ppg_dict = filtered.groupby("clean_name")["_scored_pts"].mean().to_dict()
        if ppg_dict:
            return ppg_dict
    return {}


@st.cache_data(ttl=3600, show_spinner=False)
def load_nflverse_player_catalog(year, scoring_format=DEFAULT_SCORING_FORMAT):
    """Builds a searchable player catalog (plus 32 NFL team defenses) from nflverse weekly stats."""
    fmt = normalize_scoring_format(scoring_format)
    stats_res = _load_nflverse_weekly_stats(year)
    weekly_df = stats_res.data
    if stats_res.is_error or not isinstance(weekly_df, pd.DataFrame) or weekly_df.empty:
        return get_fallback_player_catalog(df_teams, scoring_format=fmt)
    return build_player_catalog_from_weekly(
        weekly_df, clean_player_name, df_teams=df_teams, scoring_format=fmt
    )


def get_opponent_def_rank(team_abbr, week, sched_df, team_data_dict, fallback_sched_df=None):
    """Resolves opponent label, defensive rank, and explicit bye-week flag for a team and week."""
    return get_opponent_matchup_info(
        team_abbr,
        week,
        sched_df,
        team_data_dict,
        fallback_sched_df=fallback_sched_df,
    )


def get_algorithmic_projection(
    player,
    nfl_team,
    pos,
    status,
    ppg_dict,
    week,
    sched_df,
    team_data_dict,
    fallback_sched_df=None,
    scoring_format=DEFAULT_SCORING_FORMAT,
    matchup_info=None,
):
    cleaned_player = clean_player_name(player)
    matchup = (
        matchup_info
        if matchup_info is not None
        else get_opponent_def_rank(
            nfl_team, week, sched_df, team_data_dict, fallback_sched_df=fallback_sched_df
        )
    )
    if matchup["is_bye"] or status in ["O", "IR", "D", "IR-R", "PUP", "SUSP"]:
        return 0.0

    if cleaned_player in ppg_dict:
        val = ppg_dict[cleaned_player]
    else:
        pos_base = {"QB": 14.0, "RB": 7.0, "WR": 7.0, "TE": 5.0, "K": 7.0, "DEF": 6.0}
        val = pos_base.get(pos, 6.0)
        elites = [
            "Joe Burrow",
            "Christian McCaffrey",
            "Breece Hall",
            "Derrick Henry",
            "Amon-Ra St. Brown",
            "CeeDee Lamb",
            "Justin Jefferson",
            "Aaron Jones",
            "DeVonta Smith",
            "Tee Higgins",
            "Trevor Lawrence",
            "Garrett Wilson",
        ]
        if cleaned_player in elites:
            val += 7.0
        val = adjust_fallback_ppg(val, pos, scoring_format=scoring_format)

    matchup_shift = (matchup["def_rank"] - 16) * 0.15
    val += matchup_shift

    return max(0.0, round(val, 1))


def get_pipeline_freshness_label(manifest_file="data_manifest.json", metrics_df=None):
    """Resolve true pipeline freshness from data_manifest.json, falling back to model_metrics.csv date."""
    if os.path.exists(manifest_file):
        try:
            with open(manifest_file, encoding="utf-8") as mf:
                manifest = json.load(mf)
            raw_ts = manifest.get("last_run_utc")
            if raw_ts:
                parsed_ts = datetime.datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
                formatted_ts = parsed_ts.astimezone(datetime.UTC).strftime("%b %d, %Y %H:%M UTC")
                latest_week = manifest.get("latest_completed_week")
                if latest_week is not None and int(latest_week) > 0:
                    return f"Last Pipeline Run: {formatted_ts} (Through Week {int(latest_week)})"
                return f"Last Pipeline Run: {formatted_ts}"
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            manifest = None

    if metrics_df is not None and not metrics_df.empty and "date" in metrics_df.columns:
        valid_dates = metrics_df["date"].dropna()
        if not valid_dates.empty:
            raw_date = str(valid_dates.iloc[-1]).strip()
            if raw_date:
                try:
                    parsed_date = datetime.date.fromisoformat(raw_date)
                    return f"Last Pipeline Run: {parsed_date.strftime('%b %d, %Y')}"
                except ValueError:
                    return f"Last Pipeline Run: {raw_date}"

    return "Baseline Mock"


def get_max_completed_week(preds_df, season):
    """Return the maximum week with a non-null result in weekly_predictions.csv for the given season."""
    if preds_df is None or preds_df.empty:
        return 0
    if (
        "season" not in preds_df.columns
        or "week" not in preds_df.columns
        or "result" not in preds_df.columns
    ):
        return 0
    weeks = pd.to_numeric(preds_df["week"], errors="coerce")
    completed = preds_df[
        (preds_df["season"] == season) & (weeks.notna()) & (preds_df["result"].notna())
    ]
    if completed.empty:
        return 0
    return int(pd.to_numeric(completed["week"], errors="coerce").max())


def build_travel_arc_points(lat1, lon1, lat2, lon2, num_points=25):
    """Generates a smooth curved arc between origin and destination coordinates."""
    d_lat = lat2 - lat1
    d_lon = lon2 - lon1
    dist = math.hypot(d_lat, d_lon)
    if dist < 1e-6:
        return [(lat1, lon1), (lat2, lon2)]
    # Curve northward for visual clarity, bounded so international arcs stay clean
    lift = min(8.0, dist * 0.18)
    ctrl_lat = (lat1 + lat2) / 2.0 + lift
    ctrl_lon = (lon1 + lon2) / 2.0
    points = []
    for i in range(num_points + 1):
        t = i / num_points
        one_m = 1.0 - t
        lat = (one_m**2) * lat1 + 2 * one_m * t * ctrl_lat + (t**2) * lat2
        lon = (one_m**2) * lon1 + 2 * one_m * t * ctrl_lon + (t**2) * lon2
        points.append((round(lat, 5), round(lon, 5)))
    return points


def resolve_clicked_team(map_state, teams_df):
    """Resolves a Folium map click payload to a valid NFL team name, or None."""
    if not isinstance(map_state, dict):
        return None
    valid_names = set(teams_df["team"].tolist())
    tooltip = map_state.get("last_object_clicked_tooltip")
    if isinstance(tooltip, str) and tooltip in valid_names:
        return tooltip
    clicked = map_state.get("last_object_clicked")
    if isinstance(clicked, dict):
        c_lat = clicked.get("lat")
        c_lng = clicked.get("lng")
        if c_lat is not None and c_lng is not None:
            for _, r in teams_df.iterrows():
                if (
                    abs(float(r["lat"]) - float(c_lat)) < 0.01
                    and abs(float(r["lon"]) - float(c_lng)) < 0.01
                ):
                    return r["team"]
    return None


# =====================================================================
# SLIM SIDEBAR: GLOBAL CONTROLS & TEAM VITALS
# =====================================================================
team_names = df_teams["team"].tolist()
abbr_to_team_name = dict(zip(df_teams["abbr"], df_teams["team"], strict=True))


def _format_spread(val):
    return "PK" if round(val, 1) == 0.0 else f"{val:+.1f}"


def _compute_spread_edge(
    used_ml,
    game_match,
    official_schedule,
    selected_abbr,
    is_home,
    selected_team,
    opp_name,
):
    if not (used_ml and not game_match.empty and "model_margin" in game_match.columns):
        return None
    m_row = game_match.iloc[0]
    model_margin = m_row.get("model_margin", None)
    if not pd.notna(model_margin):
        return None

    market_margin = None
    if not official_schedule.empty and "game_id" in official_schedule.columns:
        match_sched = official_schedule[official_schedule["game_id"] == m_row["game_id"]]
        if not match_sched.empty:
            raw_spread = match_sched.iloc[0]["spread_line"]
            if pd.notna(raw_spread):
                market_margin = float(
                    raw_spread if m_row["home_team"] == selected_abbr else -raw_spread
                )

    team_model_margin = float(model_margin if is_home else -model_margin)
    team_market_margin = market_margin if pd.notna(market_margin) else 0.0
    team_edge = team_model_margin - team_market_margin
    return {
        "market_margin": market_margin,
        "team_market_spread": -team_market_margin,
        "team_model_spread": -team_model_margin,
        "team_edge": team_edge,
        "edge_val": abs(team_edge),
        "favored_team": selected_team if team_edge > 0 else opp_name,
    }


def _compute_matchup_context(
    *,
    has_matchup,
    selected_week,
    selected_abbr,
    selected_team,
    home_abbr,
    away_abbr,
    is_home,
    opp_name,
    loc,
    venue_name,
    dest_surface,
    dest_roof,
    travel_distance_miles,
    actual_away_flight,
    hfa_points,
    away_team_name,
    away_usual_surface,
    away_usual_roof,
    team_dict,
    official_schedule,
    inj_val,
    wea_val,
    trv_val,
    apply_live_weather,
    weather_available,
    live_weather,
    weather_affects_matchup,
    ml_file="weekly_predictions.csv",
    default_win_prob=50.0,
):
    ctx = {
        "has_game": False,
        "opp_name": opp_name,
        "loc": loc,
        "venue_name": venue_name,
        "dest_surface": dest_surface,
        "dest_roof": dest_roof,
        "travel_distance_miles": travel_distance_miles,
        "live_weather": live_weather,
        "weather_affects_matchup": weather_affects_matchup,
        "away_team_name": away_team_name,
        "away_usual_surface": away_usual_surface,
        "away_usual_roof": away_usual_roof,
        "used_ml": False,
        "win_prob": default_win_prob,
        "spread_edge": None,
    }
    if not has_matchup:
        return ctx

    used_ml = False
    raw_home_prob = 0.50
    game_match = pd.DataFrame()

    ml_mtime = _get_file_mtime_ns(ml_file)
    if ml_mtime is not None:
        try:
            ml_df = load_weekly_predictions_csv(ml_file, ml_mtime)
            game_match = ml_df[
                (ml_df["week"] == selected_week)
                & (ml_df["home_team"] == home_abbr)
                & (ml_df["away_team"] == away_abbr)
            ]
            if not game_match.empty:
                raw_home_prob = float(game_match.iloc[0]["home_win_prob"])
                used_ml = True
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ):
            used_ml = False

    if not used_ml:
        home_power = float(team_dict.get(home_abbr, {}).get("Rating", 1500))
        away_power = float(team_dict.get(away_abbr, {}).get("Rating", 1500))
        diff = (home_power + hfa_points) - away_power
        raw_home_prob = 1.0 / (10.0 ** (-diff / 400.0) + 1.0)

    raw_home_prob = max(0.01, min(0.99, raw_home_prob))
    home_log_odds = math.log(raw_home_prob / (1.0 - raw_home_prob))

    _, active_wea_val = resolve_live_weather_state(
        apply_live_weather,
        weather_available,
        live_weather,
        wea_val,
    )

    dist_penalty = (
        (min(actual_away_flight, 3000) / 500.0) * 0.08 * (1.0 + trv_val * 0.15)
        if actual_away_flight > 0
        else 0.0
    )
    inj_shift = (inj_val * 0.08) if not is_home else -(inj_val * 0.08)
    wea_shift = (active_wea_val * 0.03) if weather_affects_matchup else 0.0

    net_home_advantage_shift = dist_penalty + inj_shift + wea_shift
    adj_home_log_odds = home_log_odds + net_home_advantage_shift
    adj_home_prob = round((1.0 / (1.0 + math.exp(-adj_home_log_odds))) * 100.0, 1)
    adj_away_prob = round(100.0 - adj_home_prob, 1)

    win_prob = adj_home_prob if is_home else adj_away_prob

    spread_edge = _compute_spread_edge(
        used_ml,
        game_match,
        official_schedule,
        selected_abbr,
        is_home,
        selected_team,
        opp_name,
    )

    ctx.update(
        {
            "has_game": True,
            "used_ml": used_ml,
            "win_prob": win_prob,
            "spread_edge": spread_edge,
        }
    )
    return ctx


def _render_spread_edge_section(
    edge,
    selected_team,
    *,
    delta_team_label,
    column_layout=3,
    chart_height=150,
):
    market_margin = edge["market_margin"]
    team_market_spread = edge["team_market_spread"]
    team_model_spread = edge["team_model_spread"]
    team_edge = edge["team_edge"]
    edge_val = edge["edge_val"]
    favored_team = edge["favored_team"]

    c1, c2, c3 = st.columns(column_layout)
    c1.metric(
        "Market Spread",
        _format_spread(team_market_spread) if pd.notna(market_margin) else "N/A",
        help="Consensus Vegas spread.",
    )
    c2.metric(
        "Model Spread",
        _format_spread(team_model_spread),
        help="Where the model thinks the spread should be.",
    )
    c3.metric(
        "Hidden Value",
        f"{edge_val:.1f} pts" if pd.notna(market_margin) else "N/A",
        delta=f"{team_edge:+.1f} for {delta_team_label}" if pd.notna(market_margin) else None,
    )

    st.markdown("**Spread Comparison Indicator**")
    comp_df = pd.DataFrame(
        {"Points": [team_market_spread, team_model_spread]},
        index=["Vegas Spread", "Model Spread"],
    )
    spread_summary = (
        f"Spread comparison for {selected_team}: "
        f"Vegas Spread is {_format_spread(team_market_spread)} points and "
        f"Model Spread is {_format_spread(team_model_spread)} points."
    )
    render_accessible_chart(
        "bar",
        comp_df,
        title=f"{selected_team} Spread Comparison",
        summary=spread_summary,
        index_label="Spread Source",
        max_decimals=1,
        height=chart_height,
        color="#1f77b4",
    )

    st.markdown("---")
    if pd.notna(market_margin):
        if round(edge_val, 1) == 0.0:
            st.caption(
                "⚖️ **Perfect Agreement:** The model and the sportsbooks project the exact same margin."
            )
        else:
            logic_text = ""
            if team_edge > 0:
                if team_market_spread > 0 and team_model_spread <= 0:
                    logic_text = f"Vegas expects the {selected_team} to be underdogs (+{team_market_spread:.1f}), but the model expects an outright **UPSET victory** (winning by {abs(team_model_spread):.1f})."
                elif team_market_spread > 0 and team_model_spread > 0:
                    logic_text = f"Vegas expects the {selected_team} to lose by {team_market_spread:.1f}, but the model thinks it will be a much closer game (losing by only {team_model_spread:.1f})."
                elif team_market_spread <= 0 and team_model_spread < 0:
                    logic_text = f"Vegas expects the {selected_team} to win by {abs(team_market_spread):.1f}, but the model expects them to win by an even larger blowout ({abs(team_model_spread):.1f})."
            else:
                if team_market_spread <= 0 and team_model_spread > 0:
                    logic_text = f"Vegas expects the {selected_team} to be favorites (-{abs(team_market_spread):.1f}), but the model expects an outright **UPSET loss** (losing by {team_model_spread:.1f})."
                elif team_market_spread <= 0 and team_model_spread <= 0:
                    logic_text = f"Vegas expects the {selected_team} to win by {abs(team_market_spread):.1f}, but the model thinks it will be a much closer game (winning by only {abs(team_model_spread):.1f})."
                elif team_market_spread > 0 and team_model_spread > 0:
                    logic_text = f"Vegas expects the {selected_team} to lose by {team_market_spread:.1f}, but the model expects them to get beat even worse (losing by {team_model_spread:.1f})."
            icon = "🔥" if edge_val >= 2.0 else "💡"
            bold_alert = "**Actionable Edge:** " if edge_val >= 2.0 else "**How to read this:** "
            st.caption(
                f"{icon} {bold_alert}{logic_text} Therefore, the model identifies **{edge_val:.1f} points of betting value** on the **{favored_team}**."
            )


def _load_algorithmic_metrics(
    metrics_file="model_metrics.csv",
    manifest_file="data_manifest.json",
):
    acc, brier, ll = None, None, None
    provenance_status = "degraded"
    degraded_reason = "model_metrics.csv is missing or empty; backtest metrics unavailable."
    latest_run_date = None
    stale_days = None
    m_df = pd.DataFrame()
    metrics_mtime = _get_file_mtime_ns(metrics_file)
    if metrics_mtime is not None:
        try:
            m_df = load_model_metrics_csv(metrics_file, metrics_mtime)
            if not m_df.empty:
                if "date" in m_df.columns:
                    parsed_dates = pd.to_datetime(m_df["date"], errors="coerce")
                    valid_dates = parsed_dates.dropna()
                    if not valid_dates.empty:
                        latest_idx = valid_dates.idxmax()
                        latest_m = m_df.loc[latest_idx]
                        latest_run_date = valid_dates.loc[latest_idx].date()
                    else:
                        latest_m = m_df.iloc[-1]
                else:
                    latest_m = m_df.iloc[-1]
                acc = round(float(latest_m["accuracy"]) * 100.0, 1)
                brier = round(float(latest_m["brier_score"]), 3)
                ll = round(float(latest_m["log_loss"]), 3)
                provenance_status = "verified"
                degraded_reason = None
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as exc:
            acc, brier, ll = None, None, None
            provenance_status = "degraded"
            degraded_reason = f"Failed to parse {metrics_file} ({type(exc).__name__})."

    if os.path.exists(manifest_file):
        try:
            with open(manifest_file, encoding="utf-8") as mf:
                manifest_data = json.load(mf)
            raw_ts = manifest_data.get("last_run_utc")
            if raw_ts:
                latest_run_date = datetime.datetime.fromisoformat(
                    str(raw_ts).replace("Z", "+00:00")
                ).date()
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            RuntimeError,
            LookupError,
        ) as exc:
            provenance_status = "degraded"
            degraded_reason = (
                degraded_reason or f"Failed to parse {manifest_file} ({type(exc).__name__})."
            )

    if latest_run_date is not None:
        stale_days = (datetime.date.today() - latest_run_date).days

    freshness_label = get_pipeline_freshness_label(manifest_file, m_df)
    return {
        "acc": acc,
        "brier": brier,
        "ll": ll,
        "latest_run_date": latest_run_date,
        "stale_days": stale_days,
        "metrics_df": m_df,
        "freshness_label": freshness_label,
        "provenance_status": provenance_status,
        "degraded_reason": degraded_reason,
    }


def _render_algorithmic_performance_section(
    metrics_file="model_metrics.csv",
    manifest_file="data_manifest.json",
):
    metrics_state = _load_algorithmic_metrics(
        metrics_file=metrics_file,
        manifest_file=manifest_file,
    )
    acc = metrics_state["acc"]
    brier = metrics_state["brier"]
    ll = metrics_state["ll"]
    latest_run_date = metrics_state["latest_run_date"]
    stale_days = metrics_state["stale_days"]
    m_df = metrics_state["metrics_df"]
    freshness_label = metrics_state["freshness_label"]

    render_section_heading("📊 Algorithmic Performance (Out-of-Time Backtested)", level=2)
    st.caption(f"Pipeline Status: **{freshness_label}**")
    if metrics_state.get("provenance_status") == "degraded":
        st.warning(
            metrics_state.get("degraded_reason")
            or "Model backtest metrics are currently unavailable."
        )
    if stale_days is not None and stale_days > STALE_METRICS_DAYS and latest_run_date is not None:
        st.info(
            f"Model metrics were last recorded on **{latest_run_date.isoformat()}** "
            f"({stale_days} days ago) and may be stale until the next pipeline run."
        )

    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Historical Win/Loss Accuracy",
        f"{acc}%" if acc is not None else "Unavailable",
        help="Walk-forward accuracy on strictly unseen historical games.",
    )
    col2.metric(
        "Brier Score",
        f"{brier}" if brier is not None else "Unavailable",
        help="Measures probabilistic accuracy (0.0 is perfect, 0.250 is coin flip).",
    )
    col3.metric(
        "Log Loss",
        f"{ll}" if ll is not None else "Unavailable",
        help="Penalizes extreme misconfidence.",
    )

    if not m_df.empty and "date" in m_df.columns and len(m_df) > 1:
        tab1, tab2 = st.tabs(
            ["📉 Calibration Over Time (Log Loss & Brier)", "🎯 Accuracy Over Time"]
        )
        with tab1:
            cal_df = m_df.set_index("date")[["log_loss", "brier_score"]].rename(
                columns={"log_loss": "Log Loss", "brier_score": "Brier Score"}
            )
            render_accessible_chart(
                "line",
                cal_df,
                title="Calibration Over Time (Log Loss and Brier Score)",
                index_label="Date",
                max_decimals=3,
            )
        with tab2:
            acc_df = m_df.assign(**{"Accuracy %": m_df["accuracy"] * 100.0}).set_index("date")[
                ["Accuracy %"]
            ]
            render_accessible_chart(
                "line",
                acc_df,
                title="Historical Win/Loss Accuracy Over Time (%)",
                index_label="Date",
                max_decimals=1,
            )


def _render_map_header_and_legend(
    selected_week,
    has_matchup,
    travel_distance_miles,
    theme=None,
):
    active_theme = detect_streamlit_theme(default="auto") if theme is None else theme
    map_hdr_col, map_legend_col = st.columns([2, 3])
    with map_hdr_col:
        render_section_heading("Interactive NFL Landscape", level=2)
    with map_legend_col:
        st.markdown(
            build_map_legend_html(
                selected_week=selected_week,
                has_matchup=has_matchup,
                travel_distance_miles=travel_distance_miles,
                theme=active_theme,
            ),
            unsafe_allow_html=True,
        )


def _render_fantasy_mode_switch_buttons(
    on_switch_mode,
    *,
    demo_key=None,
    manual_key=None,
    include_sleeper=False,
    sleeper_key=None,
):
    demo_kwargs = {
        "type": "primary",
        "width": "stretch",
        "on_click": on_switch_mode,
        "args": ("demo",),
    }
    manual_kwargs = {
        "width": "stretch",
        "on_click": on_switch_mode,
        "args": ("manual",),
    }
    if demo_key is not None:
        demo_kwargs["key"] = demo_key
    if manual_key is not None:
        manual_kwargs["key"] = manual_key

    if include_sleeper:
        sleeper_kwargs = {
            "width": "stretch",
            "on_click": on_switch_mode,
            "args": ("sleeper",),
        }
        if sleeper_key is not None:
            sleeper_kwargs["key"] = sleeper_key
        c_sw_demo, c_sw_sleeper, c_sw_manual, _ = st.columns([1.2, 1.3, 1.4, 1.1])
        with c_sw_demo:
            st.button("Switch to Demo Roster", **demo_kwargs)
        with c_sw_sleeper:
            st.button("Sync Sleeper Leagues", **sleeper_kwargs)
        with c_sw_manual:
            st.button("Open Manual Roster Builder", **manual_kwargs)
    else:
        c_sw_demo, c_sw_manual, _ = st.columns([1.2, 1.4, 2.4])
        with c_sw_demo:
            st.button("Switch to Demo Roster", **demo_kwargs)
        with c_sw_manual:
            st.button("Open Manual Roster Builder", **manual_kwargs)


init_forecast_session_state(st.session_state, DEFAULT_WEEK)

# Apply pending matchup row / map selection before instantiating any bound widgets
sync_pending_team_and_forecast_state(st.session_state, team_names)


def on_sidebar_team_change():
    handle_sidebar_team_change(st.session_state)


def reset_forecast_controls():
    reset_forecast_controls_state(st.session_state)


def on_sidebar_week_change():
    sync_week_from_sidebar(st.session_state)


def on_slate_week_change():
    sync_week_from_slate(st.session_state)


render_section_heading("Matchup & Vitals Hub", level=2, sidebar=True)
st.sidebar.caption("Schedule, Travel & Odds")

team_df_row = df_teams[df_teams["team"] == st.session_state.selected_team].iloc[0]
selected_abbr = team_df_row["abbr"]

team_games = pd.DataFrame()
if not official_schedule.empty:
    team_games = official_schedule[
        (official_schedule["home_team"] == selected_abbr)
        | (official_schedule["away_team"] == selected_abbr)
    ]
    available_weeks = sorted(team_games["week"].dropna().astype(int).unique().tolist())
else:
    available_weeks = list(range(1, 19))

if not available_weeks:
    available_weeks = list(range(1, 19))

bye_week_notice = clamp_selected_week_for_bye(st.session_state, available_weeks)

col_team_sel, col_week_sel = st.sidebar.columns([11, 9])
with col_team_sel:
    st.selectbox(
        "Select Team",
        team_names,
        key="sidebar_team_select",
        on_change=on_sidebar_team_change,
    )
with col_week_sel:
    selected_week = st.selectbox(
        "Select Week",
        available_weeks,
        key="selected_week",
        format_func=lambda w: f"Wk {w}",
        on_change=on_sidebar_week_change,
    )

if bye_week_notice is not None:
    st.sidebar.caption(
        f"Info: {st.session_state.selected_team} have a Week {bye_week_notice} bye; showing Week {selected_week}."
    )

# Re-resolve active team row in case team changed via callback
team_df_row = df_teams[df_teams["team"] == st.session_state.selected_team].iloc[0]
selected_abbr = team_df_row["abbr"]

# =====================================================================
# PRE-COMPUTE MATCHUP, TRAVEL & LIVE WEATHER CONTEXT
# =====================================================================
INTERNATIONAL_GAMES = {
    (1, "LAR", "SF"): {
        "stadium": "Melbourne Cricket Ground (Australia)",
        "lat": -37.8199,
        "lon": 144.9834,
        "surface": "Hybrid Grass",
        "roof": "Open / Outdoor",
    },
    (3, "DAL", "BAL"): {
        "stadium": "Maracanã Stadium (Brazil)",
        "lat": -22.9121,
        "lon": -43.2301,
        "surface": "Bermuda Grass",
        "roof": "Open / Outdoor",
    },
    (10, "DET", "NE"): {
        "stadium": "Allianz Arena (Germany)",
        "lat": 48.2188,
        "lon": 11.6247,
        "surface": "Natural Grass",
        "roof": "Open / Outdoor",
    },
}

has_matchup = False
win_prob = 50.0
is_home = True
is_international = False
loc = "Home"
opp_abbr = None
opp_info = {}
opp_name = "Opponent"
home_abbr = selected_abbr
away_abbr = selected_abbr
venue_name = team_df_row.get("stadium", "Stadium")
dest_surface = team_df_row.get("surface", "Unknown")
dest_roof = team_df_row.get("roof", "Unknown")
target_lat_weather = float(team_df_row["lat"])
target_lon_weather = float(team_df_row["lon"])
travel_distance_miles = 0.0
actual_away_flight = 0.0
hfa_points = 45
away_team_name = team_df_row["team"]
away_usual_surface = team_df_row.get("surface", "Unknown")
away_usual_roof = team_df_row.get("roof", "Unknown")

if not team_games.empty:
    week_match = team_games[team_games["week"] == selected_week]
    if not week_match.empty:
        has_matchup = True
        game = week_match.iloc[0]
        home_abbr = game["home_team"]
        away_abbr = game["away_team"]
        is_home = home_abbr == selected_abbr
        opp_abbr = away_abbr if is_home else home_abbr
        opp_info = team_dict.get(
            opp_abbr,
            {
                "team": opp_abbr,
                "lat": team_df_row["lat"],
                "lon": team_df_row["lon"],
                "surface": "Unknown",
                "roof": "Unknown",
                "Rating": 1500,
            },
        )
        opp_name = opp_info.get("team", opp_abbr)

        game_key = (selected_week, home_abbr, away_abbr)
        is_international = game_key in INTERNATIONAL_GAMES

        if is_international:
            loc = "Neutral (International)"
            venue_name = INTERNATIONAL_GAMES[game_key]["stadium"]
            dest_surface = INTERNATIONAL_GAMES[game_key]["surface"]
            dest_roof = INTERNATIONAL_GAMES[game_key]["roof"]
            target_lat_weather = float(INTERNATIONAL_GAMES[game_key]["lat"])
            target_lon_weather = float(INTERNATIONAL_GAMES[game_key]["lon"])
            travel_distance_miles = calculate_travel_distance(
                team_df_row["lat"], team_df_row["lon"], target_lat_weather, target_lon_weather
            )
            hfa_points = 0
        else:
            loc = "Home" if is_home else "Away"
            venue_name = (
                team_df_row.get("stadium", "Stadium")
                if is_home
                else opp_info.get("stadium", "Opponent Stadium")
            )
            dest_surface = (
                team_df_row.get("surface", "Unknown")
                if is_home
                else opp_info.get("surface", "Unknown")
            )
            dest_roof = (
                team_df_row.get("roof", "Unknown") if is_home else opp_info.get("roof", "Unknown")
            )
            hfa_points = 45
            target_lat_weather = float(
                team_df_row["lat"] if is_home else opp_info.get("lat", team_df_row["lat"])
            )
            target_lon_weather = float(
                team_df_row["lon"] if is_home else opp_info.get("lon", team_df_row["lon"])
            )
            travel_distance_miles = (
                calculate_travel_distance(
                    team_df_row["lat"], team_df_row["lon"], target_lat_weather, target_lon_weather
                )
                if loc == "Away"
                else 0.0
            )

        away_team_name = team_df_row["team"] if not is_home else opp_name
        away_usual_surface = (
            team_df_row.get("surface", "Unknown")
            if not is_home
            else opp_info.get("surface", "Unknown")
        )
        away_usual_roof = (
            team_df_row.get("roof", "Unknown") if not is_home else opp_info.get("roof", "Unknown")
        )

        away_lat = team_dict.get(away_abbr, {}).get("lat", target_lat_weather)
        away_lon = team_dict.get(away_abbr, {}).get("lon", target_lon_weather)
        actual_away_flight = (
            travel_distance_miles
            if is_international
            else calculate_travel_distance(
                away_lat, away_lon, target_lat_weather, target_lon_weather
            )
        )

with st.spinner("Fetching live stadium weather & scoreboard..."):
    weather_res, live_game_res = fetch_live_matchup_feeds(
        target_lat_weather,
        target_lon_weather,
        dest_roof,
        selected_abbr,
        selected_week,
    )
weather_available = weather_res.is_ok and weather_res.data is not None
live_weather = weather_res.data if weather_available else None
live_data = live_game_res.data if live_game_res.is_ok else None
if not weather_available and st.session_state.get("apply_live_weather", False):
    st.session_state.apply_live_weather = False
weather_affects_matchup = any(
    term in str(away_usual_roof) for term in ["Dome", "Retractable"]
) and "Open" in str(dest_roof)

to_display = f"{safe_int(team_df_row.get('TO', 0), 0):+d}"
off_rank = f"#{safe_int(team_df_row.get('Off', 1), 1)}"
def_rank = f"#{safe_int(team_df_row.get('Def', 1), 1)}"

sos_val = team_df_row.get("SOS", ".500")
sos_display = "N/A" if pd.isna(sos_val) or str(sos_val).lower() == "nan" else str(sos_val)
rating_val = team_df_row.get("Rating")
rating_display = f"{float(rating_val):.1f}" if pd.notna(rating_val) else "N/A"

st.sidebar.markdown(f"### {st.session_state.selected_team} Profile")
st.sidebar.caption("TEAM VITALS")
vit_col1, vit_col2 = st.sidebar.columns(2)
vit_col1.metric("Offensive Rank", off_rank)
vit_col2.metric("Defensive Rank", def_rank)
vit_col3, vit_col4 = st.sidebar.columns(2)
vit_col3.metric("Turnover Margin", to_display)
vit_col4.metric("Strength of Sched", sos_display)
st.sidebar.metric("Elo Rating", rating_display)

st.sidebar.markdown("---")
ctrl_head_col, ctrl_reset_col = st.sidebar.columns([2, 1])
ctrl_head_col.markdown("**Manual Forecast Controls**")
ctrl_reset_col.button("Reset", on_click=reset_forecast_controls, width="stretch")

inj_val = st.sidebar.slider(
    "Injury Attrition (0-10 severity)",
    min_value=0,
    max_value=10,
    key="inj_slider",
    help="0 = healthy roster, 10 = severe starter attrition. Reduces adjusted playoff odds by 2.2% per point and shifts matchup win odds.",
)

apply_live_weather = st.sidebar.checkbox(
    "Inject live weather penalty into odds",
    key="apply_live_weather",
    disabled=not weather_available,
    help=(
        "Unavailable while live stadium weather cannot be fetched."
        if not weather_available
        else "Replaces manual Weather Severity with the live Open-Meteo stadium weather penalty."
    ),
)
live_weather_override, _ = resolve_live_weather_state(
    apply_live_weather,
    weather_available,
    live_weather,
    0,
)
wea_val = st.sidebar.slider(
    "Weather Severity (0-10 scale)",
    min_value=0,
    max_value=10,
    key="wea_slider",
    disabled=live_weather_override,
    help="0 = calm conditions, 10 = severe weather. Reduces adjusted playoff odds by 1.0% per point and impacts matchup win odds when an indoor/dome away team plays outdoors.",
)
if live_weather_override and live_weather is not None:
    st.sidebar.caption(
        f"🌤️ Overridden by live stadium weather ({live_weather['condition']}, penalty {live_weather['penalty']:.1f}/10)."
    )
elif has_matchup and not weather_affects_matchup:
    st.sidebar.caption(
        "Info: Weather Severity does not affect matchup win odds for non-dome-to-outdoor games (still adjusts playoff odds)."
    )

trv_val = st.sidebar.slider(
    "Travel Fatigue Multiplier (0-10 scale)",
    min_value=0,
    max_value=10,
    key="trv_slider",
    help="0 = baseline travel impact, 10 = maximum fatigue weight. Reduces adjusted playoff odds by 1.2% per point and scales flight-distance fatigue on matchup win odds.",
)
if has_matchup:
    if travel_distance_miles > 0:
        st.sidebar.caption(f"✈️ Applies to {travel_distance_miles:,.1f} mi flight.")
    elif actual_away_flight > 0:
        st.sidebar.caption(
            f"✈️ Applies to opponent's {actual_away_flight:,.1f} mi flight and playoff odds."
        )
    else:
        st.sidebar.caption("🏠 No travel distance for this matchup (still adjusts playoff odds).")

live_weather_override, active_wea_val = resolve_live_weather_state(
    apply_live_weather,
    weather_available,
    live_weather,
    wea_val,
)


def calculate_adjusted_playoff(row, current_abbr, inj, wea, trv):
    try:
        base = float(row.get("BasePlayoff", 50.0))
        if math.isnan(base):
            base = 50.0
    except (TypeError, ValueError):
        base = 50.0
    if row["abbr"] == current_abbr:
        return round(max(1.0, min(99.0, base - ((inj * 2.2) + (wea * 1.0) + (trv * 1.2)))), 1)
    return base


df_teams["adjusted_playoff"] = df_teams.apply(
    lambda row: calculate_adjusted_playoff(row, selected_abbr, inj_val, active_wea_val, trv_val),
    axis=1,
)
current_adjusted_score = df_teams.loc[
    df_teams["abbr"] == selected_abbr, "adjusted_playoff"
].to_numpy()[0]
with st.sidebar.container(border=True):
    st.metric("🎯 Adjusted Playoff Odds", f"{current_adjusted_score}%")
st.sidebar.download_button(
    label="⬇️ Export Adjusted Rankings (CSV)",
    data=build_adjusted_rankings_csv(df_teams),
    file_name=f"nfl_adjusted_rankings_w{selected_week}.csv",
    mime="text/csv",
    width="stretch",
    key="download_adjusted_rankings_csv",
)

matchup_ctx = _compute_matchup_context(
    has_matchup=has_matchup,
    selected_week=selected_week,
    selected_abbr=selected_abbr,
    selected_team=st.session_state.selected_team,
    home_abbr=home_abbr,
    away_abbr=away_abbr,
    is_home=is_home,
    opp_name=opp_name,
    loc=loc,
    venue_name=venue_name,
    dest_surface=dest_surface,
    dest_roof=dest_roof,
    travel_distance_miles=travel_distance_miles,
    actual_away_flight=actual_away_flight,
    hfa_points=hfa_points,
    away_team_name=away_team_name,
    away_usual_surface=away_usual_surface,
    away_usual_roof=away_usual_roof,
    team_dict=team_dict,
    official_schedule=official_schedule,
    inj_val=inj_val,
    wea_val=wea_val,
    trv_val=trv_val,
    apply_live_weather=apply_live_weather,
    weather_available=weather_available,
    live_weather=live_weather,
    weather_affects_matchup=weather_affects_matchup,
    default_win_prob=win_prob,
)
win_prob = matchup_ctx["win_prob"]

st.sidebar.download_button(
    label="⬇️ Export What-If Scenario (JSON)",
    data=build_scenario_json(
        team=st.session_state.selected_team,
        team_abbr=selected_abbr,
        week=selected_week,
        opponent=opp_name,
        opponent_abbr=opp_abbr,
        inj_val=inj_val,
        wea_val=wea_val,
        trv_val=trv_val,
        apply_live_weather=bool(apply_live_weather and weather_available),
        active_weather_penalty=active_wea_val,
        adjusted_playoff_odds=current_adjusted_score,
        adjusted_matchup_win_prob=matchup_ctx["win_prob"],
        weather_available=weather_available,
    ),
    file_name=f"nfl_scenario_{selected_abbr}_w{selected_week}.json",
    mime="application/json",
    width="stretch",
    key="download_what_if_scenario_json",
)

# =====================================================================
# MATCHUP CONTEXT & FORECAST CALCULATION
# WEEKLY SLATE & SPREAD EDGE BOARD
# =====================================================================
st.markdown("---")
render_section_heading("Weekly Slate & Spread Edge Board", level=2)

_predictions_path = "weekly_predictions.csv"
_predictions_mtime = (
    os.stat(_predictions_path).st_mtime_ns if os.path.exists(_predictions_path) else 0
)
full_slate_df = load_cached_weekly_slate(
    _predictions_path,
    _predictions_mtime,
    official_schedule,
    CURRENT_YEAR,
)
season_ats_graded_df = load_cached_ats_audit(
    _predictions_path,
    _predictions_mtime,
    official_schedule,
    CURRENT_YEAR,
)
season_actionable_ats = summarize_ats_performance(season_ats_graded_df, min_edge=2.0)
season_ats_badge = format_slate_ats_badge(season_actionable_ats)

if not full_slate_df.empty:
    available_slate_weeks = list(range(1, 19))
    if st.session_state.get("slate_week") not in available_slate_weeks:
        st.session_state.slate_week = (
            DEFAULT_WEEK if DEFAULT_WEEK in available_slate_weeks else available_slate_weeks[0]
        )

    f_col1, f_col2, f_col3, f_col4 = st.columns([1.15, 1.3, 1.45, 1.5], vertical_alignment="bottom")
    with f_col1:
        active_slate_week = st.selectbox(
            "Week",
            available_slate_weeks,
            key="slate_week",
            format_func=lambda w: f"Week {w}",
            on_change=on_slate_week_change,
        )
    with f_col2:
        min_edge_choice = st.selectbox(
            "Min Edge",
            MIN_EDGE_OPTIONS,
            index=0,
            key="slate_min_edge",
        )
    with f_col3:
        hide_unpublished = st.checkbox(
            "Hide unpublished lines",
            value=False,
            key="slate_hide_unpublished",
        )
    with f_col4:
        team_search = st.text_input(
            "Filter by team",
            placeholder="Filter by team...",
            label_visibility="visible",
            key="slate_team_search",
        )

    active_theme = detect_streamlit_theme()
    summary_theme = detect_streamlit_theme(default="auto")

    filtered_slate = filter_weekly_slate(
        full_slate_df,
        week=active_slate_week,
        min_edge_label=min_edge_choice,
        hide_unpublished=hide_unpublished,
        team_query=team_search,
        team_name_map=abbr_to_team_name,
    )
    summary = compute_slate_summary(filtered_slate)

    summary_col, export_col = st.columns([3.5, 1.3], vertical_alignment="center")
    with summary_col:
        st.markdown(
            build_slate_summary_html(
                total_games=summary["total_games"],
                published_lines=summary["published_lines"],
                actionable_edges=summary["actionable_edges"],
                theme=summary_theme,
                ats_badge=season_ats_badge,
            ),
            unsafe_allow_html=True,
        )
    with export_col:
        st.download_button(
            label="⬇️ Export Slate (CSV)",
            data=build_weekly_slate_csv(filtered_slate),
            file_name=f"nfl_weekly_slate_w{active_slate_week}.csv",
            mime="text/csv",
            disabled=filtered_slate.empty,
            width="stretch",
            key="download_weekly_slate_csv",
        )

    if filtered_slate.empty:
        st.info(
            "No games match the current filters for this week. Adjust the edge threshold, toggle unpublished lines, or clear the team search."
        )
    else:
        display_df = filtered_slate[DISPLAY_COLUMNS].copy()
        has_missing_edges = display_df["Spread Edge (pts)"].isna().any()

        def _highlight_actionable_edge(val):
            return style_slate_edge_cell(val, theme=active_theme)

        formatters = {
            "Home Win %": lambda v: f"{v:.1f}%",
            "Away Win %": lambda v: f"{v:.1f}%",
        }
        if has_missing_edges:
            display_df["Spread Edge (pts)"] = display_df["Spread Edge (pts)"].apply(
                lambda v: f"{v:.1f} pts" if pd.notna(v) else "N/A"
            )
        else:
            formatters["Spread Edge (pts)"] = lambda v: f"{v:.1f} pts"

        styled_slate = display_df.style.format(formatters, na_rep="N/A").map(
            _highlight_actionable_edge, subset=["Spread Edge (pts)"]
        )

        slate_column_config = {
            "Matchup": st.column_config.TextColumn("Matchup", width="small"),
            "Market Spread": st.column_config.TextColumn("Market Spread", width="small"),
            "Model Spread": st.column_config.TextColumn("Model Spread", width="small"),
            "Spread Edge (pts)": st.column_config.Column("Spread Edge (pts)", width=130),
            "Recommended Side": st.column_config.TextColumn("Recommended Side", width=120),
            "Home Win %": st.column_config.Column("Home Win %", width=95),
            "Away Win %": st.column_config.Column("Away Win %", width=95),
            "Line Status": st.column_config.TextColumn("Line Status", width=105),
        }

        table_height = min(600, 38 + len(display_df) * 35)
        slate_event = st.dataframe(
            styled_slate,
            width="stretch",
            hide_index=True,
            height=table_height,
            column_config=slate_column_config,
            on_select="rerun",
            selection_mode="single-row",
            key=f"weekly_slate_table_w{active_slate_week}",
        )
        st.caption(
            "Click any matchup row to sync the sidebar profile, weather, and spread breakdown."
        )

        selected_rows = slate_event.selection.rows if slate_event and slate_event.selection else []
        if selected_rows:
            sel_idx = selected_rows[0]
            if 0 <= sel_idx < len(filtered_slate):
                sel_row = filtered_slate.iloc[sel_idx]
                target_abbr = str(sel_row["select_team_abbr"])
                target_team = abbr_to_team_name.get(target_abbr)
                target_week = int(sel_row["week"])
                selection_token = (str(sel_row["game_id"]), target_team, target_week)
                if (
                    target_team
                    and st.session_state.get("_last_handled_slate_selection") != selection_token
                ):
                    st.session_state._last_handled_slate_selection = selection_token
                    st.session_state._pending_slate_selection = (target_team, target_week)
                    st.rerun()
        else:
            st.session_state._last_handled_slate_selection = None
else:
    st.info("`weekly_predictions.csv` was not found or has no predictions for the current season.")

# =====================================================================
# TOP-LEVEL TABBED NAVIGATION
# =====================================================================
st.markdown("---")
tab_labels = ["Matchup Map", "Power Rankings", "Model Performance", "Fantasy Manager"]

_CREDENTIAL_QUERY_PARAMS = frozenset({"key", "api_key", "apikey", "access_token", "token"})


def _get_configured_tile_proxy_url():
    env_url = os.getenv("TILE_PROXY_URL", "").strip()
    if env_url:
        return env_url
    try:
        secret_url = st.secrets.get("TILE_PROXY_URL", "")
        if isinstance(secret_url, str) and secret_url.strip():
            return secret_url.strip()
    except (KeyError, TypeError, AttributeError, FileNotFoundError, RuntimeError):
        return ""
    return ""


def resolve_map_tiles(tile_proxy_url=None):
    candidate = (
        _get_configured_tile_proxy_url() if tile_proxy_url is None else str(tile_proxy_url).strip()
    )
    if candidate:
        parsed = urllib.parse.urlparse(candidate)
        query_params = {
            k.lower() for k in urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        }
        if (
            parsed.scheme == "https"
            and parsed.netloc
            and parsed.username is None
            and parsed.password is None
            and not (query_params & _CREDENTIAL_QUERY_PARAMS)
        ):
            return candidate, "CARTO"

    return "CartoDB positron", None


if st.session_state.get("active_view") not in tab_labels:
    st.session_state.active_view = "Matchup Map"

st.session_state.active_view = render_labeled_segmented_control(
    "Active View",
    options=tab_labels,
    current_value=st.session_state.active_view,
    key="active_view_selector",
)

active_view = st.session_state.active_view


@st.cache_resource(max_entries=32, show_spinner=False)
def build_nfl_map(
    team_markers_tuple,
    active_team=None,
    opponent_team=None,
    matchup_loc="Home",
    is_intl=False,
    dest_lat=None,
    dest_lon=None,
    dest_venue=None,
    travel_miles=0.0,
    week_num=1,
    tile_proxy_url=None,
):
    tiles, attr = resolve_map_tiles(tile_proxy_url)
    map_kwargs = {
        "location": [39.8283, -98.5795],
        "zoom_start": 4,
        "tiles": tiles,
    }
    if attr is not None:
        map_kwargs["attr"] = attr
    m = folium.Map(**map_kwargs)
    active_coords = None
    for marker_item in team_markers_tuple:
        if len(marker_item) >= 12:
            (
                team,
                lat,
                lon,
                logo_url,
                off_r,
                def_r,
                to_m,
                sos,
                base_p,
                adj_p,
                stadium,
                rating,
            ) = marker_item[:12]
        else:
            (
                team,
                lat,
                lon,
                logo_url,
                off_r,
                def_r,
                to_m,
                sos,
                base_p,
                adj_p,
                stadium,
            ) = marker_item
            rating = None
        is_selected = team == active_team
        is_opponent = not is_intl and opponent_team is not None and team == opponent_team

        if is_selected:
            active_coords = (lat, lon)
            folium.CircleMarker(
                location=[lat, lon],
                radius=24,
                color="#bb0027",
                weight=3,
                fill=True,
                fill_color="#bb0027",
                fill_opacity=0.22,
                interactive=False,
            ).add_to(m)
        elif is_opponent:
            folium.CircleMarker(
                location=[lat, lon],
                radius=22,
                color="#0f294a",
                weight=3,
                fill=True,
                fill_color="#0f294a",
                fill_opacity=0.20,
                interactive=False,
            ).add_to(m)

        icon_size = (38, 38) if is_selected else (32, 32)
        team_safe = html_escape(str(team))
        to_safe = html_escape(str(to_m))
        sos_safe = html_escape(str(sos))
        stadium_safe = html_escape(str(stadium))
        rating_li = (
            f"<li><strong>Elo Rating:</strong> {html_escape(f'{float(rating):.1f}')}</li>"
            if rating is not None
            else ""
        )
        if is_selected:
            badge_label = html_escape("INTL" if is_intl else str(matchup_loc).upper())
            popup_html = (
                f'<div style="font-family: Inter, sans-serif; font-size: 13px; line-height: 1.35; min-width: 200px;">'
                f'<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">'
                f'<h3 style="margin: 0; font-size: 14px;">{team_safe}</h3>'
                f'<span style="background: #ffdad8; color: #bb0027; font-size: 10px; font-weight: 700; padding: 1px 6px; border-radius: 4px;">{badge_label}</span>'
                f"</div>"
                f'<ul style="margin: 0; padding-left: 16px;">'
                f"{rating_li}"
                f"<li><strong>Offense:</strong> #{off_r}</li>"
                f"<li><strong>Defense:</strong> #{def_r}</li>"
                f"<li><strong>Turnover Margin:</strong> {to_safe}</li>"
                f"<li><strong>SOS:</strong> {sos_safe}</li>"
                f'<li><strong>Adjusted Playoff:</strong> <span style="color: #bb0027; font-weight: 700;">{adj_p}%</span> <span style="color: #44474e;">(Base {base_p}%)</span></li>'
                f"<li><strong>Stadium:</strong> {stadium_safe}</li>"
                f"</ul>"
                f"</div>"
            )
        else:
            popup_html = (
                f'<div style="font-family: sans-serif; font-size: 13px; line-height: 1.35;">'
                f'<h3 style="margin: 0 0 6px 0; font-size: 14px;">{team_safe}</h3>'
                f'<ul style="margin: 0; padding-left: 16px;">'
                f"{rating_li}"
                f"<li><strong>Offense:</strong> #{off_r}</li>"
                f"<li><strong>Defense:</strong> #{def_r}</li>"
                f"<li><strong>Turnover Margin:</strong> {to_safe}</li>"
                f"<li><strong>SOS:</strong> {sos_safe}</li>"
                f"<li><strong>Base Playoff:</strong> {base_p}%</li>"
                f"<li><strong>Stadium:</strong> {stadium_safe}</li>"
                f"</ul>"
                f"</div>"
            )
        create_accessible_team_marker(
            location=[lat, lon],
            logo_url=logo_url,
            team=team,
            stadium=stadium,
            off_rank=off_r,
            def_rank=def_r,
            to_margin=to_m,
            sos=sos,
            base_playoff=base_p,
            icon_size=icon_size,
            popup_max_width=260,
            popup_html=popup_html,
        ).add_to(m)

    if is_intl and dest_lat is not None and dest_lon is not None:
        folium.CircleMarker(
            location=[dest_lat, dest_lon],
            radius=20,
            color="#0f294a",
            weight=3,
            fill=True,
            fill_color="#0f294a",
            fill_opacity=0.24,
            interactive=False,
        ).add_to(m)
        intl_label = dest_venue or "International Venue"
        intl_label_safe = html_escape(str(intl_label))
        active_safe = html_escape(str(active_team))
        opp_safe = html_escape(str(opponent_team or "Opponent"))
        intl_popup = (
            f'<div style="font-family: sans-serif; font-size: 13px; line-height: 1.35;">'
            f'<h3 style="margin: 0 0 6px 0; font-size: 14px;">{intl_label_safe}</h3>'
            f'<ul style="margin: 0; padding-left: 16px;">'
            f"<li><strong>Event:</strong> Week {week_num} International Matchup</li>"
            f"<li><strong>Matchup:</strong> {active_safe} vs {opp_safe}</li>"
            f"<li><strong>Flight:</strong> {travel_miles:,.1f} mi</li>"
            f"</ul>"
            f"</div>"
        )
        folium.Marker(
            location=[dest_lat, dest_lon],
            icon=folium.Icon(color="darkblue", icon="plane", prefix="fa"),
            tooltip=f"{intl_label} (International Venue)",
            popup=folium.Popup(intl_popup, max_width=260),
            alt=f"{intl_label} - Week {week_num} International Venue ({active_team} vs {opponent_team or 'Opponent'})",
        ).add_to(m)

    if (
        active_coords is not None
        and dest_lat is not None
        and dest_lon is not None
        and travel_miles > 0
    ):
        arc_points = build_travel_arc_points(active_coords[0], active_coords[1], dest_lat, dest_lon)
        folium.PolyLine(
            locations=arc_points,
            color="#0f294a",
            weight=3,
            opacity=0.85,
            dash_array="8, 6",
            tooltip=f"Week {week_num} Travel: {travel_miles:,.1f} mi",
        ).add_to(m)
        mid_pt = arc_points[len(arc_points) // 2]
        label_html = (
            f"<div style='background:#ffffff;border:1px solid #c4c6cf;border-radius:4px;"
            f"padding:2px 6px;font-size:11px;font-weight:600;color:#0f294a;"
            f"white-space:nowrap;box-shadow:0 1px 2px rgba(0,0,0,0.12);'>"
            f"{travel_miles:,.0f} mi</div>"
        )
        folium.Marker(
            location=mid_pt,
            icon=folium.DivIcon(icon_size=(76, 22), icon_anchor=(38, 11), html=label_html),
            interactive=False,
        ).add_to(m)

    return add_map_a11y_attributes(m, title=DEFAULT_MAP_ACCESSIBLE_TITLE)


# =====================================================================
# VIEW 1: MATCHUP MAP (HERO MAP + WIDE-COLUMN MATCHUP BREAKDOWN)
# =====================================================================
if active_view == "Matchup Map":
    _render_map_header_and_legend(
        selected_week=selected_week,
        has_matchup=has_matchup,
        travel_distance_miles=travel_distance_miles,
    )

    marker_signature = tuple(
        (
            row["team"],
            float(row["lat"]),
            float(row["lon"]),
            row["logo_url"],
            safe_int(row.get("Off", 16), 16),
            safe_int(row.get("Def", 16), 16),
            f"{safe_int(row.get('TO', 0), 0):+d}",
            "N/A" if pd.isna(row.get("SOS")) else str(row.get("SOS")),
            round(float(row["BasePlayoff"]), 1) if pd.notna(row.get("BasePlayoff")) else 50.0,
            round(float(row["adjusted_playoff"]), 1)
            if pd.notna(row.get("adjusted_playoff"))
            else 50.0,
            str(row.get("stadium", "")),
            round(float(row["Rating"]), 1) if pd.notna(row.get("Rating")) else 1500.0,
        )
        for _, row in df_teams.iterrows()
    )

    m = build_nfl_map(
        marker_signature,
        active_team=st.session_state.selected_team,
        opponent_team=opp_name if has_matchup else None,
        matchup_loc=loc,
        is_intl=is_international,
        dest_lat=target_lat_weather if has_matchup else None,
        dest_lon=target_lon_weather if has_matchup else None,
        dest_venue=venue_name if has_matchup else None,
        travel_miles=travel_distance_miles if has_matchup else 0.0,
        week_num=selected_week,
        tile_proxy_url=_get_configured_tile_proxy_url(),
    )

    folium_kwargs = {
        "height": 420,
        "key": "fully_loaded_map",
        "returned_objects": ["last_object_clicked_tooltip", "last_object_clicked"],
    }
    if "use_container_width" in inspect.signature(st_folium).parameters:
        folium_kwargs["use_container_width"] = True
    else:
        folium_kwargs["width"] = 700

    map_data = render_accessible_map(m, folium_kwargs, title=DEFAULT_MAP_ACCESSIBLE_TITLE)

    if isinstance(map_data, dict):
        clicked_tooltip = map_data.get("last_object_clicked_tooltip")
        clicked_obj = map_data.get("last_object_clicked")
        clicked_lat = (
            round(float(clicked_obj["lat"]), 5)
            if isinstance(clicked_obj, dict) and clicked_obj.get("lat") is not None
            else None
        )
        clicked_lng = (
            round(float(clicked_obj["lng"]), 5)
            if isinstance(clicked_obj, dict) and clicked_obj.get("lng") is not None
            else None
        )
        click_signature = (clicked_tooltip, clicked_lat, clicked_lng)

        if click_signature != (None, None, None) and click_signature != st.session_state.get(
            "last_map_click_signature"
        ):
            st.session_state["last_map_click_signature"] = click_signature
            clicked_team = resolve_clicked_team(map_data, df_teams)
            if queue_map_team_selection(st.session_state, clicked_team):
                st.rerun()

    # Row 1: Schedule, Travel & Weather | Market Discrepancy & Spread Edge
    col_sched, col_edge = st.columns(2)

    with col_sched:
        with st.container(border=True):
            sched_h1, sched_h2 = st.columns([3, 1])
            sched_h1.markdown("### 🏈 Schedule, Travel & Weather")
            sched_h2.caption(f"Week {selected_week}")

            if matchup_ctx["has_game"]:
                sc1, sc2 = st.columns(2)
                sc1.markdown(f"**Opponent**  \n{matchup_ctx['opp_name']} ({matchup_ctx['loc']})")
                sc2.markdown(f"**Venue**  \n{matchup_ctx['venue_name']}")

                sc3, sc4 = st.columns(2)
                sc3.markdown(f"**Field Surface**  \n{matchup_ctx['dest_surface']}")
                travel_display = (
                    f"{matchup_ctx['travel_distance_miles']:,.1f} miles"
                    if matchup_ctx["travel_distance_miles"] > 0
                    else "🏠 No Travel Required"
                )
                sc4.markdown(f"**Flight Distance**  \n{travel_display}")

                lw = matchup_ctx["live_weather"]
                if weather_available and lw is not None:
                    st.markdown(
                        f"**🌤️ Live Stadium Weather:** `{lw['temp']}°F | {lw['wind']} mph wind | {lw['condition']}`"
                    )
                else:
                    st.warning(
                        f"🌤️ **Live Stadium Weather Unavailable ({weather_res.source}):** {weather_res.error_message}"
                    )

                if matchup_ctx["away_usual_surface"] != matchup_ctx[
                    "dest_surface"
                ] and "Unknown" not in [
                    matchup_ctx["away_usual_surface"],
                    matchup_ctx["dest_surface"],
                ]:
                    st.caption(
                        f"⚠️ **Surface Change:** The {matchup_ctx['away_team_name']} normally play on {matchup_ctx['away_usual_surface']}, but this game is on {matchup_ctx['dest_surface']}."
                    )
                if matchup_ctx["weather_affects_matchup"]:
                    st.caption(
                        f"❄️ **Weather Exposure:** The {matchup_ctx['away_team_name']} are an indoor/dome team traveling outdoors."
                    )
                else:
                    st.caption(
                        "Info: **Weather Odds Scope:** Weather penalty has zero effect on matchup win odds unless an indoor/dome away team plays outdoors."
                    )

                if matchup_ctx["used_ml"]:
                    st.caption("🤖 *Baseline odds: Machine Learning Pipeline*")
                else:
                    st.caption("🧮 *Baseline odds: Elo Zero-Sum Engine*")

                st.markdown("---")
                st.metric(
                    label="Adjusted Matchup Win Likelihood", value=f"{matchup_ctx['win_prob']}%"
                )
                render_labeled_progress(
                    safe_progress_val(matchup_ctx["win_prob"]),
                    text=f"Adjusted matchup win likelihood: {matchup_ctx['win_prob']}%",
                )
            else:
                if schedule_result.is_empty:
                    st.info(
                        f"No regular-season schedule games found for {CURRENT_YEAR}. Use the top sidebar Week selector to inspect Game Tracker and Fantasy projections."
                    )
                else:
                    st.warning(
                        f"⚠️ **{schedule_result.source} Unavailable:** {schedule_result.error_message} Use the top sidebar Week selector to inspect Game Tracker and Fantasy projections."
                    )

    with col_edge:
        with st.container(border=True):
            st.markdown("### 💰 Market Discrepancy & Spread Edge")
            edge = matchup_ctx["spread_edge"]
            if edge is not None:
                _render_spread_edge_section(
                    edge,
                    st.session_state.selected_team,
                    delta_team_label=selected_abbr,
                    column_layout=[1, 1, 1.35],
                    chart_height=180,
                )
            else:
                st.info(
                    f"Market spread discrepancy data is unavailable for {st.session_state.selected_team} in Week {selected_week}."
                )

    # Row 2: Live Week Game Tracker | Stadium & Facility Profile
    col_tracker, col_stadium = st.columns(2)

    with col_tracker:
        with st.container(border=True):
            st.markdown(f"### 📡 Week {selected_week} Game Tracker")
            tab_live_res = live_game_res
            tab_live_data = live_data
            if tab_live_data and tab_live_data["status"] == "in":
                st.markdown(f"**{tab_live_data['away_abbr']} @ {tab_live_data['home_abbr']}**")
                st.markdown(
                    f"Live Score: `{tab_live_data['away_score']} - {tab_live_data['home_score']}`"
                )
                st.caption(f"Clock: {tab_live_data['clock']}")
                current_wp = (
                    tab_live_data["wp"]
                    if tab_live_data["wp"] is not None
                    else matchup_ctx["win_prob"]
                )
                st.metric(label="In-Game Live Win Probability", value=f"{current_wp}%")
                render_labeled_progress(
                    safe_progress_val(current_wp),
                    text=f"In-game win probability: {current_wp}%",
                )
                if tab_live_data.get("possession"):
                    st.caption(f"Last Play: {tab_live_data['possession']}")
            elif tab_live_data and tab_live_data["status"] == "post":
                st.markdown(f"**{tab_live_data['away_abbr']} @ {tab_live_data['home_abbr']}**")
                st.markdown(
                    f"Final Score: `{tab_live_data['away_score']} - {tab_live_data['home_score']}`"
                )
                st.success("Game Final.")
            else:
                if tab_live_res.is_error:
                    st.warning(
                        f"⚠️ **Live Scoreboard Unavailable ({tab_live_res.source}):** {tab_live_res.error_message}"
                    )
                else:
                    st.info(f"⏳ **Upcoming Matchup:** vs. {opp_name}")
                st.metric(
                    label="Projected Pre-Game Win Likelihood", value=f"{matchup_ctx['win_prob']}%"
                )
                render_labeled_progress(
                    safe_progress_val(matchup_ctx["win_prob"]),
                    text=f"Projected pre-game win likelihood: {matchup_ctx['win_prob']}%",
                )

    with col_stadium:
        with st.container(border=True):
            st.markdown(f"### 🏟️ {st.session_state.selected_team} Stadium Profile")
            st_c1, st_c2 = st.columns(2)
            st_c1.markdown(f"**Venue**  \n`{team_df_row.get('stadium', 'N/A')}`")
            st_c2.markdown(f"**Field Surface**  \n`{team_df_row.get('surface', 'N/A')}`")
            st_c3, st_c4 = st.columns(2)
            st_c3.markdown(f"**Roof Type**  \n`{team_df_row.get('roof', 'N/A')}`")
            st_c4.markdown(
                f"**Capacity**  \n`{safe_int(team_df_row.get('capacity', 0), 0):,} seats`"
            )
            st.link_button("🎟️ Get Tickets", team_df_row["ticket_link"])

    # Row 3: Live Team Vitals & News (on-demand loading)
    with st.container(border=True):
        if "team_news_requested" not in st.session_state:
            st.session_state.team_news_requested = set()
        news_key = f"{selected_abbr}_{CURRENT_YEAR}"

        def _request_team_news(target_key=news_key):
            if target_key in st.session_state.team_news_requested:
                load_league_injuries.clear()
                load_team_headlines.clear()
            st.session_state.team_news_requested.add(target_key)

        already_loaded = news_key in st.session_state.team_news_requested
        btn_label = (
            "🔄 Refresh Team News & Injuries" if already_loaded else "📥 Load Team News & Injuries"
        )

        news_head_col, news_btn_col = st.columns([3, 1], vertical_alignment="center")
        news_head_col.markdown(f"### 📰 {st.session_state.selected_team} Live Team Vitals & News")
        news_btn_col.button(
            btn_label,
            key=f"tab_load_news_btn_{selected_abbr}",
            width="stretch",
            on_click=_request_team_news,
        )

        if already_loaded:
            with st.spinner(
                f"Loading injuries & headlines for {st.session_state.selected_team}..."
            ):
                news_dict = load_team_news(selected_abbr, CURRENT_YEAR)
            tab_inj_res = news_dict["injuries"]
            tab_news_res = news_dict["news"]
            col_inj, col_news = st.columns(2)
            with col_inj:
                st.markdown("**🏥 Injuries**")
                if tab_inj_res.is_error:
                    st.warning(f"⚠️ {tab_inj_res.source} unavailable: {tab_inj_res.error_message}")
                elif tab_inj_res.is_empty or not tab_inj_res.data:
                    st.info("No active impact injuries reported for the latest available week.")
                else:
                    with st.container(height=220):
                        for item in tab_inj_res.data:
                            st.markdown(f"- {item}")
            with col_news:
                st.markdown("**📰 Headlines**")
                if tab_news_res.is_error:
                    st.warning(f"⚠️ {tab_news_res.source} unavailable: {tab_news_res.error_message}")
                elif tab_news_res.is_empty or not tab_news_res.data:
                    st.info("No breaking team headlines right now.")
                else:
                    with st.container(height=220):
                        for item in tab_news_res.data:
                            st.markdown(f"- {item}")
        else:
            st.caption(
                "Click **Load Team News & Injuries** to fetch live injury reports and headlines on demand."
            )

# =====================================================================
# VIEW 2: POWER RANKINGS (32-TEAM ELO LEADERBOARD + EPA TIERS CHART)
# =====================================================================
elif active_view == "Power Rankings":
    league_rankings_df = prepare_power_rankings_df(df_teams)

    pr_col_conf, pr_col_div, pr_col_search, pr_col_export = st.columns(
        [1, 1.3, 1.6, 1.4], vertical_alignment="bottom"
    )
    selected_conf = pr_col_conf.selectbox(
        "Conference",
        options=list(CONFERENCE_OPTIONS),
        key="pr_conf_filter",
    )
    division_options = get_division_options(selected_conf)
    if st.session_state.get("pr_div_filter") not in division_options:
        st.session_state["pr_div_filter"] = ALL_DIVISIONS_LABEL
    selected_div = pr_col_div.selectbox(
        "Division",
        options=division_options,
        key="pr_div_filter",
    )
    team_search_query = pr_col_search.text_input(
        "Filter by team",
        placeholder="Filter by team...",
        key="pr_team_search",
    )

    filtered_rankings_df = filter_power_rankings(
        league_rankings_df,
        conference=selected_conf,
        division=selected_div,
        query=team_search_query,
    )

    pr_col_export.download_button(
        label="📥 Export Power Rankings (CSV)",
        data=build_adjusted_rankings_csv(filtered_rankings_df),
        file_name=f"nfl_power_rankings_w{selected_week}.csv",
        mime="text/csv",
        width="stretch",
        key="download_power_rankings_csv",
    )

    render_section_heading("32-Team NFL Power Rankings", level=2)
    if filtered_rankings_df.empty:
        st.info(
            "No NFL teams match the current filters. Clear or adjust Conference, Division, or team search."
        )
    else:
        leaderboard_display_df = build_leaderboard_display_df(filtered_rankings_df)
        rankings_column_config = {
            "Rank": st.column_config.NumberColumn("Rank", format="#%d", width=62),
            "Team": st.column_config.TextColumn("Team", width=165),
            "Conference": st.column_config.TextColumn("Conf", width=60),
            "Division": st.column_config.TextColumn("Division", width=88),
            "Elo Rating": st.column_config.NumberColumn("Elo Rating", format="%.1f", width=86),
            "Offense Rank": st.column_config.NumberColumn("Off Rank", format="#%d", width=78),
            "Defense Rank": st.column_config.NumberColumn("Def Rank", format="#%d", width=78),
            "Turnover Margin": st.column_config.NumberColumn("TO Margin", format="%+d", width=84),
            "SOS": st.column_config.TextColumn("SOS", width=64),
            "Base Playoff %": st.column_config.NumberColumn(
                "Base Playoff %", format="%.1f%%", width=108
            ),
            "Adjusted Playoff %": st.column_config.NumberColumn(
                "Adj. Playoff %", format="%.1f%%", width=108
            ),
        }
        pr_table_height = min(640, 38 + len(leaderboard_display_df) * 35)
        rankings_event = st.dataframe(
            leaderboard_display_df,
            width="stretch",
            hide_index=True,
            height=pr_table_height,
            column_config=rankings_column_config,
            on_select="rerun",
            selection_mode="single-row",
            key="power_rankings_leaderboard",
        )
        st.caption(
            "Click any team row to update the active team in the sidebar and Matchup Map. "
            "Click any column header to sort."
        )

        selected_pr_rows = (
            rankings_event.selection.rows if rankings_event and rankings_event.selection else []
        )
        if selected_pr_rows:
            pr_sel_idx = selected_pr_rows[0]
            if 0 <= pr_sel_idx < len(filtered_rankings_df):
                chosen_team = str(filtered_rankings_df.iloc[pr_sel_idx]["team"])
                if queue_power_rankings_selection(
                    st.session_state,
                    chosen_team,
                    selection_token=(chosen_team, selected_conf, selected_div, team_search_query),
                ):
                    st.rerun()
        else:
            queue_power_rankings_selection(st.session_state, None)

        render_section_heading("Offensive vs. Defensive EPA Tiers", level=2)
        epa_spec, epa_table_df, epa_caption, epa_summary, _used_epa = build_epa_tiers_chart_spec(
            filtered_rankings_df,
            league_rankings_df,
            theme=detect_streamlit_theme(),
            selected_team=st.session_state.selected_team,
        )
        render_accessible_vega_lite_chart(
            None,
            epa_spec,
            title="Offensive vs. Defensive EPA Tiers",
            table_df=epa_table_df,
            summary=epa_summary,
            index_label="Team",
            caption=epa_caption,
            max_decimals=3,
            width="stretch",
        )

# =====================================================================
# VIEW 3: MODEL PERFORMANCE (ALGORITHMIC PERFORMANCE + CALIBRATION AUDIT)
# =====================================================================
elif active_view == "Model Performance":
    _render_algorithmic_performance_section()

    st.markdown("---")
    render_section_heading("🎯 Model Calibration & Accuracy Audit", level=2)

    ml_file = "weekly_predictions.csv"

    ml_mtime = _get_file_mtime_ns(ml_file)
    if ml_mtime is not None:
        try:
            audit_raw = deduplicate_predictions(load_weekly_predictions_csv(ml_file, ml_mtime))
            audit_raw["week"] = pd.to_numeric(audit_raw["week"], errors="coerce")

            # Compute staleness from weekly_predictions.csv BEFORE live schedule backfill
            max_completed_week = get_max_completed_week(audit_raw, CURRENT_YEAR)
            curr_yr_preds = audit_raw[
                (audit_raw["season"] == CURRENT_YEAR) & (audit_raw["week"].notna())
            ]
            max_pred_week = int(curr_yr_preds["week"].max()) if not curr_yr_preds.empty else 0

            # Cached ATS-graded predictions (includes live schedule result & line backfill)
            ats_graded_df = load_cached_ats_audit(
                ml_file, ml_mtime, official_schedule, CURRENT_YEAR
            )

            # Backfill live completed results from nflverse schedule up through current week
            if (
                not official_schedule.empty
                and "game_id" in official_schedule.columns
                and "game_id" in audit_raw.columns
            ):
                live_results = official_schedule[["game_id", "result"]].rename(
                    columns={"result": "live_result"}
                )
                audit_raw = audit_raw.merge(live_results, on="game_id", how="left")
                if "result" in audit_raw.columns:
                    audit_raw["result"] = audit_raw["result"].combine_first(
                        audit_raw["live_result"]
                    )
                else:
                    audit_raw["result"] = audit_raw["live_result"]
                audit_raw = audit_raw.drop(columns=["live_result"])

            # Alert if weekly_predictions.csv completed results lag DEFAULT_WEEK - 1
            if max_completed_week < DEFAULT_WEEK - 1:
                missing_start = max_completed_week + 1
                missing_end = DEFAULT_WEEK - 1
                missing_range = (
                    f"Week {missing_start}"
                    if missing_start == missing_end
                    else f"Weeks {missing_start}-{missing_end}"
                )
                st.warning(
                    f"⚠️ `weekly_predictions.csv` only contains completed game results through **Week {max_completed_week}** "
                    f"(current NFL week: **Week {DEFAULT_WEEK}**; missing completed results for **{missing_range}**). "
                    f"Run or update `update_model.py` in GitHub Actions to refresh the pipeline."
                )
            elif max_pred_week < DEFAULT_WEEK:
                st.warning(
                    f"⚠️ `weekly_predictions.csv` only contains model predictions through **Week {max_pred_week}** "
                    f"(current NFL week: **Week {DEFAULT_WEEK}**). Run or update `update_model.py` in GitHub Actions "
                    f"to generate Weeks {max_pred_week + 1}-{DEFAULT_WEEK}."
                )

            tab_team, tab_league, tab_brain = st.tabs(
                [
                    f"🔎 {st.session_state.selected_team} Audit",
                    "🌎 League-Wide Macro Audit",
                    "🧠 Inside the Algorithm (Live Weights)",
                ]
            )

            # --- TAB 1: TEAM SPECIFIC AUDIT ---
            with tab_team:
                t_games = ats_graded_df[
                    (
                        (ats_graded_df["home_team"] == selected_abbr)
                        | (ats_graded_df["away_team"] == selected_abbr)
                    )
                    & (ats_graded_df["result"].notna())
                    & (ats_graded_df["week"].notna())
                ].sort_values("week")

                if not t_games.empty:
                    audit_records = []
                    model_errors = []
                    directional_wins = []

                    for _, r in t_games.iterrows():
                        is_h = r["home_team"] == selected_abbr
                        actual_margin = float(r["result"] if is_h else -r["result"])
                        model_proj = float(r["model_margin"] if is_h else -r["model_margin"])

                        m_err = abs(actual_margin - model_proj)
                        model_errors.append(m_err)

                        if (
                            (actual_margin > 0 and model_proj > 0)
                            or (actual_margin < 0 and model_proj < 0)
                            or (actual_margin == 0 and round(model_proj) == 0)
                        ):
                            directional_wins.append(1)
                        else:
                            directional_wins.append(0)

                        vegas_proj = None
                        if pd.notna(r.get("home_market_margin")):
                            vegas_proj = float(
                                r["home_market_margin"] if is_h else -r["home_market_margin"]
                            )

                        abs_edge_val = r.get("abs_edge")
                        spread_edge_str = (
                            f"{float(abs_edge_val):.1f} pts" if pd.notna(abs_edge_val) else "N/A"
                        )
                        ats_pick_str = str(r.get("ats_pick_team", "N/A"))
                        ats_res_str = str(r.get("ats_result", "N/A"))

                        audit_records.append(
                            {
                                "Week": f"Wk {int(r['week']):02d}",
                                "Model Expectation": round(model_proj, 1),
                                "Actual Outcome": round(actual_margin, 1),
                                "Vegas Line (Reference)": round(vegas_proj, 1)
                                if vegas_proj is not None
                                else "N/A",
                                "Spread Edge": spread_edge_str,
                                "ATS Pick": ats_pick_str,
                                "ATS Result": ats_res_str,
                            }
                        )

                    audit_df = pd.DataFrame(audit_records).set_index("Week")
                    mean_model_err = sum(model_errors) / len(model_errors) if model_errors else 0
                    win_rate = (
                        (sum(directional_wins) / len(directional_wins)) * 100
                        if directional_wins
                        else 0
                    )
                    team_ats = summarize_team_ats(ats_graded_df, selected_abbr)

                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.metric("Games Audited", f"{len(model_errors)} Game(s)")
                    c2.metric(
                        "Mean Point Error",
                        f"±{mean_model_err:.1f} pts",
                        help="Average difference between your model's projected margin and actual reality.",
                    )
                    c3.metric(
                        "Straight-Up Win/Loss Accuracy",
                        f"{win_rate:.0f}%",
                        help="Percentage of games where the model picked the correct outright winner.",
                    )
                    c4.metric(
                        "ATS Record (W-L-P)",
                        str(team_ats["record"]) if int(team_ats["graded_games"]) > 0 else "N/A",
                        help="Against-the-spread record on completed games with published market lines (pushes and zero-edge games excluded from win %).",
                    )
                    team_ats_pct = team_ats["ats_win_pct"]
                    c5.metric(
                        "ATS Win Rate",
                        f"{float(team_ats_pct):.1f}%" if team_ats_pct is not None else "N/A",
                        delta=str(team_ats["sample_note"])
                        if int(team_ats["decided_games"]) > 0
                        else None,
                        delta_color="off",
                        help="Percentage of decided spread picks that covered (excludes pushes and zero-edge games).",
                    )

                    st.markdown("**Model Expectation vs. Actual Reality**")
                    render_accessible_chart(
                        "bar",
                        audit_df[["Model Expectation", "Actual Outcome"]],
                        title=f"{st.session_state.selected_team}: Model Expectation vs. Actual Outcome",
                        summary=(
                            f"{st.session_state.selected_team} across {len(model_errors)} completed game(s): "
                            f"mean point error ±{mean_model_err:.1f} pts, straight-up win/loss accuracy {win_rate:.0f}%, "
                            f"ATS record {team_ats['record']}."
                        ),
                        index_label="Week",
                        caption=build_audit_chart_caption(),
                        max_decimals=1,
                        color=get_audit_bar_palette(detect_streamlit_theme()),
                        stack=False,
                    )
                    st.markdown("**Raw Margin Ledger**")
                    st.dataframe(audit_df, width="stretch")
                else:
                    st.info(
                        f"Model audit data for the {st.session_state.selected_team} will populate here once completed game results are processed by the pipeline."
                    )

            # --- TAB 2: LEAGUE-WIDE MACRO AUDIT ---
            with tab_league:
                macro_games = audit_raw[
                    (audit_raw["result"].notna())
                    & (audit_raw["week"].notna())
                    & (audit_raw["season"] == CURRENT_YEAR)
                ].copy()
                if not macro_games.empty:
                    macro_games["abs_err"] = abs(
                        macro_games["result"] - macro_games["model_margin"]
                    )

                    def check_win(row):
                        if (
                            (row["result"] > 0 and row["model_margin"] > 0)
                            or (row["result"] < 0 and row["model_margin"] < 0)
                            or (row["result"] == 0 and round(row["model_margin"]) == 0)
                        ):
                            return 1
                        return 0

                    macro_games["correct"] = macro_games.apply(check_win, axis=1)

                    overall_mae = macro_games["abs_err"].mean()
                    overall_win = macro_games["correct"].mean() * 100.0
                    league_ats = summarize_ats_performance(ats_graded_df, min_edge=0.0)

                    c1, c2, c3 = st.columns(3)
                    c1.metric("League Games Audited", f"{len(macro_games)} Game(s)")
                    c2.metric("League-Wide Mean Error", f"±{overall_mae:.1f} pts")
                    c3.metric("League-Wide Win/Loss Accuracy", f"{overall_win:.1f}%")

                    st.markdown("---")
                    st.markdown("**Against-the-Spread (ATS) & Market Benchmark Audit**")
                    if int(league_ats["graded_games"]) > 0:
                        ats_c1, ats_c2, ats_c3, ats_c4 = st.columns(4)
                        ats_c1.metric(
                            "Overall ATS Record",
                            str(league_ats["record"]),
                            help="Wins-Losses-Pushes against the closing/published spread across completed games.",
                        )
                        league_win_pct = league_ats["ats_win_pct"]
                        ats_c2.metric(
                            "ATS Win Rate",
                            f"{float(league_win_pct):.1f}%"
                            if league_win_pct is not None
                            else "N/A",
                            delta=f"{float(league_win_pct) - 52.38:+.1f}% vs 52.4% breakeven"
                            if league_win_pct is not None
                            else None,
                            help="Excludes pushes and zero-edge games. 52.38% is breakeven at standard -110 odds.",
                        )
                        league_roi = league_ats["roi_pct"]
                        ats_c3.metric(
                            "Flat-Bet ROI (-110)",
                            f"{float(league_roi):+.1f}%" if league_roi is not None else "N/A",
                            delta=f"{float(league_ats['profit_units']):+.2f}u net"
                            if league_roi is not None
                            else None,
                            help="Return on investment risking 1 unit per decided spread pick at -110 odds.",
                        )
                        m_mae = league_ats["model_mae"]
                        mkt_mae = league_ats["market_mae"]
                        mae_delta = league_ats["mae_delta"]
                        ats_c4.metric(
                            "Model MAE vs. Market MAE",
                            f"{float(m_mae):.3f} vs {float(mkt_mae):.3f}"
                            if m_mae is not None and mkt_mae is not None
                            else "N/A",
                            delta=f"{float(mae_delta):+.3f} pts vs Vegas"
                            if mae_delta is not None
                            else None,
                            delta_color="inverse",
                            help="Lower MAE is better; negative delta means the model had smaller average point error than Vegas.",
                        )

                        st.markdown("**ATS Performance by Spread Edge Tier**")
                        tier_df = build_edge_tier_table(ats_graded_df)
                        tier_display_cols = [
                            "Edge Tier",
                            "Games",
                            "Record (W-L-P)",
                            "ATS Win %",
                            "Flat ROI (-110)",
                            "Profit (u)",
                            "Sample Note",
                        ]
                        st.dataframe(
                            tier_df[tier_display_cols],
                            width="stretch",
                            hide_index=True,
                        )
                        st.caption(
                            "Note: ATS win rates and flat-bet ROI (-110) exclude pushes and zero-edge games. "
                            "Tiers with fewer than 30 decided games are flagged as small samples."
                        )

                        weekly_trend_df = build_weekly_ats_trend(ats_graded_df)
                        if not weekly_trend_df.empty:
                            st.markdown("**Weekly Cumulative ATS Profit (Flat 1u at -110)**")
                            latest_wk = weekly_trend_df.index[-1]
                            latest_profit = float(
                                weekly_trend_df["Cumulative Profit (Units)"].iloc[-1]
                            )
                            latest_pct = weekly_trend_df["Cumulative ATS Win %"].iloc[-1]
                            trend_summary = (
                                f"Weekly cumulative ATS profit across {len(weekly_trend_df)} completed week(s) "
                                f"through {latest_wk}: {latest_profit:+.2f} units at -110 "
                                f"(cumulative ATS win rate {latest_pct:.1f}%)."
                            )
                            render_accessible_chart(
                                "line",
                                weekly_trend_df[["Cumulative Profit (Units)"]],
                                title="Weekly Cumulative ATS Profit (Units at -110)",
                                summary=trend_summary,
                                index_label="Week",
                                caption="Tracks cumulative flat-bet profit in units risking 1 unit per decided spread pick at -110 odds.",
                                max_decimals=2,
                                color=get_audit_bar_palette(detect_streamlit_theme())[0],
                            )
                    else:
                        st.info(
                            "No graded ATS games are available yet. ATS record, ROI, Market MAE, and edge-tier "
                            "metrics will populate once completed games with published market lines are recorded."
                        )

                    st.markdown("---")
                    colA, colB = st.columns(2)
                    macro_games["Matchup"] = (
                        macro_games["away_team"]
                        + " @ "
                        + macro_games["home_team"]
                        + " (Wk "
                        + macro_games["week"].astype(int).astype(str)
                        + ")"
                    )

                    with colA:
                        st.success("**🎯 Top 3 Best Predictions (Closest Hits)**")
                        best = macro_games.nsmallest(3, "abs_err")
                        for _, row in best.iterrows():
                            st.markdown(
                                f"- **{row['Matchup']}**: Off by just **{row['abs_err']:.1f} pts**"
                            )
                    with colB:
                        st.error("**⚠️ Top 3 Worst Whiffs (Biggest Misses)**")
                        worst = macro_games.nlargest(3, "abs_err")
                        for _, row in worst.iterrows():
                            st.markdown(
                                f"- **{row['Matchup']}**: Off by **{row['abs_err']:.1f} pts**"
                            )
                else:
                    st.info(
                        "League-wide metrics will populate here once completed game results are processed."
                    )

            # --- TAB 3: INSIDE THE ALGORITHM (LIVE BRAIN WEIGHTS) ---
            with tab_brain:
                st.markdown("**What is the Machine Learning model currently prioritizing?**")
                st.caption(
                    "Every week, the algorithm retrains itself on the newest data. This chart extracts the actual mathematical weights (coefficients) from the AI's Ridge regression brain. As the season progresses, you will literally watch it dynamically shift priority between these variables based on what is actually winning football games."
                )

                weights_file = "feature_weights.csv"
                weights_mtime = _get_file_mtime_ns(weights_file)
                if weights_mtime is not None:
                    weights_df = load_feature_weights_csv(weights_file, weights_mtime).set_index(
                        "Feature"
                    )
                    top_feature = weights_df.iloc[:, 0].idxmax() if not weights_df.empty else "N/A"
                    top_weight = weights_df.iloc[:, 0].max() if not weights_df.empty else 0.0
                    render_accessible_chart(
                        "bar",
                        weights_df,
                        title="Ridge Regression Feature Weights",
                        summary=(
                            f"Ridge regression importance across {len(weights_df)} features; "
                            f"highest weight is {top_feature} ({top_weight:.2f})."
                        ),
                        index_label="Feature",
                        max_decimals=3,
                        color="#9467bd",
                    )
                else:
                    st.info(
                        "Live feature weights will be extracted and displayed after your next automated pipeline run."
                    )

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as e:
            st.warning(f"Model Audit rendering error: {e}")
    else:
        st.info(
            "`weekly_predictions.csv` was not found in the repository root. Run your GitHub Actions workflow to populate model predictions and audit metrics."
        )

# =====================================================================
# TAB 3 (GATED): ZERO-SUM FANTASY COMMAND CENTER & MANAGERIAL AUDIT
# =====================================================================
MANUAL_SYNC_COOLDOWN_SECONDS = 60


def try_acquire_sync_cooldown(
    source_mode="yahoo",
    cooldown_seconds=MANUAL_SYNC_COOLDOWN_SECONDS,
    session_state=None,
):
    state_store = st.session_state if session_state is None else session_state
    source_key = str(source_mode or "yahoo").strip().lower()
    cooldown_map = state_store.setdefault("manual_sync_last_ts_by_source", {})
    now = time.monotonic()
    last_ts = cooldown_map.get(source_key)
    if last_ts is not None:
        elapsed = now - last_ts
        if elapsed < cooldown_seconds:
            remaining = max(1, math.ceil(cooldown_seconds - elapsed))
            return False, remaining
    cooldown_map[source_key] = now
    return True, 0


if active_view == "Fantasy Manager":
    with st.container():
        sync_cooldown_remaining = None
        col_head, col_sync = st.columns([3.5, 1])
        with col_head:
            render_section_heading(
                "⚡ Live Fantasy Intelligence & Prescriptive Managerial Audit", level=2
            )
        sync_notice_slot = st.empty()

        if "fantasy_scoring_format" not in st.session_state:
            st.session_state.fantasy_scoring_format = DEFAULT_SCORING_FORMAT

        nflverse_stats_res = _load_nflverse_weekly_stats(CURRENT_YEAR)
        if nflverse_stats_res.is_error:
            st.warning(
                f"⚠️ **{nflverse_stats_res.source} Degraded:** {nflverse_stats_res.error_message} "
                "Using fallback positional PPG baselines."
            )
        yahoo_creds_present = has_yahoo_credentials()
        fantasy_authorized = is_fantasy_authorized()

        # Initialize fantasy mode in session_state: unauthenticated visitors always land on Demo Roster.
        default_fantasy_mode = "yahoo" if fantasy_authorized else "demo"

        if "fantasy_roster_mode" not in st.session_state:
            st.session_state.fantasy_roster_mode = default_fantasy_mode

        def _set_fantasy_mode(target_mode):
            st.session_state.fantasy_roster_mode = target_mode
            st.session_state.fantasy_mode_switcher = target_mode

        def _format_mode_label(mode_key):
            if mode_key == "demo":
                return "Demo Roster"
            if mode_key == "manual":
                return "Manual Roster Builder"
            if mode_key == "sleeper":
                return "Sleeper Sync"
            if not fantasy_authorized:
                return "Live Yahoo Sync · Locked"
            return "Live Yahoo Sync" if yahoo_creds_present else "Live Yahoo Sync · Setup"

        roster_mode_options = ["demo", "manual", "sleeper", "yahoo"]
        col_mode_ctrl, col_scoring_ctrl = st.columns([2.0, 1.2])
        with col_mode_ctrl:
            st.session_state.fantasy_roster_mode = render_labeled_segmented_control(
                "Roster Source Mode",
                options=roster_mode_options,
                current_value=st.session_state.fantasy_roster_mode,
                format_func=_format_mode_label,
                key="fantasy_mode_switcher",
            )

        with col_scoring_ctrl:
            st.session_state.fantasy_scoring_format = render_labeled_segmented_control(
                "Scoring Format",
                options=list(SCORING_FORMATS),
                current_value=st.session_state.fantasy_scoring_format,
                key="fantasy_scoring_switcher",
            )

        active_scoring_format = normalize_scoring_format(st.session_state.fantasy_scoring_format)
        real_ppg_data = load_real_ppg_baselines(CURRENT_YEAR, scoring_format=active_scoring_format)
        player_catalog = load_nflverse_player_catalog(
            CURRENT_YEAR, scoring_format=active_scoring_format
        )

        if "manual_roster_entries" not in st.session_state:
            st.session_state.manual_roster_entries = get_demo_roster_entries(
                ppg_dict=real_ppg_data,
                player_catalog=player_catalog,
                scoring_format=active_scoring_format,
            )

        active_mode = st.session_state.fantasy_roster_mode

        active_roster_df = pd.DataFrame()
        active_league_metadata = {}
        selected_league = None

        if active_mode == "demo":
            active_roster_df, active_league_metadata = build_demo_roster(
                ppg_dict=real_ppg_data,
                player_catalog=player_catalog,
                scoring_format=active_scoring_format,
            )
            selected_league = DEMO_LEAGUE_NAME
            col_demo_info, col_demo_cta = st.columns([3.5, 1])
            with col_demo_info:
                st.caption(
                    f"Instant zero-auth preview powered by live public **nflverse** {active_scoring_format} PPG baselines and matchup defensive rankings."
                )
            with col_demo_cta:
                st.button(
                    "Customize in Manual Builder",
                    width="stretch",
                    on_click=_set_fantasy_mode,
                    args=("manual",),
                )

        elif active_mode == "manual":
            catalog_labels = [
                f"{p['Player']} - {p['Real_Pos']}, {p['NFL_Team']}" for p in player_catalog
            ]
            catalog_by_label = dict(zip(catalog_labels, player_catalog, strict=True))

            with st.container(border=True):
                st.markdown("**Add Player to Roster**")
                c_player, c_slot, c_health, c_add, c_reset = st.columns(
                    [2.6, 0.9, 1.0, 1.0, 1.2], vertical_alignment="bottom"
                )
                with c_player:
                    chosen_label = st.selectbox(
                        "Player",
                        options=catalog_labels,
                        key="manual_player_select",
                    )
                with c_slot:
                    chosen_slot = st.selectbox(
                        "Slot",
                        options=VALID_SLOTS,
                        index=VALID_SLOTS.index("BN"),
                        key="manual_slot_select",
                    )
                with c_health:
                    chosen_health = st.selectbox(
                        "Health Status",
                        options=VALID_HEALTH_STATUSES,
                        index=0,
                        key="manual_health_select",
                    )
                with c_add:
                    if st.button("Add Player", type="primary", width="stretch"):
                        selected_p = catalog_by_label[chosen_label]
                        st.session_state.manual_roster_entries = add_manual_player(
                            st.session_state.manual_roster_entries,
                            player=selected_p["Player"],
                            nfl_team=selected_p["NFL_Team"],
                            real_pos=selected_p["Real_Pos"],
                            fantasy_slot=chosen_slot,
                            health_status=chosen_health,
                        )
                        st.rerun()
                with c_reset:
                    if st.button("Reset to Demo Roster", width="stretch"):
                        st.session_state.manual_roster_entries = get_demo_roster_entries(
                            ppg_dict=real_ppg_data,
                            player_catalog=player_catalog,
                            scoring_format=active_scoring_format,
                        )
                        st.rerun()

                if st.session_state.manual_roster_entries:
                    rostered_names = [
                        f"{e['Player']} ({e['Fantasy_Slot']} · {e['Health_Status']})"
                        for e in st.session_state.manual_roster_entries
                    ]
                    name_map = dict(
                        zip(
                            rostered_names,
                            [e["Player"] for e in st.session_state.manual_roster_entries],
                            strict=True,
                        )
                    )
                    c_rm_sel, c_rm_btn, c_clear_btn = st.columns(
                        [3.5, 1.1, 1.1], vertical_alignment="bottom"
                    )
                    with c_rm_sel:
                        remove_label = st.selectbox(
                            "Remove Player from Roster",
                            options=rostered_names,
                            key="manual_remove_select",
                        )
                    with c_rm_btn:
                        if st.button("Remove Player", width="stretch"):
                            st.session_state.manual_roster_entries = remove_manual_player(
                                st.session_state.manual_roster_entries,
                                name_map[remove_label],
                            )
                            st.rerun()
                    with c_clear_btn:
                        if st.button("Clear Roster", width="stretch"):
                            st.session_state.manual_roster_entries = []
                            st.rerun()

            with st.expander("📋 Bulk Import Roster (Paste Text or Upload CSV)", expanded=False):
                st.caption(
                    "Paste one player per line (optionally `Player, Slot, Health` such as "
                    "`Ja'Marr Chase, WR, Healthy` or `Breece Hall, RB, Q`), or upload a CSV with a "
                    "`Player` column and optional `Fantasy_Slot`, `Health_Status`, `NFL_Team`, and `Real_Pos` columns."
                )
                bulk_pasted_text = st.text_area(
                    "Paste player list or CSV",
                    height=140,
                    max_chars=MAX_BULK_IMPORT_BYTES,
                    placeholder=(
                        "Joe Burrow, QB, Healthy\n"
                        "Christian McCaffrey, RB, Healthy\n"
                        "Ja'Marr Chase, WR, Healthy\n"
                        "Breece Hall, RB, Q"
                    ),
                    key="manual_bulk_paste_text",
                )
                bulk_uploaded_file = st.file_uploader(
                    "Or upload a CSV / TXT file",
                    type=["csv", "txt"],
                    key="manual_bulk_file_upload",
                )
                bulk_import_mode = st.radio(
                    "Import Mode",
                    options=["replace", "merge"],
                    format_func=lambda m: (
                        "Replace current roster" if m == "replace" else "Merge into current roster"
                    ),
                    horizontal=True,
                    key="manual_bulk_import_mode",
                )
                if st.button("Import Roster", type="primary", key="manual_bulk_import_btn"):
                    raw_bulk_text = ""
                    bulk_error_msg = None
                    if bulk_uploaded_file is not None:
                        uploaded_size = getattr(bulk_uploaded_file, "size", None)
                        if uploaded_size is not None and uploaded_size > MAX_BULK_IMPORT_BYTES:
                            bulk_error_msg = (
                                f"Uploaded file exceeds the {MAX_BULK_IMPORT_BYTES:,}-byte "
                                f"({MAX_BULK_IMPORT_BYTES // 1024} KB) limit."
                            )
                        else:
                            uploaded_bytes = bulk_uploaded_file.getvalue()
                            if len(uploaded_bytes) > MAX_BULK_IMPORT_BYTES:
                                bulk_error_msg = (
                                    f"Uploaded file exceeds the {MAX_BULK_IMPORT_BYTES:,}-byte "
                                    f"({MAX_BULK_IMPORT_BYTES // 1024} KB) limit."
                                )
                            else:
                                raw_bulk_text = uploaded_bytes.decode("utf-8", errors="replace")
                    elif bulk_pasted_text and bulk_pasted_text.strip():
                        raw_bulk_text = bulk_pasted_text

                    if bulk_error_msg:
                        st.session_state["bulk_import_feedback"] = {
                            "status": "error",
                            "error": bulk_error_msg,
                            "matched_count": 0,
                            "unmatched": [],
                            "unmatched_total": 0,
                            "mode": bulk_import_mode,
                        }
                    elif not raw_bulk_text.strip():
                        st.session_state["bulk_import_feedback"] = {
                            "status": "empty",
                            "matched_count": 0,
                            "unmatched": [],
                            "unmatched_total": 0,
                            "mode": bulk_import_mode,
                        }
                    else:
                        try:
                            parsed_bulk = parse_bulk_roster_input(
                                raw_bulk_text, player_catalog=player_catalog
                            )
                        except ValueError as exc:
                            st.session_state["bulk_import_feedback"] = {
                                "status": "error",
                                "error": str(exc),
                                "matched_count": 0,
                                "unmatched": [],
                                "unmatched_total": 0,
                                "mode": bulk_import_mode,
                            }
                        else:
                            matched_entries = parsed_bulk["matched"]
                            unmatched_names = parsed_bulk["unmatched"]
                            if matched_entries:
                                st.session_state.manual_roster_entries = apply_bulk_roster_import(
                                    st.session_state.manual_roster_entries,
                                    matched_entries,
                                    mode=bulk_import_mode,
                                )
                            st.session_state["bulk_import_feedback"] = {
                                "status": "ok" if matched_entries else "no_matches",
                                "matched_count": len(matched_entries),
                                "unmatched": unmatched_names[:MAX_UNMATCHED_PREVIEW],
                                "unmatched_total": len(unmatched_names),
                                "mode": bulk_import_mode,
                            }
                            if matched_entries:
                                st.rerun()

                bulk_fb = st.session_state.get("bulk_import_feedback")
                if bulk_fb:
                    if bulk_fb["status"] == "error":
                        st.warning(
                            bulk_fb.get("error")
                            or "Bulk roster import exceeds the allowed size or line limit."
                        )
                    elif bulk_fb["status"] == "empty":
                        st.warning(
                            "Paste player names or upload a CSV file before clicking Import Roster."
                        )
                    elif bulk_fb["status"] == "no_matches":
                        st.warning(
                            "No players could be matched against the NFL player catalog. "
                            "Check spelling and try again."
                        )
                    elif bulk_fb["status"] == "ok":
                        action_word = (
                            "Replaced roster with" if bulk_fb["mode"] == "replace" else "Merged"
                        )
                        st.success(f"{action_word} {bulk_fb['matched_count']} matched player(s).")
                    if bulk_fb.get("unmatched"):
                        st.warning(
                            format_unmatched_preview(
                                bulk_fb["unmatched"],
                                max_entries=MAX_UNMATCHED_PREVIEW,
                                total_count=bulk_fb.get("unmatched_total"),
                            )
                        )

            active_roster_df, active_league_metadata = build_manual_roster_df(
                st.session_state.manual_roster_entries,
                player_catalog=player_catalog,
            )
            selected_league = MANUAL_LEAGUE_NAME

        elif active_mode == "sleeper":
            st.caption(
                "Zero-auth live sync via Sleeper's public read-only API. Enter your Sleeper username to import your NFL leagues."
            )
            with st.container(border=True):
                c_s_user, c_s_btn = st.columns([3.2, 1.2], vertical_alignment="bottom")
                with c_s_user:
                    sleeper_input = st.text_input(
                        "Sleeper Username",
                        value=st.session_state.get("sleeper_active_username", ""),
                        max_chars=64,
                        placeholder="Enter your Sleeper username",
                        key="sleeper_username_input",
                    )
                with c_s_btn:
                    sync_sleeper_clicked = st.button(
                        "Sync Sleeper Leagues",
                        type="primary",
                        width="stretch",
                        key="sleeper_sync_btn",
                    )

            if sync_sleeper_clicked:
                st.session_state["sleeper_active_username"] = sleeper_input.strip()

            active_sleeper_username = st.session_state.get("sleeper_active_username", "").strip()
            sleeper_error_msg = None

            if not active_sleeper_username:
                st.info(
                    "Enter a public Sleeper username above and click **Sync Sleeper Leagues** to load your live starters, bench, and IR alerts."
                )
            else:
                norm_sleeper_user = active_sleeper_username.lower()
                with st.spinner(
                    f"Fetching {CURRENT_YEAR} NFL leagues for Sleeper user '{active_sleeper_username}'..."
                ):
                    sleeper_leagues_res = load_sleeper_user_leagues(norm_sleeper_user, CURRENT_YEAR)

                if sleeper_leagues_res["status"] != "ok":
                    sleeper_error_msg = (
                        sleeper_leagues_res["error"] or "Unable to reach Sleeper API."
                    )
                elif not sleeper_leagues_res["leagues"]:
                    display_handle = (
                        sleeper_leagues_res["user"].get("display_name") or active_sleeper_username
                    )
                    sleeper_error_msg = f"No active {CURRENT_YEAR} NFL fantasy leagues were found for Sleeper user **{display_handle}**."
                else:
                    sleeper_user = sleeper_leagues_res["user"]
                    sleeper_leagues = sleeper_leagues_res["leagues"]
                    name_counts = {}
                    for lg in sleeper_leagues:
                        raw_lg_name = str(
                            lg.get("name") or f"Sleeper League {lg.get('league_id', '')}"
                        ).strip()
                        name_counts[raw_lg_name] = name_counts.get(raw_lg_name, 0) + 1

                    league_label_to_obj = {}
                    league_labels = []
                    for lg in sleeper_leagues:
                        lg_id = str(lg.get("league_id") or "")
                        raw_lg_name = str(lg.get("name") or f"Sleeper League {lg_id}").strip()
                        label = (
                            f"{raw_lg_name} ({lg_id})"
                            if name_counts[raw_lg_name] > 1
                            else raw_lg_name
                        )
                        league_labels.append(label)
                        league_label_to_obj[label] = lg

                    picked_sleeper_label = st.selectbox(
                        "Select Active Sleeper League:",
                        options=league_labels,
                        key="sleeper_league_select",
                    )
                    picked_league_obj = league_label_to_obj[picked_sleeper_label]
                    picked_league_id = str(picked_league_obj.get("league_id") or "")

                    with st.spinner("Loading Sleeper league roster and player directory..."):
                        league_data_res, players_dir_res = fetch_sleeper_league_and_players(
                            picked_league_id
                        )

                    if league_data_res["status"] != "ok":
                        sleeper_error_msg = (
                            league_data_res["error"] or "Failed to load Sleeper league rosters."
                        )
                    elif players_dir_res["status"] != "ok":
                        sleeper_error_msg = (
                            players_dir_res["error"]
                            or "Failed to load Sleeper NFL players directory."
                        )
                    else:
                        sleeper_df, sleeper_meta = build_sleeper_roster_df(
                            picked_league_obj,
                            league_data_res["rosters"],
                            league_data_res["users"],
                            players_dir_res["data"],
                            user_id=sleeper_user["user_id"],
                            player_catalog=player_catalog,
                            league_name_override=picked_sleeper_label,
                        )
                        if sleeper_df.empty:
                            sleeper_error_msg = f"No roster was found for **{active_sleeper_username}** in **{picked_sleeper_label}**."
                        else:
                            active_roster_df = sleeper_df
                            active_league_metadata = sleeper_meta
                            selected_league = picked_sleeper_label

            if sleeper_error_msg:
                st.warning(sleeper_error_msg)
                _render_fantasy_mode_switch_buttons(
                    _set_fantasy_mode,
                    demo_key="sleeper_fallback_demo_btn",
                    manual_key="sleeper_fallback_manual_btn",
                )

        elif active_mode == "yahoo":
            if render_fantasy_auth_gate():
                fantasy_authorized = True
                roster_res = load_live_rosters_and_meta()
                live_roster_df, live_league_metadata = roster_res.data

                if roster_res.is_error:
                    st.warning(f"⚠️ **{roster_res.source} Unavailable:** {roster_res.error_message}")

                if not live_roster_df.empty:
                    active_roster_df = live_roster_df
                    active_league_metadata = live_league_metadata
                    available_leagues = active_roster_df["League"].unique().tolist()
                    col_sel, col_lock = st.columns([2.2, 1])
                    with col_sel:
                        selected_league = st.selectbox(
                            "Select Active Fantasy League:", available_leagues
                        )
                    with col_lock:
                        if st.session_state.get("fantasy_authenticated", False):
                            st.write("")
                            if st.button("🔒 Lock Private League View", width="stretch"):
                                st.session_state["fantasy_authenticated"] = False
                                st.rerun()
                else:
                    if not roster_res.is_error:
                        if yahoo_creds_present:
                            st.warning(
                                "Yahoo credentials were detected, but no active NFL fantasy leagues were returned. "
                                "Verify your OAuth token is valid or check `YAHOO_ALLOWED_LEAGUE_IDS`."
                            )
                        else:
                            st.info(
                                "Live Yahoo Sync requires Yahoo OAuth2 credentials in Streamlit Secrets. "
                                "You can explore the full lineup audit right now using Demo Roster, Sleeper Sync, or Manual Roster Builder."
                            )
                    if st.session_state.get("fantasy_authenticated", False):
                        if st.button("🔒 Lock Private League View"):
                            st.session_state["fantasy_authenticated"] = False
                            st.rerun()

                    _render_fantasy_mode_switch_buttons(_set_fantasy_mode, include_sleeper=True)

                    with st.expander("Yahoo Fantasy OAuth Setup Guide", expanded=False):
                        st.markdown(
                            """
1. **Create a Yahoo Developer App** at [developer.yahoo.com/apps](https://developer.yahoo.com/apps/) with **Fantasy Sports (Read)** permission.
2. **Add credentials in Streamlit Secrets (`.streamlit/secrets.toml`)** (loaded in memory — never commit `oauth2.json` or `secrets.toml` to Git):
   ```toml
   [yahoo]
   consumer_key = "YOUR_CLIENT_ID"
   consumer_secret = "YOUR_CLIENT_SECRET"
   access_token = "YOUR_ACCESS_TOKEN"
   refresh_token = "YOUR_REFRESH_TOKEN"
   token_type = "bearer"
   # Optional: restrict to specific league IDs (omit to sync all NFL leagues)
   # allowed_league_ids = ["123456", "789012"]

   # Configure owner authentication to unlock private league views:
   FANTASY_ADMIN_PASSCODE = "YOUR_PRIVATE_PASSCODE"
   # or FANTASY_ALLOWED_EMAILS = ["owner@example.com"]
   ```
3. **Optional Environment Variable Filter:** Set `YAHOO_ALLOWED_LEAGUE_IDS="123456,789012"` to filter synced leagues, or leave unset to dynamically sync every NFL league on your Yahoo account.
                            """
                        )
            else:
                _render_fantasy_mode_switch_buttons(_set_fantasy_mode, include_sleeper=True)

        sleeper_active_username = st.session_state.get("sleeper_active_username", "").strip()
        show_live_sync = (active_mode == "yahoo" and fantasy_authorized) or (
            active_mode == "sleeper" and bool(sleeper_active_username)
        )
        if show_live_sync:
            with col_sync:
                st.write("")
                if st.button(
                    "🔄 Force Real-Time Sync",
                    width="stretch",
                    key=f"force_realtime_sync_btn_{active_mode}",
                ):
                    allowed, remaining = try_acquire_sync_cooldown(source_mode=active_mode)
                    if allowed:
                        with st.spinner("Refreshing live fantasy and scoreboard caches..."):
                            if active_mode == "yahoo":
                                load_live_rosters_and_meta.clear()
                                load_league_waivers.clear()
                                st.session_state.pop("yahoo_waivers_loaded", None)
                            elif active_mode == "sleeper":
                                load_sleeper_user_leagues.clear()
                                load_sleeper_league_data.clear()
                            fetch_espn_scoreboard.clear()
                        sync_timestamps = st.session_state.setdefault(
                            "last_realtime_sync_by_source", {}
                        )
                        sync_timestamps[active_mode] = datetime.datetime.now().strftime("%H:%M:%S")
                        st.session_state["last_realtime_sync"] = sync_timestamps[active_mode]
                        st.rerun()
                    else:
                        sync_cooldown_remaining = remaining
                last_sync_ts = st.session_state.get("last_realtime_sync_by_source", {}).get(
                    active_mode
                )
                if last_sync_ts:
                    st.caption(f"Live caches synced at {last_sync_ts}")

        if sync_cooldown_remaining is not None:
            sync_notice_slot.info(
                f"Live data was recently refreshed. Please wait {sync_cooldown_remaining}s before syncing again."
            )

        if not active_roster_df.empty and selected_league:
            league_roster = active_roster_df[active_roster_df["League"] == selected_league].copy()
            locked_nfl_teams = get_locked_nfl_teams(CURRENT_YEAR, selected_week)
            effective_locked_teams = (
                locked_nfl_teams if active_mode in ("yahoo", "sleeper") else set()
            )

            fallback_sched_df = pd.DataFrame()
            fallback_sched_path = "weekly_predictions.csv"
            if os.path.exists(fallback_sched_path):
                try:
                    fallback_sched_df = load_weekly_predictions_csv(
                        fallback_sched_path, os.stat(fallback_sched_path).st_mtime_ns
                    )
                except Exception:  # noqa: BLE001
                    fallback_sched_df = pd.DataFrame()

            matchup_infos = league_roster["NFL_Team"].apply(
                lambda team: get_opponent_def_rank(
                    team,
                    selected_week,
                    official_schedule,
                    team_dict,
                    fallback_sched_df=fallback_sched_df,
                )
            )
            league_roster["Opponent"] = matchup_infos.apply(lambda info: info["opponent"])
            league_roster["Is_Bye"] = matchup_infos.apply(lambda info: bool(info["is_bye"]))
            league_roster["Matchup_Proj"] = [
                get_algorithmic_projection(
                    player,
                    nfl_team,
                    pos,
                    status,
                    real_ppg_data,
                    selected_week,
                    official_schedule,
                    team_dict,
                    fallback_sched_df=fallback_sched_df,
                    scoring_format=active_scoring_format,
                    matchup_info=info,
                )
                for player, nfl_team, pos, status, info in zip(
                    league_roster["Player"],
                    league_roster["NFL_Team"],
                    league_roster["Real_Pos"],
                    league_roster["Health_Status"],
                    matchup_infos,
                    strict=True,
                )
            ]

            current_meta = active_league_metadata.get(selected_league, {})
            league_limits = current_meta.get("settings", {"IR": 1, "BN": 6})
            waiver_pool = dict(current_meta.get("waivers", {}))
            league_key = current_meta.get("league_key")

            if (
                active_mode == "yahoo"
                and league_key
                and st.session_state.get("yahoo_waivers_loaded", {}).get(league_key)
            ):
                missing_yahoo_positions = [
                    pos for pos in WAIVER_POSITIONS if pos not in waiver_pool
                ]
                if missing_yahoo_positions:
                    fetched_all_waivers = load_league_waivers(
                        league_key, tuple(missing_yahoo_positions)
                    )
                    if fetched_all_waivers:
                        waiver_pool = {**waiver_pool, **fetched_all_waivers}

            def _score_waiver_player(player, nfl_team, pos, status):
                return get_algorithmic_projection(
                    player,
                    nfl_team,
                    pos,
                    status,
                    real_ppg_data,
                    selected_week,
                    official_schedule,
                    team_dict,
                    fallback_sched_df=fallback_sched_df,
                    scoring_format=active_scoring_format,
                )

            def _waiver_matchup_info(nfl_team):
                return get_opponent_def_rank(
                    nfl_team,
                    selected_week,
                    official_schedule,
                    team_dict,
                    fallback_sched_df=fallback_sched_df,
                )

            tab_starters, tab_bench, tab_manager_audit, tab_waivers = st.tabs(
                [
                    "🔥 Active Starters",
                    "🛋️ Bench & Reserves",
                    "⚖️ Prescriptive Action Directives",
                    "🔄 Waiver Wire & Streaming",
                ]
            )

            display_cols = [
                "Fantasy_Slot",
                "Player",
                "Opponent",
                "Matchup_Proj",
                "Real_Pos",
                "NFL_Team",
                "Health_Status",
            ]
            display_rename = {
                "Fantasy_Slot": "Slot",
                "Player": "Player",
                "Opponent": "Opponent",
                "Matchup_Proj": "Matchup Proj",
                "Real_Pos": "Pos",
                "NFL_Team": "Team",
                "Health_Status": "Health",
            }

            starters = league_roster[~league_roster["Fantasy_Slot"].isin(["BN", "IR"])]
            bench = league_roster[league_roster["Fantasy_Slot"].isin(["BN", "IR"])]

            with tab_starters:
                st.dataframe(
                    starters[display_cols].rename(columns=display_rename),
                    width="stretch",
                    hide_index=True,
                )

            with tab_bench:
                st.dataframe(
                    bench[display_cols].rename(columns=display_rename),
                    width="stretch",
                    hide_index=True,
                )

            with tab_manager_audit:
                col_roster_view, col_directives = st.columns([1.2, 1])

                with col_roster_view:
                    st.dataframe(
                        league_roster[display_cols].rename(columns=display_rename),
                        width="stretch",
                        hide_index=True,
                    )

                with col_directives:
                    render_section_heading(
                        f"Algorithmic Decision Matrix & Directives (Week {selected_week} · {active_scoring_format})",
                        level=3,
                    )
                    directives_issued = False

                    bye_alerts = evaluate_bye_week_starters(
                        starters,
                        bench,
                        waiver_pool=waiver_pool,
                        locked_teams=effective_locked_teams,
                        week=selected_week,
                        sched_df=official_schedule,
                        team_data_dict=team_dict,
                        fallback_sched_df=fallback_sched_df,
                    )
                    if bye_alerts:
                        directives_issued = True
                        for alert in bye_alerts:
                            repl = alert["Replacement"]
                            if repl is not None:
                                st.error(
                                    f"🚨 **URGENT: Bye-Week Starter Detected**\n\n"
                                    f"- **Active Starter on Bye:** **{alert['Starter_Player']} ({alert['NFL_Team']})** is on **BYE** in your **{alert['Fantasy_Slot']}** slot (Matchup Proj: `0.0` pts).\n"
                                    f"- **Recommended Swap:** Start **{repl['Player']} ({repl['NFL_Team']})** ({repl['Opponent']}, Matchup Proj: **{repl['Matchup_Proj']}** pts) from your bench immediately."
                                )
                            else:
                                st.error(
                                    f"🚨 **URGENT: Bye-Week Starter Detected**\n\n"
                                    f"- **Active Starter on Bye:** **{alert['Starter_Player']} ({alert['NFL_Team']})** is on **BYE** in your **{alert['Fantasy_Slot']}** slot (Matchup Proj: `0.0` pts) with **0 active bench replacements**.\n"
                                    f"- **Waiver Directive:** Add active waiver target {', '.join(alert['Waiver_Targets'])} before kickoff to avoid an automatic zero."
                                )

                    max_ir = league_limits.get("IR", 1)
                    ir_occupied_players = league_roster[
                        league_roster["Fantasy_Slot"].isin(["IR", "IR-R"])
                    ]["Player"].tolist()
                    ir_occupied_count = len(ir_occupied_players)
                    ir_eligible_on_bench = bench[
                        (bench["Health_Status"].isin(["IR", "IR-R", "O"]))
                        & (bench["Fantasy_Slot"] == "BN")
                    ]

                    if not ir_eligible_on_bench.empty:
                        directives_issued = True
                        for _, ir_p in ir_eligible_on_bench.iterrows():
                            if ir_occupied_count >= max_ir:
                                render_bulleted_alert(
                                    "error",
                                    "STRUCTURAL BOTTLENECK: IR Overflow",
                                    [
                                        f"**Asset:** **{ir_p['Player']}** carries an active **{ir_p['Health_Status']}** designation but is burning a regular bench spot (`BN`).",
                                        f"**Cause:** Dynamic league capacity is maxed at **{max_ir} IR slot(s)** (Occupied by: {', '.join(ir_occupied_players)}).",
                                        "**Action Required:** Monitor active IR players. Unblock this slot as soon as a player clears protocol to generate a free waiver acquisition.",
                                    ],
                                    icon="⛔",
                                )
                            else:
                                render_bulleted_alert(
                                    "info",
                                    "OPTIMIZATION: Open IR Slot Available",
                                    [
                                        f"**Action:** Shift **{ir_p['Player']}** to your vacant IR slot immediately.",
                                        "**Result:** Unlocks 1 free roster spot for a speculative skill-position stash prior to kickoff.",
                                    ],
                                    icon="💡",
                                )

                    benched_skill = bench[
                        (bench["Real_Pos"].isin(["QB", "RB", "WR", "TE", "K", "DEF"]))
                        & (~bench["Is_Bye"])
                        & (bench["Matchup_Proj"] > 0)
                    ]
                    starters_skill = starters[
                        (starters["Real_Pos"].isin(["QB", "RB", "WR", "TE", "K", "DEF"]))
                        & (~starters["Is_Bye"])
                    ]

                    start_sit_moves = []
                    for _, bench_p in benched_skill.iterrows():
                        if bench_p["NFL_Team"] in effective_locked_teams:
                            continue

                        b_val = bench_p["Matchup_Proj"]
                        valid_slots = get_eligible_slots_for_pos(bench_p["Real_Pos"])

                        eligible_starters = starters_skill[
                            (starters_skill["Fantasy_Slot"].isin(valid_slots))
                            & (~starters_skill["NFL_Team"].isin(effective_locked_teams))
                        ]

                        if not eligible_starters.empty:
                            weakest_starter = eligible_starters.loc[
                                eligible_starters["Matchup_Proj"].idxmin()
                            ]
                            if b_val > weakest_starter["Matchup_Proj"] + 1.5:
                                start_sit_moves.append(
                                    {
                                        "Bench_Player": bench_p["Player"],
                                        "Bench_Val": b_val,
                                        "Starter_Player": weakest_starter["Player"],
                                        "Starter_Val": weakest_starter["Matchup_Proj"],
                                        "Slot": weakest_starter["Fantasy_Slot"],
                                    }
                                )

                    if start_sit_moves:
                        directives_issued = True
                        start_sit_moves = sorted(
                            start_sit_moves,
                            key=lambda x: x["Bench_Val"] - x["Starter_Val"],
                            reverse=True,
                        )
                        seen_starters = set()

                        for move in start_sit_moves:
                            if move["Starter_Player"] not in seen_starters:
                                render_bulleted_alert(
                                    "error",
                                    "SUBOPTIMAL DEPLOYMENT: Matchup/Sit Error Detected",
                                    [
                                        f"**Benched Asset:** **{move['Bench_Player']}** (Matchup Proj: {move['Bench_Val']} pts) is trapped on your bench.",
                                        f"**Active Vulnerability:** **{move['Starter_Player']}** (Matchup Proj: {move['Starter_Val']} pts) is currently starting in the **{move['Slot']}** slot.",
                                        f"**Directive:** Based on defensive matchup variances, bench {move['Starter_Player']} and activate {move['Bench_Player']} immediately to recover **{round(move['Bench_Val'] - move['Starter_Val'], 1)}** projected points.",
                                    ],
                                    icon="🚨",
                                )
                                seen_starters.add(move["Starter_Player"])

                    injured_starters = starters[
                        (starters["Health_Status"].isin(["Q", "D", "O"])) & (~starters["Is_Bye"])
                    ]
                    if not injured_starters.empty:
                        directives_issued = True
                        unhedged_missing_positions = []
                        for _, s in injured_starters.iterrows():
                            if s["NFL_Team"] in effective_locked_teams:
                                continue
                            pos = s["Real_Pos"]
                            if bench[bench["Real_Pos"] == pos].empty and pos not in waiver_pool:
                                unhedged_missing_positions.append(pos)

                        if active_mode == "yahoo" and league_key and unhedged_missing_positions:
                            fetched_waivers = load_league_waivers(
                                league_key, tuple(sorted(set(unhedged_missing_positions)))
                            )
                            if fetched_waivers:
                                waiver_pool = {**waiver_pool, **fetched_waivers}

                        for _, s in injured_starters.iterrows():
                            if s["NFL_Team"] in effective_locked_teams:
                                continue

                            pos = s["Real_Pos"]
                            pos_bench = bench[(bench["Real_Pos"] == pos) & (~bench["Is_Bye"])]

                            pool = waiver_pool.get(pos, [])
                            waiver_recommendations = format_projected_waiver_targets(
                                pool, _score_waiver_player, limit=2
                            )

                            if pos_bench.empty:
                                render_bulleted_alert(
                                    "warning",
                                    f"ACTION REQUIRED: Critical {pos} Fragility",
                                    [
                                        f"**Exposure:** Starter **{s['Player']} ({s['NFL_Team']})** is listed as **{s['Health_Status']}** with **0 active backup {pos}s** rostered.",
                                        f"**Directive Claim:** Add waiver target {', '.join(waiver_recommendations)} to prevent an automatic zero if scratched Sunday morning.",
                                    ],
                                    icon="🚨",
                                )
                            else:
                                healthy_backup = pos_bench[pos_bench["Health_Status"] == "Healthy"]
                                backup_name = (
                                    healthy_backup.iloc[0]["Player"]
                                    if not healthy_backup.empty
                                    else pos_bench.iloc[0]["Player"]
                                )
                                render_bulleted_alert(
                                    "info",
                                    "LINEUP ALERT: Pre-Game Contingency Swap",
                                    [
                                        f"**Starter:** **{s['Player']} ({s['NFL_Team']})** is **{s['Health_Status']}**.",
                                        f"**In-House Protocol:** Roster holds redundancy via **{backup_name}**. Prepare to swap into starting lineup if game-time scratch occurs.",
                                    ],
                                    icon="⚠️",
                                )

                    full_waiver_board = build_waiver_wire_board(
                        waiver_pool=waiver_pool,
                        league_roster_df=league_roster,
                        projection_fn=_score_waiver_player,
                        matchup_fn=_waiver_matchup_info,
                        locked_teams=effective_locked_teams,
                    )

                    kickers_on_bench = bench[bench["Real_Pos"] == "K"]
                    defs_on_bench = bench[bench["Real_Pos"] == "DEF"]

                    if not kickers_on_bench.empty:
                        directives_issued = True
                        k_upgrade = find_top_streaming_upgrade(full_waiver_board, starters, "K")
                        for _, k in kickers_on_bench.iterrows():
                            if k_upgrade and k_upgrade.get("Starter_Player"):
                                st.warning(
                                    f"📉 **PURGE DIRECTIVE:** Drop backup kicker **{k['Player']} ({k['NFL_Team']})**. "
                                    f"Top streaming upgrade **{k_upgrade['Player']} ({k_upgrade['NFL_Team']}, {k_upgrade['Opponent']}, "
                                    f"{k_upgrade['Matchup_Proj']:.1f} pts)** outscores starter "
                                    f"**{k_upgrade['Starter_Player']} ({k_upgrade['Starter_Proj']:.1f} pts)** by **+{k_upgrade['Delta']:.1f} pts**."
                                )
                            else:
                                st.warning(
                                    f"📉 **PURGE DIRECTIVE:** Drop backup kicker **{k['Player']} ({k['NFL_Team']})**. Zero marginal variance; backup kickers hold negative opportunity cost."
                                )

                    if not defs_on_bench.empty:
                        directives_issued = True
                        def_upgrade = find_top_streaming_upgrade(full_waiver_board, starters, "DEF")
                        for _, d in defs_on_bench.iterrows():
                            if def_upgrade and def_upgrade.get("Starter_Player"):
                                st.warning(
                                    f"📉 **PURGE DIRECTIVE:** Drop backup defense **{d['Player']} ({d['NFL_Team']})**. "
                                    f"Top streaming upgrade **{def_upgrade['Player']} ({def_upgrade['NFL_Team']}, {def_upgrade['Opponent']}, "
                                    f"{def_upgrade['Matchup_Proj']:.1f} pts)** outscores starter "
                                    f"**{def_upgrade['Starter_Player']} ({def_upgrade['Starter_Proj']:.1f} pts)** by **+{def_upgrade['Delta']:.1f} pts**."
                                )
                            else:
                                st.warning(
                                    f"📉 **PURGE DIRECTIVE:** Drop backup defense **{d['Player']} ({d['NFL_Team']})**. Defensive streaming assets are redundant roster holds."
                                )

                    if not directives_issued:
                        st.success(
                            "✅ **Zero-Sum Validation:** Roster is mathematically calibrated. Zero structural inefficiencies, unhedged starting liabilities, or Start/Sit errors detected."
                        )

            with tab_waivers:
                swap_feedback = st.session_state.pop("waiver_swap_feedback", None)
                if swap_feedback:
                    st.success(swap_feedback)

                if active_mode == "yahoo" and league_key:
                    missing_waiver_positions = [
                        pos for pos in WAIVER_POSITIONS if pos not in waiver_pool
                    ]
                    if missing_waiver_positions:
                        col_yw_msg, col_yw_btn = st.columns([3.2, 1.3], vertical_alignment="center")
                        with col_yw_msg:
                            st.info(
                                "Yahoo waiver wire pools are fetched on demand (read-only) to keep initial league sync fast."
                            )
                        with col_yw_btn:
                            if st.button(
                                "🔄 Load Live Yahoo Waivers",
                                type="primary",
                                width="stretch",
                                key="load_yahoo_waivers_btn",
                            ):
                                st.session_state.setdefault("yahoo_waivers_loaded", {})[
                                    league_key
                                ] = True
                                st.rerun()

                col_pos_filter, col_stream_toggle, col_locked_toggle = st.columns(
                    [3.6, 2.2, 1.4], vertical_alignment="bottom"
                )
                pos_filter_options = ["All", *WAIVER_POSITIONS]
                with col_pos_filter:
                    if hasattr(st, "segmented_control"):
                        selected_waiver_pos = st.segmented_control(
                            "Position Filter",
                            options=pos_filter_options,
                            default="All",
                            key="waiver_pos_filter",
                        )
                        if selected_waiver_pos is None:
                            selected_waiver_pos = "All"
                    else:
                        selected_waiver_pos = st.radio(
                            "Position Filter",
                            options=pos_filter_options,
                            index=0,
                            horizontal=True,
                            key="waiver_pos_filter_radio",
                        )
                with col_stream_toggle:
                    streaming_focus = st.toggle(
                        "⚡ Streaming Focus (TE / K / DEF)",
                        value=False,
                        key="waiver_streaming_focus",
                    )
                with col_locked_toggle:
                    hide_locked_teams = st.checkbox(
                        "Hide Locked Teams",
                        value=bool(effective_locked_teams),
                        key="waiver_hide_locked",
                    )

                filtered_waiver_board = full_waiver_board.copy()
                if not filtered_waiver_board.empty:
                    if streaming_focus:
                        filtered_waiver_board = filtered_waiver_board[
                            filtered_waiver_board["Position"].isin(STREAMING_POSITIONS)
                        ]
                    elif selected_waiver_pos != "All":
                        filtered_waiver_board = filtered_waiver_board[
                            filtered_waiver_board["Position"] == selected_waiver_pos
                        ]
                    if hide_locked_teams:
                        filtered_waiver_board = filtered_waiver_board[
                            ~filtered_waiver_board["Is_Locked"]
                        ]
                    filtered_waiver_board = filtered_waiver_board.reset_index(drop=True)

                col_waiver_table, col_sim = st.columns([7, 3], gap="large")
                selected_row_idx = 0

                with col_waiver_table:
                    render_section_heading(
                        f"Top Available Free Agents & Streamers (Week {selected_week})",
                        level=3,
                    )
                    if streaming_focus:
                        st.caption(
                            "Streaming Focus active (TE / K / DEF) · Ranked by matchup-adjusted projections."
                        )
                    elif active_mode == "manual":
                        st.caption(
                            "Click any row to load into Simulate Add/Drop · Ranked by matchup-adjusted projections."
                        )
                    else:
                        st.caption(
                            "Ranked by matchup-adjusted projections · Compare Add/Drop Delta against your weakest rostered player at each position."
                        )

                    if filtered_waiver_board.empty:
                        st.info(
                            "No available free agents match the current filters. "
                            "Try switching to **All** positions, turning off **Hide Locked Teams**, "
                            "or loading live Yahoo waivers."
                        )
                    else:
                        waiver_display = pd.DataFrame(
                            {
                                "Player": filtered_waiver_board["Player"],
                                "Pos": filtered_waiver_board["Position"],
                                "Team": filtered_waiver_board["NFL_Team"],
                                "Matchup": filtered_waiver_board["Opponent"],
                                "Opp Def Rank": filtered_waiver_board["Opp_Def_Rank"].apply(
                                    lambda r: f"#{int(r)}"
                                ),
                                "Matchup Proj": filtered_waiver_board["Matchup_Proj"],
                                "Weakest Rostered": filtered_waiver_board["Weakest_Rostered_Proj"],
                                "Add/Drop Delta": filtered_waiver_board["Add_Drop_Delta"],
                            }
                        )

                        def _style_delta_cell(val):
                            try:
                                num = float(val)
                            except (TypeError, ValueError):
                                return ""
                            if num > 0:
                                return "color: #007230; background-color: rgba(127, 252, 151, 0.28); font-weight: 600;"
                            if num < 0:
                                return "color: #93000a;"
                            return ""

                        styled_waiver = waiver_display.style.map(
                            _style_delta_cell, subset=["Add/Drop Delta"]
                        )
                        table_event = st.dataframe(
                            styled_waiver,
                            width="stretch",
                            hide_index=True,
                            on_select="rerun",
                            selection_mode="single-row",
                            key="waiver_wire_table",
                            column_config={
                                "Opp Def Rank": st.column_config.TextColumn(
                                    "Opp Def", width="small"
                                ),
                                "Matchup Proj": st.column_config.NumberColumn(
                                    "Proj", format="%.1f pts", width="small"
                                ),
                                "Weakest Rostered": st.column_config.NumberColumn(
                                    "Weakest", format="%.1f pts", width="small"
                                ),
                                "Add/Drop Delta": st.column_config.NumberColumn(
                                    "Delta", format="%+.1f", width="small"
                                ),
                            },
                        )
                        sel_rows = (
                            getattr(getattr(table_event, "selection", None), "rows", None) or []
                        )
                        if sel_rows and 0 <= sel_rows[0] < len(filtered_waiver_board):
                            selected_row_idx = int(sel_rows[0])

                with col_sim:
                    with st.container(border=True):
                        render_section_heading("Simulate Add/Drop", level=3)
                        if filtered_waiver_board.empty:
                            st.caption(
                                "Select a position with available players to simulate a move."
                            )
                        else:
                            target_labels = [
                                f"{row['Player']} ({row['Position']} · {row['Matchup_Proj']:.1f} pts)"
                                for _, row in filtered_waiver_board.iterrows()
                            ]
                            chosen_target_label = st.selectbox(
                                "Selected Target",
                                options=target_labels,
                                index=selected_row_idx,
                                key=f"waiver_sim_target_select_{selected_waiver_pos}_{int(streaming_focus)}",
                            )
                            target_idx = target_labels.index(chosen_target_label)
                            target_row = filtered_waiver_board.iloc[target_idx]

                            if active_mode == "manual":
                                drop_candidates_df = league_roster.copy()
                                drop_candidates_df["_same_pos"] = (
                                    drop_candidates_df["Real_Pos"].astype(str).str.upper()
                                    == str(target_row["Position"]).upper()
                                )
                                drop_candidates_df = drop_candidates_df.sort_values(
                                    ["_same_pos", "Matchup_Proj", "Player"],
                                    ascending=[False, True, True],
                                ).reset_index(drop=True)

                                drop_labels = [
                                    f"{r['Player']} ({r['Fantasy_Slot']} · {float(r['Matchup_Proj']):.1f} pts)"
                                    for _, r in drop_candidates_df.iterrows()
                                ]
                                default_drop_idx = 0
                                weakest_name = str(target_row.get("Weakest_Rostered_Player") or "")
                                if weakest_name:
                                    for idx_d, r_d in drop_candidates_df.iterrows():
                                        if str(r_d["Player"]) == weakest_name:
                                            default_drop_idx = int(idx_d)
                                            break

                                chosen_drop_label = st.selectbox(
                                    "Drop Candidate",
                                    options=drop_labels,
                                    index=default_drop_idx,
                                    key=f"waiver_sim_drop_select_{target_row['Position']}",
                                )
                                drop_idx = drop_labels.index(chosen_drop_label)
                                drop_row = drop_candidates_df.iloc[drop_idx]

                                sim_delta = compute_add_drop_delta(
                                    target_row["Matchup_Proj"], drop_row["Matchup_Proj"]
                                )
                                delta_text = (
                                    f"**Net Projected Gain:** {sim_delta:+.1f} Projected Points "
                                    f"(Week {selected_week})"
                                )
                                if sim_delta > 0:
                                    st.success(delta_text)
                                elif sim_delta < 0:
                                    st.warning(delta_text)
                                else:
                                    st.info(delta_text)

                                if st.button(
                                    "Apply Swap to Roster",
                                    type="primary",
                                    width="stretch",
                                    key="waiver_apply_swap_btn",
                                ):
                                    drop_slot = str(drop_row.get("Fantasy_Slot") or "BN").upper()
                                    eligible_slots = get_eligible_slots_for_pos(
                                        target_row["Position"]
                                    )
                                    assigned_slot = (
                                        drop_slot if drop_slot in eligible_slots else "BN"
                                    )
                                    updated_entries = remove_manual_player(
                                        st.session_state.manual_roster_entries,
                                        str(drop_row["Player"]),
                                    )
                                    updated_entries = add_manual_player(
                                        updated_entries,
                                        player=str(target_row["Player"]),
                                        nfl_team=str(target_row["NFL_Team"]),
                                        real_pos=str(target_row["Position"]),
                                        fantasy_slot=assigned_slot,
                                        health_status=str(target_row.get("Status") or "Healthy"),
                                    )
                                    st.session_state.manual_roster_entries = updated_entries
                                    st.session_state["waiver_swap_feedback"] = (
                                        f"Swapped in **{target_row['Player']}** ({assigned_slot}) "
                                        f"for **{drop_row['Player']}** ({sim_delta:+.1f} projected pts in Week {selected_week})."
                                    )
                                    st.rerun()
                            else:
                                st.markdown(
                                    f"**Weakest Rostered ({target_row['Position']}):** "
                                    f"{target_row['Weakest_Rostered']}"
                                )
                                preview_delta = float(target_row["Add_Drop_Delta"])
                                preview_text = (
                                    f"**Net Projected Gain:** {preview_delta:+.1f} Projected Points "
                                    f"(Week {selected_week})"
                                )
                                if preview_delta > 0:
                                    st.success(preview_text)
                                elif preview_delta < 0:
                                    st.warning(preview_text)
                                else:
                                    st.info(preview_text)

                                if active_mode == "yahoo":
                                    st.caption(
                                        "Live Yahoo Sync is read-only. Switch to Manual Roster Builder to simulate roster swaps."
                                    )
                                st.button(
                                    "Simulate Swap in Manual Builder",
                                    width="stretch",
                                    key="waiver_switch_manual_btn",
                                    on_click=_set_fantasy_mode,
                                    args=("manual",),
                                )

            if active_mode == "yahoo":
                st.markdown(
                    "<br><small>[Fantasy data provided by Yahoo Fantasy](https://football.fantasysports.yahoo.com/)</small>",
                    unsafe_allow_html=True,
                )
            elif active_mode == "sleeper":
                st.markdown(
                    "<br><small>Roster synced via [Sleeper](https://sleeper.com/) public read-only API; player baselines provided by [nflverse](https://github.com/nflverse/nflverse-data).</small>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<br><small>Player baselines provided by [nflverse](https://github.com/nflverse/nflverse-data) public NFL stats.</small>",
                    unsafe_allow_html=True,
                )
        elif active_mode == "manual":
            st.info(
                "Your manual roster is currently empty. Add players above or click **Reset to Demo Roster** to run the lineup audit."
            )
