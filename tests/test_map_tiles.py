import ast
import pathlib
import re
import sys
import types
import urllib.parse
from html import escape as html_escape
from unittest.mock import MagicMock, patch

import folium
import pytest
from streamlit.testing.v1 import AppTest

from a11y_helpers import (
    DEFAULT_MAP_ACCESSIBLE_TITLE,
    add_map_a11y_attributes,
    create_accessible_team_marker,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "app.py"

FORBIDDEN_CREDENTIAL_PARAMS = ("key", "api_key", "apikey", "access_token", "token")

SAMPLE_MARKERS = (
    (
        "Kansas City Chiefs",
        39.0489,
        -94.4839,
        "https://a.espncdn.com/i/teamlogos/nfl/500/kc.png",
        4,
        2,
        "+8",
        ".488",
        92.0,
        92.0,
        "GEHA Field at Arrowhead",
    ),
)


def _assert_no_embedded_credentials(rendered_html: str) -> list[str]:
    tile_urls = re.findall(r'L\.tileLayer\(\s*"([^"]+)"', rendered_html)
    assert tile_urls, "Expected at least one L.tileLayer URL in rendered Folium HTML"
    for url in tile_urls:
        qs = {
            k.lower(): v
            for k, v in urllib.parse.parse_qs(
                urllib.parse.urlparse(url).query, keep_blank_values=True
            ).items()
        }
        for param in FORBIDDEN_CREDENTIAL_PARAMS:
            assert param not in qs, (
                f"Embedded credential query param '{param}' found in tileLayer URL: {url}"
            )
    return tile_urls


def _load_map_helpers(fake_secrets=None):
    """Extract and load tile/map helper functions from app.py without executing Streamlit top-level code."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    wanted_names = {
        "_CREDENTIAL_QUERY_PARAMS",
        "_get_configured_tile_proxy_url",
        "resolve_map_tiles",
        "build_travel_arc_points",
        "build_nfl_map",
    }
    selected_nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id in wanted_names for t in node.targets):
                selected_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_names:
            # Strip @st.cache_resource so unit tests don't share Streamlit cache across cases
            node.decorator_list = []
            selected_nodes.append(node)

    module = ast.Module(body=selected_nodes, type_ignores=[])
    ast.fix_missing_locations(module)

    fake_st = types.SimpleNamespace(secrets=fake_secrets if fake_secrets is not None else {})
    ns = {
        "os": __import__("os"),
        "math": __import__("math"),
        "urllib": urllib,
        "html_escape": html_escape,
        "folium": folium,
        "st": fake_st,
        "DEFAULT_MAP_ACCESSIBLE_TITLE": DEFAULT_MAP_ACCESSIBLE_TITLE,
        "add_map_a11y_attributes": add_map_a11y_attributes,
        "create_accessible_team_marker": create_accessible_team_marker,
    }
    exec(compile(module, str(APP_PATH), "exec"), ns)
    return ns


def test_app_source_contains_no_hardcoded_carto_key():
    source = APP_PATH.read_text(encoding="utf-8")
    assert not re.search(
        r"basemaps\.cartocdn\.com[^\n]*[?&](?:key|api_key|apikey|access_token|token)=",
        source,
        re.IGNORECASE,
    )


def test_build_nfl_map_default_uses_unauthenticated_cartodb_positron(monkeypatch):
    monkeypatch.delenv("TILE_PROXY_URL", raising=False)
    ns = _load_map_helpers()
    fig = ns["build_nfl_map"](SAMPLE_MARKERS)

    rendered_html = fig.get_root().render()
    tile_urls = _assert_no_embedded_credentials(rendered_html)
    assert any("basemaps.cartocdn.com" in u for u in tile_urls)


def test_build_nfl_map_accepts_valid_https_tile_proxy_url(monkeypatch):
    proxy_url = "https://tiles.example.com/carto/{z}/{x}/{y}.png"
    monkeypatch.setenv("TILE_PROXY_URL", proxy_url)
    ns = _load_map_helpers()
    fig = ns["build_nfl_map"](SAMPLE_MARKERS)

    rendered_html = fig.get_root().render()
    tile_urls = _assert_no_embedded_credentials(rendered_html)
    assert proxy_url in tile_urls


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://tiles.example.com/carto/{z}/{x}/{y}.png",
        "javascript:alert(1)",
        "https://tiles.example.com/carto/{z}/{x}/{y}.png?key=secret123",
        "https://tiles.example.com/carto/{z}/{x}/{y}.png?api_key=secret123",
        "https://tiles.example.com/carto/{z}/{x}/{y}.png?apikey=secret123",
        "https://tiles.example.com/carto/{z}/{x}/{y}.png?access_token=secret123",
        "https://tiles.example.com/carto/{z}/{x}/{y}.png?token=secret123",
        "https://tiles.example.com/carto/{z}/{x}/{y}.png?API_KEY=secret123",
        "https://user:pass@tiles.example.com/carto/{z}/{x}/{y}.png",
    ],
)
def test_resolve_map_tiles_rejects_insecure_or_credentialed_proxy_urls(monkeypatch, bad_url):
    monkeypatch.setenv("TILE_PROXY_URL", bad_url)
    ns = _load_map_helpers()

    tiles, attr = ns["resolve_map_tiles"]()
    assert tiles == "CartoDB positron"
    assert attr is None

    fig = ns["build_nfl_map"](SAMPLE_MARKERS)
    _assert_no_embedded_credentials(fig.get_root().render())


def test_resolve_map_tiles_reads_from_streamlit_secrets_and_handles_missing_secrets(monkeypatch):
    monkeypatch.delenv("TILE_PROXY_URL", raising=False)
    proxy_url = "https://proxy.example.org/tiles/{z}/{x}/{y}.png"
    ns = _load_map_helpers(fake_secrets={"TILE_PROXY_URL": proxy_url})
    assert ns["resolve_map_tiles"]() == (proxy_url, "CARTO")

    class BrokenSecrets:
        def get(self, *_args, **_kwargs):
            raise RuntimeError("No secrets file found")

    ns_broken = _load_map_helpers(fake_secrets=BrokenSecrets())
    assert ns_broken["resolve_map_tiles"]() == ("CartoDB positron", None)


def _build_fake_fantasy_module():
    fake_fantasy_module = types.ModuleType("fantasy_pipeline")
    fake_fantasy_module.fetch_complete_fantasy_state = lambda *args, **kwargs: (
        _ for _ in ()
    ).throw(FileNotFoundError("offline test"))
    fake_fantasy_module.get_allowed_league_ids = lambda *args, **kwargs: set()
    fake_fantasy_module.ROSTER_COLUMNS = [
        "League",
        "Fantasy_Team",
        "Player",
        "NFL_Team",
        "Real_Pos",
        "Fantasy_Slot",
        "Health_Status",
        "Player_ID",
    ]
    fake_fantasy_module.DEFAULT_LEAGUE_SETTINGS = {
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
    fake_fantasy_module.SLEEPER_SLOT_MAP = {
        "QB": "QB",
        "RB": "RB",
        "WR": "WR",
        "TE": "TE",
        "FLEX": "W/R/T",
        "SUPER_FLEX": "S-FLEX",
        "K": "K",
        "DEF": "DEF",
        "BN": "BN",
        "IR": "IR",
    }
    fake_fantasy_module.extract_sleeper_league_settings = lambda *args, **kwargs: dict(
        fake_fantasy_module.DEFAULT_LEAGUE_SETTINGS
    )
    fake_fantasy_module.normalize_sleeper_injury_status = lambda status: str(status or "Healthy")
    return fake_fantasy_module


def test_apptest_offline_rendered_map_has_no_credential_query_params(monkeypatch):
    monkeypatch.delenv("TILE_PROXY_URL", raising=False)
    captured_maps = []

    def fake_st_folium(fig, *args, **kwargs):
        captured_maps.append(fig)
        return {}

    fake_fantasy_module = _build_fake_fantasy_module()

    mock_response = MagicMock()
    mock_response.status_code = 503
    mock_response.json.return_value = {}

    with (
        patch.dict(sys.modules, {"fantasy_pipeline": fake_fantasy_module}),
        patch("streamlit.secrets", {}),
        patch("streamlit_folium.st_folium", side_effect=fake_st_folium),
        patch("a11y_helpers.st_folium", side_effect=fake_st_folium),
        patch("requests.get", return_value=mock_response),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.run()

    assert not at.exception, f"AppTest raised unexpected exceptions: {at.exception}"
    assert captured_maps, "Expected st_folium to be called with a folium.Map object"
    rendered_html = captured_maps[0].get_root().render()
    _assert_no_embedded_credentials(rendered_html)


@pytest.mark.parametrize(
    ("env_key", "fake_secrets"),
    [
        ("STITCH_TEST_CARTO_KEY_MARKER", {}),
        (None, {"CARTO_API_KEY": "STITCH_TEST_CARTO_KEY_MARKER"}),
        (None, {"carto": {"api_key": "STITCH_TEST_CARTO_KEY_MARKER"}}),
        (None, {"carto": {"key": "STITCH_TEST_CARTO_KEY_MARKER"}}),
        (None, {"carto": {"CARTO_API_KEY": "STITCH_TEST_CARTO_KEY_MARKER"}}),
    ],
)
@pytest.mark.parametrize(
    "proxy_url",
    [
        None,
        "https://tiles.example.com/carto/{z}/{x}/{y}.png?key=secret123",
    ],
)
def test_resolve_map_tiles_never_embeds_carto_api_key(
    monkeypatch, env_key, fake_secrets, proxy_url
):
    if env_key is None:
        monkeypatch.delenv("CARTO_API_KEY", raising=False)
    else:
        monkeypatch.setenv("CARTO_API_KEY", env_key)

    if proxy_url is None:
        monkeypatch.delenv("TILE_PROXY_URL", raising=False)
    else:
        monkeypatch.setenv("TILE_PROXY_URL", proxy_url)

    ns = _load_map_helpers(fake_secrets=fake_secrets)
    assert ns["resolve_map_tiles"]() == ("CartoDB positron", None)

    fig = ns["build_nfl_map"](SAMPLE_MARKERS)
    rendered_html = fig.get_root().render()
    tile_urls = _assert_no_embedded_credentials(rendered_html)
    assert tile_urls and all("STITCH_TEST_CARTO_KEY_MARKER" not in u for u in tile_urls)
    assert "STITCH_TEST_CARTO_KEY_MARKER" not in rendered_html


def test_apptest_offline_ignores_carto_api_key_in_env_and_secrets(monkeypatch):
    marker = "STITCH_TEST_CARTO_KEY_MARKER"
    monkeypatch.delenv("TILE_PROXY_URL", raising=False)
    monkeypatch.setenv("CARTO_API_KEY", marker)
    captured_maps = []

    def fake_st_folium(fig, *args, **kwargs):
        captured_maps.append(fig)
        return {}

    fake_fantasy_module = _build_fake_fantasy_module()

    mock_response = MagicMock()
    mock_response.status_code = 503
    mock_response.json.return_value = {}

    fake_secrets = {
        "CARTO_API_KEY": marker,
        "carto": {"api_key": marker, "key": marker, "CARTO_API_KEY": marker},
    }

    with (
        patch.dict(sys.modules, {"fantasy_pipeline": fake_fantasy_module}),
        patch("streamlit.secrets", fake_secrets),
        patch("streamlit_folium.st_folium", side_effect=fake_st_folium),
        patch("a11y_helpers.st_folium", side_effect=fake_st_folium),
        patch("requests.get", return_value=mock_response),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.run()

    assert not at.exception, f"AppTest raised unexpected exceptions: {at.exception}"
    assert captured_maps, "Expected st_folium to be called with a folium.Map object"
    rendered_html = captured_maps[0].get_root().render()
    tile_urls = _assert_no_embedded_credentials(rendered_html)
    assert tile_urls and all(marker not in u for u in tile_urls)
    assert marker not in rendered_html
