"""Regression tests for Folium map and local CSV loader caching in app.py."""

from __future__ import annotations

import ast
import math
import os
import urllib.parse
from html import escape as html_escape
from pathlib import Path
from unittest.mock import patch

import folium
import pandas as pd
import pytest
import streamlit as st

from a11y_helpers import (
    DEFAULT_MAP_ACCESSIBLE_TITLE,
    add_map_a11y_attributes,
    create_accessible_team_marker,
)
from nfl_utils import clean_abbr
from power_rankings import TEAM_CONF, TEAM_DIV

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "app.py"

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
    (
        "Buffalo Bills",
        42.7731,
        -78.7922,
        "https://a.espncdn.com/i/teamlogos/nfl/500/buf.png",
        3,
        8,
        "+5",
        ".467",
        78.0,
        78.0,
        "Highmark Stadium",
    ),
)


def _load_cached_app_helpers():
    """Extract and execute map + CSV loader functions from app.py with real Streamlit caches."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    wanted_funcs = {
        "_get_file_mtime_ns",
        "_record_provenance_issue",
        "load_team_data",
        "load_weekly_predictions_csv",
        "load_model_metrics_csv",
        "load_feature_weights_csv",
        "_get_configured_tile_proxy_url",
        "resolve_map_tiles",
        "build_travel_arc_points",
        "build_nfl_map",
    }
    wanted_assigns = {"_CREDENTIAL_QUERY_PARAMS"}

    selected_nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            selected_nodes.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in wanted_assigns for t in node.targets
        ):
            selected_nodes.append(node)

    module = ast.Module(body=selected_nodes, type_ignores=[])
    ast.fix_missing_locations(module)

    ns = {
        "os": os,
        "math": math,
        "urllib": urllib,
        "html_escape": html_escape,
        "folium": folium,
        "pd": pd,
        "st": st,
        "clean_abbr": clean_abbr,
        "TEAM_CONF": TEAM_CONF,
        "TEAM_DIV": TEAM_DIV,
        "DEFAULT_MAP_ACCESSIBLE_TITLE": DEFAULT_MAP_ACCESSIBLE_TITLE,
        "add_map_a11y_attributes": add_map_a11y_attributes,
        "create_accessible_team_marker": create_accessible_team_marker,
        "_NFL_RUNTIME_PROVENANCE_ISSUES": [],
    }
    exec(compile(module, str(APP_PATH), "exec"), ns)
    return ns


@pytest.fixture
def cached_ns():
    st.cache_data.clear()
    st.cache_resource.clear()
    ns = _load_cached_app_helpers()
    yield ns
    st.cache_data.clear()
    st.cache_resource.clear()


def test_build_nfl_map_is_cached_with_cache_resource_and_reused(cached_ns, monkeypatch):
    monkeypatch.delenv("TILE_PROXY_URL", raising=False)
    build_nfl_map = cached_ns["build_nfl_map"]

    orig_map = folium.Map
    with patch("folium.Map", side_effect=orig_map) as mock_map:
        m1 = build_nfl_map(
            SAMPLE_MARKERS,
            active_team="Kansas City Chiefs",
            opponent_team="Buffalo Bills",
        )
        m2 = build_nfl_map(
            SAMPLE_MARKERS,
            active_team="Kansas City Chiefs",
            opponent_team="Buffalo Bills",
        )
        m3 = build_nfl_map(
            SAMPLE_MARKERS,
            active_team="Buffalo Bills",
            opponent_team="Kansas City Chiefs",
        )

    assert m1 is m2
    assert m3 is not m1
    assert mock_map.call_count == 2


def test_load_team_data_caches_merges_once_and_invalidates_on_mtime(
    cached_ns, tmp_path, monkeypatch
):
    rank_csv = tmp_path / "team_rankings.csv"
    rank_csv.write_text(
        "abbr,Off,Def,TO,SOS,Rating,BasePlayoff\nKC,1,1,10,.500,1700,95.0\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    load_team_data = cached_ns["load_team_data"]
    orig_read_csv = pd.read_csv
    orig_merge = pd.merge

    with (
        patch.object(pd, "read_csv", side_effect=orig_read_csv) as mock_read,
        patch.object(pd, "merge", side_effect=orig_merge) as mock_merge,
    ):
        df1 = load_team_data()
        df2 = load_team_data()

        assert mock_read.call_count == 1
        assert mock_merge.call_count == 1
        assert float(df1.loc[df1["abbr"] == "KC", "Rating"].iloc[0]) == 1700.0
        assert float(df2.loc[df2["abbr"] == "KC", "Rating"].iloc[0]) == 1700.0

        # Mutating returned DataFrame must not corrupt cached DataFrame
        df1["adjusted_playoff"] = 12.3
        df3 = load_team_data()
        assert "adjusted_playoff" not in df3.columns
        assert mock_read.call_count == 1

        # Updating file content and mtime invalidates cache
        rank_csv.write_text(
            "abbr,Off,Def,TO,SOS,Rating,BasePlayoff\nKC,2,2,9,.510,1750,96.0\n",
            encoding="utf-8",
        )
        new_ns = os.stat(rank_csv).st_mtime_ns + 1_000_000_000
        os.utime(rank_csv, ns=(new_ns, new_ns))

        df4 = load_team_data()
        assert mock_read.call_count == 2
        assert mock_merge.call_count == 2
        assert float(df4.loc[df4["abbr"] == "KC", "Rating"].iloc[0]) == 1750.0


def test_load_team_data_missing_rankings_file_uses_base_data(cached_ns, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    load_team_data = cached_ns["load_team_data"]

    with patch.object(pd, "read_csv") as mock_read:
        df = load_team_data()

    assert len(df) == 32
    assert mock_read.call_count == 0


def test_local_csv_loaders_cache_invalidate_copy_and_handle_missing(cached_ns, tmp_path):
    preds_csv = tmp_path / "weekly_predictions.csv"
    preds_csv.write_text(
        "season,week,home_team,away_team,home_win_prob\n2026,1,LA,WSH,0.61\n",
        encoding="utf-8",
    )
    metrics_csv = tmp_path / "model_metrics.csv"
    metrics_csv.write_text(
        "date,accuracy,brier_score,log_loss\n2026-09-10,0.65,0.21,0.60\n",
        encoding="utf-8",
    )
    weights_csv = tmp_path / "feature_weights.csv"
    weights_csv.write_text(
        "Feature,Importance\nEPA,0.45\n",
        encoding="utf-8",
    )

    get_mtime = cached_ns["_get_file_mtime_ns"]
    load_preds = cached_ns["load_weekly_predictions_csv"]
    load_metrics = cached_ns["load_model_metrics_csv"]
    load_weights = cached_ns["load_feature_weights_csv"]

    # Missing file returns None mtime and empty DataFrame without raising
    missing_path = str(tmp_path / "does_not_exist.csv")
    assert get_mtime(missing_path) is None
    assert load_preds(missing_path, None).empty
    assert load_metrics(missing_path, None).empty
    assert load_weights(missing_path, None).empty

    orig_read_csv = pd.read_csv
    with patch.object(pd, "read_csv", side_effect=orig_read_csv) as mock_read:
        p_mtime = get_mtime(str(preds_csv))
        m_mtime = get_mtime(str(metrics_csv))
        w_mtime = get_mtime(str(weights_csv))

        # Repeated calls hit cache (1 read per loader) and normalize team abbreviations
        p1 = load_preds(str(preds_csv), p_mtime)
        p2 = load_preds(str(preds_csv), p_mtime)
        assert p1["home_team"].iloc[0] == "LAR"
        assert p1["away_team"].iloc[0] == "WAS"
        assert p1.equals(p2)

        m1 = load_metrics(str(metrics_csv), m_mtime)
        m1["Accuracy %"] = m1["accuracy"] * 100.0
        m2 = load_metrics(str(metrics_csv), m_mtime)
        assert "Accuracy %" not in m2.columns

        w1 = load_weights(str(weights_csv), w_mtime)
        w2 = load_weights(str(weights_csv), w_mtime)
        assert w1.equals(w2)

        assert mock_read.call_count == 3

        # Updating mtime invalidates cache
        metrics_csv.write_text(
            "date,accuracy,brier_score,log_loss\n2026-09-17,0.70,0.19,0.55\n",
            encoding="utf-8",
        )
        new_m_mtime = m_mtime + 1_000_000_000
        os.utime(metrics_csv, ns=(new_m_mtime, new_m_mtime))
        m3 = load_metrics(str(metrics_csv), get_mtime(str(metrics_csv)))
        assert float(m3["accuracy"].iloc[0]) == 0.70
        assert mock_read.call_count == 4


def _decorator_name(dec: ast.AST) -> str:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        return f"{target.value.id}.{target.attr}"
    if isinstance(target, ast.Name):
        return target.id
    return ""


def test_app_py_decorators_and_no_uncached_local_read_csv():
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

    # build_nfl_map must be decorated with @st.cache_resource(max_entries=32, show_spinner=False)
    build_map_node = funcs["build_nfl_map"]
    build_map_decs = [_decorator_name(d) for d in build_map_node.decorator_list]
    assert build_map_decs == ["st.cache_resource"]
    dec_call = build_map_node.decorator_list[0]
    assert isinstance(dec_call, ast.Call)
    kw = {k.arg: ast.literal_eval(k.value) for k in dec_call.keywords}
    assert kw == {"max_entries": 32, "show_spinner": False}

    # load_weekly_predictions_csv must have a single @st.cache_data(ttl=3600) decorator
    lwp_node = funcs["load_weekly_predictions_csv"]
    lwp_decs = [_decorator_name(d) for d in lwp_node.decorator_list]
    assert lwp_decs == ["st.cache_data"]
    lwp_dec = lwp_node.decorator_list[0]
    assert isinstance(lwp_dec, ast.Call)
    lwp_kw = {k.arg: ast.literal_eval(k.value) for k in lwp_dec.keywords}
    assert lwp_kw == {"ttl": 3600, "show_spinner": False}

    # Duplicate prediction loader and redundant secret wrapper must be removed
    assert "load_weekly_predictions" not in funcs
    assert "_safe_get_secret" not in funcs

    # No function in app.py may stack multiple @st.cache_data decorators
    for func_node in ast.walk(tree):
        if isinstance(func_node, ast.FunctionDef):
            cache_decs = [
                d for d in func_node.decorator_list if _decorator_name(d) == "st.cache_data"
            ]
            assert len(cache_decs) <= 1, f"{func_node.name} stacks {len(cache_decs)} @st.cache_data"

    # load_team_data must contain only a single pd.merge call
    merge_calls = [
        n
        for n in ast.walk(funcs["load_team_data"])
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "merge"
    ]
    assert len(merge_calls) == 1

    # Every local pd.read_csv call in app.py must live inside a @st.cache_data function
    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "pd"
            and node.func.attr == "read_csv"
        ):
            # Skip remote HTTP / StringIO helper calls
            arg0 = node.args[0] if node.args else None
            if isinstance(arg0, ast.Call):
                continue
            if isinstance(arg0, ast.Name) and arg0.id in {"url", "inj_url"}:
                continue

            # Walk ancestors to find enclosing FunctionDef with @st.cache_data
            cur: ast.AST | None = node
            enclosing_cached = False
            while cur is not None:
                if isinstance(cur, ast.FunctionDef) and any(
                    _decorator_name(d) == "st.cache_data" for d in cur.decorator_list
                ):
                    enclosing_cached = True
                    break
                cur = parent_map.get(cur)

            assert enclosing_cached, f"Uncached local pd.read_csv found at app.py:{node.lineno}"
