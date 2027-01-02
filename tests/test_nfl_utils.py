import importlib
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from nfl_utils import (
    LOCKED_ABBR_ALIASES,
    NFL_ABBR_MAP,
    clean_abbr,
    is_directional_win,
    to_espn_abbr,
)

ROOT_DIR = Path(__file__).resolve().parents[1]


def _import_update_model():
    """Import update_model even if optional training-only deps are absent."""
    try:
        return importlib.import_module("update_model")
    except ModuleNotFoundError:
        stub_names = [
            "nfl_data_py",
            "sklearn",
            "sklearn.linear_model",
            "sklearn.preprocessing",
            "sklearn.pipeline",
            "sklearn.model_selection",
            "sklearn.metrics",
        ]
        stubs = {}
        for name in stub_names:
            if name not in sys.modules:
                mod = types.ModuleType(name)
                if name == "sklearn.linear_model":
                    mod.LogisticRegressionCV = object
                    mod.RidgeCV = object
                elif name == "sklearn.preprocessing":
                    mod.StandardScaler = object
                elif name == "sklearn.pipeline":
                    mod.Pipeline = object
                elif name == "sklearn.model_selection":
                    mod.TimeSeriesSplit = object
                elif name == "sklearn.metrics":
                    mod.accuracy_score = object
                    mod.brier_score_loss = object
                    mod.log_loss = object
                stubs[name] = mod
        with mock.patch.dict(sys.modules, stubs):
            sys.modules.pop("update_model", None)
            return importlib.import_module("update_model")


def test_nfl_utils_has_no_heavy_imports():
    assert "streamlit" not in sys.modules or "streamlit" not in dir(sys.modules["nfl_utils"])
    assert "sklearn" not in dir(sys.modules["nfl_utils"])


def test_nfl_abbr_map_matches_original():
    assert NFL_ABBR_MAP == {
        "LA": "LAR",
        "OAK": "LV",
        "SD": "LAC",
        "WSH": "WAS",
        "STL": "LAR",
    }


def test_clean_abbr_normalizes_target_columns_and_ignores_missing():
    df = pd.DataFrame(
        {
            "home_team": ["LA", "OAK", "SD", "WSH", "STL", "KC"],
            "away_team": ["STL", "KC", "LA", "BUF", "OAK", "WAS"],
            "untouched": ["LA", "OAK", "SD", "WSH", "STL", "KC"],
        }
    )

    result = clean_abbr(df.copy(), ["home_team", "away_team", "nonexistent_col"])

    assert result["home_team"].tolist() == ["LAR", "LV", "LAC", "WAS", "LAR", "KC"]
    assert result["away_team"].tolist() == ["LAR", "KC", "LAR", "BUF", "LV", "WAS"]
    assert result["untouched"].tolist() == ["LA", "OAK", "SD", "WSH", "STL", "KC"]


@pytest.mark.parametrize(
    ("team_abbr", "expected"),
    [
        ("WAS", "WSH"),
        ("WSH", "WSH"),
        ("KC", "KC"),
        ("LAR", "LAR"),
        ("LV", "LV"),
    ],
)
def test_to_espn_abbr(team_abbr, expected):
    assert to_espn_abbr(team_abbr) == expected


def test_locked_abbr_aliases_preserves_legacy_pairs():
    assert LOCKED_ABBR_ALIASES == {
        "WSH": "WAS",
        "LAR": "LA",
        "LV": "OAK",
    }

    locked = set()
    for espn_abbr in ["WSH", "LAR", "LV", "KC"]:
        locked.add(espn_abbr)
        alias = LOCKED_ABBR_ALIASES.get(espn_abbr)
        if alias:
            locked.add(alias)

    assert locked == {"WSH", "WAS", "LAR", "LA", "LV", "OAK", "KC"}


@pytest.mark.parametrize(
    ("actual_margin", "projected_margin", "expected"),
    [
        (7.0, 3.5, True),
        (-3.0, -1.2, True),
        (7.0, -2.0, False),
        (-7.0, 2.0, False),
        (0.0, 0.0, True),
        (0.0, 0.4, True),
        (0.0, -0.4, True),
        (0.0, 0.6, False),
        (0.0, -1.0, False),
        (3.0, 0.0, False),
        (-3.0, 0.0, False),
    ],
)
def test_is_directional_win(actual_margin, projected_margin, expected):
    original = (
        (actual_margin > 0 and projected_margin > 0)
        or (actual_margin < 0 and projected_margin < 0)
        or (actual_margin == 0 and round(projected_margin) == 0)
    )
    assert is_directional_win(actual_margin, projected_margin) is expected
    assert is_directional_win(actual_margin, projected_margin) is original


def test_aggregate_team_side_matches_original_groupby_blocks():
    update_model = _import_update_model()

    pbp = pd.DataFrame(
        {
            "game_id": ["2025_01_KC_BUF"] * 4,
            "season": [2025] * 4,
            "week": [1] * 4,
            "posteam": ["KC", "KC", "BUF", "BUF"],
            "defteam": ["BUF", "BUF", "KC", "KC"],
            "epa": [0.5, 0.3, -0.2, 0.8],
            "early_pass_epa": [0.5, np.nan, -0.2, 0.8],
            "rush_epa": [np.nan, 0.3, 0.1, np.nan],
            "success": [1, 1, 0, 1],
            "is_explosive": [1, 0, 0, 1],
            "interception": [0, 0, 1, 0],
            "fumble": [0, 1, 0, 0],
            "fumble_lost": [0, 1, 0, 0],
        }
    )

    expected_off = (
        pbp.groupby(["game_id", "season", "week", "posteam"])
        .agg(
            off_epa=("epa", "mean"),
            off_early_pass_epa=("early_pass_epa", "mean"),
            off_rush_epa=("rush_epa", "mean"),
            off_success=("success", "mean"),
            off_explosive=("is_explosive", "mean"),
            off_ints=("interception", "sum"),
            off_fumbles=("fumble", "sum"),
            off_fumbles_lost=("fumble_lost", "sum"),
        )
        .reset_index()
        .rename(columns={"posteam": "team"})
    )

    expected_def = (
        pbp.groupby(["game_id", "season", "week", "defteam"])
        .agg(
            def_epa=("epa", "mean"),
            def_early_pass_epa=("early_pass_epa", "mean"),
            def_rush_epa=("rush_epa", "mean"),
            def_success=("success", "mean"),
            def_explosive=("is_explosive", "mean"),
            def_ints=("interception", "sum"),
            def_fumbles=("fumble", "sum"),
            def_fumbles_lost=("fumble_lost", "sum"),
        )
        .reset_index()
        .rename(columns={"defteam": "team"})
    )

    actual_off = update_model._aggregate_team_side(pbp, "posteam", "off")
    actual_def = update_model._aggregate_team_side(pbp, "defteam", "def")

    pd.testing.assert_frame_equal(actual_off, expected_off)
    pd.testing.assert_frame_equal(actual_def, expected_def)


def test_team_model_features_order_preserved():
    update_model = _import_update_model()

    assert update_model.TEAM_MODEL_FEATURES == (
        "off_early_pass_epa",
        "off_rush_epa",
        "off_success",
        "off_explosive",
        "def_early_pass_epa",
        "def_rush_epa",
        "def_success",
        "def_explosive",
        "exp_to_margin",
    )
