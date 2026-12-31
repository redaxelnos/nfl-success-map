"""Unit tests for forecast state synchronization and sidebar control ordering.

All behavioral tests exercise ``forecast_state`` directly without importing
``app.py`` at module top level; wiring and widget-order checks parse ``app.py``
statically via ``ast``.
"""

import ast
from pathlib import Path

from forecast_state import (
    DEFAULT_TEAM,
    clamp_selected_week_for_bye,
    handle_sidebar_team_change,
    init_forecast_session_state,
    queue_map_team_selection,
    reset_forecast_controls_state,
    resolve_live_weather_state,
    sync_pending_team_and_forecast_state,
    sync_week_from_sidebar,
    sync_week_from_slate,
)

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
SAMPLE_TEAMS = ["Kansas City Chiefs", "Buffalo Bills", "Philadelphia Eagles"]


def _make_dirty_state(team: str = "Kansas City Chiefs", week: int = 5) -> dict:
    return {
        "selected_team": team,
        "sidebar_team_select": team,
        "selected_week": week,
        "slate_week": week,
        "inj_slider": 7,
        "wea_slider": 6,
        "trv_slider": 4,
        "apply_live_weather": True,
    }


def test_init_forecast_session_state_sets_defaults_without_overwriting():
    state: dict = {"selected_team": "Buffalo Bills", "inj_slider": 3}
    init_forecast_session_state(state, default_week=4)

    assert state["selected_team"] == "Buffalo Bills"
    assert state["sidebar_team_select"] == "Buffalo Bills"
    assert state["selected_week"] == 4
    assert state["slate_week"] == 4
    assert state["inj_slider"] == 3
    assert state["wea_slider"] == 0
    assert state["trv_slider"] == 0
    assert state["apply_live_weather"] is False

    fresh: dict = {}
    init_forecast_session_state(fresh, default_week=1)
    assert fresh["selected_team"] == DEFAULT_TEAM
    assert fresh["sidebar_team_select"] == DEFAULT_TEAM


def test_reset_forecast_controls_clears_sliders_and_live_weather():
    state = _make_dirty_state()
    reset_forecast_controls_state(state)

    assert state["inj_slider"] == 0
    assert state["wea_slider"] == 0
    assert state["trv_slider"] == 0
    assert state["apply_live_weather"] is False


def test_sidebar_team_change_resets_forecast_controls():
    state = _make_dirty_state("Kansas City Chiefs", week=5)
    state["sidebar_team_select"] = "Buffalo Bills"

    changed = handle_sidebar_team_change(state)

    assert changed is True
    assert state["selected_team"] == "Buffalo Bills"
    assert state["inj_slider"] == 0
    assert state["wea_slider"] == 0
    assert state["trv_slider"] == 0
    assert state["apply_live_weather"] is False


def test_sidebar_team_change_same_team_preserves_controls():
    state = _make_dirty_state("Kansas City Chiefs", week=5)

    changed = handle_sidebar_team_change(state)

    assert changed is False
    assert state["inj_slider"] == 7
    assert state["wea_slider"] == 6
    assert state["trv_slider"] == 4
    assert state["apply_live_weather"] is True


def test_pending_slate_selection_resets_controls_when_team_changes():
    state = _make_dirty_state("Kansas City Chiefs", week=3)
    state["_pending_slate_selection"] = ("Philadelphia Eagles", 8)

    was_reset = sync_pending_team_and_forecast_state(state, SAMPLE_TEAMS)

    assert was_reset is True
    assert "_pending_slate_selection" not in state
    assert state["selected_team"] == "Philadelphia Eagles"
    assert state["sidebar_team_select"] == "Philadelphia Eagles"
    assert state["selected_week"] == 8
    assert state["slate_week"] == 8
    assert state["inj_slider"] == 0
    assert state["wea_slider"] == 0
    assert state["trv_slider"] == 0
    assert state["apply_live_weather"] is False


def test_pending_slate_selection_same_team_preserves_controls_and_syncs_week():
    state = _make_dirty_state("Kansas City Chiefs", week=3)
    state["_pending_slate_selection"] = ("Kansas City Chiefs", 9)

    was_reset = sync_pending_team_and_forecast_state(state, SAMPLE_TEAMS)

    assert was_reset is False
    assert state["selected_week"] == 9
    assert state["slate_week"] == 9
    assert state["inj_slider"] == 7
    assert state["wea_slider"] == 6
    assert state["trv_slider"] == 4
    assert state["apply_live_weather"] is True


def test_map_team_click_queues_reset_and_clears_controls_on_rerun():
    state = _make_dirty_state("Kansas City Chiefs", week=6)

    # Same team or None should be a no-op
    assert queue_map_team_selection(state, None) is False
    assert queue_map_team_selection(state, "Kansas City Chiefs") is False
    assert state["inj_slider"] == 7

    # Clicking a new team updates selected_team and queues reset for rerun
    assert queue_map_team_selection(state, "Buffalo Bills") is True
    assert state["selected_team"] == "Buffalo Bills"
    assert state["_pending_forecast_reset"] is True

    # On rerun before widgets instantiate, pending reset clears all controls
    was_reset = sync_pending_team_and_forecast_state(state, SAMPLE_TEAMS)
    assert was_reset is True
    assert "_pending_forecast_reset" not in state
    assert state["sidebar_team_select"] == "Buffalo Bills"
    assert state["inj_slider"] == 0
    assert state["wea_slider"] == 0
    assert state["trv_slider"] == 0
    assert state["apply_live_weather"] is False


def test_bidirectional_week_synchronization():
    state = _make_dirty_state(week=4)

    # Sidebar Select Week -> Weekly Slate Week
    state["selected_week"] = 11
    assert sync_week_from_sidebar(state) == 11
    assert state["slate_week"] == 11

    # Weekly Slate Week -> Sidebar Select Week
    state["slate_week"] = 14
    assert sync_week_from_slate(state) == 14
    assert state["selected_week"] == 14


def test_bye_week_clamping_and_notice_lifecycle():
    # Team has a bye in Week 10
    available_weeks = [w for w in range(1, 19) if w != 10]
    state = _make_dirty_state(week=9)

    # User selects Week 10 in Weekly Slate -> syncs to selected_week -> clamps to Week 11
    state["slate_week"] = 10
    sync_week_from_slate(state)
    bye_week = clamp_selected_week_for_bye(state, available_weeks)

    assert bye_week == 10
    assert state["selected_week"] == 11
    assert state["slate_week"] == 10

    # On a subsequent rerun (e.g. slider drag) while slate stays on Week 10, notice persists
    assert clamp_selected_week_for_bye(state, available_weeks) == 10
    assert state["selected_week"] == 11

    # When user changes sidebar Select Week to Week 12, slate syncs and notice clears
    state["selected_week"] = 12
    sync_week_from_sidebar(state)
    assert clamp_selected_week_for_bye(state, available_weeks) is None
    assert state["slate_week"] == 12


def test_bye_week_clamping_past_last_available_week():
    available_weeks = [1, 2, 3, 4, 5]
    state = _make_dirty_state(week=5)
    state["slate_week"] = 18
    sync_week_from_slate(state)

    bye_week = clamp_selected_week_for_bye(state, available_weeks)

    assert bye_week == 18
    assert state["selected_week"] == 5


def test_resolve_live_weather_state():
    live_weather = {"temp": 34.0, "wind": 18.0, "condition": "Windy", "penalty": 4.5}

    # Live weather enabled & available -> overrides manual slider immediately
    assert resolve_live_weather_state(True, True, live_weather, 2) == (True, 4.5)

    # Live weather disabled -> uses manual slider value
    assert resolve_live_weather_state(False, True, live_weather, 6) == (False, 6.0)

    # Weather unavailable -> never overrides, falls back to manual slider
    assert resolve_live_weather_state(True, False, live_weather, 3) == (False, 3.0)
    assert resolve_live_weather_state(True, True, None, 3) == (False, 3.0)


def test_app_py_orders_live_weather_checkbox_above_slider_and_wires_week_callbacks():
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    checkbox_line = None
    wea_slider_line = None
    adjusted_odds_line = None
    week_callbacks: dict[str, str | None] = {}

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
        key_node = kw.get("key")
        key_val = (
            key_node.value
            if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str)
            else None
        )

        if node.func.attr == "checkbox" and key_val == "apply_live_weather":
            checkbox_line = node.lineno
        elif node.func.attr == "slider" and key_val == "wea_slider":
            wea_slider_line = node.lineno
        elif node.func.attr == "metric" and node.args:
            first_arg = node.args[0]
            if (
                isinstance(first_arg, ast.Constant)
                and isinstance(first_arg.value, str)
                and "Adjusted Playoff Odds" in first_arg.value
            ):
                adjusted_odds_line = node.lineno
        elif node.func.attr == "selectbox" and key_val in {"selected_week", "slate_week"}:
            cb_node = kw.get("on_change")
            week_callbacks[key_val] = cb_node.id if isinstance(cb_node, ast.Name) else None

    assert checkbox_line is not None, "apply_live_weather checkbox not found in app.py"
    assert wea_slider_line is not None, "wea_slider not found in app.py"
    assert adjusted_odds_line is not None, "Adjusted Playoff Odds metric not found in app.py"
    assert checkbox_line < wea_slider_line < adjusted_odds_line, (
        f"Expected apply_live_weather ({checkbox_line}) < wea_slider ({wea_slider_line}) "
        f"< Adjusted Playoff Odds ({adjusted_odds_line})"
    )

    assert week_callbacks.get("selected_week") == "on_sidebar_week_change"
    assert week_callbacks.get("slate_week") == "on_slate_week_change"
