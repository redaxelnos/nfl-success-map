"""Pure session-state transition helpers for forecast controls and week sync.

Kept free of Streamlit imports so unit tests can verify team switches,
slider resets, live weather overrides, and week synchronization directly
without executing top-level ``app.py`` code.
"""

from collections.abc import Collection, Mapping, MutableMapping, Sequence
from typing import Any

DEFAULT_TEAM = "Kansas City Chiefs"

FORECAST_CONTROL_DEFAULTS: dict[str, Any] = {
    "inj_slider": 0,
    "wea_slider": 0,
    "trv_slider": 0,
    "apply_live_weather": False,
}


def init_forecast_session_state(
    state: MutableMapping[str, Any],
    default_week: int,
    default_team: str = DEFAULT_TEAM,
) -> None:
    """Ensure all forecast, team, and week session keys are initialized."""
    if "selected_team" not in state:
        state["selected_team"] = default_team
    if "sidebar_team_select" not in state:
        state["sidebar_team_select"] = state["selected_team"]
    if "selected_week" not in state:
        state["selected_week"] = default_week
    if "slate_week" not in state:
        state["slate_week"] = default_week
    for key, default_value in FORECAST_CONTROL_DEFAULTS.items():
        if key not in state:
            state[key] = default_value


def reset_forecast_controls_state(state: MutableMapping[str, Any]) -> None:
    """Reset manual forecast sliders and live weather override to defaults."""
    state["inj_slider"] = 0
    state["wea_slider"] = 0
    state["trv_slider"] = 0
    state["apply_live_weather"] = False


def handle_sidebar_team_change(state: MutableMapping[str, Any]) -> bool:
    """Sync ``selected_team`` from ``sidebar_team_select`` and reset on change."""
    new_team = state["sidebar_team_select"]
    changed = new_team != state.get("selected_team")
    state["selected_team"] = new_team
    if changed:
        reset_forecast_controls_state(state)
    return changed


def queue_map_team_selection(
    state: MutableMapping[str, Any],
    clicked_team: str | None,
) -> bool:
    """Queue a team switch from a Folium map click before ``st.rerun()``.

    Widget-bound keys (sliders, checkbox, sidebar selectbox) cannot be mutated
    after instantiation in Streamlit, so this sets ``selected_team`` and marks
    ``_pending_forecast_reset`` for ``sync_pending_team_and_forecast_state`` to
    apply at the start of the rerun before widgets are created.
    """
    if clicked_team and clicked_team != state.get("selected_team"):
        state["selected_team"] = clicked_team
        state["_pending_forecast_reset"] = True
        return True
    return False


def queue_power_rankings_selection(
    state: MutableMapping[str, Any],
    selected_team: str | None,
    selection_token: Any = None,
) -> bool:
    """Queue a team switch from the Power Rankings leaderboard before ``st.rerun()``.

    Deduplicates repeated reruns while a dataframe row remains selected via
    ``_last_handled_rankings_selection``, then delegates to
    ``queue_map_team_selection`` so the sidebar selector and forecast sliders
    stay synchronized.
    """
    if not selected_team:
        state["_last_handled_rankings_selection"] = None
        return False

    token = selected_team if selection_token is None else selection_token
    if state.get("_last_handled_rankings_selection") == token:
        return False

    state["_last_handled_rankings_selection"] = token
    return queue_map_team_selection(state, selected_team)


def sync_pending_team_and_forecast_state(
    state: MutableMapping[str, Any],
    team_names: Collection[str],
) -> bool:
    """Apply pending Weekly Slate or map selections before widget creation.

    Returns ``True`` if forecast controls were reset during synchronization.
    """
    reset_needed = bool(state.pop("_pending_forecast_reset", False))
    pending_selection = state.pop("_pending_slate_selection", None)

    if pending_selection is not None:
        target_team, target_week = pending_selection
        if target_team in team_names:
            if target_team != state.get("selected_team"):
                reset_needed = True
            state["selected_team"] = target_team
            state["sidebar_team_select"] = target_team
        if (
            isinstance(target_week, int)
            and not isinstance(target_week, bool)
            and 1 <= target_week <= 18
        ):
            state["slate_week"] = target_week
            state["selected_week"] = target_week
    elif state.get("sidebar_team_select") != state.get("selected_team"):
        state["sidebar_team_select"] = state["selected_team"]
        reset_needed = True

    if reset_needed:
        reset_forecast_controls_state(state)
    return reset_needed


def sync_week_from_sidebar(state: MutableMapping[str, Any]) -> int:
    """Copy sidebar ``selected_week`` to Weekly Slate ``slate_week``."""
    week = state["selected_week"]
    state["slate_week"] = week
    return week


def sync_week_from_slate(state: MutableMapping[str, Any]) -> int:
    """Copy Weekly Slate ``slate_week`` to sidebar ``selected_week``."""
    week = state["slate_week"]
    state["selected_week"] = week
    return week


def clamp_selected_week_for_bye(
    state: MutableMapping[str, Any],
    available_weeks: Sequence[int],
) -> int | None:
    """Clamp ``selected_week`` into ``available_weeks`` and report bye weeks.

    Preserves upcoming-week clamping (first available week >= requested, or the
    last available week if none remain). Returns the bye week number when
    clamping occurred or while ``slate_week`` points to a bye week for the
    active team; otherwise returns ``None``.
    """
    weeks = list(available_weeks) if available_weeks else list(range(1, 19))
    current_week = state["selected_week"]

    if current_week not in weeks:
        upcoming = [w for w in weeks if w >= current_week]
        state["selected_week"] = upcoming[0] if upcoming else weeks[-1]
        return int(current_week)

    slate_week = state.get("slate_week")
    if isinstance(slate_week, int) and not isinstance(slate_week, bool) and slate_week not in weeks:
        return slate_week

    return None


def resolve_live_weather_state(
    apply_live_weather: bool,
    weather_available: bool,
    live_weather: Mapping[str, Any] | None,
    manual_weather_val: float,
) -> tuple[bool, float]:
    """Compute ``(live_weather_override, active_wea_val)`` in one pass."""
    live_weather_override = (
        bool(apply_live_weather) and bool(weather_available) and live_weather is not None
    )
    active_wea_val = (
        float(live_weather["penalty"]) if live_weather_override else float(manual_weather_val)
    )
    return live_weather_override, active_wea_val
