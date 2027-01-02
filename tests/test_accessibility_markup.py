import ast
from html import escape as html_escape
from pathlib import Path

import folium

from a11y_helpers import (
    DEFAULT_MAP_ACCESSIBLE_TITLE,
    add_map_a11y_attributes,
    create_accessible_team_marker,
)

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _parse_app_ast():
    source = APP_PATH.read_text(encoding="utf-8")
    return source, ast.parse(source, filename=str(APP_PATH))


def _dotted_call_name(node: ast.Call) -> str | None:
    parts = []
    curr = node.func
    while isinstance(curr, ast.Attribute):
        parts.append(curr.attr)
        curr = curr.value
    if isinstance(curr, ast.Name):
        parts.append(curr.id)
        return ".".join(reversed(parts))
    return None


def _extract_string_literals(node: ast.AST) -> str:
    """Concatenate all string constant fragments inside a string or f-string expression."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            part.value
            for part in node.values
            if isinstance(part, ast.Constant) and isinstance(part.value, str)
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _extract_string_literals(node.left) + _extract_string_literals(node.right)
    return ""


def _load_build_nfl_map():
    """Compile only build_nfl_map from app.py without executing top-level Streamlit calls."""
    _, tree = _parse_app_ast()
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "build_nfl_map"
    )
    func_node = ast.FunctionDef(
        name=func_node.name,
        args=func_node.args,
        body=func_node.body,
        decorator_list=[],
        returns=func_node.returns,
        type_comment=func_node.type_comment,
    )
    module = ast.Module(body=[func_node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "folium": folium,
        "html_escape": html_escape,
        "create_accessible_team_marker": create_accessible_team_marker,
        "add_map_a11y_attributes": add_map_a11y_attributes,
        "DEFAULT_MAP_ACCESSIBLE_TITLE": DEFAULT_MAP_ACCESSIBLE_TITLE,
        "resolve_map_tiles": lambda _url=None: ("CartoDB positron", None),
    }
    exec(compile(module, str(APP_PATH), "exec"), namespace)
    return namespace["build_nfl_map"]


def _kwarg_value(node: ast.Call, name: str) -> ast.AST | None:
    for kw in node.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _extract_heading_call(node: ast.Call) -> tuple[int, str, str] | None:
    """Normalize direct Streamlit heading calls and render_section_heading() calls."""
    name = _dotted_call_name(node)
    if name in {
        "st.title",
        "st.header",
        "st.subheader",
        "st.sidebar.title",
        "st.sidebar.header",
        "st.sidebar.subheader",
    }:
        text = _extract_string_literals(node.args[0]) if node.args else ""
        return (node.lineno, name, text)

    if name in {"render_section_heading", "a11y_helpers.render_section_heading"}:
        text_node = node.args[0] if node.args else _kwarg_value(node, "text")
        text = _extract_string_literals(text_node) if text_node is not None else ""
        level_node = _kwarg_value(node, "level")
        level = level_node.value if isinstance(level_node, ast.Constant) else 2
        sidebar_node = _kwarg_value(node, "sidebar")
        sidebar = bool(sidebar_node.value) if isinstance(sidebar_node, ast.Constant) else False
        prefix = "st.sidebar" if sidebar else "st"
        if level == 2:
            return (node.lineno, f"{prefix}.header", text)
        if level == 3:
            return (node.lineno, f"{prefix}.subheader", text)
        return (node.lineno, f"{prefix}.heading_level_{level}", text)

    return None


def test_single_h1_and_heading_hierarchy():
    _, tree = _parse_app_ast()
    heading_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            extracted = _extract_heading_call(node)
            if extracted is not None:
                heading_calls.append(extracted)

    heading_calls.sort(key=lambda item: item[0])

    st_titles = [c for c in heading_calls if c[1] == "st.title"]
    sidebar_titles = [c for c in heading_calls if c[1] == "st.sidebar.title"]
    sidebar_headers = [c for c in heading_calls if c[1] == "st.sidebar.header"]
    main_headers = [c for c in heading_calls if c[1] == "st.header"]
    main_subheaders = [c for c in heading_calls if c[1] == "st.subheader"]

    assert len(st_titles) == 1, f"Expected exactly 1 st.title (<h1>), found {st_titles}"
    assert len(sidebar_titles) == 0, f"st.sidebar.title emits duplicate <h1>: {sidebar_titles}"
    assert len(sidebar_headers) >= 1, "Expected sidebar <h2> heading as sidebar root heading"

    # Sidebar h3 headings must appear after sidebar h2
    first_sidebar_h2_line = sidebar_headers[0][0]
    sidebar_subheaders = [c for c in heading_calls if c[1] == "st.sidebar.subheader"]
    assert all(line > first_sidebar_h2_line for line, _, _ in sidebar_subheaders)

    # Top-level main sections across tabs must use h2 headings
    main_header_texts = " ".join(text for _, _, text in main_headers)
    for expected in [
        "Weekly Slate & Spread Edge Board",
        "Algorithmic Performance",
        "Interactive NFL Landscape",
        "Live Fantasy Intelligence",
        "Model Calibration & Accuracy Audit",
    ]:
        assert expected in main_header_texts, f"Expected '{expected}' in main h2 heading calls"

    # Any main h3 heading must appear after a main h2 heading (no skipped heading levels)
    first_main_h2_line = main_headers[0][0]
    assert all(line > first_main_h2_line for line, _, _ in main_subheaders), (
        f"Found main h3 heading before first h2 (line {first_main_h2_line}): {main_subheaders}"
    )


def test_sidebar_progress_bars_have_descriptive_text_labels():
    _, tree = _parse_app_ast()
    raw_progress_calls = []
    helper_progress_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _dotted_call_name(node)
            if name in {"st.progress", "st.sidebar.progress"}:
                raw_progress_calls.append(node)
            elif name in {"render_labeled_progress", "a11y_helpers.render_labeled_progress"}:
                helper_progress_calls.append(node)

    assert len(raw_progress_calls) == 0, (
        "All progress widgets in app.py must route through render_labeled_progress(); "
        f"found raw calls at lines {[c.lineno for c in raw_progress_calls]}"
    )
    assert len(helper_progress_calls) >= 3, (
        f"Expected at least 3 render_labeled_progress calls, found {len(helper_progress_calls)}"
    )
    for call in helper_progress_calls:
        text_node = call.args[1] if len(call.args) >= 2 else _kwarg_value(call, "text")
        assert text_node is not None, (
            f"render_labeled_progress at line {call.lineno} is missing text label"
        )
        literal = _extract_string_literals(text_node)
        assert literal.strip(), (
            f"render_labeled_progress at line {call.lineno} has empty text label"
        )


def test_segmented_controls_and_radios_do_not_hide_labels():
    _, tree = _parse_app_ast()
    hidden_visibility_calls = []
    helper_calls = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _dotted_call_name(node)
        if name in {
            "st.segmented_control",
            "st.sidebar.segmented_control",
            "st.radio",
            "st.sidebar.radio",
        }:
            vis_node = _kwarg_value(node, "label_visibility")
            if isinstance(vis_node, ast.Constant) and vis_node.value in {"collapsed", "hidden"}:
                hidden_visibility_calls.append((node.lineno, name, vis_node.value))
        elif name in {
            "render_labeled_segmented_control",
            "a11y_helpers.render_labeled_segmented_control",
        }:
            label_node = node.args[0] if node.args else _kwarg_value(node, "label")
            label = _extract_string_literals(label_node) if label_node is not None else ""
            assert label.strip(), (
                f"render_labeled_segmented_control at line {node.lineno} has empty label"
            )
            helper_calls.append((node.lineno, label))

    assert len(hidden_visibility_calls) == 0, (
        "No st.segmented_control or st.radio call in app.py may pass "
        'label_visibility="collapsed" or "hidden" (WCAG 2.2 SC 3.3.2); '
        f"found violations at {hidden_visibility_calls}"
    )

    helper_labels = {label for _, label in helper_calls}
    for expected_label in ("Roster Source Mode", "Scoring Format"):
        assert expected_label in helper_labels, (
            f"Expected '{expected_label}' to route through render_labeled_segmented_control(), "
            f"found labels {sorted(helper_labels)}"
        )


def test_fantasy_alerts_use_markdown_lists_without_unicode_bullets():
    _, tree = _parse_app_ast()
    direct_alert_calls = []
    helper_alert_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _dotted_call_name(node)
            if name in {"st.error", "st.warning", "st.info"} and node.args:
                text = _extract_string_literals(node.args[0])
                direct_alert_calls.append((node.lineno, name, text))
            elif name in {"render_bulleted_alert", "a11y_helpers.render_bulleted_alert"}:
                heading_node = (
                    node.args[1] if len(node.args) >= 2 else _kwarg_value(node, "heading")
                )
                items_node = node.args[2] if len(node.args) >= 3 else _kwarg_value(node, "items")
                heading = _extract_string_literals(heading_node) if heading_node is not None else ""
                items_text = []
                if isinstance(items_node, (ast.List, ast.Tuple)):
                    items_text = [_extract_string_literals(el) for el in items_node.elts]
                helper_alert_calls.append((node.lineno, name, heading, items_text))

    # No direct or helper alert may contain Unicode bullet glyphs
    for lineno, name, text in direct_alert_calls:
        assert "•" not in text, f"{name} at line {lineno} still uses Unicode bullet glyph"
    for lineno, name, heading, items_text in helper_alert_calls:
        assert "•" not in heading, f"{name} at line {lineno} heading contains Unicode bullet glyph"
        for item in items_text:
            assert "•" not in item, f"{name} at line {lineno} item contains Unicode bullet glyph"

    # All five multi-item fantasy alerts must route through render_bulleted_alert
    expected_headings = [
        "STRUCTURAL BOTTLENECK: IR Overflow",
        "OPTIMIZATION: Open IR Slot Available",
        "SUBOPTIMAL DEPLOYMENT: Matchup/Sit Error Detected",
        "ACTION REQUIRED: Critical ",
        "LINEUP ALERT: Pre-Game Contingency Swap",
    ]
    for heading in expected_headings:
        helper_matches = [c for c in helper_alert_calls if heading in c[2]]
        assert len(helper_matches) == 1, (
            f"Expected 1 render_bulleted_alert matching '{heading}', found {len(helper_matches)}"
        )
        _, _, _, items_text = helper_matches[0]
        assert len(items_text) >= 2, (
            f"Alert '{heading}' must pass at least 2 list items to render_bulleted_alert"
        )


def test_build_nfl_map_popup_uses_semantic_html_and_escapes_values():
    build_nfl_map = _load_build_nfl_map()
    sample_markers = (
        (
            "Baltimore Ravens",
            39.2779,
            -76.6227,
            "https://a.espncdn.com/i/teamlogos/nfl/500/bal.png",
            2,
            3,
            "+7",
            ".529",
            82.0,
            84.5,
            "M&T Bank Stadium",
        ),
        (
            "San Francisco <49ers>",
            37.4033,
            -121.9694,
            "https://a.espncdn.com/i/teamlogos/nfl/500/sf.png",
            2,
            5,
            "+7",
            ".564",
            85.0,
            88.0,
            "Levi's Stadium <script>alert(1)</script>",
        ),
    )

    m = build_nfl_map(sample_markers, active_team="Baltimore Ravens")
    markers = [child for child in m._children.values() if type(child) is folium.Marker]
    assert len(markers) == 2

    popups_html = []
    for marker in markers:
        popup = next(
            child for child in marker._children.values() if isinstance(child, folium.Popup)
        )
        popups_html.append(popup.html.render())

    for rendered in popups_html:
        assert "<h3" in rendered and "</h3>" in rendered
        assert "<ul" in rendered and "</ul>" in rendered
        assert "<li>" in rendered and "</li>" in rendered
        assert "<b>" not in rendered
        assert "<br>" not in rendered
        assert "<small>" not in rendered
        assert " | " not in rendered

    assert "M&amp;T Bank Stadium" in popups_html[0]
    assert "San Francisco &lt;49ers&gt;" in popups_html[1]
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in popups_html[1]
    assert "<script>alert(1)</script>" not in popups_html[1]
