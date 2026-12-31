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
    func_nodes = []
    for target_name in ("resolve_map_tiles", "build_nfl_map"):
        node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == target_name
        )
        func_nodes.append(
            ast.FunctionDef(
                name=node.name,
                args=node.args,
                body=node.body,
                decorator_list=[],
                returns=node.returns,
                type_comment=node.type_comment,
            )
        )
    module = ast.Module(body=func_nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    import urllib.parse

    namespace = {
        "folium": folium,
        "html_escape": html_escape,
        "urllib": urllib,
        "_get_configured_tile_proxy_url": lambda: "",
        "create_accessible_team_marker": create_accessible_team_marker,
        "add_map_a11y_attributes": add_map_a11y_attributes,
        "DEFAULT_MAP_ACCESSIBLE_TITLE": DEFAULT_MAP_ACCESSIBLE_TITLE,
    }
    exec(compile(module, str(APP_PATH), "exec"), namespace)
    return namespace["build_nfl_map"]


def test_single_h1_and_heading_hierarchy():
    _, tree = _parse_app_ast()
    heading_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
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
                heading_calls.append((node.lineno, name, text))

    heading_calls.sort(key=lambda item: item[0])

    st_titles = [c for c in heading_calls if c[1] == "st.title"]
    sidebar_titles = [c for c in heading_calls if c[1] == "st.sidebar.title"]
    sidebar_headers = [c for c in heading_calls if c[1] == "st.sidebar.header"]
    main_headers = [c for c in heading_calls if c[1] == "st.header"]
    main_subheaders = [c for c in heading_calls if c[1] == "st.subheader"]

    assert len(st_titles) == 1, f"Expected exactly 1 st.title (<h1>), found {st_titles}"
    assert len(sidebar_titles) == 0, f"st.sidebar.title emits duplicate <h1>: {sidebar_titles}"
    assert len(sidebar_headers) >= 1, "Expected st.sidebar.header (<h2>) as sidebar root heading"

    # Sidebar h3 headings must appear after st.sidebar.header
    first_sidebar_h2_line = sidebar_headers[0][0]
    sidebar_subheaders = [c for c in heading_calls if c[1] == "st.sidebar.subheader"]
    assert all(line > first_sidebar_h2_line for line, _, _ in sidebar_subheaders)

    # Top-level main sections must use st.header (<h2>)
    main_header_texts = " ".join(text for _, _, text in main_headers)
    for expected in [
        "Algorithmic Performance",
        "Interactive NFL Landscape",
        "Live Fantasy Intelligence",
        "Model Calibration & Accuracy Audit",
    ]:
        assert expected in main_header_texts, f"Expected '{expected}' in st.header calls"

    # Any main st.subheader (<h3>) must appear after a main st.header (<h2>)
    first_main_h2_line = main_headers[0][0]
    assert all(line > first_main_h2_line for line, _, _ in main_subheaders)


def test_sidebar_progress_bars_have_descriptive_text_labels():
    _, tree = _parse_app_ast()
    progress_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _dotted_call_name(node)
            if name in {"st.progress", "st.sidebar.progress"}:
                progress_calls.append(node)

    assert len(progress_calls) == 5, f"Expected 5 progress calls, found {len(progress_calls)}"
    for call in progress_calls:
        text_kw = next((kw for kw in call.keywords if kw.arg == "text"), None)
        assert text_kw is not None, f"Progress call at line {call.lineno} is missing text= label"
        literal = _extract_string_literals(text_kw.value)
        assert literal.strip(), f"Progress call at line {call.lineno} has empty text= label"


def test_fantasy_alerts_use_markdown_lists_without_unicode_bullets():
    _, tree = _parse_app_ast()
    alert_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _dotted_call_name(node)
            if name in {"st.error", "st.warning", "st.info"} and node.args:
                text = _extract_string_literals(node.args[0])
                alert_calls.append((node.lineno, name, text))

    # No alert may contain Unicode bullet glyphs
    for lineno, name, text in alert_calls:
        assert "•" not in text, f"{name} at line {lineno} still uses Unicode bullet glyph"

    # All five multi-item fantasy alerts must use heading + blank line + native Markdown list items
    expected_headings = [
        "STRUCTURAL BOTTLENECK: IR Overflow",
        "OPTIMIZATION: Open IR Slot Available",
        "SUBOPTIMAL DEPLOYMENT: Matchup/Sit Error Detected",
        "ACTION REQUIRED: Critical ",
        "LINEUP ALERT: Pre-Game Contingency Swap",
    ]
    for heading in expected_headings:
        matches = [c for c in alert_calls if heading in c[2]]
        assert len(matches) == 1, f"Expected 1 alert matching '{heading}', found {len(matches)}"
        _, _, body = matches[0]
        assert "\n\n- " in body, (
            f"Alert '{heading}' must separate heading and Markdown list with blank line"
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
