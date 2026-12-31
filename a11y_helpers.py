"""Shared WCAG 2.2 Level A & AA accessibility helpers for UI structure, map, iframes, and charts.

This module centralizes:
- Consistent `h2`/`h3` section headings preventing duplicate `h1` or skipped levels
  (SC 1.3.1; G141, H101).
- Labeled progress bars requiring non-empty accessible `text=` labels
  (SC 4.1.2; G108, ARIA14, avoiding F68/F111).
- Semantic Markdown bulleted alerts rendering native `<ul>`/`<li>` lists without
  Unicode bullet glyphs (SC 1.3.1; G115, avoiding F2).
- Unique, descriptive `alt` text for Folium team markers (SC 1.1.1, SC 2.4.6; H37, G94, G131).
- ARIA region labeling and frame titles for `st_folium` maps (SC 4.1.2, SC 1.1.1; ARIA6, ARIA14, G108).
- Consolidated non-visual analytics iframe hidden from assistive technology and tab order
  (SC 1.1.1, SC 4.1.2) with graceful cross-origin `window.frameElement` handling.
- Accessible chart wrappers pairing canvas charts with plain-text summaries and collapsible
  semantic HTML data tables (SC 1.1.1; G95, G92).
- Verified colorblind-safe chart palettes meeting >= 3.0:1 background and inter-series contrast
  and non-color-only captions (SC 1.4.11, SC 1.4.1; G209, G14).
"""

from __future__ import annotations

import html
import json
import math
from typing import Any, Mapping, Sequence

import folium
import pandas as pd
import streamlit as st
from branca.element import Template
from streamlit.components.v1 import html as st_components_html
from streamlit_folium import st_folium

# Verified WCAG 2.2 SC 1.4.11 colorblind-safe paired series palettes (>= 3.0:1 vs background
# and >= 3.0:1 inter-series contrast).
# Light mode (#FFFFFF bg): #002B5C (14.4:1 vs bg) and #D97706 (3.19:1 vs bg); pair contrast 4.52:1.
AUDIT_BAR_PALETTE_LIGHT: tuple[str, str] = ("#002B5C", "#D97706")
# Dark mode (#0E1117 bg): #2B6CB0 (3.70:1 vs bg) and #F6E05E (15.0:1 vs bg); pair contrast 4.06:1.
AUDIT_BAR_PALETTE_DARK: tuple[str, str] = ("#2B6CB0", "#F6E05E")

DEFAULT_ANALYTICS_IFRAME_TITLE = "Background analytics scripts (non-visual)"
DEFAULT_MAP_ACCESSIBLE_TITLE = (
    "Interactive NFL team landscape map showing 32 team locations, stadiums, and rankings"
)


# =====================================================================
# WCAG 2.2 COLOR CONTRAST & PALETTE HELPERS (SC 1.4.11, SC 1.4.1)
# =====================================================================
def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    if len(cleaned) != 6:
        raise ValueError(f"Expected 3- or 6-digit hex color, got {hex_color!r}")
    return int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16)


def relative_luminance(hex_color: str) -> float:
    """Compute WCAG 2.2 relative luminance for an sRGB hex color."""
    r, g, b = _hex_to_rgb(hex_color)

    def _linearize(channel: int) -> float:
        srgb = channel / 255.0
        if srgb <= 0.04045:
            return srgb / 12.92
        return ((srgb + 0.055) / 1.055) ** 2.4

    return 0.2126 * _linearize(r) + 0.7152 * _linearize(g) + 0.0722 * _linearize(b)


def contrast_ratio(color_a: str, color_b: str) -> float:
    """Compute WCAG 2.2 contrast ratio between two hex colors."""
    lum_a = relative_luminance(color_a)
    lum_b = relative_luminance(color_b)
    lighter = max(lum_a, lum_b)
    darker = min(lum_a, lum_b)
    return (lighter + 0.05) / (darker + 0.05)


def get_audit_bar_palette(theme: str = "light") -> list[str]:
    """Return a WCAG 2.2 AA (>= 3.0:1) colorblind-safe two-series palette."""
    if str(theme).strip().lower() == "dark":
        return list(AUDIT_BAR_PALETTE_DARK)
    return list(AUDIT_BAR_PALETTE_LIGHT)


def build_audit_chart_caption(
    expected_label: str = "Model Expectation",
    actual_label: str = "Actual Outcome",
) -> str:
    """Return a non-color-only caption identifying paired audit series by label (WCAG G14)."""
    return (
        f"This chart pairs **{expected_label}** (projected point margin) alongside "
        f"**{actual_label}** (final on-field margin) for each completed week. "
        "Closer bar heights in the same direction indicate a more accurate prediction."
    )


# =====================================================================
# CONSOLIDATED HIDDEN ANALYTICS IFRAME HELPER (SC 1.1.1, SC 4.1.2)
# =====================================================================
def build_hidden_analytics_html(
    script_snippets: str | Sequence[str],
    title: str = DEFAULT_ANALYTICS_IFRAME_TITLE,
) -> str:
    """Combine non-visual analytics scripts into one accessible-hidden HTML payload.

    Marks the iframe `aria-hidden="true"`, `tabindex="-1"`, and gives it a descriptive
    `title` when `window.frameElement` is accessible, while catching cross-origin
    SecurityErrors gracefully.
    """
    if isinstance(script_snippets, str):
        snippets = [script_snippets]
    else:
        snippets = [s for s in script_snippets if s and str(s).strip()]

    escaped_title = html.escape(title, quote=True)
    js_title = json.dumps(title)
    combined_scripts = "\n".join(s.strip() for s in snippets)

    return f"""<!DOCTYPE html>
<html lang="en" aria-hidden="true">
<head>
  <meta charset="utf-8" />
  <title>{escaped_title}</title>
</head>
<body aria-hidden="true">
<script>
  (function () {{
    var frameTitle = {js_title};
    try {{
      document.title = frameTitle;
      if (document.documentElement) {{
        document.documentElement.setAttribute("aria-hidden", "true");
      }}
      var frame = window.frameElement;
      if (frame) {{
        frame.setAttribute("title", frameTitle);
        frame.setAttribute("aria-hidden", "true");
        frame.setAttribute("tabindex", "-1");
      }}
    }} catch (_err) {{
      // Cross-origin frameElement access may be restricted by the host frame.
    }}
  }})();
</script>
{combined_scripts}
</body>
</html>"""


def render_hidden_analytics_iframe(
    script_snippets: str | Sequence[str],
    title: str = DEFAULT_ANALYTICS_IFRAME_TITLE,
) -> str:
    """Render consolidated non-visual analytics scripts in a single hidden iframe."""
    payload = build_hidden_analytics_html(script_snippets, title=title)
    st_components_html(payload, height=0)
    return payload


# =====================================================================
# FOLIUM MARKER & MAP ACCESSIBILITY HELPERS (SC 1.1.1, SC 2.4.6, SC 4.1.2)
# =====================================================================
def build_team_marker_alt(
    team: str,
    stadium: str,
    off_rank: int | str,
    def_rank: int | str,
    base_playoff: float | str | None = None,
) -> str:
    """Build a unique, descriptive `alt` attribute for an NFL team map marker (H37, G94, G131)."""
    team_clean = str(team).strip() or "NFL Team"
    stadium_clean = str(stadium).strip()
    rank_parts = [f"Offense #{off_rank}", f"Defense #{def_rank}"]
    if base_playoff is not None and str(base_playoff).strip() != "":
        rank_parts.append(f"Base Playoff {base_playoff}%")
    rank_summary = ", ".join(rank_parts)
    if stadium_clean:
        return f"{team_clean} - {stadium_clean} ({rank_summary})"
    return f"{team_clean} ({rank_summary})"


def create_accessible_team_marker(
    location: Sequence[float],
    logo_url: str,
    team: str,
    stadium: str,
    off_rank: int | str,
    def_rank: int | str,
    to_margin: str,
    sos: str,
    base_playoff: float | str,
    icon_size: tuple[int, int] = (32, 32),
    popup_max_width: int = 240,
    popup_html: str | None = None,
) -> folium.Marker:
    """Create a Folium team marker with unique Leaflet `alt` text and informative popup."""
    icon = folium.CustomIcon(logo_url, icon_size=icon_size)
    alt_text = build_team_marker_alt(
        team=team,
        stadium=stadium,
        off_rank=off_rank,
        def_rank=def_rank,
        base_playoff=base_playoff,
    )
    if popup_html is None:
        popup_html = (
            f"<b>{html.escape(str(team))}</b><br>"
            f"Off: #{html.escape(str(off_rank))} | Def: #{html.escape(str(def_rank))} | "
            f"TO: {html.escape(str(to_margin))}<br>"
            f"SOS: {html.escape(str(sos))} | Base Playoff: {html.escape(str(base_playoff))}%<br>"
            f"<small>{html.escape(str(stadium))}</small>"
        )
    return folium.Marker(
        location=list(location),
        icon=icon,
        tooltip=str(team),
        popup=folium.Popup(popup_html, max_width=popup_max_width),
        alt=alt_text,
    )


class _MapA11yElement(folium.MacroElement):
    """Folium MacroElement that injects ARIA region & iframe title setup into map JS."""

    _template = Template(
        """
        {% macro script(this, kwargs) %}
        (function () {
            var mapTitle = {{ this.js_title }};
            try {
                document.title = mapTitle;
                var mapContainer =
                    document.getElementById("map_div") ||
                    document.querySelector(".folium-map");
                if (mapContainer) {
                    mapContainer.setAttribute("role", "region");
                    mapContainer.setAttribute("aria-label", mapTitle);
                    mapContainer.setAttribute("aria-roledescription", "interactive map");
                }
            } catch (_domErr) {
                // Ignore DOM errors if map container is not yet mounted.
            }
            try {
                var frame = window.frameElement;
                if (frame) {
                    frame.setAttribute("title", mapTitle);
                    frame.setAttribute("aria-label", mapTitle);
                }
            } catch (_frameErr) {
                // Cross-origin frameElement access may be restricted by the host frame.
            }
        })();
        {% endmacro %}
        """
    )

    def __init__(self, title: str) -> None:
        super().__init__()
        self._name = "MapA11yElement"
        self.js_title = json.dumps(title)


def add_map_a11y_attributes(
    folium_map: folium.Map,
    title: str = DEFAULT_MAP_ACCESSIBLE_TITLE,
) -> folium.Map:
    """Attach ARIA region labeling and graceful iframe `title` setup to a Folium map.

    Attaches a lightweight `folium.MacroElement` directly to `folium_map` so that both
    `st_folium` and standalone Folium HTML execute it, while remaining cached inside
    `@st.cache_resource`.
    """
    folium_map.add_child(_MapA11yElement(title=title))
    return folium_map


def render_accessible_map(
    folium_map: folium.Map,
    folium_kwargs: Mapping[str, Any],
    title: str = DEFAULT_MAP_ACCESSIBLE_TITLE,
    description: str | None = None,
) -> Any:
    """Render a Folium map via `st_folium` with an accessible region label and description."""
    escaped_title = html.escape(title, quote=True)
    desc_text = (
        description
        or "Interactive map displaying all 32 NFL team locations, stadiums, and rankings. "
        "Select any team marker or use the Active Team dropdown above to inspect team details."
    )
    st.markdown(
        f'<div role="region" aria-label="{escaped_title}">'
        f'<p style="margin:0 0 0.25rem 0;font-size:0.875rem;opacity:0.85;">'
        f"{html.escape(desc_text)}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )
    return st_folium(folium_map, **dict(folium_kwargs))


# =====================================================================
# ACCESSIBLE STREAMLIT CHART HELPERS (SC 1.1.1; G95, G92)
# =====================================================================
def _format_cell_value(val: Any, max_decimals: int = 3) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, (int,)):
        return str(val)
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return "N/A"
        if val.is_integer():
            return f"{val:.1f}"
        formatted = f"{val:.{max_decimals}f}".rstrip("0").rstrip(".")
        return formatted
    try:
        if pd.isna(val):
            return "N/A"
    except (TypeError, ValueError):
        return str(val)
    return str(val)


def build_chart_summary(
    df: pd.DataFrame,
    title: str,
    summary_override: str | None = None,
    max_decimals: int = 2,
) -> str:
    """Generate a concise plain-text summary describing a chart's data (WCAG G95)."""
    if summary_override and summary_override.strip():
        return summary_override.strip()

    if df is None or df.empty:
        return f"{title}: No data points available."

    row_count = len(df)
    series_parts: list[str] = []
    for col in df.columns:
        numeric = pd.to_numeric(df[col], errors="coerce").dropna()
        if numeric.empty:
            continue
        latest_val = _format_cell_value(float(numeric.iloc[-1]), max_decimals=max_decimals)
        min_val = _format_cell_value(float(numeric.min()), max_decimals=max_decimals)
        max_val = _format_cell_value(float(numeric.max()), max_decimals=max_decimals)
        if row_count == 1 or min_val == max_val:
            series_parts.append(f"{col}: {latest_val}")
        else:
            series_parts.append(f"{col} ranges from {min_val} to {max_val} (latest {latest_val})")

    if not series_parts:
        return f"{title}: {row_count} entries."

    noun = "entry" if row_count == 1 else "entries"
    return f"{title} ({row_count} {noun}): " + "; ".join(series_parts) + "."


def build_semantic_table_html(
    df: pd.DataFrame,
    caption: str,
    index_label: str | None = None,
    summary_label: str = "View accessible data table",
    max_decimals: int = 3,
) -> str:
    """Render a collapsible semantic HTML `<table>` alternative for a chart (WCAG G92, H51, H39)."""
    escaped_summary = html.escape(summary_label)
    escaped_caption = html.escape(caption)

    if df is None or df.empty:
        return (
            f'<details style="margin:0.25rem 0 0.75rem 0;">'
            f'<summary style="cursor:pointer;font-size:0.875rem;">{escaped_summary}</summary>'
            f"<p>No data available for {escaped_caption}.</p>"
            f"</details>"
        )

    idx_header = index_label or (str(df.index.name) if df.index.name else "Category")
    col_headers = [html.escape(idx_header)] + [html.escape(str(c)) for c in df.columns]

    header_cells = "".join(
        f'<th scope="col" style="text-align:left;padding:0.35rem 0.6rem;'
        f'border-bottom:2px solid currentColor;">{col_h}</th>'
        for col_h in col_headers
    )

    body_rows: list[str] = []
    for idx_val, row in df.iterrows():
        row_header = (
            f'<th scope="row" style="text-align:left;padding:0.3rem 0.6rem;'
            f'border-bottom:1px solid rgba(128,128,128,0.35);font-weight:600;">'
            f"{html.escape(_format_cell_value(idx_val, max_decimals=max_decimals))}</th>"
        )
        data_cells = "".join(
            f'<td style="padding:0.3rem 0.6rem;border-bottom:1px solid rgba(128,128,128,0.35);">'
            f"{html.escape(_format_cell_value(row[col], max_decimals=max_decimals))}</td>"
            for col in df.columns
        )
        body_rows.append(f"<tr>{row_header}{data_cells}</tr>")

    table_html = (
        '<details style="margin:0.25rem 0 0.75rem 0;">'
        f'<summary style="cursor:pointer;font-size:0.875rem;font-weight:500;">'
        f"{escaped_summary}</summary>"
        '<div style="overflow-x:auto;margin-top:0.4rem;">'
        '<table style="width:100%;border-collapse:collapse;font-size:0.85rem;">'
        f'<caption style="text-align:left;font-weight:600;margin-bottom:0.35rem;">'
        f"{escaped_caption}</caption>"
        f"<thead><tr>{header_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
        "</div>"
        "</details>"
    )
    return table_html


def render_accessible_chart(
    chart_type: str,
    df: pd.DataFrame,
    *,
    title: str,
    summary: str | None = None,
    table_label: str | None = None,
    index_label: str | None = None,
    caption: str | None = None,
    max_decimals: int = 3,
    **chart_kwargs: Any,
) -> tuple[str, str]:
    """Render a Streamlit chart with a plain-text summary and collapsible semantic data table.

    Parameters
    ----------
    chart_type : {"bar", "line"}
        Which Streamlit chart widget to invoke.
    df : pd.DataFrame
        DataFrame passed directly to `st.bar_chart` or `st.line_chart`.
    title : str
        Human-readable chart title used in the text summary and table `<caption>`.
    summary : str, optional
        Optional domain-specific text summary; auto-generated from `df` when omitted.
    table_label : str, optional
        Label for the collapsible `<summary>` toggle.
    index_label : str, optional
        Column header for the DataFrame index in the semantic HTML table.
    caption : str, optional
        Optional `st.caption` rendered below the chart (e.g., series explanation).
    max_decimals : int
        Maximum decimal places when formatting numeric table cells.
    **chart_kwargs : Any
        Additional keyword arguments forwarded to `st.bar_chart` / `st.line_chart`.

    Returns
    -------
    tuple[str, str]
        The rendered plain-text summary and semantic HTML table markup.
    """
    chart_kind = str(chart_type).strip().lower()
    if chart_kind == "bar":
        st.bar_chart(df, **chart_kwargs)
    elif chart_kind == "line":
        st.line_chart(df, **chart_kwargs)
    else:
        raise ValueError(f"Unsupported chart_type {chart_type!r}; expected 'bar' or 'line'.")

    if caption:
        st.caption(caption)

    summary_text = build_chart_summary(
        df,
        title=title,
        summary_override=summary,
        max_decimals=min(max_decimals, 2) if summary is None else max_decimals,
    )
    st.caption(f"Chart summary: {summary_text}")

    toggle_label = table_label or f"View data table: {title}"
    table_html = build_semantic_table_html(
        df,
        caption=title,
        index_label=index_label,
        summary_label=toggle_label,
        max_decimals=max_decimals,
    )
    st.markdown(table_html, unsafe_allow_html=True)
    return summary_text, table_html


# =====================================================================
# HEADING, PROGRESS BAR, AND SEMANTIC ALERT HELPERS (SC 1.3.1, SC 4.1.2)
# =====================================================================
def render_section_heading(
    text: str,
    *,
    level: int = 2,
    sidebar: bool = False,
    **kwargs: Any,
) -> Any:
    """Render an accessible section heading (`h2` or `h3`) without emitting duplicate `h1`s.

    Parameters
    ----------
    text : str
        Non-empty heading text.
    level : {2, 3}, default 2
        Heading level (`2` -> `st.header`, `3` -> `st.subheader`). Level 1 is disallowed
        so the page retains a single `st.title` (`<h1>`) per WCAG 2.2 SC 1.3.1 (G141).
    sidebar : bool, default False
        When True, renders via `st.sidebar.header` / `st.sidebar.subheader`.
    **kwargs : Any
        Optional keyword arguments forwarded to Streamlit's heading widget.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Heading text must be a non-empty string.")
    if level not in (2, 3):
        raise ValueError(f"Unsupported heading level {level!r}; expected 2 or 3.")

    container = st.sidebar if sidebar else st
    if level == 2:
        return container.header(text, **kwargs)
    return container.subheader(text, **kwargs)


def render_labeled_progress(
    value: int | float,
    text: str,
    *,
    sidebar: bool = False,
) -> Any:
    """Render a Streamlit progress bar with a required descriptive `text=` label (SC 4.1.2).

    Enforces WCAG 2.2 SC 4.1.2 (technique G108, avoiding failures F68 and F111) by
    requiring a non-empty programmatic label for every progress widget.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Progress widget requires a non-empty descriptive text label.")
    label = text.strip()
    container = st.sidebar if sidebar else st
    return container.progress(value, text=label)


def format_bulleted_alert(
    heading: str,
    items: Sequence[str],
    *,
    icon: str = "",
) -> str:
    """Format a multi-item alert as a heading followed by a native Markdown list (SC 1.3.1).

    Separates the bold heading from `- ` list items with a blank line (`\\n\\n- `) so
    assistive technologies announce a semantic `<ul>`/`<li>` list instead of flat text
    with Unicode bullet glyphs (technique G115, avoiding failure F2).
    """
    if not isinstance(heading, str) or not heading.strip():
        raise ValueError("Alert heading must be a non-empty string.")

    cleaned_items: list[str] = []
    for raw_item in items:
        item_text = str(raw_item).strip()
        while item_text.startswith(("•", "-")):
            item_text = item_text[1:].strip()
        if item_text:
            cleaned_items.append(item_text)

    if not cleaned_items:
        raise ValueError("Alert must contain at least one non-empty list item.")

    heading_text = heading.strip()
    if not (heading_text.startswith("**") and heading_text.endswith("**")):
        heading_text = f"**{heading_text}**"
    prefix = f"{icon.strip()} " if icon and icon.strip() else ""
    bullet_lines = "\n".join(f"- {item}" for item in cleaned_items)
    return f"{prefix}{heading_text}\n\n{bullet_lines}"


def render_bulleted_alert(
    severity: str,
    heading: str,
    items: Sequence[str],
    *,
    icon: str = "",
) -> str:
    """Render a multi-item Streamlit alert with native Markdown list semantics."""
    body = format_bulleted_alert(heading, items, icon=icon)
    kind = str(severity).strip().lower()
    dispatch = {
        "error": st.error,
        "warning": st.warning,
        "info": st.info,
        "success": st.success,
    }
    if kind not in dispatch:
        raise ValueError(
            f"Unsupported alert severity {severity!r}; expected one of {sorted(dispatch)}."
        )
    dispatch[kind](body)
    return body
