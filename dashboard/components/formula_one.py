"""
formula_one.py: the look of the app (Formula 1 theme, or plain light when it is
switched off), its tables and the animated race. Presentation only: every
number is worked out elsewhere.

The Formula 1 colours are the app's own theme, in .streamlit/config.toml.
LIGHT below overrides them when the switch at the top right is off.
"""

import html
import json
from pathlib import Path

import pandas as pd

TEMPLATE = Path(__file__).resolve().parent / "race_animation.html"

# ---- Styles for both looks
COMMON = """
.st-key-f1_switch { position: fixed; top: .6rem; right: 3.5rem; z-index: 1000000; width: auto !important; }
.stApp .katex-display { overflow: visible; }

/* The title and the tabs stay at the top of the screen while the rest scrolls under them.
   --title-top: where the title stops. --title-height: its height, where the tabs stop.
   The title goes over Streamlit's header bar (z-index 999990) but under the theme switch
   and the full-screen race (1000000). */
:root { --title-top: 3.75rem; --title-size: clamp(1.2rem, 5vw, 1.75rem); }
[data-testid="stMainBlockContainer"] { padding-top: 3.75rem; }
div:has(> .st-key-frozen_title) { position: sticky; top: var(--title-top); z-index: 999991;
                                  height: var(--title-height); background: var(--page); }
.st-key-frozen_title { gap: 0; }
.st-key-frozen_title [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.stApp .st-key-frozen_title h1 { font-size: var(--title-size); line-height: 3.75rem; padding: 0; white-space: nowrap; }
[data-testid="stTabs"] div:has(> [role="tablist"]) { position: sticky; z-index: 999989; background: var(--page);
                                  top: calc(var(--title-top) + var(--title-height)); padding-top: .25rem; }
[data-testid="stMain"] { scroll-padding-top: calc(var(--title-top) + var(--title-height) + 4rem); }
/* With enough room beside the theme switch, the title moves up into the header bar */
@media (min-width: 1200px) { :root { --title-top: 0rem; --title-size: 2.25rem; } }

.data-scroll { overflow-x: auto; }
.data-table { width: 100%; border-collapse: collapse; font-size: .875rem; white-space: nowrap;
              font-variant-numeric: tabular-nums; color: var(--ink); }
.data-table :is(th, td) { padding: 8px 7px; text-align: right; border: 0; border-bottom: 1px solid var(--line); }
.data-table th { font-weight: 500; color: var(--muted); }
.data-table .left { text-align: left; }
.data-table tr.pick td { background: var(--pick); font-weight: 600; }
"""

# ---- Formula 1 look
FORMULA_ONE = """
:root { --ink: #f5f5f7; --muted: #a9a9b4; --line: #343442; --pick: #3a1a20;
        --page: #15151e; --title-height: 4.5rem; }
[data-testid="stHeader"] { background: #15151e; }
.stApp h1 { font-style: italic; font-weight: 800; }
.chequer { height: 12px; border-radius: 3px;
           background: repeating-conic-gradient(#f5f5f7 0 25%, #15151e 0 50%) 0 0 / 12px 12px; }
[data-testid="stMain"] h2 { font-style: italic; font-weight: 800; }
[data-testid="stMain"] h3 { border-left: 5px solid #ff2d20; padding: 4px 0 4px 12px; margin-bottom: .6rem; }
[class*="st-key-card_"], [data-testid="stExpander"] details { background: #1f1f2a; }
[data-testid="stMetric"] { background: #1f1f2a; border-top: 3px solid #ff2d20 !important; }
[data-testid="stCaptionContainer"] { opacity: 1; }
[data-testid="stCaptionContainer"] p { color: #b9b9c4; }
.f1-tower { width: 100%; border-collapse: separate; border-spacing: 0 5px; color: #f5f5f7;
            font-variant-numeric: tabular-nums; white-space: nowrap; }
.f1-tower th { text-align: right; padding: 2px 12px; font-weight: 500; font-size: .8rem; color: #a9a9b4; border: 0; }
.f1-tower td { text-align: right; padding: 9px 12px; background: #262633; border: 0; }
.f1-tower td:first-child { font-weight: 800; text-align: center; background: #f5f5f7; color: #15151e;
                           border-radius: 6px 0 0 6px; width: 46px; }
.f1-tower td:last-child { border-radius: 0 6px 6px 0; }
.f1-tower :is(th, td):is(:nth-child(2), :last-child) { text-align: left; }
.f1-tower td:nth-child(2) { font-weight: 700; }
"""

# ---- Plain light look, when the switch is off
LIGHT = """
:root { --ink: #191919; --muted: #666666; --line: #e2e4e8; --pick: #e8f1fc;
        --page: #ffffff; --title-height: 3.75rem; }
.stApp, [data-testid="stHeader"] { background: #ffffff; color: #191919; }
[data-testid="stSidebar"], [data-testid="stSidebarContent"] { background: #f5f6f8; }
.stApp :is(h1, h2, h3, p, li, strong, label, .katex, [data-testid="stMetricValue"]) { color: #191919; }
.stApp [data-testid="stCaptionContainer"] { opacity: 1; }
.stApp [data-testid="stCaptionContainer"] p { color: #666666; }
.stApp [role="tab"][aria-selected="true"] p { color: #d40600; }
.stApp button[kind="primary"] p { color: #ffffff; }
.stApp [data-baseweb="select"] > div { background: #ffffff; color: #191919; border-color: #e2e4e8; }
.stApp [data-baseweb="select"] svg, .stApp [data-testid="stTooltipIcon"] svg { color: #666666; stroke: #666666; }
.stApp [data-testid="stTooltipIcon"] svg, .stApp [data-testid="stTooltipHoverTarget"] svg { color: #666666 !important; stroke: #666666 !important; }
.stApp [data-testid="stRadio"] label:not(:has(input:checked)) > div:first-child { background: #ffffff; border: 1px solid #a5a5ad; }
.stApp [data-testid="stRadio"] label:not(:has(input:checked)) > div:first-child > div { background: #ffffff; }
.stApp [data-testid="stCheckbox"] label:not(:has(input:checked)) > div:first-child { background: #b4b4bd; }
[class*="st-key-card_"], [data-testid="stMetric"], [data-testid="stExpander"] details { border-color: #e2e4e8 !important; }
.stApp [data-testid="stExpander"] summary { background: #f5f6f8; color: #191919; }
.stApp [data-testid="stAlertContainer"] { border: 1px solid #e2e4e8; }
"""


# The tabs can be clicked from far down a page, so a new tab starts at its top. The
# listener is added once, however often the app reruns.
TAB_TO_TOP = """<script>
window.tabToTop ||= document.addEventListener("click", event => {
  if (event.target.closest('[role="tab"]'))
    document.querySelector('[data-testid="stMain"]').scrollTo({top: 0});
}) || true;
</script>"""


def css(f1):
    """The style sheet for the chosen look."""
    return f"<style>{COMMON}{FORMULA_ONE if f1 else LIGHT}</style>"


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
TEXT_COLUMNS = {"Model", "Test", "What it checks", "Result", "Expected effect", "Significant?",
                "Sign as expected?"}


def _cell(value, style):
    if not isinstance(value, str) and pd.isna(value):
        return "–"
    text = style.format(value) if isinstance(style, str) else style(value) if style else str(value)
    return html.escape(text)


def data_table(frame, formats=None, highlight=None, hide_index=False):
    """A table as HTML, so that it follows the theme switch.
    formats: one function for every column, or {column: format string or function}
    highlight: index label of one row to pick out"""
    formats = formats or {}
    align = {c: ' class="left"' if c in TEXT_COLUMNS else "" for c in frame.columns}
    head = "" if hide_index else f'<th class="left">{html.escape(str(frame.index.name or ""))}</th>'
    head += "".join(f"<th{align[c]}>{html.escape(str(c))}</th>" for c in frame.columns)
    body = ""
    for label, row in frame.iterrows():
        picked = ' class="pick"' if highlight is not None and label == highlight else ""
        cells = "" if hide_index else f'<td class="left">{html.escape(str(label))}</td>'
        cells += "".join(
            f"<td{align[c]}>{_cell(row[c], formats if callable(formats) else formats.get(c))}</td>"
            for c in frame.columns)
        body += f"<tr{picked}>{cells}</tr>"
    return (f'<div class="data-scroll"><table class="data-table"><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def tower(rows, colors):
    """Scoreboard as a timing tower. rows: DataFrame of text, best model first,
    indexed by model name."""
    head = "".join(f"<th>{html.escape(c)}</th>" for c in rows.columns)
    body = ""
    for place, (name, row) in enumerate(rows.iterrows(), start=1):
        cells = "".join(f"<td>{html.escape(str(v))}</td>" for v in row)
        body += (f'<tr><td>P{place}</td><td style="box-shadow: inset 5px 0 {colors[name]}">'
                 f"{html.escape(name)}</td>{cells}</tr>")
    return (f'<div class="data-scroll"><table class="f1-tower"><thead><tr><th></th><th>Model</th>'
            f"{head}</tr></thead><tbody>{body}</tbody></table></div>")


# --------------------------------------------------------------------------
# The animated race
# --------------------------------------------------------------------------
def race_page(curves, colors, dark, note, seconds, results):
    """The animated race, as a web page for st.iframe.
    curves: {model: Series of its cumulative lead over the naive forecast}
    note: what the result means, shown under the winner's name
    seconds: how long the race lasts
    results: key of the st.container holding the results. The page hides it
             until the race has been run, or skipped."""
    dates = next(iter(curves.values())).index
    runners = [{"name": name, "color": colors[name],
                "values": [round(float(v), 3) for v in series]}
               for name, series in curves.items()]
    runners.append({"name": "Naive", "color": colors["Naive"], "values": [0] * len(dates)})
    data = json.dumps({"dates": [f"{d.day} {d:%b %Y}" for d in dates], "runners": runners,
                       "note": note, "seconds": seconds, "results": results})
    page = TEMPLATE.read_text(encoding="utf-8").split("-->", 1)[1]     # drop the notes on top
    return page.replace("__THEME__", "dark" if dark else "light").replace("__DATA__", data)
