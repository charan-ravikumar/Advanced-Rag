"""The page's look: one stylesheet and the header. Colours and fonts come from ``.streamlit/config.toml``; this adds what the theme cannot set.

Import-safe: nothing runs at import. Visual only: no text that tests or users depend on is changed or hidden; the CSS targets Streamlit's
``data-testid`` hooks, so an unknown selector after a Streamlit upgrade only loses a style, never content.
"""

from __future__ import annotations

from html import escape

ACCENT, ACCENT_2, MUTED = "#22d3ee", "#a78bfa", "#8b98a9"

CSS = f"""
<style>
:root {{ --acc: {ACCENT}; --acc2: {ACCENT_2}; --muted: {MUTED}; --line: rgba(148,163,184,.14); --glass: rgba(14,19,26,.62); }}

/* canvas: near-black with a faint grid and two soft glows */
[data-testid="stApp"] {{
  background:
    radial-gradient(1100px 520px at 8% -12%, rgba(34,211,238,.10), transparent 62%),
    radial-gradient(900px 480px at 108% -6%, rgba(167,139,250,.09), transparent 60%),
    linear-gradient(rgba(148,163,184,.035) 1px, transparent 1px) 0 0 / 44px 44px,
    linear-gradient(90deg, rgba(148,163,184,.035) 1px, transparent 1px) 0 0 / 44px 44px,
    #07090d;
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1120px; padding-top: 3rem; }}

/* header */
.rag-hero {{ margin: 0 0 .4rem; }}
.rag-eyebrow {{ font-family: "JetBrains Mono", monospace; font-size: .7rem; letter-spacing: .24em; text-transform: uppercase; color: var(--acc); opacity: .9; }}
.rag-eyebrow::before {{ content: ""; display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: .6rem; vertical-align: 1px;
  background: var(--acc); box-shadow: 0 0 10px var(--acc), 0 0 22px rgba(34,211,238,.45); animation: rag-pulse 2.6s ease-in-out infinite; }}
@keyframes rag-pulse {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: .35; }} }}
.rag-title {{ font-family: "Space Grotesk", sans-serif; font-weight: 600; font-size: clamp(2rem, 3.4vw, 2.85rem); line-height: 1.08; letter-spacing: -.025em;
  margin: .55rem 0 .55rem; background: linear-gradient(92deg, #f1f5f9 0%, #a5f3fc 48%, #c4b5fd 100%); -webkit-background-clip: text; background-clip: text; color: transparent; }}
.rag-sub {{ color: var(--muted); font-size: 1rem; line-height: 1.55; max-width: 62ch; margin: 0; }}
.rag-chips {{ display: flex; flex-wrap: wrap; gap: .45rem; margin-top: 1.05rem; }}
.rag-chip {{ font-family: "JetBrains Mono", monospace; font-size: .68rem; letter-spacing: .06em; color: #b9c4d2; padding: .3rem .65rem;
  border: 1px solid var(--line); border-radius: 999px; background: var(--glass); backdrop-filter: blur(6px); }}
.rag-rule {{ height: 1px; margin: 1.5rem 0 .2rem; background: linear-gradient(90deg, rgba(34,211,238,.55), rgba(167,139,250,.28) 40%, transparent 85%); }}

/* tabs: small monospace capitals, gradient underline */
[data-testid="stTabs"] [data-baseweb="tab-list"] {{ gap: .4rem; border-bottom: 1px solid var(--line); }}
[data-testid="stTab"] {{ padding: .55rem .85rem; background: transparent; }}
[data-testid="stTab"] p {{ font-family: "JetBrains Mono", monospace; font-size: .74rem; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); }}
[data-testid="stTab"][aria-selected="true"] p {{ color: #e6edf3; }}
[data-testid="stTab"]:hover p {{ color: #e6edf3; }}
[data-baseweb="tab-highlight"] {{ background: linear-gradient(90deg, var(--acc), var(--acc2)) !important; height: 2px; }}
[data-baseweb="tab-border"] {{ display: none; }}

/* buttons: hairline glass, glow on hover */
[data-testid="stBaseButton-secondary"] {{ background: var(--glass); border: 1px solid var(--line); color: #cbd5e1; transition: all .18s ease; }}
[data-testid="stBaseButton-secondary"]:hover {{ border-color: rgba(34,211,238,.55); color: #f1f5f9; box-shadow: 0 0 0 1px rgba(34,211,238,.18), 0 6px 24px -10px rgba(34,211,238,.55); }}
[data-testid="stBaseButton-secondary"] p {{ font-size: .86rem; }}

/* chat input: the focal point */
[data-testid="stChatInput"] > div, [data-testid="stChatInputTextArea"] {{ background: rgba(10,14,19,.85); }}
[data-testid="stChatInput"] > div {{ border: 1px solid rgba(34,211,238,.28); border-radius: .9rem;
  box-shadow: 0 0 0 1px rgba(34,211,238,.06), 0 10px 40px -18px rgba(34,211,238,.45); transition: box-shadow .2s ease, border-color .2s ease; }}
[data-testid="stChatInput"] > div:focus-within {{ border-color: rgba(34,211,238,.6); box-shadow: 0 0 0 1px rgba(34,211,238,.25), 0 12px 48px -14px rgba(34,211,238,.6); }}
[data-testid="stChatInputSubmitButton"] {{ background: linear-gradient(135deg, var(--acc), var(--acc2)); color: #05070a; }}
[data-testid="stBottom"] > div {{ background: transparent; }}

/* chat turns and cards */
[data-testid="stChatMessage"] {{ background: var(--glass); border: 1px solid var(--line); border-radius: .9rem; padding: 1rem 1.1rem; backdrop-filter: blur(6px); }}
[data-testid="stChatMessageAvatarUser"] {{ background: #131a23; color: var(--acc); border: 1px solid rgba(34,211,238,.35); }}
[data-testid="stChatMessageAvatarAssistant"] {{ background: linear-gradient(135deg, var(--acc), var(--acc2)); color: #05070a; box-shadow: 0 0 16px -4px rgba(34,211,238,.6); }}
[class*="st-key-srccard"] {{ background: rgba(10,14,19,.55); border-color: var(--line) !important; transition: border-color .18s ease; }}
[class*="st-key-srccard"]:hover {{ border-color: rgba(34,211,238,.35) !important; }}
[data-testid="stExpander"] details {{ border-color: var(--line); background: rgba(10,14,19,.4); }}
[data-testid="stExpander"] summary p {{ font-size: .85rem; color: var(--muted); }}
[data-testid="stAlert"] > div {{ border: 1px solid var(--line); backdrop-filter: blur(6px); }}
[data-testid="stMetric"] {{ background: var(--glass); border: 1px solid var(--line); border-radius: .8rem; padding: .85rem 1rem; }}
[data-testid="stMetricLabel"] p {{ font-family: "JetBrains Mono", monospace; font-size: .7rem; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); }}

/* quieter small print, labels and headings */
[data-testid="stCaptionContainer"] {{ color: #7d8a9b; }}
[data-testid="stWidgetLabel"] p {{ font-size: .82rem; letter-spacing: .01em; color: var(--muted); }}
[data-testid="stHeading"] h2, [data-testid="stHeading"] h3 {{ letter-spacing: -.015em; }}

/* sidebar: a thin status rail */
[data-testid="stSidebar"] {{ background: rgba(9,12,17,.92); border-right: 1px solid var(--line); }}
[data-testid="stSidebar"] [data-testid="stHeading"] h3 {{ font-family: "JetBrains Mono", monospace; font-size: .74rem; font-weight: 500; letter-spacing: .2em;
  text-transform: uppercase; color: var(--acc); }}

/* scrollbars and selection */
::selection {{ background: rgba(34,211,238,.28); }}
::-webkit-scrollbar {{ width: 8px; height: 8px; }}
::-webkit-scrollbar-thumb {{ background: #1b2430; border-radius: 8px; }}
::-webkit-scrollbar-thumb:hover {{ background: #263241; }}
</style>
"""


def header_html(title: str, subtitle: str, chips: list[str] | tuple[str, ...] = (), eyebrow: str = "Retrieval-augmented QA") -> str:
    """The page header as one HTML block (every text is escaped)."""
    chip_html = "".join(f'<span class="rag-chip">{escape(c)}</span>' for c in chips)
    return (f'<div class="rag-hero"><div class="rag-eyebrow">{escape(eyebrow)}</div><h1 class="rag-title">{escape(title)}</h1>'
            f'<p class="rag-sub">{escape(subtitle)}</p>' + (f'<div class="rag-chips">{chip_html}</div>' if chips else "") + '<div class="rag-rule"></div></div>')


def apply() -> None:
    """Inject the stylesheet (call once per run, after ``st.set_page_config``)."""
    import streamlit as st

    st.html(CSS)


def header(title: str, subtitle: str, chips: list[str] | tuple[str, ...] = ()) -> None:
    import streamlit as st

    st.html(header_html(title, subtitle, chips))
