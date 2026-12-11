"""The page theme: header markup is escaped, the Streamlit config parses, and a local secrets file can never be committed."""

import subprocess
from pathlib import Path

import tomllib

from app import theme

ROOT = Path(__file__).resolve().parents[2]


def test_header_escapes_every_text():
    html = theme.header_html("<b>T</b>", "a & b", ["<x>"])
    assert "<b>T</b>" not in html and "&lt;b&gt;T&lt;/b&gt;" in html and "a &amp; b" in html and "&lt;x&gt;" in html


def test_header_without_chips_has_no_chip_row():
    assert "rag-chips" not in theme.header_html("T", "S") and "rag-chips" in theme.header_html("T", "S", ["c"])


def test_css_is_one_style_block():
    assert theme.CSS.strip().startswith("<style>") and theme.CSS.strip().endswith("</style>") and "{{" not in theme.CSS


def test_streamlit_config_parses_and_uses_the_theme_accent():
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["theme"]["base"] == "dark" and cfg["theme"]["primaryColor"].lower() == theme.ACCENT


def test_local_streamlit_secrets_are_git_ignored():
    out = subprocess.run(["git", "check-ignore", "-q", ".streamlit/secrets.toml"], cwd=ROOT, check=False)
    assert out.returncode == 0
