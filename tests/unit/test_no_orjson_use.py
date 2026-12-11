"""The orjson advisories in .github/pip-audit-ignore.txt are ignored because no project code calls orjson. Keep it that way."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("api", "app", "rag", "rag_core", "db", "eval", "scripts", "utils", "observability")


def test_no_project_code_uses_orjson_or_orjson_responses():
    offenders = [p.relative_to(ROOT).as_posix() for pkg in PACKAGES for p in (ROOT / pkg).rglob("*.py")
                 if "orjson" in p.read_text(encoding="utf-8", errors="replace").lower()]
    assert offenders == [], f"orjson is used here, so the orjson ignores in .github/pip-audit-ignore.txt no longer hold: {offenders}"
