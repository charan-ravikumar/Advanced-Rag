"""The data side of the single final evaluation (eval/PREREGISTRATION_final.md, section 7 and Deviation (e)).

    python -m eval.final_test check                              # read-only: is the frozen code intact, what exists in the private folder
    python -m eval.final_test prepare --i-understand-this-is-final   # opens the official test set ONCE (eval.heldout.open_heldout) and derives the inputs

The official test file is read in exactly one place, ``prepare``, straight after ``eval.heldout.open_heldout`` has recorded the opening. Everything
the later steps need is DERIVED there and written to a private folder outside the repository (``~/.local/share/advrag/final_test``, never committed:
the repository is public and the test papers, questions and references must not be published):

* ``corpus_test.json``          the papers (title, abstract, full_text, figures_and_tables), questions stripped
* ``golden_set_test.json``      every question with its flags, gold spans and per-annotator references (``scripts/build_golden_v3.build``, the dev builder)
* ``references.json``           ``{"<paper>:<question>": references}`` as Qasper's evaluator reads them (and ``references_text_only.json``)
* ``derivation.json``           counts, the sha256 of the test file and of each derived file

A crash after the opening is repaired by ``prepare --repair``: it re-derives from the file that ``open_heldout`` already returned; it never opens again.

Frozen code: ``eval/heldout_freeze.json`` pins the code fingerprint (sha256 over all .py/.yaml files) of the commit the owner froze. Code written AFTER
the freeze (this module, the builder and the runners of the final run) cannot be part of that fingerprint, so ``frozen_code_check`` proves the
weaker, checkable thing: the tree at the frozen commit reproduces the frozen fingerprint, and since then ONLY new files were added (plus the one
test the freeze itself made stale). ``prepare`` passes the frozen fingerprint to ``open_heldout`` only when that proof holds."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PRIVATE_DIR = Path(os.environ.get("ADVRAG_FINAL_TEST_DIR", Path.home() / ".local" / "share" / "advrag" / "final_test"))
PREREG = ROOT / "eval" / "PREREGISTRATION_final.md"
ARMS = ("R0", "R4")
TOP_K, CANDIDATE_K = 10, 20
PURPOSE = "single final evaluation: frozen RAG (R4 + generator), B5 whole paper, R0 retrieval baseline (eval/PREREGISTRATION_final.md section 7, Deviation (e))"
FILES = ("corpus_test.json", "golden_set_test.json", "references.json", "references_text_only.json")
# Files that may differ from the frozen commit besides NEW files: the one unit test that asserted "no freeze file exists" (the freeze exists by the owner's request).
ALLOWED_MODIFIED = frozenset({"tests/unit/test_heldout.py"})


class FinalTestRefused(SystemExit):
    pass


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def fingerprint_at(rev: str) -> str:
    """The code fingerprint (``utils.fingerprint``) of the tree at commit ``rev``."""
    from utils.fingerprint import code_fingerprint

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "tree.tar"
        with open(archive, "wb") as f:
            subprocess.run(["git", "archive", rev], cwd=ROOT, check=True, stdout=f)
        with tarfile.open(archive) as tar:
            tar.extractall(Path(tmp) / "tree", filter="data")
        return code_fingerprint(Path(tmp) / "tree")


def changed_since(rev: str) -> dict[str, list[str]]:
    """``.py``/``.yaml`` files that differ from commit ``rev``: ``added`` (new, tracked or not), ``modified``, ``deleted``."""
    out: dict[str, list[str]] = {"added": [], "modified": [], "deleted": []}
    for line in _git("diff", "--name-status", "--no-renames", rev, "--", "*.py", "*.yaml").splitlines():
        status, path = line.split("\t", 1)
        out[{"A": "added", "M": "modified", "D": "deleted"}.get(status[0], "modified")].append(path)
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", "*.py", "*.yaml").splitlines()
    out["added"] += [p for p in untracked if p not in out["added"]]
    return out


def frozen_code_check(freeze_path: Path | None = None, *, search: int = 40, allowed_modified: frozenset[str] = ALLOWED_MODIFIED) -> dict:
    """Prove the code of the freeze is intact. Returns ``{"frozen_fingerprint", "commit", "added", "modified"}`` or refuses."""
    from eval import heldout as ho

    freeze_path = Path(freeze_path or ho.FREEZE_FILE)
    if not freeze_path.exists():
        raise FinalTestRefused(f"REFUSED: no freeze at {freeze_path}.")
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))["code_fingerprint"]
    commit = next((c for c in _git("rev-list", f"--max-count={search}", "HEAD").split() if fingerprint_at(c) == frozen), None)
    if commit is None:
        raise FinalTestRefused(f"REFUSED: no commit among the last {search} reproduces the frozen code fingerprint {frozen[:12]}.")
    changes = changed_since(commit)
    bad = changes["deleted"] + [p for p in changes["modified"] if p not in allowed_modified]
    if bad:
        raise FinalTestRefused(f"REFUSED: frozen code changed since {commit[:8]}: {sorted(bad)}")
    return {"frozen_fingerprint": frozen, "commit": commit, "added": sorted(changes["added"]), "modified": sorted(changes["modified"])}


# ---- derivation (pure: no I/O, no network) -----------------------------------------------------------------------------------------

def derive(raw: dict) -> dict:
    """``{"corpus", "golden", "references", "references_text_only"}`` from a Qasper-format file already in memory."""
    from unittest import mock

    from eval.official_metrics import references_of
    from scripts import build_golden_v3

    with mock.patch.object(build_golden_v3, "file_sha256", lambda path: "set by write_derived"):  # the dev builder hashes the DEV file: not wanted here
        corpus, golden = build_golden_v3.build(raw)
    refs = {f"{pid}:{qa['question_id']}": references_of(qa) for pid, paper in raw.items() for qa in paper.get("qas", [])}
    refs_text = {f"{pid}:{qa['question_id']}": references_of(qa, text_evidence_only=True) for pid, paper in raw.items() for qa in paper.get("qas", [])}
    return {"corpus": corpus, "golden": golden, "references": refs, "references_text_only": refs_text}


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_derived(raw_path: Path, raw: dict, *, directory: Path = PRIVATE_DIR) -> dict:
    d = derive(raw)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    golden = d["golden"]
    golden["inputs"] = {"test_file_sha256": _sha256(raw_path)}
    names = dict(zip(FILES, (d["corpus"], golden, d["references"], d["references_text_only"])))
    for name, payload in names.items():
        (directory / name).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    info = {"created_utc": datetime.now(timezone.utc).isoformat(), "test_file_sha256": golden["inputs"]["test_file_sha256"],
            "papers": golden["n_papers"], "questions": golden["n_questions"], "counts_per_flag": golden["counts_per_flag"], "answerability": golden["answerability"],
            "files_sha256": {name: _sha256(directory / name) for name in names}}
    (directory / "derivation.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def load_private(directory: Path = PRIVATE_DIR) -> dict:
    """The derived inputs of the later steps. Refuses when ``prepare`` has not run or a file changed since."""
    directory = Path(directory)
    info_path = directory / "derivation.json"
    if not info_path.exists():
        raise FinalTestRefused(f"REFUSED: {info_path} is missing: run `python -m eval.final_test prepare` first (it is the only door to the test set).")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    for name, sha in info["files_sha256"].items():
        if _sha256(directory / name) != sha:
            raise FinalTestRefused(f"REFUSED: {directory / name} changed since it was derived.")
    corpus, golden, refs, refs_text = (json.loads((directory / n).read_text(encoding="utf-8")) for n in FILES)
    return {"corpus": corpus, "golden": golden, "references": refs, "references_text_only": refs_text, "info": info, "directory": directory}


def prepare(*, confirmed: bool, repair: bool = False, directory: Path = PRIVATE_DIR) -> dict:
    from eval import heldout as ho

    check = frozen_code_check()
    data_dir = ho.data_dir()
    if repair:
        if not ho.openings(directory=data_dir):
            raise FinalTestRefused("REFUSED: --repair re-derives after an opening; the set has not been opened.")
        raw_path = data_dir / ho.TEST_FILE
    else:
        if (Path(directory) / "derivation.json").exists():
            raise FinalTestRefused("REFUSED: the inputs were derived already (use --repair only to rebuild them after a crash).")
        raw_path = ho.open_heldout(confirmed=confirmed, arms=ARMS, top_k=TOP_K, candidate_k=CANDIDATE_K, preregistration=PREREG, purpose=PURPOSE,
                                   directory=data_dir, fingerprint=check["frozen_fingerprint"])
    raw = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    info = write_derived(raw_path, raw, directory=directory)
    return {"frozen_code": check, "derived": info}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    p = sub.add_parser("prepare")
    p.add_argument("--i-understand-this-is-final", dest="final", action="store_true")
    p.add_argument("--repair", action="store_true")
    args = ap.parse_args(argv)
    if args.command == "check":
        print(json.dumps(frozen_code_check() | {"private_dir": str(PRIVATE_DIR), "derived": (PRIVATE_DIR / "derivation.json").exists()}, indent=2))
        return 0
    result = prepare(confirmed=args.final, repair=args.repair)
    print(json.dumps({"frozen_code": {k: v for k, v in result["frozen_code"].items() if k != "added"} | {"n_added": len(result["frozen_code"]["added"])},
                      "derived": {k: v for k, v in result["derived"].items() if k != "files_sha256"}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
