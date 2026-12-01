"""The hosted copy: app/cloud_app.py starts the API beside the page and serves the Qwen3 collection. No process, network or model."""

import re
import sys
from pathlib import Path

import pytest

import app.bootstrap as bs
from app import ui_about
from config import cfg
from db import serving
from rag.concurrency import set_torch_threads
from rag_core.env import APP_VARIABLES

ROOT = Path(__file__).resolve().parents[2]


def pins(path: Path) -> dict:
    rows = (line.split("#")[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
    return {re.sub(r"[-_.]+", "-", r.split("==")[0]).lower(): r.split("==")[1].split()[0].rstrip(";") for r in rows if "==" in r}


def test_the_hosted_requirements_are_a_light_subset_of_the_lock():
    hosted, lock = pins(ROOT / "app" / "requirements.txt"), pins(ROOT / "requirements.lock")
    assert hosted and {n: v for n, v in hosted.items() if lock.get(n) != v} == {}
    assert not set(hosted) & {"torch", "transformers", "sentence-transformers", "chromadb"}
    assert {"streamlit", "fastapi", "uvicorn", "slowapi", "qdrant-client", "httpx", "numpy", "pyyaml", "python-dotenv"} <= set(hosted)


def test_the_hosted_copy_serves_qwen_and_the_configured_default_stays_minilm():
    env = bs.hosted_api_environment({"ADVRAG_STORE": "", "OTHER": "x"})
    assert env["ADVRAG_STORE"] == "qdrant" and env["OTHER"] == "x"
    assert serving.serving_target(cfg, env) == "dev200_qwen3" and serving.uses_remote_embedder(cfg, env)
    assert serving.serving_target(cfg, {}) == cfg.store.qdrant.serving == "dev200_minilm"
    assert bs.hosted_api_environment({"ADVRAG_SERVING": "full_qwen3"})["ADVRAG_SERVING"] == "full_qwen3"
    with pytest.raises(ValueError):
        serving.serving_target(cfg, {"ADVRAG_SERVING": "no_such_collection"})


def test_every_server_secret_is_one_the_api_reads():
    assert set(bs.SERVER_SECRET_NAMES) <= set(APP_VARIABLES)


class Process:
    def __init__(self, exits_with=None):
        self.returncode, self.terminated = exits_with, False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True


def start(env, answers, process=None, timeout_s=3.0):
    calls = []

    def popen(command, **kwargs):
        calls.append((command, kwargs))
        return process

    replies = iter(answers)
    result = bs.start_api_process(env, popen=popen, answers=lambda url: next(replies, False), sleep=lambda s: None, timeout_s=timeout_s)
    return result, calls


def test_no_process_is_started_for_a_remote_api_or_one_that_already_answers():
    assert start({"ADVRAG_API_URL": "https://api.example.org"}, []) == (None, [])
    assert start({}, [True]) == (None, [])


def test_the_api_starts_on_the_loopback_address_and_is_waited_for():
    process = Process()
    result, calls = start({"QDRANT_API_KEY": "k"}, [False, False, True], process)
    command, kwargs = calls[0]
    assert result is process and command[:4] == [sys.executable, "-m", "uvicorn", "api.main:app"]
    assert command[command.index("--host") + 1] == "127.0.0.1" and kwargs["env"]["ADVRAG_SERVING"] == "dev200_qwen3"
    assert kwargs["env"]["QDRANT_API_KEY"] == "k" and "k" not in command


def test_a_process_that_ends_or_stays_silent_is_an_error():
    with pytest.raises(RuntimeError, match="exit code 3"):
        start({}, [], Process(exits_with=3))
    silent = Process()
    with pytest.raises(RuntimeError, match="did not answer"):
        start({}, [], silent)
    assert silent.terminated


def test_importing_the_entry_point_does_nothing_and_it_runs_the_ordinary_page():
    import app.cloud_app as cloud

    text = Path(cloud.__file__).read_text(encoding="utf-8")
    assert 'if __name__ == "__main__":' in text and '"streamlit_app.py"' in text


def test_thread_setting_is_skipped_without_pytorch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch now raises ImportError
    set_torch_threads(1)


def test_the_about_tab_says_which_embedder_this_copy_uses():
    qwen = type("R", (), {"version_info": {"embedder": {"name": "@cf/qwen/qwen3-embedding-0.6b"}}})()
    minilm = type("R", (), {"version_info": {"embedder": {"name": "sentence-transformers/all-MiniLM-L6-v2"}}})()
    assert ui_about.serves_qwen(qwen) and not ui_about.serves_qwen(minilm)
    assert ui_about.QWEN_DECISION in ui_about.decisions(None, True) and ui_about.QWEN_DECISION not in ui_about.decisions(None)
    assert not any("in process with MiniLM" in d for d in ui_about.decisions(None, True))
    assert "(MiniLM)" in ui_about.ARCHITECTURE
