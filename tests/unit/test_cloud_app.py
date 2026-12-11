"""The hosted copy: app/cloud_app.py starts the API beside the page and serves the frozen Snowflake/Qdrant collection. No process, network or model."""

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


def test_the_hosted_copy_serves_the_same_frozen_collection_as_everything_else():
    env = bs.hosted_api_environment({"ADVRAG_STORE": "", "OTHER": "x"})
    assert env["ADVRAG_STORE"] == "qdrant" and env["OTHER"] == "x" and "ADVRAG_SERVING" not in env  # nothing re-points the hosted copy
    assert serving.serving_target(cfg, env) == serving.serving_target(cfg, {}) == cfg.store.qdrant.serving == "dev281_arctic_headers"
    assert bs.hosted_api_environment({"ADVRAG_SERVING": "dev281_minilm_raw"})["ADVRAG_SERVING"] == "dev281_minilm_raw"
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
    assert command[command.index("--host") + 1] == "127.0.0.1" and kwargs["env"]["ADVRAG_STORE"] == "qdrant" and "ADVRAG_SERVING" not in kwargs["env"]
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


def test_the_about_tab_describes_the_served_configuration_not_a_local_model():
    assert ui_about.SERVED_DECISION in ui_about.decisions(None)
    text = " ".join(ui_about.decisions(None) + list(ui_about.LIMITATIONS) + list(ui_about.PRIVACY)) + ui_about.ARCHITECTURE
    assert "Arctic" in ui_about.ARCHITECTURE and "MiniLM" not in ui_about.ARCHITECTURE and "Qwen3" not in text and "Cloudflare" not in text
    assert "measured once on Qasper's official test set" in text and "older configurations" in text and "in process with MiniLM" not in text
