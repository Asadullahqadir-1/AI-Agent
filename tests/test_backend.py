"""Run from the main folder with: python -m pytest   (no AI model is needed)"""
import time

import pytest
from fastapi.testclient import TestClient

from Backend import main
from Backend.dialer import DialerManager
from Backend.model_manager import ModelManager

client = TestClient(main.app)


def test_frontend_is_allowed_to_call_the_backend():
    reply = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert reply.headers["access-control-allow-origin"] == "http://localhost:5173"
    other = client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in other.headers


def test_a_stopped_call_stays_stopped(monkeypatch):
    monkeypatch.setattr("Backend.dialer.STEP_SECONDS", 0.05)
    dialer = DialerManager()
    call = dialer.start_call("+920000000000")
    assert dialer.stop_call(call)
    time.sleep(0.4)
    assert dialer.get_status(call)["status"] == "stopped"
    assert dialer.get_status(call)["transcript"] == []
    assert not dialer.stop_call(call)


def test_a_call_that_is_left_alone_completes(monkeypatch):
    monkeypatch.setattr("Backend.dialer.STEP_SECONDS", 0.01)
    dialer = DialerManager()
    call = dialer.start_call("+920000000000")
    time.sleep(0.3)
    assert dialer.get_status(call)["status"] == "completed"
    assert len(dialer.get_status(call)["transcript"]) == 2


@pytest.mark.parametrize("name", ["../secret", "..", ".", "", "/etc", "a/../../b"])
def test_model_names_cannot_leave_the_models_folder(tmp_path, monkeypatch, name):
    manager = ModelManager(str(tmp_path / "models"))
    (tmp_path / "secret").mkdir()
    with pytest.raises(ValueError):
        manager.local_path(name)
    monkeypatch.setattr(main, "model_manager", manager)
    assert client.post("/models/load", params={"name": name}).status_code == 400
    assert client.post("/models/download", params={"name": name}).status_code == 400
    assert client.post("/infer", json={"model_name": name, "prompt": "hi"}).status_code == 400


def test_ordinary_model_names_still_work(tmp_path):
    manager = ModelManager(str(tmp_path))
    assert manager.local_path("GPT-2 Medium") == str(tmp_path / "GPT-2 Medium")
    assert manager.local_path("microsoft/DialoGPT-medium").startswith(str(tmp_path))
