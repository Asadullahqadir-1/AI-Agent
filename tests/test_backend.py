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
