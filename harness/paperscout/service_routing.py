"""Explicit local model routes, shared by launchers and SSH monitoring."""
from __future__ import annotations

import os
from urllib.parse import urlsplit

PROFILES = ("legacy", "replicas")
REPLICA_ENDPOINTS = {
    "PAPER_AGENT_V2_API_BASE": "http://127.0.0.1:9018/v1",
    "PAPER_AGENT_V2_SELECTOR_URL": "http://127.0.0.1:9013/classify",
}


def apply_service_profile(settings, profile):
    """Call after restoring the original model profile so it cannot overwrite routing."""
    if profile not in PROFILES:
        raise ValueError("Unknown service profile")
    result = dict(settings)
    if profile == "replicas":
        result.update(REPLICA_ENDPOINTS)
        os.environ.update(REPLICA_ENDPOINTS)
    return result


def uses_replica_gateway(environment=None):
    environment = os.environ if environment is None else environment
    for key, expected in REPLICA_ENDPOINTS.items():
        actual = urlsplit(environment.get(key, ""))
        target = urlsplit(expected)
        if actual.hostname in {"127.0.0.1", "localhost", "::1"} and actual.port == target.port:
            return True
    return False
