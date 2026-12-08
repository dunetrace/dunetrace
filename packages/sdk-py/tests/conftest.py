"""Suite-wide defaults for the SDK tests.

Implicit runs (dunetrace.implicit) are on by default for users, but every
test written before they existed assumes the attach-only behaviour: a patched
call outside a run records nothing. With implicit runs on, those tests left
implicit runs open on clients they never shut down; each closed on its idle
timer ~30s later and shipped from that leaked client while an unrelated test
was counting HTTP calls. Default them off here; tests/test_implicit_runs.py
clears every DUNETRACE_* variable in setUp, so it runs with the product
default (on).
"""

import os

os.environ.setdefault("DUNETRACE_IMPLICIT_RUNS", "0")

# Dunetrace() has no default endpoint: built with none it raises
# MissingEndpointError. Nearly every test here builds a client to exercise
# something else and mocks the HTTP layer, so give the suite an endpoint. It is
# a port nothing listens on, not the quickstart's localhost:8001: a client
# fetches policies and detector config at run start (no key needed), and a dev
# stack left running there would feed its policies into unrelated tests and
# collect their events. Tests of the unconfigured path clear it themselves
# (test_emitters.TestEndpointResolution; test_implicit_runs clears every
# DUNETRACE_* variable in setUp and passes its endpoint explicitly).
os.environ.setdefault("DUNETRACE_ENDPOINT", "http://127.0.0.1:9")


import threading  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_remote_config_fetch_outlives_its_test():
    """A run start spawns a short-lived thread that fetches policies and
    detector config. Left running past its test, it can call urlopen while the
    next test has patched it process-wide and consume that test's scripted
    responses. Against the closed port above it finishes in milliseconds."""
    yield
    for t in threading.enumerate():
        if t.name == "dunetrace-remote-config":
            t.join(timeout=2)
