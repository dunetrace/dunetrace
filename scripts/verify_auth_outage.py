#!/usr/bin/env python3
"""
API-key authentication across a database outage, against a real Postgres.

Starts a throwaway Postgres container plus the real ingest and Customer API
processes (AUTH_MODE=prod), then drives them with both SDKs' durable emitters:

  1. HEALTHY.  Valid key stored; unknown, inactive and missing keys 401;
     insufficient scope 403; an SDK holding a bad key drops its batch.
  2. REFUSED.  Postgres stopped. Every authenticated route is 503 + Retry-After,
     a missing credential is still 401, and both SDKs keep their batch.
  3. RECOVERY. Postgres started again, services NOT restarted. Nothing was
     stored during the outage; both SDKs deliver the same event ids once each,
     and a key first seen during the outage gets its own rate limit back.
  4. HUNG.     Postgres paused (connections open, nothing answers: what a
     failover or a network partition looks like). The same, in bounded time.
  5. LOGS.     No key, password or database URL in either service's log.

A local simulation: it says nothing about a managed database's real failover.

Safety: only ever touches the container and processes it starts, on free
loopback ports. Services run from a temp directory, so no .env is read.

Usage (needs Docker, the services' Python deps, `npm ci` in packages/sdk-ts and
Node 22+ on PATH):
    python scripts/verify_auth_outage.py
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHONPATH = [
    str(ROOT / p)
    for p in (
        "packages/schemas-py",
        "packages/sdk-py",
        "services/explainer",
        "services/ingest",
        "services/api",
    )
]
sys.path[:0] = PYTHONPATH
CONTAINER = f"dunetrace-auth-outage-check-{uuid.uuid4().hex}"
IMAGE = "postgres:16-alpine"
# Longest a request may take while Postgres is hung. Several bounded lookups run
# in sequence, so this is well above one lookup's own deadline.
HUNG_LIMIT_S = 20.0
# A key provisioned below the default, to tell its own limit from the fallback.
LOW_RPM = 3

import asyncpg  # noqa: E402
from dunetrace.emitters import DurableRetryEmitter, HttpBatchingEmitter  # noqa: E402
from dunetrace.models import AgentEvent, EventType  # noqa: E402
from dunetrace_schemas.keys import KEY_LOOKUP_RETRY_AFTER_S  # noqa: E402

failures: list = []


def check(name: str, ok: bool, detail: object = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail != "" else ""))
    if not ok:
        failures.append(name)


def docker(*args: str) -> None:
    subprocess.run(["docker", *args], check=True, capture_output=True, timeout=60)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def request(method: str, url: str, body=None, key=None, timeout: float = HUNG_LIMIT_S):
    """(status, headers, text, seconds). status is None when nothing answered."""
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers, r.read().decode(), time.monotonic() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read().decode(), time.monotonic() - t0
    except OSError as e:
        return None, {}, type(e).__name__, time.monotonic() - t0


def wait_for(what: str, probe, timeout: float = 40.0) -> None:
    deadline = time.monotonic() + timeout
    while not probe():
        if time.monotonic() > deadline:
            raise SystemExit(f"timed out waiting for {what}")
        time.sleep(0.2)


class Harness:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.password = "synthetic-" + secrets.token_hex(8)
        self.admin_secret = "synthetic-" + secrets.token_hex(8)
        self.pg_port, ingest_port, api_port = free_port(), free_port(), free_port()
        self.dsn = f"postgresql://dt:{self.password}@127.0.0.1:{self.pg_port}/postgres"
        self.ingest = f"http://127.0.0.1:{ingest_port}"
        self.api = f"http://127.0.0.1:{api_port}"
        self.ports = {"ingest": ingest_port, "api": api_port}
        self.procs: list = []
        self.owns_container = False

    # ── Setup ────────────────────────────────────────────────────────────────

    def sql(self, query: str, *args):
        async def run():
            conn = await asyncpg.connect(self.dsn, timeout=3)
            try:
                return await conn.fetch(query, *args)
            finally:
                await conn.close()

        return asyncio.run(run())

    def _pg_up(self) -> bool:
        try:
            return bool(self.sql("SELECT 1"))
        except Exception:
            return False

    def start(self) -> None:
        docker(
            *("create", "--name", CONTAINER, "-e", "POSTGRES_USER=dt"),
            *("-e", f"POSTGRES_PASSWORD={self.password}", "-e", "POSTGRES_DB=postgres"),
            *("-p", f"127.0.0.1:{self.pg_port}:5432", IMAGE),
        )
        # Before starting it: a container that fails to start still needs removing.
        self.owns_container = True
        docker("start", CONTAINER)
        wait_for("postgres", self._pg_up)
        # One at a time: ingest's startup applies the shared migrations.
        for name in ("ingest", "api"):
            log = open(self.tmp / f"{name}.log", "w")
            cmd = [sys.executable, "-m", "uvicorn", f"{name}_svc.main:app", "--host", "127.0.0.1"]
            self.procs.append(
                subprocess.Popen(
                    [*cmd, "--port", str(self.ports[name])],
                    cwd=self.tmp,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={
                        "PATH": os.environ["PATH"],
                        "PYTHONPATH": os.pathsep.join(PYTHONPATH),
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "DATABASE_URL": self.dsn,
                        "AUTH_MODE": "prod",
                        "ENV": "prod",
                        "ADMIN_API_KEY": self.admin_secret,
                    },
                )
            )
            url = getattr(self, name)
            wait_for(name, lambda: request("GET", url + "/ready", timeout=2)[0] == 200)

        self.valid = self._mint("org-outage", ["ingest"])
        self.admin = self._mint("org-outage", ["admin"])
        self.inactive = self._mint("org-outage", ["ingest"])
        self.unknown = "dt_" + secrets.token_urlsafe(32)
        from dunetrace_schemas.keys import hash_api_key

        self.sql(
            "UPDATE api_keys SET active = FALSE WHERE key_hash = $1", hash_api_key(self.inactive)
        )

    def _mint(self, org: str, scopes: list) -> str:
        body = {"admin_key": self.admin_secret, "org_id": org, "scopes": scopes}
        status, _, text, _ = request("POST", self.ingest + "/v1/keys", body)
        if status != 201:
            raise SystemExit(f"could not mint a key: HTTP {status}")
        return json.loads(text)["key"]

    def low_limit_key(self) -> str:
        from dunetrace_schemas.keys import hash_api_key

        key = self._mint("org-outage", ["ingest"])
        self.sql(
            "UPDATE api_keys SET rate_limit_rpm = $1 WHERE key_hash = $2",
            LOW_RPM,
            hash_api_key(key),
        )
        return key

    def close(self) -> None:
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
        if self.owns_container:
            subprocess.run(["docker", "rm", "-f", "-v", CONTAINER], capture_output=True)

    # ── Requests ─────────────────────────────────────────────────────────────

    def routes(self, key: str) -> dict:
        event = {
            "event_type": "run.started",
            "run_id": "probe",
            "agent_id": "probe",
            "agent_version": "v1",
            "step_index": 0,
            "timestamp": time.time(),
            "event_id": str(uuid.uuid4()),
        }
        batch = {"api_key": key, "agent_id": "probe", "events": [event]}
        deploy = {"api_key": key, "agent_id": "probe", "version": "v1"}
        query = "?agent_id=probe"
        return {
            "ingest": ("POST", self.ingest + "/v1/ingest", batch, None),
            "deploy": ("POST", self.ingest + "/v1/deploy", deploy, None),
            "policies": ("GET", self.ingest + "/v1/policies" + query, None, key),
            "detector-config": ("GET", self.ingest + "/v1/detector-config" + query, None, key),
            "otlp": ("POST", self.ingest + "/v1/otlp/traces", {"resourceSpans": []}, key),
            "api": ("GET", self.api + "/v1/agents", None, key),
        }

    def send_all(self, key: str) -> dict:
        with ThreadPoolExecutor(8) as ex:
            sent = {n: ex.submit(request, *r) for n, r in self.routes(key).items()}
            return {n: f.result() for n, f in sent.items()}

    # ── SDKs ─────────────────────────────────────────────────────────────────

    def queue(self, sdk: str) -> Path:
        return self.tmp / f"queue-{sdk}.db"

    def queued_ids(self, sdk: str) -> list:
        conn = sqlite3.connect(self.queue(sdk))
        try:
            rows = conn.execute("SELECT payload FROM queue ORDER BY id").fetchall()
        finally:
            conn.close()
        return [e["event_id"] for (payload,) in rows for e in json.loads(payload)]

    def sdk(self, sdk: str, action: str, key: str, ids: tuple = ()) -> list:
        """One delivery attempt on a fresh emitter; the HTTP layer's outcomes."""
        return (self._ts if sdk == "ts" else self._py)(action, key, ids)

    def _py(self, action: str, key: str, ids: tuple) -> list:
        outcomes = []

        class Recording(HttpBatchingEmitter):
            def ship(self, batch):
                outcome = super().ship(batch)
                outcomes.append(outcome.value)
                return outcome

        emitter = DurableRetryEmitter(
            Recording(self.ingest, api_key=key), queue_path=str(self.queue("py"))
        )
        if action == "ship":
            emitter.ship(
                [
                    AgentEvent(
                        event_type=EventType.RUN_STARTED,
                        run_id=f"py-{ids[0]}",
                        agent_id="outage-agent-py",
                        agent_version="v1",
                        step_index=i,
                        event_id=event_id,
                    )
                    for i, event_id in enumerate(ids)
                ]
            )
        else:
            emitter.retry_pending()
        return outcomes

    def _ts(self, action: str, key: str, ids: tuple) -> list:
        tsx = ROOT / "packages/sdk-ts/node_modules/.bin/tsx"
        out = subprocess.run(
            [str(tsx), str(ROOT / "scripts/auth_outage_ts_driver.ts"), action, *ids],
            env={
                "PATH": os.environ["PATH"],
                "HOME": str(self.tmp),
                "TMPDIR": str(self.tmp),
                "DT_ENDPOINT": self.ingest,
                "DT_API_KEY": key,
                "DT_QUEUE": str(self.queue("ts")),
            },
            capture_output=True,
            text=True,
            timeout=60,
        )
        if out.returncode:
            raise SystemExit(f"TypeScript driver failed: {out.stderr[-2000:]}")
        return json.loads(out.stdout.strip().splitlines()[-1])["outcomes"]

    def each_sdk(self, fn) -> dict:
        with ThreadPoolExecutor(2) as ex:
            futures = {sdk: ex.submit(fn, sdk) for sdk in ("py", "ts")}
            return {sdk: f.result() for sdk, f in futures.items()}

    def stored(self, ids) -> list:
        rows = self.sql("SELECT event_id FROM events WHERE event_id = ANY($1::text[])", list(ids))
        return sorted(r["event_id"] for r in rows)


def expect_unavailable(h: Harness, limit: float) -> None:
    for label, key in (("valid", h.valid), ("unknown", h.unknown)):
        for name, (status, headers, text, secs) in h.send_all(key).items():
            ok = status == 503 and headers.get("Retry-After") == "5" and secs < limit
            check(f"{name}, {label} key: 503 + Retry-After", ok, f"{status} in {secs:.1f}s")
            check(f"{name}, {label} key: body is generic", key not in text and "Error" not in text)
    check("missing key is still 401", request(*h.routes("")["ingest"])[0] == 401)


def outage(h: Harness, title: str, down: str, up: str, limit: float) -> None:
    print(f"\n{title}")
    ids = {sdk: (str(uuid.uuid4()), str(uuid.uuid4())) for sdk in ("py", "ts")}
    every_id = [i for pair in ids.values() for i in pair]
    limited = h.low_limit_key()
    docker(down, *(("-t", "5") if down == "stop" else ()), CONTAINER)
    try:
        # First use of this key, so the limiter has no earlier value for it.
        sent_at = time.monotonic()
        status = request(*h.routes(limited)["deploy"])[0]
        answered_at = time.monotonic()
        check("low-limit key, first seen in the outage: 503", status == 503, status)
        expect_unavailable(h, limit)
        for sdk, outcomes in h.each_sdk(lambda s: h.sdk(s, "ship", h.valid, ids[s])).items():
            check(f"{sdk} SDK: retryable, not rejected", outcomes == ["retryable"], outcomes)
            check(f"{sdk} SDK: batch queued on disk", h.queued_ids(sdk) == list(ids[sdk]))
    finally:
        docker(up, CONTAINER)

    wait_for("postgres", h._pg_up)
    ready = lambda: all(  # noqa: E731
        request(*h.routes(h.valid)[n], timeout=5)[0] == 200 for n in ("policies", "api")
    )
    wait_for("services to recover without a restart", ready)
    check("services recovered without a restart", all(p.poll() is None for p in h.procs))
    if down == "stop":
        check("nothing was stored during the outage", h.stored(every_id) == [])
    for sdk, outcomes in h.each_sdk(lambda s: h.sdk(s, "drain", h.valid)).items():
        check(f"{sdk} SDK: delivered after recovery", outcomes == ["delivered"], outcomes)
        check(f"{sdk} SDK: queue is empty", h.queued_ids(sdk) == [])
    check("same event ids, stored exactly once each", h.stored(every_id) == sorted(every_id))
    time.sleep(max(0.0, answered_at + KEY_LOOKUP_RETRY_AFTER_S - time.monotonic()) + 0.5)
    # The limiter counted that request at some point between sent and answered, and
    # does so for 60 seconds. Close to the end, wait until it surely no longer does.
    still_counts = time.monotonic() < sent_at + 55
    if not still_counts:
        time.sleep(max(0.0, answered_at + 60.5 - time.monotonic()))
    allowed = LOW_RPM - still_counts
    # A new agent each time, so the per-agent share is never what refuses.
    got = []
    for i in range(allowed + 1):
        method, url, body, _ = h.routes(limited)["deploy"]
        got.append(request(method, url, {**body, "agent_id": f"limit-{i}"})[0])
    want = [202] * allowed + [429]
    check(f"low-limit key: exactly {LOW_RPM} a minute after recovery", got == want, got)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="dt-auth-outage-") as tmp:
        h = Harness(Path(tmp))
        try:
            h.start()
            print(f"Postgres: real ({IMAGE}); services: real processes, AUTH_MODE=prod")

            print("\nHealthy database")
            for name, (status, *_rest) in h.send_all(h.valid).items():
                want = 202 if name in ("ingest", "deploy") else 200
                check(f"{name}, valid key: {want}", status == want, status)
            for label, key in (("unknown", h.unknown), ("inactive", h.inactive), ("missing", "")):
                got = {n: r[0] for n, r in h.send_all(key).items()}
                check(f"{label} key: 401 everywhere", set(got.values()) == {401}, got)
            for label, key, want in (("ingest", h.valid, 403), ("admin", h.admin, 200)):
                status = request("GET", h.api + "/v1/keys", key=key)[0]
                check(f"{label}-scoped key on an admin route: {want}", status == want, status)
            bad = {sdk: (str(uuid.uuid4()),) for sdk in ("py", "ts")}
            for sdk, outcomes in h.each_sdk(lambda s: h.sdk(s, "ship", h.unknown, bad[s])).items():
                check(f"{sdk} SDK, unknown key: rejected", outcomes == ["rejected"], outcomes)
                check(f"{sdk} SDK, unknown key: not queued", h.queued_ids(sdk) == [])

            outage(h, "Postgres stopped (connection refused)", "stop", "start", 5.0)
            outage(h, "Postgres paused (connections hang)", "pause", "unpause", HUNG_LIMIT_S)
            rejected_ids = [i for pair in bad.values() for i in pair]
            check("rejected batches were never stored", h.stored(rejected_ids) == [])

            print("\nLogs")
            for name in ("ingest", "api"):
                log = (h.tmp / f"{name}.log").read_text()
                secrets_ = (h.valid, h.admin, h.inactive, h.unknown, h.password, "postgresql://")
                check(
                    f"{name}: no key, password or database URL", not any(s in log for s in secrets_)
                )
                check(f"{name}: no driver text", "Connect call failed" not in log)
                if failures and os.environ.get("KEEP_LOGS"):
                    Path(os.environ["KEEP_LOGS"], f"{name}.log").write_text(log)
        finally:
            h.close()
    print(f"\n{len(failures)} check(s) failed" if failures else "\nAll checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
