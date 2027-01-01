.PHONY: up down logs build test test-sdk-py test-sdk-ts test-frameworks test-pg test-pg-alerts test-pg-semantic check-pg-dsn test-schema-parity check-schema-owners verify-boot-order verify-boot-order-existing verify-auth-outage

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f

build:
	docker compose build --no-cache

test-ingest:
	PYTHONPATH=packages/sdk-py:packages/schemas-py:services/ingest python -m pytest services/ingest/tests/ -v

test-schemas:
	PYTHONPATH=packages/sdk-py:packages/schemas-py python -m pytest packages/schemas-py/tests/ -v

test-detector:
	PYTHONPATH=packages/schemas-py:packages/sdk-py:services/detector python -m pytest services/detector/tests/ -v

test-explainer:
	PYTHONPATH=packages/schemas-py:packages/sdk-py:services/explainer python -m pytest services/explainer/tests/ -v

test-alerts:
	PYTHONPATH=packages/schemas-py:packages/sdk-py:services/explainer:services/alerts python -m pytest services/alerts/tests/ -v

test-api:
	PYTHONPATH=packages/schemas-py:packages/sdk-py:services/explainer:services/api python -m pytest services/api/tests/ -v

# pytest, not `unittest discover`: discovery finds ~110 fewer tests here (the
# whole tests/test_integrations/ tree among them), and pre-commit and CI both
# use pytest — so a green `unittest` run could and did hide a real failure.
test-sdk-py:
	cd packages/sdk-py && python -m pytest tests/ -q

# Real crewai / openai-agents / google-adk, which `make test` stubs. Skips what isn't installed.
test-frameworks:
	cd packages/sdk-py && python -m pytest framework_tests/ -v

# Queries `make test` mocks, on a throwaway Postgres: set DUNETRACE_TEST_PG_DSN.
test-pg: test-pg-alerts test-pg-semantic

check-pg-dsn:
	@test -n "$$DUNETRACE_TEST_PG_DSN" || (echo "set DUNETRACE_TEST_PG_DSN to a throwaway database" && exit 1)

test-pg-alerts: check-pg-dsn
	PYTHONPATH=packages/schemas-py:packages/sdk-py:services/explainer:services/alerts python -m pytest services/alerts/tests/test_rate_queries_pg.py -v

test-pg-semantic: check-pg-dsn
	PYTHONPATH=packages/schemas-py:packages/sdk-py:services/explainer:services/semantic python -m pytest services/semantic/tests/test_evaluation_retry.py -v

test-mcp:
	python -m pytest packages/mcp-server/tests/ -v

test-semantic:
	PYTHONPATH=packages/schemas-py:packages/sdk-py:services/explainer:services/semantic python -m pytest services/semantic/tests/ -v

test-integrations:
	PYTHONPATH=packages/schemas-py:services/integrations python -m pytest services/integrations/tests/ -v

test-sdk-ts:
	cd packages/sdk-ts && npm test

# Cross-service: asserts the tables declared by more than one service agree.
# No PYTHONPATH — it parses the sources rather than importing them.
test-schema-parity:
	python -m pytest tests/ -v

# Boot-order verification against a REAL Postgres. Not part of `make test`:
# it needs a database, and every other target is deliberately DB-free. This is
# what closes the gap CLAUDE.md records as pending — the failure mode the whole
# migration refactor exists to kill is a service booting first and finding a
# table another service was supposed to have declared.
#   make verify-boot-order                 # starts a throwaway container itself
#   DATABASE_URL=... make verify-boot-order-existing
verify-boot-order:
	python scripts/verify_schema_boot_order.py --start-container

verify-boot-order-existing:
	python scripts/verify_schema_boot_order.py

# API-key authentication across a database outage, against a REAL Postgres and
# both SDKs. Starts and stops its own container. Needs Docker, Node 22+ and
# `npm ci` in packages/sdk-ts, so it is not part of `make test` either.
verify-auth-outage:
	python scripts/verify_auth_outage.py

# Schema ownership: every table declared in exactly one place (a shared table in
# migrations.py, a single-owner table in its service). Stdlib only. --check is a
# ratchet against scripts/schema_owners_baseline.json; the target is zero.
check-schema-owners:
	python scripts/check_schema_owners.py --check
	python -m unittest scripts.test_check_schema_owners

test:
	$(MAKE) test-sdk-py test-schemas test-ingest test-detector test-explainer test-alerts test-api test-mcp test-semantic test-integrations test-schema-parity test-sdk-ts
