from __future__ import annotations

import os

from dunetrace_schemas.deploy_guard import assert_safe_deployment


def _load_dotenv(path: str = ".env") -> None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                val = val.strip()
                if " #" in val:
                    val = val[: val.index(" #")].strip()
                os.environ.setdefault(key.strip(), val)
    except FileNotFoundError:
        pass


_load_dotenv()


class Settings:
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "postgresql://dunetrace:dunetrace@localhost:5432/dunetrace",
    )
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    # Deployment identity — read only by the startup guard at the bottom of
    # this file. This worker authenticates nothing, so neither value changes
    # its behaviour; they exist so ENV=prod with AUTH_MODE=dev is refused on
    # every container, not just the two HTTP services. Same defaults as
    # ingest_svc/api_svc: ENV is dev unless told otherwise, AUTH_MODE fails
    # closed to prod.
    ENV: str = os.getenv("ENV", "dev")
    AUTH_MODE: str = os.getenv("AUTH_MODE", "prod")
    POLL_INTERVAL: float = float(os.getenv("POLL_INTERVAL", "15"))
    BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "100"))
    # How long a completed run waits for the detector before it is evaluated
    # anyway. A run is normally picked up as soon as the detector has processed
    # it, because sampling reads its structural signals ("100% of runs where a
    # structural signal fired"); reading them first sampled a failing run at
    # the 5% baseline whenever this worker's poll beat the detector's. The
    # fallback keeps evaluation going if the detector is down or backlogged.
    STRUCTURAL_WAIT_SECS: float = float(os.getenv("SEMANTIC_STRUCTURAL_WAIT_SECS", "600"))

    # Build identity for dunetrace_build_info{service="semantic",version=...}.
    # Same resolution as ingest_svc/api_svc: APP_VERSION, else GIT_COMMIT, else "dev".
    # Unstamped builds report "dev": a literal version here goes stale (it
    # read 0.5.0 on the v0.6.0 images). Published images carry the tag.
    APP_VERSION: str = os.getenv("APP_VERSION") or os.getenv("GIT_COMMIT") or "dev"
    # Port for the worker's own /metrics, /ready and /health (stdlib HTTP server
    # from dunetrace_schemas.metrics, bound on every interface so the compose
    # healthcheck and an in-network scraper can reach it; compose does not
    # publish it). 0 disables the server. Only started when the worker is
    # enabled — a disabled worker exits 0 and has nothing to scrape.
    METRICS_PORT: int = int(os.getenv("METRICS_PORT", "9103"))

    # Disabled by default — an OSS install that never sets this never opens a DB
    # pool for this service, let alone calls an LLM. See run_worker().
    SEMANTIC_WORKER_ENABLED: bool = os.getenv("SEMANTIC_WORKER_ENABLED", "false").lower() in (
        "1",
        "true",
        "yes",
    )

    # "openai" | "anthropic" | "mistral" — which model class evaluators build by
    # default. Explicit instantiation, not DeepEval's own env/keyfile provider
    # auto-detection (see evaluators/models.py's docstring for why). openai and
    # anthropic map to DeepEval's own classes; mistral maps to
    # evaluators/mistral_model.py, since DeepEval 4.0.9 ships no Mistral class.
    SEMANTIC_LLM_PROVIDER: str = os.getenv("SEMANTIC_LLM_PROVIDER", "openai")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    # BYOK for the mistral provider, same shape as the two above.
    MISTRAL_API_KEY: str = os.getenv("MISTRAL_API_KEY", "")

    # Second opinions (semantic-evaluators.yml's require_second_opinion) re-run an
    # evaluator against a *different* model to confirm a HIGH finding. By default
    # that second model is a different vendor, which is fine for openai/anthropic
    # but breaks the residency expectation of a mistral deployment: the whole run
    # text would go to a US API on exactly the findings that matter most. So when
    # the primary provider is mistral the second opinion stays on Mistral, and a
    # cross-vendor second_opinion_provider is suppressed with a warning. Set this
    # to true to allow it — for a deployment that chose Mistral on cost rather
    # than residency and wants cross-vendor model diversity.
    # See worker.py::_resolve_second_opinion and docs/integrations/mistral.md.
    SEMANTIC_ALLOW_CROSS_PROVIDER_SECOND_OPINION: bool = os.getenv(
        "SEMANTIC_ALLOW_CROSS_PROVIDER_SECOND_OPINION", "false"
    ).lower() in ("1", "true", "yes")

    # Per-evaluator model override. Empty string means "use the provider's
    # cost-conscious default" — see evaluators/models.py::_DEFAULT_MODEL_BY_PROVIDER.
    HALLUCINATION_MODEL: str = os.getenv("HALLUCINATION_MODEL", "")
    TASK_COMPLETION_MODEL: str = os.getenv("TASK_COMPLETION_MODEL", "")
    USER_FRUSTRATION_MODEL: str = os.getenv("USER_FRUSTRATION_MODEL", "")
    CONFUSION_LOOP_MODEL: str = os.getenv("CONFUSION_LOOP_MODEL", "")
    TASK_UNDERSTANDING_FAILURE_MODEL: str = os.getenv("TASK_UNDERSTANDING_FAILURE_MODEL", "")
    SYCOPHANCY_SIGNAL_MODEL: str = os.getenv("SYCOPHANCY_SIGNAL_MODEL", "")
    OFF_TOPIC_DRIFT_MODEL: str = os.getenv("OFF_TOPIC_DRIFT_MODEL", "")


settings = Settings()

# ENV=prod with AUTH_MODE=dev never comes up — see dunetrace_schemas.deploy_guard.
assert_safe_deployment("semantic", settings.ENV, settings.AUTH_MODE)
