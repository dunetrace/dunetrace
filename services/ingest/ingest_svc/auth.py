from __future__ import annotations

import secrets

from fastapi import HTTPException, Request, status

from dunetrace_schemas.keys import KEY_LOOKUP_RETRY_AFTER_S
from ingest_svc.config import settings


def key_lookup_unavailable() -> HTTPException:
    """The response to KeyLookupUnavailable: retryable, and says nothing about
    the key (it was never checked) or the cause (already logged by type)."""
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Authentication is temporarily unavailable; retry the request.",
        headers={"Retry-After": str(KEY_LOOKUP_RETRY_AFTER_S)},
    )


def is_trusted(request: Request) -> bool:
    """True when the request carries a valid internal token from the auth service.

    INTERNAL_TOKEN must be non-empty (not set in dev) for this path to activate,
    preventing accidental trust escalation in local environments.
    """
    if not settings.INTERNAL_TOKEN:
        return False
    token = request.headers.get("x-internal-token", "")
    return secrets.compare_digest(token, settings.INTERNAL_TOKEN)
