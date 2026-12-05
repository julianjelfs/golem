from __future__ import annotations

from typing import Protocol

import httpx

from golem.messages import Request, Response


class ProviderError(Exception):
    """A failed call to a provider, with enough detail to decide whether to retry."""

    def __init__(self, provider: str, status: int, body: str, retry_after: float | None = None):
        super().__init__(f"{provider} returned {status}: {body[:500]}")
        self.provider = provider
        self.status = status
        self.body = body
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        # 429 = rate limited, 529 = Anthropic overloaded, 5xx = their problem.
        return self.status == 429 or self.status >= 500


class Provider(Protocol):
    name: str

    async def complete(self, request: Request) -> Response: ...


def raise_for_status(provider: str, resp: httpx.Response) -> None:
    if resp.is_success:
        return
    retry_after = resp.headers.get("retry-after")
    try:
        parsed = float(retry_after) if retry_after is not None else None
    except ValueError:
        parsed = None  # Could be an HTTP date; not worth handling yet.
    raise ProviderError(provider, resp.status_code, resp.text, parsed)
