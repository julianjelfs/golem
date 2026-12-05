"""Keep secrets out of logs, traces and error output.

Two layers: exact values we know are secret (registered when credentials are
resolved), and patterns that look like API keys, for anything we didn't see coming.
"""

from __future__ import annotations

import logging
import re

REDACTED = "[REDACTED]"

_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"),  # Anthropic
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),  # OpenAI and friends
]
_secrets: set[str] = set()


def register_secret(value: str | None) -> None:
    # Very short values would redact half the output; they aren't real keys anyway.
    if value and len(value) >= 8:
        _secrets.add(value)


def redact(text: str) -> str:
    for secret in sorted(_secrets, key=len, reverse=True):
        text = text.replace(secret, REDACTED)
    for pattern in _PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


class RedactingFilter(logging.Filter):
    """Attach to *handlers*, not loggers.

    A filter on the "golem" logger only sees records logged to "golem" itself;
    records from "golem.retry" propagate up to the handlers without passing
    through the parent logger's filters. Handler filters see everything.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage())
        record.args = None
        if record.exc_info:
            # Format the traceback now, redacted, so the handler doesn't redo it raw.
            record.exc_text = redact(logging.Formatter().formatException(record.exc_info))
            record.exc_info = None
        return True


def configure_logging(level: int = logging.WARNING) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    handler.addFilter(RedactingFilter())
    root = logging.getLogger("golem")
    root.handlers[:] = [handler]
    root.setLevel(level)
    root.propagate = False
