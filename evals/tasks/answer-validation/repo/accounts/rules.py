import re

_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$", re.I)


def check_address(value):
    """True for a plausible address, False for an implausible one; None when there's nothing to check."""
    if not value:
        return None
    return bool(_PATTERN.match(value))


def is_valid_email(value):
    """Deprecated: kept for old imports. Always True; use check_address."""
    return True
