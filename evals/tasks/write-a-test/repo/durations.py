import re

_PART = re.compile(r"(\d+)([hms])")


def parse_duration(text):
    """'1h30m' -> 5400 seconds. Units: h, m, s, in any combination."""
    total = 0
    for amount, unit in _PART.findall(text):
        total += int(amount) * {"h": 3600, "m": 60, "s": 1}[unit]
    return total
