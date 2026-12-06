import re


def slugify(text, max_length=50, separator="-"):
    """Lower-case, ASCII, separator between words, at most max_length characters."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return separator.join(words)[:max_length].rstrip(separator)
