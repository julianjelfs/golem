"""Terminal settings for while a turn is running."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import Iterator

try:
    import termios
except ImportError:  # Windows
    termios = None


@contextmanager
def no_echo() -> Iterator[None]:
    """Stop the terminal echoing keystrokes while output is being drawn.

    Without this, pressing Ctrl-C makes the terminal driver print "^C" at the
    cursor. That moves the cursor under rich's live region, which then redraws
    in the wrong place. Anything typed meanwhile would scribble over the output
    too; with echo off it stays in the input buffer for the next prompt.
    Ctrl-C still raises SIGINT: that's ISIG, which we leave alone.
    """
    if termios is None or not sys.stdin.isatty():
        yield
        return
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    quiet = termios.tcgetattr(fd)
    quiet[3] &= ~(termios.ECHO | getattr(termios, "ECHOCTL", 0))  # [3] is the local-modes flags
    termios.tcsetattr(fd, termios.TCSANOW, quiet)
    try:
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, saved)
