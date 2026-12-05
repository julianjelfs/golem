"""Who may run what.

Rules look like `tool` or `tool(pattern)`. The tool name may use wildcards
(`mcp__github__*`); the pattern is matched against the tool's *subject*: the
command for a shell tool, the project-relative path for a file tool. `*`
matches anything, including spaces and slashes.

    deny  = ["shell(rm -rf*)", "read_file(.env*)"]
    ask   = ["shell(git push*)"]
    allow = ["shell(git status*)", "shell(uv run pytest*)"]

The first of these that matches decides:
  1. deny rules            -> refused, and the model is told why
  2. this session's "always" approvals -> allowed
  3. ask rules             -> ask the user
  4. allow rules           -> allowed
  5. default               -> read-only tools allowed, mutating tools ask

Ask beats allow so you can allow a tool broadly and still be asked about the
dangerous corner of it. --yolo turns every "ask" into "allow"; deny still wins.

Compound subjects: `shell(git status*)` must not allow `git status; rm -rf ~`.
A tool can split its subject into parts (the shell splits on ; && || | &), and
then a wildcard allow rule applies only if every part matches one. Deny and ask
rules apply if any part matches. If the tool can't split a subject reliably
(command substitution, subshells, redirection to files), allow rules don't apply
to it at all and the user is asked. Deny rules remain best-effort for the same
reason: `bash -c "$(echo rm) -rf x"` gets past any pattern, so deny is a guard
rail, not a sandbox.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from fnmatch import fnmatchcase
from typing import Any, Awaitable, Callable, Protocol

from golem.messages import ToolCall
from golem.tools import Tool

_RULE = re.compile(r"\s*([A-Za-z0-9_\-*?]+)\s*(?:\((.*)\))?\s*", re.DOTALL)


class RuleError(ValueError):
    pass


@dataclass(frozen=True)
class Rule:
    tool: str
    pattern: str | None
    text: str

    @classmethod
    def parse(cls, text: str) -> Rule:
        m = _RULE.fullmatch(text)
        if not m:
            raise RuleError(f"Not a valid permission rule: {text!r} (expected `tool` or `tool(pattern)`)")
        return cls(m.group(1), m.group(2), text.strip())

    def matches(self, tool: str, subject: str | None) -> bool:
        if not fnmatchcase(tool, self.tool):
            return False
        if self.pattern is None:
            return True
        return subject is not None and fnmatchcase(subject, self.pattern)


class Decision(Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True)
class Verdict:
    decision: Decision
    reason: str
    subject: str | None = None
    preview: str | None = None  # what the call would do, for the person deciding


class Approval(Enum):
    ONCE = "once"
    ALWAYS_EXACT = "always_exact"  # this tool with this exact subject, for the session
    ALWAYS_TOOL = "always_tool"  # this tool, any subject, for the session
    DENY = "deny"


@dataclass(frozen=True)
class Answer:
    approval: Approval
    reason: str | None = None  # passed to the model when denying


class Approver(Protocol):
    def __call__(self, call: ToolCall, tool: Tool, verdict: Verdict) -> Awaitable[Answer]: ...


@dataclass
class PermissionPolicy:
    allow: list[Rule] = field(default_factory=list)
    ask: list[Rule] = field(default_factory=list)
    deny: list[Rule] = field(default_factory=list)
    yolo: bool = False
    session: list[Rule] = field(default_factory=list)

    @classmethod
    def from_strings(
        cls, allow: list[str] = (), ask: list[str] = (), deny: list[str] = (), yolo: bool = False
    ) -> PermissionPolicy:
        return cls(
            [Rule.parse(r) for r in allow],
            [Rule.parse(r) for r in ask],
            [Rule.parse(r) for r in deny],
            yolo,
        )

    def check(self, tool: Tool, args: dict[str, Any]) -> Verdict:
        name = tool.spec.name
        try:
            subject = tool.subject(args) if tool.subject else None
        except Exception as e:  # noqa: BLE001 - e.g. a path outside the project
            return Verdict(Decision.DENY, str(e))

        # Whole subject plus its parts, for "does anything match" (deny, ask);
        # parts alone for "does everything match" (allow).
        parts: list[str | None] | None = [subject]
        if tool.parts and subject is not None:
            try:
                split = tool.parts(subject)
            except Exception:  # noqa: BLE001
                split = None
            parts = list(split) if split is not None else None
        anything = [subject, *(parts or [])]

        if rule := _first_any(self.deny, name, anything):
            return Verdict(Decision.DENY, f"denied by rule `{rule.text}`", subject)
        # Session approvals are exact (escaped) or whole-tool, so the whole subject is safe to match.
        if _first(self.session, name, subject) or _all_match(self.session, name, parts):
            return Verdict(Decision.ALLOW, "approved earlier this session", subject)
        if rule := _first_any(self.ask, name, anything):
            if self.yolo:
                return Verdict(Decision.ALLOW, f"--yolo (rule `{rule.text}` would ask)", subject)
            return Verdict(Decision.ASK, f"rule `{rule.text}`", subject)
        if rule := _all_match(self.allow, name, parts):
            return Verdict(Decision.ALLOW, f"allowed by rule `{rule.text}`", subject)
        if parts is None and _first(self.allow, name, subject):
            if self.yolo:
                return Verdict(Decision.ALLOW, "--yolo", subject)
            return Verdict(Decision.ASK, "too complex for allow rules to vouch for", subject)
        if not tool.mutating:
            return Verdict(Decision.ALLOW, "read-only", subject)
        if self.yolo:
            return Verdict(Decision.ALLOW, "--yolo", subject)
        return Verdict(Decision.ASK, "changes things", subject)

    def remember(self, tool: Tool, verdict: Verdict, approval: Approval) -> None:
        name = tool.spec.name
        if approval is Approval.ALWAYS_TOOL:
            self.session.append(Rule(name, None, name))
        elif approval is Approval.ALWAYS_EXACT:
            if verdict.subject is None:
                self.session.append(Rule(name, None, name))
            else:
                # Escape wildcards so "always" means exactly this subject.
                pattern = re.sub(r"([*?\[])", r"[\1]", verdict.subject)
                self.session.append(Rule(name, pattern, f"{name}({verdict.subject})"))

    def describe(self) -> str:
        lines = []
        for label, rules in (("deny", self.deny), ("session", self.session), ("ask", self.ask), ("allow", self.allow)):
            lines += [f"{label:<8} {r.text}" for r in rules]
        lines.append("default  read-only tools allowed; others " + ("allowed (--yolo)" if self.yolo else "ask"))
        return "\n".join(lines)


def _first(rules: list[Rule], tool: str, subject: str | None) -> Rule | None:
    return next((r for r in rules if r.matches(tool, subject)), None)


def _first_any(rules: list[Rule], tool: str, subjects: list[str | None]) -> Rule | None:
    return next((r for s in subjects if (r := _first(rules, tool, s))), None)


def _all_match(rules: list[Rule], tool: str, parts: list[str | None] | None) -> Rule | None:
    """A rule that vouches for every part (the first part's, for the reason), or None."""
    if parts is None:  # can't vouch for the parts; only a rule for the whole tool can
        return next((r for r in rules if r.pattern is None and fnmatchcase(tool, r.tool)), None)
    if not parts:
        return None
    found = [_first(rules, tool, p) for p in parts]
    return found[0] if all(found) else None


NO_ONE_TO_ASK = (
    "This tool call needs the user's approval, but golem is running non-interactively. "
    "Ask the user to add an allow rule to their config, or to rerun with --yolo."
)


def declined_message(reason: str | None) -> str:
    message = "The user declined this tool call."
    return message + (f" They said: {reason}" if reason else " Ask them how they'd like to proceed if it's unclear.")


ApproverFn = Callable[[ToolCall, Tool, Verdict], Awaitable[Answer]]
