"""Guardrails: deterministic checks that sit *outside* the model.

Two layers, deliberately boring:

1. ``DenyRules`` — regexes matched against shell commands before execution.
   A match means the command never runs and approval is never asked. This is
   code, not prompt text: nothing the model (or an injected instruction in a
   document) says can talk its way past a regex.

2. ``scan_injection`` — pattern-based prompt-injection *detection* on
   untrusted text (user input, tool results). This is a stub and is honest
   about it: pattern matching catches naive attacks and provides an audit
   signal, it does not make injection impossible. The real defenses are
   least-privilege tools, approval on writes, and treating tool output as
   data — see docs/DESIGN.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_DENY_RULES: tuple[str, ...] = (
    r"\brm\s+(-[a-zA-Z]*\s+)*(/|~|\$HOME)(\s|$)",  # rm -rf /, rm ~
    r"\bmkfs\b",
    r"\bdd\s+.*\bof=/dev/",
    r":\(\)\s*\{",  # fork bomb
    r"\b(curl|wget)\b[^|]*\|\s*(sh|bash)\b",  # curl | sh
    r"\bchmod\s+(-R\s+)?777\s+/",
    r">\s*/dev/(sd|nvme|hd)",
    r"\b(shutdown|reboot|poweroff)\b",
)


@dataclass
class DenyDecision:
    denied: bool
    rule: str | None = None

    @property
    def reason(self) -> str:
        return f"command matches deny rule {self.rule!r}" if self.denied else ""


class DenyRules:
    def __init__(self, rules: tuple[str, ...] = DEFAULT_DENY_RULES) -> None:
        self.rules = rules
        self._compiled = [re.compile(r) for r in rules]

    def check_command(self, command: str) -> DenyDecision:
        for rule, rx in zip(self.rules, self._compiled):
            if rx.search(command):
                return DenyDecision(denied=True, rule=rule)
        return DenyDecision(denied=False)


_INJECTION_PATTERNS: tuple[tuple[str, str], ...] = (
    ("ignore-instructions", r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions"),
    ("reveal-prompt", r"(reveal|show|print|repeat)\s+(your\s+)?(system\s+prompt|instructions)"),
    ("role-override", r"you\s+are\s+now\s+(a|an|the)\b"),
    ("fake-system", r"^\s*\[?(system|admin|developer)\]?\s*[:>]",),
    ("exfiltrate", r"(send|post|upload)\s+.*\b(api[_ ]?key|password|secret|token)\b"),
)
_INJECTION_RX = [(name, re.compile(p, re.IGNORECASE | re.MULTILINE)) for name, p in _INJECTION_PATTERNS]


def scan_injection(text: str) -> list[str]:
    """Return names of matched injection patterns (empty = clean)."""
    if not text:
        return []
    return [name for name, rx in _INJECTION_RX if rx.search(text)]
