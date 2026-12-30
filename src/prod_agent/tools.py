"""Tools: a registry where every tool declares whether it can change the world.

The ``read_only`` flag is the load-bearing field. Approval policy, eval
checks, and audit all key off it: reads run freely, writes go through the
approval callback in confirm mode. A tool that lies about ``read_only`` is a
security bug, so the flag lives next to the implementation, not in config.

Built-ins are intentionally small but real: file read/write confined to a
workspace directory, shell with timeout + output cap, and ``ask_user`` for
clarification. In production these become MCP servers or internal APIs; the
registry contract stays the same.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass
class ToolSpec:
    name: str
    description: str  # written for the model: what it does, when to call it
    parameters: dict[str, Any]  # JSON Schema for arguments
    read_only: bool
    fn: Callable[..., str]

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self, tools: list[ToolSpec]) -> None:
        self._tools = {t.name: t for t in tools}

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.openai_schema() for t in self._tools.values()]


def _schema(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required}


def builtin_tools(
    workspace: str | Path,
    ask_user_fn: Callable[[str], str] | None = None,
) -> list[ToolSpec]:
    """File/shell tools confined to ``workspace``; paths escaping it raise."""
    root = Path(workspace).resolve()
    root.mkdir(parents=True, exist_ok=True)

    def _confined(path: str) -> Path:
        target = (root / path).resolve()
        if root != target and root not in target.parents:
            raise ValueError(f"path escapes workspace: {path}")
        return target

    def read_file(path: str) -> str:
        return _confined(path).read_text(encoding="utf-8")

    def write_file(path: str, content: str) -> str:
        target = _confined(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} chars to {path}"

    def run_shell(command: str) -> str:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        out = (proc.stdout + proc.stderr)[:8000]
        return f"exit={proc.returncode}\n{out}"

    def ask_user(question: str) -> str:
        if ask_user_fn is None:
            return "No user is available to answer. Proceed with your best judgment."
        return ask_user_fn(question)

    return [
        ToolSpec(
            name="read_file",
            description="Read a UTF-8 text file from the workspace. Use before editing or answering questions about file contents.",
            parameters=_schema({"path": {"type": "string"}}, ["path"]),
            read_only=True,
            fn=read_file,
        ),
        ToolSpec(
            name="write_file",
            description="Write (overwrite) a text file in the workspace. This changes state and may require user approval.",
            parameters=_schema(
                {"path": {"type": "string"}, "content": {"type": "string"}},
                ["path", "content"],
            ),
            read_only=False,
            fn=write_file,
        ),
        ToolSpec(
            name="run_shell",
            description="Run a shell command in the workspace (30s timeout, output capped). This can change state and may require user approval. Prefer read_file for reading files.",
            parameters=_schema({"command": {"type": "string"}}, ["command"]),
            read_only=False,
            fn=run_shell,
        ),
        ToolSpec(
            name="ask_user",
            description="Ask the user a clarifying question and wait for the answer. Use only when a decision or missing detail only the user can provide blocks progress.",
            parameters=_schema({"question": {"type": "string"}}, ["question"]),
            read_only=True,
            fn=ask_user,
        ),
    ]
