from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


MAX_OUTPUT_CHARS = 8_000
COMMAND_TIMEOUT_SECONDS = 10
BLOCKED_COMMANDS = {
    "rm",
    "rmdir",
    "shutdown",
    "reboot",
    "mkfs",
    "dd",
    "chmod",
    "chown",
    "sudo",
}


@dataclass(frozen=True)
class ToolResult:
    tool: str
    ok: bool
    output: str

    def to_prompt_dict(self) -> dict[str, Any]:
        return {"tool": self.tool, "ok": self.ok, "output": self.output[-MAX_OUTPUT_CHARS:]}


class ToolRunner:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def execute(self, tool: str, tool_input: dict[str, Any]) -> ToolResult:
        try:
            if tool == "read_file":
                return self.read_file(tool_input["path"])
            if tool == "write_file":
                return self.write_file(tool_input["path"], tool_input["content"])
            if tool == "fim_edit":
                return self.fim_edit(
                    tool_input["path"],
                    tool_input["prefix"],
                    tool_input["suffix"],
                    tool_input["middle"],
                )
            if tool == "list_files":
                return self.list_files(tool_input["path"])
            if tool == "search_files":
                return self.search_files(tool_input["query"])
            if tool == "run_command":
                return self.run_command(tool_input["cmd"])
        except Exception as exc:
            return ToolResult(tool=tool, ok=False, output=str(exc))

        return ToolResult(tool=tool, ok=False, output=f"Unknown tool: {tool}")

    def read_file(self, path: str) -> ToolResult:
        try:
            file_path = self._resolve_inside_root(path)
        except ValueError as exc:
            return ToolResult("read_file", False, str(exc))
        if not file_path.is_file():
            return ToolResult("read_file", False, f"Not a file: {path}")
        return ToolResult("read_file", True, _trim(file_path.read_text(encoding="utf-8")))

    def write_file(self, path: str, content: str) -> ToolResult:
        try:
            file_path = self._resolve_inside_root(path)
        except ValueError as exc:
            return ToolResult("write_file", False, str(exc))
        if file_path.exists():
            return ToolResult(
                "write_file",
                False,
                "write_file can only create new files. Use fim_edit for existing files.",
            )
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return ToolResult("write_file", True, f"Wrote {path}")

    def fim_edit(self, path: str, prefix: str, suffix: str, middle: str) -> ToolResult:
        try:
            file_path = self._resolve_inside_root(path)
        except ValueError as exc:
            return ToolResult("fim_edit", False, str(exc))
        if not file_path.is_file():
            return ToolResult("fim_edit", False, f"Not a file: {path}")

        original = file_path.read_text(encoding="utf-8")
        start = original.find(prefix)
        if start == -1:
            return ToolResult("fim_edit", False, "PREFIX not found in target file.")

        middle_start = start + len(prefix)
        suffix_start = original.find(suffix, middle_start)
        if suffix_start == -1:
            return ToolResult("fim_edit", False, "SUFFIX not found after PREFIX in target file.")

        replacement = prefix + middle + suffix
        updated = original[:start] + replacement + original[suffix_start + len(suffix) :]
        file_path.write_text(updated, encoding="utf-8")
        return ToolResult("fim_edit", True, f"Applied FIM edit to {path}")

    def list_files(self, path: str) -> ToolResult:
        try:
            directory = self._resolve_inside_root(path)
        except ValueError as exc:
            return ToolResult("list_files", False, str(exc))
        if not directory.is_dir():
            return ToolResult("list_files", False, f"Not a directory: {path}")
        entries = []
        for item in sorted(directory.iterdir(), key=lambda candidate: candidate.name):
            suffix = "/" if item.is_dir() else ""
            entries.append(f"{item.relative_to(self.root)}{suffix}")
        return ToolResult("list_files", True, _trim("\n".join(entries)))

    def search_files(self, query: str) -> ToolResult:
        matches: list[str] = []
        for directory, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [name for name in dirnames if name not in {".git", "__pycache__"}]
            for filename in filenames:
                path = Path(directory) / filename
                if path.stat().st_size > 1_000_000:
                    continue
                try:
                    lines = path.read_text(encoding="utf-8").splitlines()
                except UnicodeDecodeError:
                    continue
                for index, line in enumerate(lines, start=1):
                    if query in line:
                        rel = path.relative_to(self.root)
                        matches.append(f"{rel}:{index}: {line}")
                        if len(matches) >= 100:
                            return ToolResult("search_files", True, _trim("\n".join(matches)))
        return ToolResult("search_files", True, _trim("\n".join(matches) or "No matches."))

    def run_command(self, cmd: str) -> ToolResult:
        blocked = _blocked_reason(cmd)
        if blocked:
            return ToolResult("run_command", False, blocked)

        completed = subprocess.run(
            cmd,
            cwd=self.root,
            shell=True,
            text=True,
            capture_output=True,
            timeout=COMMAND_TIMEOUT_SECONDS,
        )
        output = completed.stdout
        if completed.stderr:
            output = f"{output}\nSTDERR:\n{completed.stderr}"
        if completed.returncode != 0:
            return ToolResult(
                "run_command",
                False,
                _trim(f"exit code {completed.returncode}\n{output}"),
            )
        return ToolResult("run_command", True, _trim(output or "Command completed."))

    def _resolve_inside_root(self, path: str) -> Path:
        candidate = (self.root / path).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise ValueError(f"Path escapes project root: {path}")
        return candidate


def _blocked_reason(cmd: str) -> str | None:
    try:
        words = shlex.split(cmd)
    except ValueError as exc:
        return f"Could not parse command: {exc}"
    if not words:
        return "Command cannot be empty."

    executable = Path(words[0]).name
    if executable in BLOCKED_COMMANDS:
        return f"Blocked destructive command: {executable}"

    joined = " ".join(words)
    if "rm -rf" in joined or "rm -fr" in joined:
        return "Blocked destructive rm command."
    return None


def _trim(text: str) -> str:
    return text if len(text) <= MAX_OUTPUT_CHARS else text[:MAX_OUTPUT_CHARS] + "\n...truncated..."
