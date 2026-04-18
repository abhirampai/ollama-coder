from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


READ_ONLY_TOOLS = {"read_file", "list_files", "search_files"}
EDIT_TOOLS = READ_ONLY_TOOLS | {"fim_edit", "write_file", "run_command"}
MODE_TOOLS = {
    "ask": READ_ONLY_TOOLS,
    "plan": READ_ONLY_TOOLS,
    "edit": EDIT_TOOLS,
}
ALLOWED_TOOLS = EDIT_TOOLS


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    action: dict[str, Any] | None = None
    error: str | None = None


def extract_json(text: str) -> ValidationResult:
    """Parse strict JSON, falling back to the first balanced object."""
    try:
        parsed = json.loads(text)
        return ValidationResult(ok=True, action=parsed)
    except json.JSONDecodeError:
        pass

    candidate = _first_json_object(text)
    if candidate is None:
        return ValidationResult(ok=False, error="Response was not valid JSON.")

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return ValidationResult(ok=False, error=f"Could not parse JSON object: {exc}")
    return ValidationResult(ok=True, action=parsed)


def validate_action(text: str, allowed_tools: set[str] | None = None) -> ValidationResult:
    allowed_tools = allowed_tools or ALLOWED_TOOLS
    parsed = extract_json(text)
    if not parsed.ok:
        return parsed

    action = parsed.action
    if not isinstance(action, dict):
        return ValidationResult(ok=False, error="Action must be a JSON object.")

    action_type = action.get("type")
    if action_type not in {"tool", "final", "question", "plan"}:
        return ValidationResult(
            ok=False,
            error='Action type must be "tool", "final", "question", or "plan".',
        )

    if action_type == "final":
        message = action.get("message")
        if not isinstance(message, str) or not message.strip():
            return ValidationResult(ok=False, error="Final action requires a non-empty message.")
        return ValidationResult(ok=True, action={"type": "final", "message": message})

    if action_type == "question":
        question = action.get("question")
        if not isinstance(question, str) or not question.strip():
            return ValidationResult(ok=False, error="Question action requires a non-empty question.")
        return ValidationResult(ok=True, action={"type": "question", "question": question})

    if action_type == "plan":
        steps = action.get("steps")
        files = action.get("files")
        edits = action.get("edits")
        if not isinstance(steps, list) or not steps:
            return ValidationResult(ok=False, error="Plan action requires a non-empty steps list.")
        if not all(isinstance(step, str) and step.strip() for step in steps):
            return ValidationResult(ok=False, error="Every plan step must be a non-empty string.")
        if not isinstance(files, list) or not all(isinstance(file, str) and file.strip() for file in files):
            return ValidationResult(ok=False, error="Plan action requires a files list of strings.")
        if not isinstance(edits, list):
            return ValidationResult(ok=False, error="Plan action requires an edits list.")
        for edit in edits:
            if not isinstance(edit, dict):
                return ValidationResult(ok=False, error="Every plan edit must be an object.")
            error = _require_strings(edit, "file", "intent", "location_hint")
            if error:
                return ValidationResult(ok=False, error=f"Invalid plan edit: {error}")
        return ValidationResult(
            ok=True,
            action={"type": "plan", "steps": steps, "files": files, "edits": edits},
        )

    tool = action.get("tool")
    if tool not in ALLOWED_TOOLS:
        return ValidationResult(ok=False, error=f"Unknown tool: {tool!r}.")
    if tool not in allowed_tools:
        choices = ", ".join(sorted(allowed_tools))
        return ValidationResult(ok=False, error=f"Tool {tool!r} is not allowed in this mode. Use: {choices}.")

    tool_input = action.get("input")
    if not isinstance(tool_input, dict):
        return ValidationResult(ok=False, error="Tool action requires an input object.")

    error = _validate_tool_input(tool, tool_input)
    if error:
        return ValidationResult(ok=False, error=error)

    return ValidationResult(ok=True, action={"type": "tool", "tool": tool, "input": tool_input})


def _validate_tool_input(tool: str, tool_input: dict[str, Any]) -> str | None:
    if tool == "read_file":
        return _require_strings(tool_input, "path")
    if tool == "write_file":
        return _require_strings(tool_input, "path", "content")
    if tool == "fim_edit":
        return _require_strings(tool_input, "path", "prefix", "suffix", "middle")
    if tool == "list_files":
        return _require_strings(tool_input, "path")
    if tool == "search_files":
        return _require_strings(tool_input, "query")
    if tool == "run_command":
        return _require_strings(tool_input, "cmd")
    return f"Unhandled tool: {tool}"


def _require_strings(data: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        if not isinstance(data.get(key), str):
            return f"Input field {key!r} must be a string."
    return None


def _first_json_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text[start:], start=start):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None
