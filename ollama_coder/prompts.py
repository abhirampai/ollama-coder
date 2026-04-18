from __future__ import annotations

import json

from .actions import MODE_TOOLS
from .tools import ToolResult


TOOL_DESCRIPTIONS = {
    "fim_edit": (
        '- fim_edit: {"path":"relative/path","prefix":"exact code before insertion",'
        '"suffix":"exact code after insertion","middle":"ONLY inserted replacement code"}'
    ),
    "read_file": '- read_file: {"path":"relative/path"}',
    "write_file": '- write_file: {"path":"relative/path","content":"full new file content for a NEW file only"}',
    "list_files": '- list_files: {"path":"relative/path"}',
    "search_files": '- search_files: {"query":"text to find"}',
    "run_command": '- run_command: {"cmd":"command to run"}',
}


MODE_INSTRUCTIONS = {
    "ask": (
        "Mode: ask.\n"
        "Answer questions using read-only inspection. Do not modify files or run commands. "
        "If the user asks about this repo, this project, or the codebase, inspect the project root. "
        "If a required detail is missing after inspection, ask a question."
    ),
    "plan": (
        "Mode: plan.\n"
        "Investigate with read-only tools, then return a concrete implementation plan. "
        "Do not modify files or run commands. Use the plan response format when ready. "
        "If the user asks about this repo, this project, or the codebase, inspect the project root. "
        "If a required detail is missing after inspection, ask a question."
    ),
    "edit": (
        "Mode: edit.\n"
        "Make the requested changes. After editing code, run a relevant check or test when possible. "
        "For existing files, use fim_edit only. Use write_file only for brand-new files. "
        "If the user asks about this repo, this project, or the codebase, inspect the project root. "
        "If a required detail is missing after inspection, ask a question before changing files."
    ),
}


SYSTEM_PROMPT = """You are a coding agent.

You MUST respond with exactly one valid JSON object.

Rules:
- No prose.
- No markdown.
- No code fences.
- Always choose one tool when more information is needed.
- Break tasks into small steps.
- Use only paths inside the project root.
- Never rewrite an existing file. Existing-file edits MUST use fim_edit.
- In fim_edit, middle must contain only the replacement code between prefix and suffix.
- Do not repeat prefix or suffix inside middle.
- Treat "this repo", "the repo", "this project", and "the codebase" as the current project root.
- Continue using tools until the task is genuinely complete.
- Do not return final after inspecting only one thing unless the task is clearly answered.

Tool response format:
{"type":"tool","tool":"read_file","input":{"path":"README.md"}}

Question response format:
{"type":"question","question":"Which test command should I use?"}

Plan response format:
{"type":"plan","steps":["Inspect the CLI entrypoint.","Add a run_tests tool.","Cover it with tests."],"files":["ollama_coder/__main__.py"],"edits":[{"file":"ollama_coder/__main__.py","intent":"Add CLI flag","location_hint":"build_parser"}]}

Final response format:
{"type":"final","message":"Task completed"}

Only use the final response when no more tool calls are needed.
Only ask a question when the answer is needed to proceed safely and cannot be discovered with the available tools.
"""


def build_prompt(
    task: str,
    history: list[ToolResult],
    step: int,
    mode: str,
    project_root: str,
    session_context: list[str] | None = None,
    feedback: str = "",
) -> str:
    recent = [item.to_prompt_dict() for item in history[-3:]]
    payload = {
        "task": task,
        "mode": mode,
        "project_root": project_root,
        "step": step,
        "session_context": session_context or [],
        "recent_results": recent,
    }
    tools = "\n".join(TOOL_DESCRIPTIONS[tool] for tool in sorted(MODE_TOOLS[mode]))
    parts = [
        SYSTEM_PROMPT,
        MODE_INSTRUCTIONS[mode],
        "Available tools:",
        tools,
        "Current state:",
        json.dumps(payload, indent=2),
    ]
    if feedback:
        parts.append(feedback)
    parts.append("Return exactly one valid JSON object now. Start with { and end with }.")
    return "\n\n".join(parts)


def invalid_json_feedback(error: str) -> str:
    return (
        "INVALID JSON. The previous response was rejected.\n"
        f"Error: {error}\n"
        'Return ONLY one JSON object like {"type":"final","message":"..."} or '
        '{"type":"tool","tool":"read_file","input":{"path":"README.md"}}.'
    )
