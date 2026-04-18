from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import AgentConfig, AgentEvent, LocalCodeAgent
from .context import SessionContext
from .llm import OllamaClient
from .tools import ToolRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a local Ollama coding agent.")
    parser.add_argument("task", nargs="?", help="The coding task for the agent.")
    parser.add_argument("--root", default=".", help="Project root sandbox.")
    parser.add_argument("--model", default="qwen2.5-coder", help="Ollama model name.")
    parser.add_argument("--host", default="http://localhost:11434/v1", help="Ollama v1 host URL.")
    parser.add_argument("--max-steps", type=int, default=50, help="Maximum agent steps.")
    parser.add_argument(
        "--mode",
        choices=("ask", "plan", "edit"),
        default="edit",
        help="Agent mode: ask and plan are read-only; edit can modify files and run commands.",
    )
    parser.add_argument("--quiet", action="store_true", help="Only print the final answer.")
    parser.add_argument(
        "--show-thinking",
        action="store_true",
        help="Show model action proposals and control-loop decisions.",
    )
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.9, help="Ollama top_p option.")
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for each Ollama response before showing an error.",
    )
    parser.add_argument(
        "--repeat-penalty",
        type=float,
        default=1.1,
        help="Ollama repeat_penalty option.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = Path(args.root).resolve()
    client = OllamaClient(
        host=args.host,
        model=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        repeat_penalty=args.repeat_penalty,
        timeout=args.timeout,
    )
    agent = LocalCodeAgent(
        llm=client,
        tools=ToolRunner(root=root),
        config=AgentConfig(max_steps=args.max_steps, mode=args.mode),
    )
    if args.task is None:
        return run_interactive(agent, args.quiet, args.show_thinking)

    result = run_agent_once(
        agent,
        args.task,
        on_event=None if args.quiet else make_event_printer(args.show_thinking),
        ask_user=make_question_handler(args.quiet) if sys.stdin.isatty() else None,
    )
    if result is None:
        return 1
    if args.quiet:
        print(result)
    return 0


def run_interactive(agent: LocalCodeAgent, quiet: bool, show_thinking: bool) -> int:
    mode = agent.config.mode
    session_context = SessionContext()
    print_banner()
    print("Enter a task. Type /ask, /plan, /edit to switch modes. Type /exit or press Ctrl-D to quit.")
    while True:
        try:
            task = input(f"\nollama-coder:{mode}> ").strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print("\nInterrupted. Type /exit to quit.")
            continue

        if not task:
            continue
        if task in {"/exit", "/quit"}:
            return 0
        if task == "/help":
            print("Type a coding task, /ask, /plan, /edit, /thinking, /mode, /context, /compact, /clear, or /exit.")
            continue
        if task == "/mode":
            print(f"Current mode: {mode}")
            print("ask: read-only answers. plan: read-only implementation plans. edit: writes files and runs commands.")
            continue
        if task == "/thinking":
            show_thinking = not show_thinking
            state = "on" if show_thinking else "off"
            print(f"Model thinking trace is {state}.")
            continue
        if task == "/context":
            print_context(session_context)
            continue
        if task == "/compact":
            if session_context.compact():
                print("Compacted session context.")
            else:
                print("Session context is already compact.")
            continue
        if task == "/clear":
            session_context.clear()
            print("Cleared session context.")
            continue
        if task in {"/ask", "/plan", "/edit"}:
            mode = task[1:]
            agent = with_mode(agent, mode)
            print(f"Switched to {mode} mode.")
            continue

        result = run_agent_once(
            agent,
            task,
            on_event=None if quiet else make_event_printer(show_thinking),
            ask_user=make_question_handler(quiet),
            session_context=session_context.as_prompt_items(),
        )
        if result is None:
            continue
        compacted = session_context.add(f"[{mode}] user: {task}")
        compacted = session_context.add(f"[{mode}] assistant: {result}") or compacted
        if compacted and not quiet:
            print("Compacted session context automatically.")
        if quiet:
            print(result)


def with_mode(agent: LocalCodeAgent, mode: str) -> LocalCodeAgent:
    config = AgentConfig(
        max_steps=agent.config.max_steps,
        max_retries=agent.config.max_retries,
        history_limit=agent.config.history_limit,
        mode=mode,
    )
    return LocalCodeAgent(llm=agent.llm, tools=agent.tools, config=config)


def run_agent_once(
    agent: LocalCodeAgent,
    task: str,
    on_event=None,
    ask_user=None,
    session_context: list[str] | None = None,
) -> str | None:
    try:
        return agent.run(
            task,
            on_event=on_event,
            ask_user=ask_user,
            session_context=session_context,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return None


def print_banner() -> None:
    print(
        r"""
  ____  _ _                         ____          _
 / __ \| | |                       / ___|___   __| | ___ _ __
| |  | | | | __ _ _ __ ___   __ _ | |   / _ \ / _` |/ _ \ '__|
| |__| | | |/ _` | '_ ` _ \ / _` || |__| (_) | (_| |  __/ |
 \____/|_|_|\__,_|_| |_| |_|\__,_| \____\___/ \__,_|\___|_|
"""
    )


def make_event_printer(show_thinking: bool):
    def print_event(event: AgentEvent) -> None:
        if event.kind in {"thinking", "model_response", "accepted"} and not show_thinking:
            return
        print_event_line(event)

    return print_event


def print_event_line(event: AgentEvent) -> None:
    if event.kind == "start":
        print(f"Task: {event.message}")
    elif event.kind == "thinking":
        print(f"[{event.step}] thinking: {event.message}")
    elif event.kind == "model_response":
        print(f"[{event.step}] model: {_preview(event.message, limit=1000)}")
    elif event.kind == "accepted":
        print(f"[{event.step}] accepted: {event.message}")
    elif event.kind == "action" and event.action is not None:
        tool = event.action["tool"]
        tool_input = json.dumps(event.action["input"], ensure_ascii=True)
        print(f"[{event.step}] -> {tool} {tool_input}")
    elif event.kind == "result" and event.result is not None:
        status = "ok" if event.result.ok else "error"
        print(f"[{event.step}] <- {event.result.tool} {status}: {_preview(event.result.output)}")
    elif event.kind == "retry":
        print(f"[{event.step}] retry: {event.message}")
    elif event.kind == "validation_failed":
        print(f"[{event.step}] validation: {_preview(event.message)}")
    elif event.kind == "question":
        print(f"Question: {event.message}")
    elif event.kind == "plan":
        print(f"Plan:\n{event.message}")
    elif event.kind == "final":
        print(f"Final: {event.message}")
    elif event.kind == "stop":
        print(event.message)


def _preview(text: str, limit: int = 500) -> str:
    compact = " ".join(text.strip().split())
    if len(compact) <= limit:
        return compact
    return compact[:limit] + "...truncated..."


def make_question_handler(quiet: bool):
    def ask(question: str) -> str | None:
        prompt = "answer> " if not quiet else f"{question}\nanswer> "
        try:
            return input(prompt)
        except EOFError:
            print()
            return None
        except KeyboardInterrupt:
            print()
            return None

    return ask


def print_context(session_context: SessionContext) -> None:
    items = session_context.as_prompt_items()
    if not items:
        print("Session context is empty.")
        return
    print("Session context:")
    for index, item in enumerate(items, start=1):
        print(f"{index}. {item}")


if __name__ == "__main__":
    raise SystemExit(main())
