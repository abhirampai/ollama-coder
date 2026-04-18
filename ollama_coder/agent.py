from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol

from .actions import MODE_TOOLS, validate_action
from .prompts import build_prompt, invalid_json_feedback
from .tools import ToolResult, ToolRunner


class LLMClient(Protocol):
    def generate(self, prompt: str) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class AgentConfig:
    max_steps: int = 20
    max_retries: int = 3
    history_limit: int = 3
    mode: str = "edit"


@dataclass(frozen=True)
class AgentEvent:
    kind: str
    step: int
    message: str
    action: dict[str, Any] | None = None
    result: ToolResult | None = None


@dataclass(frozen=True)
class ActionDecision:
    action: dict[str, Any] | None
    error: str | None = None


EventHandler = Callable[[AgentEvent], None]
QuestionHandler = Callable[[str], str | None]


class LocalCodeAgent:
    def __init__(self, llm: LLMClient, tools: ToolRunner, config: AgentConfig | None = None):
        self.llm = llm
        self.tools = tools
        self.config = config or AgentConfig()
        if self.config.mode not in MODE_TOOLS:
            raise ValueError(f"Unknown agent mode: {self.config.mode}")

    def run(
        self,
        task: str,
        on_event: EventHandler | None = None,
        ask_user: QuestionHandler | None = None,
        session_context: list[str] | None = None,
    ) -> str:
        self._emit(on_event, AgentEvent("start", 0, f"{task} (mode: {self.config.mode})"))
        history = self._bootstrap_history(task, on_event)

        for step in range(1, self.config.max_steps + 1):
            decision = self._next_valid_action(task, history, step, on_event, session_context or [])
            action = decision.action
            if action is None:
                output = (
                    "Invalid model output after retry limit. "
                    f"Last error: {decision.error or 'unknown validation error'}. "
                    "Retrying with this feedback in context."
                )
                result = ToolResult(
                    tool="validation",
                    ok=False,
                    output=output,
                )
                history.append(result)
                history = history[-self.config.history_limit :]
                self._emit(on_event, AgentEvent("validation_failed", step, result.output, result=result))
                continue

            if action["type"] == "final":
                self._emit(on_event, AgentEvent("final", step, action["message"], action=action))
                return action["message"]

            if action["type"] == "plan":
                message = self._format_plan(action)
                self._emit(on_event, AgentEvent("plan", step, message, action=action))
                return message

            if action["type"] == "question":
                question = action["question"]
                self._emit(on_event, AgentEvent("question", step, question, action=action))
                if ask_user is None:
                    return question
                answer = ask_user(question)
                if answer is None or not answer.strip():
                    message = "Stopped because the question was not answered."
                    self._emit(on_event, AgentEvent("stop", step, message))
                    return message
                result = ToolResult(tool="user_answer", ok=True, output=answer.strip())
                history.append(result)
                history = history[-self.config.history_limit :]
                self._emit(on_event, AgentEvent("result", step, result.output, result=result))
                continue

            self._emit(
                on_event,
                AgentEvent(
                    "action",
                    step,
                    f'{action["tool"]} {action["input"]}',
                    action=action,
                ),
            )
            result = self.tools.execute(action["tool"], action["input"])
            history.append(result)
            history = history[-self.config.history_limit :]
            self._emit(on_event, AgentEvent("result", step, result.output, result=result))

        message = f"Stopped after {self.config.max_steps} steps without a final answer."
        self._emit(on_event, AgentEvent("stop", self.config.max_steps, message))
        return message

    def _next_valid_action(
        self,
        task: str,
        history: list[ToolResult],
        step: int,
        on_event: EventHandler | None,
        session_context: list[str],
    ) -> ActionDecision:
        feedback = ""
        last_error = None
        for attempt in range(1, self.config.max_retries + 1):
            self._emit(
                on_event,
                AgentEvent("thinking", step, f"Requesting model action (attempt {attempt})."),
            )
            prompt = build_prompt(
                task=task,
                history=history,
                step=step,
                mode=self.config.mode,
                project_root=str(self.tools.root),
                session_context=session_context,
                feedback=feedback,
            )
            response = self.llm.generate(prompt)
            self._emit(on_event, AgentEvent("model_response", step, response))
            validation = validate_action(response, allowed_tools=MODE_TOOLS[self.config.mode])
            if validation.ok and validation.action is not None:
                policy_error = self._policy_error(task, history, validation.action)
                if policy_error is None:
                    self._emit(
                        on_event,
                        AgentEvent(
                            "accepted",
                            step,
                            f'Accepted {validation.action["type"]} action.',
                            action=validation.action,
                        ),
                    )
                    return ActionDecision(action=validation.action)
                validation = type(validation)(ok=False, error=policy_error)

            error = validation.error or "Invalid action."
            last_error = error
            self._emit(
                on_event,
                AgentEvent("retry", step, f"Attempt {attempt}: {error}"),
            )
            feedback = invalid_json_feedback(error)

        return ActionDecision(action=None, error=last_error)

    def _bootstrap_history(self, task: str, on_event: EventHandler | None) -> list[ToolResult]:
        if not _is_repo_overview_task(task):
            return []

        history = []
        for result in self._repo_context_results():
            history.append(result)
            self._emit(on_event, AgentEvent("result", 0, result.output, result=result))
        return history[-self.config.history_limit :]

    def _repo_context_results(self) -> list[ToolResult]:
        results = [self.tools.list_files(".")]
        for filename in ("README.md", "README", "pyproject.toml", "package.json"):
            candidate = self.tools.root / filename
            if candidate.is_file():
                results.append(self.tools.read_file(filename))
                break
        return results

    def _policy_error(
        self,
        task: str,
        history: list[ToolResult],
        action: dict[str, Any],
    ) -> str | None:
        action_type = action["type"]
        if action_type == "plan" and self.config.mode != "plan":
            return "Plan responses are only allowed in plan mode. Use tools or final in this mode."

        if action_type == "question" and _is_repo_overview_task(task):
            return (
                "Do not ask what the current repo is about. The project root and file tools "
                "are available; inspect README or project files instead."
            )

        if action_type == "final" and self.config.mode == "ask" and _is_generic_final(action["message"]):
            return "Ask mode final answers must answer the user's question, not say the task is complete."

        if action_type in {"final", "plan"} and _is_repo_overview_task(task) and not _has_file_context(history):
            return "Inspect the project root or README before answering questions about the current repo."

        return None

    @staticmethod
    def _format_plan(action: dict[str, Any]) -> str:
        lines = ["Plan:"]
        lines.extend(f"{index}. {step.strip()}" for index, step in enumerate(action["steps"], start=1))
        if action["files"]:
            lines.append("Files: " + ", ".join(action["files"]))
        if action["edits"]:
            lines.append("Edits:")
            for edit in action["edits"]:
                lines.append(f'- {edit["file"]}: {edit["intent"]} ({edit["location_hint"]})')
        return "\n".join(lines)

    @staticmethod
    def _emit(on_event: EventHandler | None, event: AgentEvent) -> None:
        if on_event is not None:
            on_event(event)


def _is_repo_overview_task(task: str) -> bool:
    normalized = task.lower()
    subject_terms = ("repo", "repository", "project", "codebase")
    overview_terms = ("about", "overview", "purpose", "what is", "what's", "summarize", "summary")
    return any(term in normalized for term in subject_terms) and any(
        term in normalized for term in overview_terms
    )


def _has_file_context(history: list[ToolResult]) -> bool:
    return any(result.ok and result.tool in {"read_file", "list_files", "search_files"} for result in history)


def _is_generic_final(message: str) -> bool:
    normalized = " ".join(message.lower().strip().split())
    return normalized in {
        "done",
        "task completed",
        "completed",
        "finished",
        "ok",
    }
