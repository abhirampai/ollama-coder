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
        history: list[ToolResult] = []
        self._emit(on_event, AgentEvent("start", 0, f"{task} (mode: {self.config.mode})"))

        for step in range(1, self.config.max_steps + 1):
            action = self._next_valid_action(task, history, step, on_event, session_context or [])
            if action is None:
                result = ToolResult(
                    tool="validation",
                    ok=False,
                    output="Model did not produce a valid action. Continuing with stricter feedback.",
                )
                history.append(result)
                history = history[-self.config.history_limit :]
                self._emit(on_event, AgentEvent("result", step, result.output, result=result))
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
    ) -> dict[str, Any] | None:
        feedback = ""
        for attempt in range(1, self.config.max_retries + 1):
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
            validation = validate_action(response, allowed_tools=MODE_TOOLS[self.config.mode])
            if validation.ok and validation.action is not None:
                return validation.action

            error = validation.error or "Invalid action."
            self._emit(
                on_event,
                AgentEvent("retry", step, f"Attempt {attempt}: {error}"),
            )
            feedback = invalid_json_feedback(error)

        return None

    @staticmethod
    def _format_plan(action: dict[str, Any]) -> str:
        lines = [action["summary"].strip()]
        lines.extend(f"{index}. {step.strip()}" for index, step in enumerate(action["steps"], start=1))
        return "\n".join(lines)

    @staticmethod
    def _emit(on_event: EventHandler | None, event: AgentEvent) -> None:
        if on_event is not None:
            on_event(event)
