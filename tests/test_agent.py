import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ollama_coder.agent import AgentConfig, LocalCodeAgent
from ollama_coder.tools import ToolRunner


class ScriptedLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def generate(self, prompt):
        self.calls += 1
        self.last_prompt = prompt
        return self.responses.pop(0)


class LocalCodeAgentTest(unittest.TestCase):
    def test_runs_multiple_tool_steps_until_final(self):
        llm = ScriptedLLM(
            [
                '{"type":"tool","tool":"write_file","input":{"path":"hello.txt","content":"hi"}}',
                '{"type":"tool","tool":"read_file","input":{"path":"hello.txt"}}',
                '{"type":"final","message":"done"}',
            ]
        )

        with TemporaryDirectory() as directory:
            events = []
            agent = LocalCodeAgent(
                llm=llm,
                tools=ToolRunner(Path(directory)),
                config=AgentConfig(max_steps=5),
            )
            result = agent.run("create and read a file", on_event=events.append)

            self.assertEqual(result, "done")
            self.assertEqual(Path(directory, "hello.txt").read_text(encoding="utf-8"), "hi")

        self.assertEqual([event.kind for event in events].count("action"), 2)
        self.assertEqual(events[-1].kind, "final")
        self.assertIn("thinking", [event.kind for event in events])
        self.assertIn("model_response", [event.kind for event in events])
        self.assertIn("accepted", [event.kind for event in events])

    def test_continues_after_invalid_retry_exhaustion(self):
        llm = ScriptedLLM(
            [
                "not json",
                "also not json",
                '{"type":"final","message":"recovered"}',
            ]
        )

        with TemporaryDirectory() as directory:
            events = []
            agent = LocalCodeAgent(
                llm=llm,
                tools=ToolRunner(Path(directory)),
                config=AgentConfig(max_steps=3, max_retries=2),
            )
            result = agent.run("recover from bad output", on_event=events.append)

        self.assertEqual(result, "recovered")
        self.assertIn("retry", [event.kind for event in events])
        self.assertIn("validation_failed", [event.kind for event in events])
        validation_event = next(event for event in events if event.kind == "validation_failed")
        self.assertIn("Response was not valid JSON", validation_event.message)
        self.assertNotIn("Model did not produce a valid action", validation_event.message)

    def test_questions_are_answered_and_loop_continues(self):
        llm = ScriptedLLM(
            [
                '{"type":"question","question":"Which file should I inspect?"}',
                '{"type":"final","message":"thanks"}',
            ]
        )

        with TemporaryDirectory() as directory:
            events = []
            agent = LocalCodeAgent(llm=llm, tools=ToolRunner(Path(directory)))
            result = agent.run(
                "inspect a file",
                on_event=events.append,
                ask_user=lambda question: "README.md",
            )

        self.assertEqual(result, "thanks")
        self.assertIn("question", [event.kind for event in events])
        self.assertIn("user_answer", [event.result.tool for event in events if event.result])

    def test_plan_action_returns_formatted_plan(self):
        llm = ScriptedLLM(
            [
                '{"type":"plan","steps":["Inspect the CLI.","Add tests."],'
                '"files":["ollama_coder/__main__.py"],'
                '"edits":[{"file":"ollama_coder/__main__.py","intent":"Update CLI","location_hint":"build_parser"}]}',
            ]
        )

        with TemporaryDirectory() as directory:
            events = []
            agent = LocalCodeAgent(
                llm=llm,
                tools=ToolRunner(Path(directory)),
                config=AgentConfig(mode="plan"),
            )
            result = agent.run("plan the feature", on_event=events.append)

        self.assertIn("1. Inspect the CLI.", result)
        self.assertIn("Files: ollama_coder/__main__.py", result)
        self.assertEqual(events[-1].kind, "plan")

    def test_session_context_is_included_in_prompt(self):
        llm = ScriptedLLM(['{"type":"final","message":"done"}'])

        with TemporaryDirectory() as directory:
            agent = LocalCodeAgent(llm=llm, tools=ToolRunner(Path(directory)))
            agent.run("continue", session_context=["Earlier: use ask mode first."])

        self.assertIn("Earlier: use ask mode first.", llm.last_prompt)

    def test_project_root_is_included_in_prompt(self):
        llm = ScriptedLLM(['{"type":"final","message":"done"}'])

        with TemporaryDirectory() as directory:
            agent = LocalCodeAgent(llm=llm, tools=ToolRunner(Path(directory)))
            agent.run("What is this repo about?")

            self.assertIn(str(Path(directory).resolve()), llm.last_prompt)
            self.assertIn('"project_root"', llm.last_prompt)
            self.assertIn("Treat \"this repo\"", llm.last_prompt)

    def test_repo_overview_reads_context_before_prompting_model(self):
        llm = ScriptedLLM(
            ['{"type":"final","message":"This repo is a local Ollama coding agent."}']
        )

        with TemporaryDirectory() as directory:
            Path(directory, "README.md").write_text("# Ollama Coder\n\nLocal code agent.", encoding="utf-8")
            events = []
            agent = LocalCodeAgent(
                llm=llm,
                tools=ToolRunner(Path(directory)),
                config=AgentConfig(mode="ask"),
            )
            result = agent.run("What is the current repo about?", on_event=events.append)

        self.assertIn("local Ollama coding agent", result)
        self.assertIn("Ollama Coder", llm.last_prompt)
        self.assertEqual(events[0].kind, "start")
        self.assertIn("read_file", [event.result.tool for event in events if event.result])

    def test_repo_overview_rejects_discoverable_question(self):
        llm = ScriptedLLM(
            [
                '{"type":"question","question":"What is this repo about?"}',
                '{"type":"final","message":"This repo is an Ollama coding agent."}',
            ]
        )

        with TemporaryDirectory() as directory:
            Path(directory, "README.md").write_text("# Ollama Coder", encoding="utf-8")
            events = []
            agent = LocalCodeAgent(
                llm=llm,
                tools=ToolRunner(Path(directory)),
                config=AgentConfig(mode="ask"),
            )
            result = agent.run(
                "What is the current repo about?",
                on_event=events.append,
                ask_user=lambda question: "you should not ask",
            )

        self.assertIn("Ollama coding agent", result)
        self.assertIn("retry", [event.kind for event in events])
        self.assertNotIn("question", [event.kind for event in events])

    def test_ask_mode_rejects_generic_final(self):
        llm = ScriptedLLM(
            [
                '{"type":"final","message":"Task completed"}',
                '{"type":"final","message":"This repo is a local code agent."}',
            ]
        )

        with TemporaryDirectory() as directory:
            events = []
            agent = LocalCodeAgent(
                llm=llm,
                tools=ToolRunner(Path(directory)),
                config=AgentConfig(mode="ask"),
            )
            result = agent.run("What is the current repo about?", on_event=events.append)

        self.assertEqual(result, "This repo is a local code agent.")
        self.assertIn("retry", [event.kind for event in events])

    def test_edit_mode_rejects_plan_action(self):
        llm = ScriptedLLM(
            [
                '{"type":"plan","steps":["Read README."],"files":["README.md"],'
                '"edits":[{"file":"README.md","intent":"Inspect docs","location_hint":"top"}]}',
                '{"type":"final","message":"I need to inspect files before editing."}',
            ]
        )

        with TemporaryDirectory() as directory:
            events = []
            agent = LocalCodeAgent(
                llm=llm,
                tools=ToolRunner(Path(directory)),
                config=AgentConfig(mode="edit"),
            )
            result = agent.run("What is the current repo about?", on_event=events.append)

        self.assertIn("inspect files", result)
        self.assertIn("retry", [event.kind for event in events])


if __name__ == "__main__":
    unittest.main()
