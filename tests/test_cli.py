import contextlib
import io
import unittest

from ollama_coder.__main__ import make_event_printer
from ollama_coder.agent import AgentEvent


class CliEventPrinterTest(unittest.TestCase):
    def test_hides_thinking_trace_by_default(self):
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            printer = make_event_printer(False)
            printer(AgentEvent("thinking", 1, "Requesting model action."))
            printer(AgentEvent("model_response", 1, '{"type":"final","message":"ok"}'))
            printer(AgentEvent("accepted", 1, "Accepted final action."))
            printer(AgentEvent("final", 1, "ok"))

        text = output.getvalue()
        self.assertNotIn("thinking:", text)
        self.assertNotIn("model:", text)
        self.assertNotIn("accepted:", text)
        self.assertIn("Final: ok", text)

    def test_shows_thinking_trace_when_enabled(self):
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            printer = make_event_printer(True)
            printer(AgentEvent("thinking", 1, "Requesting model action."))
            printer(AgentEvent("model_response", 1, '{"type":"final","message":"ok"}'))
            printer(AgentEvent("accepted", 1, "Accepted final action."))

        text = output.getvalue()
        self.assertIn("thinking:", text)
        self.assertIn("model:", text)
        self.assertIn("accepted:", text)

    def test_prints_validation_failed_event(self):
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            printer = make_event_printer(False)
            printer(AgentEvent("validation_failed", 1, "Invalid model output after retry limit."))

        self.assertIn("[1] validation: Invalid model output", output.getvalue())


if __name__ == "__main__":
    unittest.main()
