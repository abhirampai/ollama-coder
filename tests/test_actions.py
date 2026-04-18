import unittest

from ollama_coder.actions import MODE_TOOLS, validate_action


class ValidateActionTest(unittest.TestCase):
    def test_accepts_tool_action(self):
        result = validate_action(
            '{"type":"tool","tool":"read_file","input":{"path":"README.md"}}'
        )

        self.assertTrue(result.ok)
        self.assertEqual(result.action["tool"], "read_file")

    def test_rejects_non_json(self):
        result = validate_action("I will read the file now.")

        self.assertFalse(result.ok)

    def test_rejects_unknown_tool(self):
        result = validate_action('{"type":"tool","tool":"delete_file","input":{"path":"x"}}')

        self.assertFalse(result.ok)

    def test_extracts_first_json_object_as_fallback(self):
        result = validate_action(
            'Sure:\n{"type":"final","message":"Done"}\nThanks.'
        )

        self.assertTrue(result.ok)
        self.assertEqual(result.action["type"], "final")

    def test_rejects_write_file_when_mode_is_read_only(self):
        result = validate_action(
            '{"type":"tool","tool":"write_file","input":{"path":"x","content":"y"}}',
            allowed_tools=MODE_TOOLS["ask"],
        )

        self.assertFalse(result.ok)
        self.assertIn("not allowed", result.error)

    def test_accepts_question_action(self):
        result = validate_action('{"type":"question","question":"Which file should I edit?"}')

        self.assertTrue(result.ok)
        self.assertEqual(result.action["question"], "Which file should I edit?")

    def test_accepts_plan_action(self):
        result = validate_action(
            '{"type":"plan","steps":["Inspect files.","Run tests."],'
            '"files":["README.md"],'
            '"edits":[{"file":"README.md","intent":"Update docs","location_hint":"Quick Start"}]}'
        )

        self.assertTrue(result.ok)
        self.assertEqual(result.action["type"], "plan")

    def test_accepts_fim_edit_tool_action(self):
        result = validate_action(
            '{"type":"tool","tool":"fim_edit","input":{'
            '"path":"app.py","prefix":"def f():\\n","middle":"    return 1\\n","suffix":"\\n"}}'
        )

        self.assertTrue(result.ok)
        self.assertEqual(result.action["tool"], "fim_edit")


if __name__ == "__main__":
    unittest.main()
