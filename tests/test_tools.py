import tempfile
import unittest
from pathlib import Path

from ollama_coder.tools import ToolRunner


class ToolRunnerTest(unittest.TestCase):
    def test_blocks_path_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = ToolRunner(Path(directory))
            result = runner.read_file("../outside.txt")

        self.assertFalse(result.ok)
        self.assertIn("escapes project root", result.output)

    def test_write_and_read_file(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = ToolRunner(Path(directory))
            write = runner.write_file("hello.txt", "hello")
            read = runner.read_file("hello.txt")

        self.assertTrue(write.ok)
        self.assertTrue(read.ok)
        self.assertEqual(read.output, "hello")

    def test_write_file_rejects_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "hello.txt")
            path.write_text("hello", encoding="utf-8")
            runner = ToolRunner(Path(directory))
            result = runner.write_file("hello.txt", "replacement")

        self.assertFalse(result.ok)
        self.assertIn("fim_edit", result.output)

    def test_fim_edit_replaces_middle_between_exact_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "hello.py")
            path.write_text("def value():\n    return 1\n\nprint(value())\n", encoding="utf-8")
            runner = ToolRunner(Path(directory))
            result = runner.fim_edit(
                "hello.py",
                "def value():\n",
                "\nprint(value())\n",
                "    return 2\n",
            )
            updated = path.read_text(encoding="utf-8")

        self.assertTrue(result.ok)
        self.assertEqual(updated, "def value():\n    return 2\n\nprint(value())\n")

    def test_fim_edit_rejects_missing_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "hello.py").write_text("print('hello')\n", encoding="utf-8")
            runner = ToolRunner(Path(directory))
            result = runner.fim_edit("hello.py", "missing", "\n", "x")

        self.assertFalse(result.ok)
        self.assertIn("PREFIX", result.output)

    def test_blocks_destructive_command(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = ToolRunner(Path(directory))
            result = runner.run_command("rm -rf .")

        self.assertFalse(result.ok)
        self.assertIn("Blocked", result.output)


if __name__ == "__main__":
    unittest.main()
