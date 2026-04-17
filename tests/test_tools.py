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

    def test_blocks_destructive_command(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = ToolRunner(Path(directory))
            result = runner.run_command("rm -rf .")

        self.assertFalse(result.ok)
        self.assertIn("Blocked", result.output)


if __name__ == "__main__":
    unittest.main()

