import json
import unittest
from unittest.mock import patch

from ollama_coder.llm import OllamaClient


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self):
        return json.dumps(
            {"choices": [{"message": {"content": '{"type":"final","message":"ok"}'}}]}
        ).encode("utf-8")


class OllamaClientTest(unittest.TestCase):
    def test_uses_v1_chat_completions_endpoint(self):
        captured = {}

        def fake_urlopen(request, timeout):
            captured["url"] = request.full_url
            captured["body"] = json.loads(request.data.decode("utf-8"))
            captured["timeout"] = timeout
            return FakeResponse()

        with patch("urllib.request.urlopen", fake_urlopen):
            text = OllamaClient().generate("hello")

        self.assertEqual(text, '{"type":"final","message":"ok"}')
        self.assertEqual(captured["url"], "http://localhost:11434/v1/chat/completions")
        self.assertEqual(captured["body"]["messages"][0]["content"], "hello")
        self.assertFalse(captured["body"]["stream"])


if __name__ == "__main__":
    unittest.main()

