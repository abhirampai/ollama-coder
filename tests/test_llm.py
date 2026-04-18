import json
import socket
import unittest
import urllib.error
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
        self.assertEqual(captured["body"]["response_format"], {"type": "json_object"})
        self.assertEqual(captured["timeout"], 30.0)

    def test_uses_configured_timeout(self):
        captured = {}

        def fake_urlopen(request, timeout):
            captured["timeout"] = timeout
            return FakeResponse()

        with patch("urllib.request.urlopen", fake_urlopen):
            OllamaClient(timeout=2.5).generate("hello")

        self.assertEqual(captured["timeout"], 2.5)

    def test_http_error_body_is_shown(self):
        def fake_urlopen(request, timeout):
            raise urllib.error.HTTPError(
                url=request.full_url,
                code=404,
                msg="not found",
                hdrs={},
                fp=FakeErrorBody({"error": "model 'qwen3.5' not found"}),
            )

        with patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaisesRegex(RuntimeError, "model 'qwen3.5' not found"):
                OllamaClient().generate("hello")

    def test_timeout_error_is_shown(self):
        def fake_urlopen(request, timeout):
            raise socket.timeout()

        with patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaisesRegex(RuntimeError, "timed out after 1s"):
                OllamaClient(timeout=1).generate("hello")


class FakeErrorBody:
    def __init__(self, body):
        self.body = body

    def read(self):
        return json.dumps(self.body).encode("utf-8")

    def close(self):
        pass


if __name__ == "__main__":
    unittest.main()
