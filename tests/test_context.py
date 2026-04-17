import unittest

from ollama_coder.context import SessionContext


class SessionContextTest(unittest.TestCase):
    def test_auto_compacts_when_threshold_is_crossed(self):
        context = SessionContext(max_items=6, compact_threshold=7, keep_recent=3)

        compacted = False
        for index in range(8):
            compacted = context.add(f"turn {index}") or compacted

        items = context.as_prompt_items()
        self.assertTrue(compacted)
        self.assertLessEqual(len(items), 4)
        self.assertTrue(items[0].startswith("Compact summary: "))
        self.assertIn("turn 0", items[0])
        self.assertEqual(items[-3:], ["turn 5", "turn 6", "turn 7"])

    def test_manual_compact_is_noop_when_already_small(self):
        context = SessionContext(max_items=6)
        context.add("turn 1")

        self.assertFalse(context.compact())
        self.assertEqual(context.as_prompt_items(), ["turn 1"])

    def test_repeated_compaction_preserves_previous_summary(self):
        context = SessionContext(max_items=5, compact_threshold=6, keep_recent=2)
        for index in range(7):
            context.add(f"turn {index}")
        for index in range(7, 13):
            context.add(f"turn {index}")

        items = context.as_prompt_items()
        self.assertTrue(items[0].startswith("Compact summary: "))
        self.assertIn("turn 0", items[0])
        self.assertIn("turn 6", items[0])
        self.assertEqual(items[-2:], ["turn 11", "turn 12"])


if __name__ == "__main__":
    unittest.main()

