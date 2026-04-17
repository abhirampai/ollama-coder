from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SessionContext:
    max_items: int = 10
    compact_threshold: int = 14
    keep_recent: int = 6
    max_item_chars: int = 1_000
    max_summary_chars: int = 2_000
    items: list[str] = field(default_factory=list)

    def add(self, item: str) -> bool:
        self.items.append(_preview(item, self.max_item_chars))
        return self.auto_compact()

    def auto_compact(self) -> bool:
        if len(self.items) <= self.compact_threshold:
            return False
        self.compact()
        return True

    def compact(self) -> bool:
        if len(self.items) <= self.max_items:
            return False

        recent_count = min(self.keep_recent, len(self.items))
        older = self.items[:-recent_count]
        recent = self.items[-recent_count:]
        summary = self._merge_summary(older)
        self.items = [summary, *recent]
        return True

    def clear(self) -> None:
        self.items.clear()

    def as_prompt_items(self) -> list[str]:
        return list(self.items)

    def _merge_summary(self, older: list[str]) -> str:
        previous_summary = ""
        details = older
        if older and older[0].startswith("Compact summary: "):
            previous_summary = older[0].removeprefix("Compact summary: ")
            details = older[1:]

        lines = []
        if previous_summary:
            lines.append(previous_summary)
        lines.extend(details)

        compacted = " | ".join(line.strip() for line in lines if line.strip())
        return "Compact summary: " + _preview(compacted, self.max_summary_chars)


def _preview(text: str, limit: int) -> str:
    compact = " ".join(text.strip().split())
    if len(compact) <= limit:
        return compact
    return compact[:limit] + "...truncated..."

