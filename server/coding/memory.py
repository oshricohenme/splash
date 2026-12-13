"""What the agent did not see: the hidden steps behind each reply, put back
into the conversation when the agent sends that reply again."""

import hashlib
import re
import threading
from dataclasses import dataclass, field

from .. import json_codec
from ..lru import LRUCache
from .draft import Unread, read_text

BUDGET_BYTES = 64 * 1024 * 1024
_SPACES = re.compile(r"\s*")


@dataclass
class Reply:
    """A reply of the model that waits for the edits before it."""

    # The model's message and the answers the server gave to calls in it.
    messages: list
    content: str
    calls: list


@dataclass
class Record:
    """What stands behind one reply the agent has."""

    messages: list
    # For a batch of edits: the IDs of its calls, the files' texts once they
    # are written, by path, and the reply that waits for them.
    ids: frozenset = frozenset()
    files: dict = field(default_factory=dict)
    waiting: Reply | None = None
    # What the batch became once the agent reported it.
    settled: list | None = None

    def written(self):
        """Whether every file on disk is as the batch makes it."""
        try:
            return all(read_text(path) == text for path, text in self.files.items())
        except Unread:
            return False

    def unsent(self, written, report):
        """The conversation where the waiting reply is not sent."""
        waiting = self.waiting
        came_back = "The edits were sent to be written, and this came back:\n" + report
        if waiting is not None and waiting.calls:
            why = "the user wrote first." if written else came_back
            return [
                *self.messages,
                *waiting.messages,
                *(tool_result(call["id"], f"Not run: {why}") for call in waiting.calls),
            ]
        if written or not self.messages:
            return self.messages
        *others, last = self.messages
        return [*others, {**last, "content": f"{last['content']}\n\n{came_back}"}]


def tool_result(call_id, text):
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def text_of(message):
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(
        part["text"]
        for part in content
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    )


def _only_reminders(message):
    """Whether a user's message holds only what agents add after tool results
    on their own, which no user wrote."""
    content = message.get("content")
    if isinstance(content, list) and not all(
        isinstance(part, dict) and isinstance(part.get("text"), str) for part in content
    ):
        return False
    text, at = text_of(message), 0
    while (at := _SPACES.match(text, at).end()) < len(text):
        end = text.find("</system-reminder>", at)
        if end < 0 or not text.startswith("<system-reminder>", at):
            return False
        at = end + len("</system-reminder>")
    return True


def _call_ids(message):
    calls = message.get("tool_calls")
    if message.get("role") != "assistant" or not isinstance(calls, list):
        return []
    return [call.get("id") for call in calls if isinstance(call, dict)]


class _Digest:
    """A key for a reply without calls: the conversation before it and its
    text. Spaces and system messages, which agents change, do not count."""

    def __init__(self):
        self._hash = hashlib.sha256()

    def add(self, message):
        if message.get("role") not in ("system", "developer"):
            self._add(message.get("role"), text_of(message), _call_ids(message))

    def _add(self, *parts):
        words = " ".join(" ".join(str(part).split()) for part in parts)
        self._hash.update(words.encode("utf-8", "surrogatepass") + b"\0")

    def of(self, text):
        found = self._hash.copy()
        found.update(" ".join(text.split()).encode("utf-8", "surrogatepass"))
        return found.hexdigest()


class Memory:
    def __init__(self):
        self._records = LRUCache(BUDGET_BYTES)
        self._lock = threading.Lock()

    def remember(self, salt, conversation, content, calls, record):
        """Keep `record` for the reply of `content` and `calls` to the
        conversation as the agent sent it."""
        if calls:
            key = calls[0]["id"]
        else:
            digest = _Digest()
            for message in conversation:
                digest.add(message)
            key = digest.of(content)
        waiting = record.waiting
        size = json_codec.encoded_size(
            [record.messages, [] if waiting is None else waiting.messages]
        ) + sum(len(text or "") for text in record.files.values())
        with self._lock:
            self._records.put((salt, key), record, size)

    def _find(self, salt, key):
        with self._lock:
            return self._records.get((salt, key))

    def restore(self, salt, messages, *, settle=True):
        """The conversation with its hidden steps, and the reply that can be
        sent without the model, None where the model continues. Without
        `settle` nothing is decided about a batch just reported."""
        restored, ready, digest, index = [], None, _Digest(), 0
        while index < len(messages):
            message = messages[index]
            start, index = index, index + 1
            record = None
            if isinstance(message, dict) and message.get("role") == "assistant":
                ids = _call_ids(message)
                key = ids[0] if ids else digest.of(text_of(message))
                record = self._find(salt, key)
            if record is None:
                restored.append(message)
            elif not record.ids:
                restored += record.messages
            else:
                report = []
                while index < len(messages) and self._reports(messages[index], record):
                    if messages[index].get("role") == "tool":
                        report.append(text_of(messages[index]))
                    index += 1
                rest = messages[index:]
                if settle:
                    ready = self._settled(record, "\n".join(report), rest)
                restored += record.settled or record.messages
            for seen in messages[start:index]:
                if isinstance(seen, dict):
                    digest.add(seen)
        return restored, ready

    @staticmethod
    def _reports(message, record):
        """Whether `message` belongs to the batch: its results, and its other
        calls where an agent splits them over messages."""
        if not isinstance(message, dict):
            return False
        if message.get("role") == "tool":
            return message.get("tool_call_id") in record.ids
        ids = _call_ids(message)
        return bool(ids) and record.ids.issuperset(ids)

    @staticmethod
    def _settled(record, report, rest):
        """Decide once what a reported batch became. The waiting reply goes
        out only if the files are as the batch makes them and nobody wrote
        anything since."""
        last = all(
            isinstance(message, dict)
            and message.get("role") == "user"
            and _only_reminders(message)
            for message in rest
        )
        if not last and record.settled is not None:
            return None
        written = record.written()
        if last and written and record.waiting is not None:
            record.settled = record.messages
            return record.waiting
        if record.settled is None:
            record.settled = record.unsent(written, report)
        return None

    def stats(self):
        with self._lock:
            return {"replies": len(self._records), "bytes": self._records.bytes}
