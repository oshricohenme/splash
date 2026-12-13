"""The coding address's frontend: Splash's own, with code lookups, the draft
and the memory of hidden steps around its Chat jobs."""

import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .. import request_fields
from .check import Checker
from .edits import EditTools
from .graph import Graphs
from .memory import Memory
from .repository import RepositoryError, Roots
from .session import LOOKUP, LOOKUP_TOOL, Session


class CodingFrontend:
    """What FrontendHandler.app is on /code/v1. It prepares Chat jobs, which
    every API's requests become, and is the Frontend `app` in all else."""

    def __init__(self, app, roots, *, graph=False, repair=False, check=False):
        self.app = app
        self.roots = Roots(roots)
        self.graphs = Graphs() if graph else None
        self.repair = repair
        self.checker = Checker(self.count_unchecked) if check else None
        self.memory = Memory()
        self.workers = ThreadPoolExecutor(8, "coding")
        self._counts, self._unchecked = Counter(), Counter()
        self._lock = threading.Lock()
        self._options = {"graph": graph, "repair": repair, "check": check}

    def __getattr__(self, name):
        return getattr(self.app, name)

    def close(self):
        self.workers.shutdown(wait=False, cancel_futures=True)
        if self.checker is not None:
            self.checker.close()

    # Splash's Frontend, where the coding address differs.

    def prepare(self, body, *, deadline, **fields):
        with self.app.preparation(deadline) as without_slot:
            return self.chat_job(
                body, deadline=deadline, without_slot=without_slot, **fields
            )

    def chat_job(self, body, *, deadline, without_slot, **fields):
        session = self._session(body, fields)
        job = self.app.chat_job(
            body if session is None else session.body,
            deadline=deadline,
            without_slot=without_slot,
            **fields,
        )
        job.coding = session
        return job

    def count_tokens(self, body, *, deadline):
        if _has_messages(body):
            messages, _ = self.memory.restore(
                request_fields.cache_salt(body), body["messages"], settle=False
            )
            tools = self._tools(body)
            body = {**body, "messages": messages}
            if tools:
                body["tools"] = tools
        return self.app.count_tokens(body, deadline=deadline)

    def _session(self, body, fields):
        """The session of a request; None for one that is Splash's alone: a
        malformed one, which it refuses, and structured output."""
        if not _has_messages(body) or body.get("response_format") is not None:
            return None
        salt, visible = request_fields.cache_salt(body), body["messages"]
        messages, ready = self.memory.restore(salt, visible)
        tools = self._tools(body)
        lookups = tools is not body.get("tools")
        body = {**body, "messages": messages}
        if lookups:
            body["tools"] = tools
        # A batch is several calls at once.
        drafts = (
            (self.repair or self.checker is not None)
            and _chooses(body)
            and body.get("parallel_tool_calls") is not False
        )
        session = Session(
            self,
            body,
            fields,
            salt=salt,
            visible=visible,
            ready=ready,
            tools=EditTools(tools if drafts else None),
            lookups=lookups,
        )
        self._warm(session.repository, lookups, bool(session.tools))
        return session

    def _tools(self, body):
        """The request's tools, with code_lookup after them where the model
        may choose among them and the agent has none of that name."""
        tools = body.get("tools")
        if (
            self.graphs is None
            or not isinstance(tools, list)
            or not tools
            or not _chooses(body)
            or any(_name(tool) == LOOKUP for tool in tools)
        ):
            return tools
        return [*tools, LOOKUP_TOOL]

    def _warm(self, repository, lookups, edits):
        """Start on a repository first seen, so that the model's first lookup
        or edit finds it read."""
        if repository is None:
            return
        if lookups and not self.graphs.has(repository):
            self.workers.submit(_build, self.graphs.get(repository))
        if edits and self.checker is not None:
            self.checker.warm(repository)

    # What /status says.

    def count(self, name, number=1):
        with self._lock:
            self._counts[name] += number

    def count_unchecked(self, reason):
        with self._lock:
            self._unchecked[reason] += 1

    def status(self):
        with self._lock:
            counts, unchecked = dict(self._counts), dict(self._unchecked)
        names = ("hidden_steps", "lookups", "corrections", "batches", "batch_edits")
        return {
            **{name: counts.get(name, 0) for name in names},
            "replies_without_model": counts.get("replies_without_model", 0),
            "options": self._options,
            "unchecked_edits": unchecked,
            "memory": self.memory.stats(),
            "graphs": [] if self.graphs is None else self.graphs.stats(),
            "check": None if self.checker is None else self.checker.stats(),
        }


def _build(graph):
    try:
        graph.refresh()
    except RepositoryError:
        # The lookup that needs it says so.
        pass


def _has_messages(body):
    messages = body.get("messages")
    return isinstance(messages, list) and all(isinstance(m, dict) for m in messages)


def _chooses(body):
    return body.get("tool_choice") in (None, "auto")


def _name(tool):
    function = tool.get("function") if isinstance(tool, dict) else None
    return function.get("name") if isinstance(function, dict) else None
