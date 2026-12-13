"""One request to the coding address: the model's lookups and edits are
answered here, in hidden steps, and the agent gets the finished result."""

import dataclasses
import queue
import secrets

from .. import json_codec
from .. import protocol as wire
from ..backend import CacheInfo, NativeResult
from ..diagnostics import log_unexpected
from ..errors import APIError, ContextLengthError
from ..output import argument_deltas
from .draft import Draft, Unread
from .edits import EditError
from .memory import Record, Reply, tool_result

LOOKUP = "code_lookup"
LOOKUP_TOOL = {
    "type": "function",
    "function": {
        "name": LOOKUP,
        "description": (
            "Looks code up in an index of the repository, which is always current "
            "and answers at once. Prefer it to searching files for a name. It does "
            "not replace reading a file before you edit it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["definition", "references", "outline", "search"],
                    "description": (
                        "definition: where a name is defined, with its code. "
                        "references: every use of a name. outline: what a file "
                        "defines. search: names that contain a text."
                    ),
                },
                "query": {
                    "type": "string",
                    "description": "The name, the file path or part of a name.",
                },
            },
            "required": ["kind", "query"],
        },
    },
}
# In a row, and in all.
MAX_LOOKUP_STEPS = 8
MAX_CORRECTIONS = 2
MAX_HIDDEN_STEPS = 32
_LIMITS = ("max_completion_tokens", "max_tokens")


class _Ended(Exception):
    """The output limit or the context leaves no room for another step."""


class Session:
    def __init__(self, coding, body, fields, *, salt, visible, ready, tools, lookups):
        self.coding = coding
        self.body, self.fields = body, fields
        self.salt = salt
        # The conversation as the agent sent it, and a reply that is ready.
        self.visible, self.ready = visible, ready
        self.tools, self.lookups = tools, lookups
        self.repository = coding.roots.repository(visible)
        folder = coding.roots.working_folder(visible)
        self.draft = Draft(coding.roots, self.repository, folder, coding.repair)
        # The messages of the hidden steps.
        self.hidden = []
        self.steps = self.lookup_steps = self.corrections = 0
        self.results, self.reasoning_tokens = [], 0
        # What the agent has been shown, and what is held back while the draft
        # holds edits: a reply that says they are made must not come first.
        self.shown = {"content": [], "reasoning_content": []}
        self.held, self.holding, self.fresh = [], False, set()

    # The output, towards the agent.

    def collect(self, exchange, job, **callbacks):
        self.exchange, self.job = exchange, job
        try:
            return self._collect(callbacks)
        finally:
            # The job holds the session: without this its input stays reserved
            # until Python looks for cycles.
            self.exchange = self.job = None
            self.on_text = self.on_tool_delta = self.on_idle = None

    def _collect(self, callbacks):
        job = self.job
        self.on_text = callbacks.get("on_text")
        self.on_tool_delta = callbacks.get("on_tool_delta")
        self.on_idle = callbacks.get("on_idle")
        if self.ready is not None:
            return self._send_ready(callbacks.get("on_start"))
        step = job
        starts = {name: callbacks.get(name) for name in ("on_start", "on_progress")}
        while True:
            try:
                collected = self._run(step, starts)
                if (reply := self._after(collected)) is not None:
                    return reply
                step, starts = self._next_step(), {}
            except _Ended:
                return self._unfinished()
            except (ConnectionError, TimeoutError):
                # The agent left.
                raise
            except Exception as error:
                # No edit is lost with the step that failed.
                if not self.draft or (reply := self._batch(None)) is None:
                    raise
                if not isinstance(error, APIError):
                    log_unexpected(error)
                return reply

    def _run(self, step, starts):
        self.holding, self.held = bool(self.draft), []
        self.fresh = set(self.shown)
        try:
            collected = self.exchange.collect_step(
                step,
                on_text=self._text,
                on_tool_delta=lambda _: None,
                on_idle=self.on_idle,
                **starts,
            )
        except BaseException:
            self.coding.backend.cancel(step)
            raise
        self.results.append(collected.result)
        self.reasoning_tokens += step.reasoning_tokens
        return collected

    def _text(self, field, text):
        if self.holding and field == "content":
            self.held.append(text)
        else:
            self._show(field, text)

    def _show(self, field, text):
        shown = self.shown[field]
        if field in self.fresh:
            self.fresh.discard(field)
            if shown:
                text = "\n\n" + text
        shown.append(text)
        if self.on_text is not None:
            self.on_text(field, text)

    def _show_held(self):
        if text := "".join(self.held):
            self._show("content", text)
        self.held = []

    def _next_step(self):
        """The engine job that continues the conversation, submitted."""
        self.steps += 1
        body = {**self.body, "messages": [*self.body["messages"], *self.hidden]}
        used = sum(result.completion_tokens for result in self.results)
        for name in _LIMITS:
            if body.get(name) is not None:
                body[name] -= used
                if body[name] <= 0:
                    raise _Ended
        app, deadline = self.coding.app, self.job.deadline
        try:
            with app.preparation(deadline) as without_slot:
                step = app.chat_job(
                    body, deadline=deadline, without_slot=without_slot, **self.fields
                )
        except ContextLengthError as error:
            raise _Ended from error
        # A step waits behind nobody who came after its request.
        step.priority = wire.RequestPriority(
            max(wire.RequestPriority.FOREGROUND, self.job.priority - 1)
        )
        self.exchange.submit(step)
        self.coding.count("hidden_steps")
        return step

    # The model's calls.

    def _after(self, collected):
        """Answer the calls of one step: the reply for the agent, None where
        the model continues."""
        result = collected.result
        if result.reason == "length" or result.stop_sequence is not None:
            if self.draft:
                return self._unfinished()
            calls = [call for call in collected.tool_calls if not self._is_lookup(call)]
            if self.hidden:
                messages = _step_messages(collected, {}, calls)
                self._remember(calls, Record([*self.hidden, *messages]))
            return self._reply(collected, calls)
        answers, others, wrong, edited = {}, [], False, False
        for call in collected.tool_calls:
            name, arguments = _read_call(call)
            if self._is_lookup(call):
                answers[call["id"]] = self._lookup(arguments)
                continue
            edits = self.tools.read(name, arguments) if self.tools else None
            if edits is not None and others:
                # The agent runs its calls in order, and the batch goes first.
                self.coding.count_unchecked("edit after another call")
                edits = None
            if edits is None:
                others.append(call)
                continue
            try:
                repaired = self.draft.take((name, arguments), edits)
                self.coding.count("repairs", repaired)
            except Unread as error:
                self.coding.count_unchecked(str(error))
                others.append(call)
            except EditError as error:
                if not self.coding.repair or self.corrections >= MAX_CORRECTIONS:
                    self.coding.count_unchecked("edit does not fit")
                    others.append(call)
                else:
                    wrong = True
                    answers[call["id"]] = f"The edit was not made. {error}"
            else:
                edited = True
                names = ", ".join(dict.fromkeys(edit.path for edit in edits))
                answers[call["id"]] = f"The edit to {names} was made."
                last_edit = call["id"]
        if edited and (errors := self._check()):
            answers[last_edit] += (
                "\n\nIt causes new errors. Fix them with further edits; do not "
                "repeat the edit:\n" + "\n".join(errors)
            )
            wrong = True
        if wrong and self.corrections < MAX_CORRECTIONS:
            self.corrections += 1
            self.coding.count("corrections")
            for call in others:
                answers[call["id"]] = (
                    "Not run yet: correct the edits first, then call this again."
                )
            others = []
        elif wrong:
            # The draft goes out as it is.
            self.corrections = 0
            if not others:
                return self._finish(collected, answers, None)
        elif edited:
            self.corrections = 0
        if others or not answers:
            return self._finish(collected, answers, others)
        self.lookup_steps = 0 if edited or wrong else self.lookup_steps + 1
        self._show_held()
        self.hidden += _step_messages(collected, answers, others)
        if self.steps >= MAX_HIDDEN_STEPS:
            return self._unfinished()
        return None

    def _is_lookup(self, call):
        return self.lookups and call["function"]["name"] == LOOKUP

    def _lookup(self, arguments):
        if self.lookup_steps >= MAX_LOOKUP_STEPS:
            return "The limit of lookups in a row is reached. Continue without."
        kind, query = arguments.get("kind"), arguments.get("query")
        if not isinstance(kind, str) or not isinstance(query, str):
            return "kind and query must be texts."
        self.coding.count("lookups")
        if self.repository is None:
            return (
                "No repository was found for this conversation. Use your other tools."
            )
        graph = self.coding.graphs.get(self.repository)
        try:
            return self._wait_for(graph.lookup, kind, query, self.draft.texts())
        except (APIError, ConnectionError):
            raise
        except Exception as error:
            log_unexpected(error)
            return "The lookup failed. Use your other tools."

    def _check(self):
        """The new errors the draft causes; None where it was not checked."""
        checker = self.coding.checker
        if checker is None or self.repository is None:
            return None
        files = {
            path: (file.before, file.after) for path, file in self.draft.files.items()
        }
        try:
            return self._wait_for(checker.check, self.repository, files)
        except (APIError, ConnectionError):
            raise
        except Exception as error:
            log_unexpected(error)
            self.coding.count_unchecked("check failed")
            return None

    def _wait_for(self, work, *arguments):
        """What `work` returns, run beside this thread, which meanwhile keeps
        the stream alive and watches for the agent leaving."""
        # The engine is done with this job; its events are the session's now.
        self.job.events = events = queue.Queue()
        future = self.coding.workers.submit(work, *arguments)
        future.add_done_callback(lambda done: events.put(("work", done)))
        _, done = self.exchange.next_event(self.job, self.on_idle)
        return done.result()

    # The reply.

    def _finish(self, collected, answers, others):
        """The reply after a step that ends the model's turn: `others` are the
        agent's calls in it, None where its edits are to be corrected and the
        draft goes out instead."""
        messages = _step_messages(collected, answers, others or [])
        if others is None:
            self.hidden += messages
            return self._unfinished()
        if self.draft:
            waiting = Reply(messages, "".join(self.held), others)
            if (reply := self._batch(waiting)) is not None:
                return reply
            self._show_held()
        if answers or self.hidden:
            self._remember(others, Record([*self.hidden, *messages]))
        return self._reply(collected, others)

    def _unfinished(self):
        """The reply after a step that did not end: the draft as it is, and
        the model continues once the agent reports it."""
        reply = self._batch(None)
        if reply is not None:
            return reply
        if self.hidden:
            self._remember([], Record(self.hidden))
        return self._collected([], self._result("length"))

    def _batch(self, waiting):
        """The draft as one batch of edit calls; None where it changes
        nothing."""
        written = None
        try:
            files = self.draft.settle()
            if not files:
                return None
            written = self.tools.calls(
                [(file.name, file.before, file.after) for file in files],
                everywhere={file.name: file.everywhere for file in files},
                windows={file.name for file in files if file.windows},
            )
        except (EditError, Unread):
            self.coding.count_unchecked("batch could not be written")
        except Exception as error:
            log_unexpected(error)
        if written is None:
            written = self.draft.calls
        salt = secrets.token_hex(16)
        calls = [
            {
                "id": f"call_{salt}_{index}",
                "type": "function",
                "function": {"name": name, "arguments": json_codec.dumps(arguments)},
            }
            for index, (name, arguments) in enumerate(written)
        ]
        self.coding.count("batches")
        self.coding.count("batch_edits", len(calls))
        record = Record(
            self.hidden,
            frozenset(call["id"] for call in calls),
            {path: file.after for path, file in self.draft.files.items()},
            waiting,
        )
        self._remember(calls, record)
        return self._collected(calls, self._result("stop"))

    def _remember(self, calls, record):
        content = "".join(self.shown["content"])
        self.coding.memory.remember(self.salt, self.visible, content, calls, record)

    def _send_ready(self, on_start):
        """The reply that waited for the edits, without the model."""
        ready = self.ready
        if on_start is not None:
            on_start()
        if ready.content:
            self._show("content", ready.content)
        self._remember(ready.calls, Record(ready.messages))
        self.coding.count("replies_without_model")
        result = NativeResult(
            "stop", len(self.job.prompt_tokens), 0, 0.0, 0.0, 0.0, cache=CacheInfo()
        )
        return self._collected(ready.calls, result)

    def _reply(self, collected, calls):
        """The last step's own ending, with what came before it."""
        reply = self._collected(calls, self._result(None))
        reply.reasoning_open = collected.reasoning_open
        reply.cut_in_call = collected.cut_in_call
        return reply

    def _collected(self, calls, result):
        if self.on_tool_delta is not None:
            for index, call in enumerate(calls):
                name = {"name": call["function"]["name"]}
                head = {"id": call["id"], "type": "function", "function": name}
                self.on_tool_delta({"index": index, **head})
                for chunk in argument_deltas(call["function"]["arguments"]):
                    self.on_tool_delta(
                        {"index": index, "function": {"arguments": chunk}}
                    )
        self.job.reasoning_tokens = self.reasoning_tokens
        if self.steps:
            steps = "step" if self.steps == 1 else "steps"
            self.exchange.report(self.job, "Coding", f"{self.steps} hidden {steps}")
        return self.exchange.collected(
            "".join(self.shown["reasoning_content"]),
            "".join(self.shown["content"]),
            calls,
            result,
        )

    def _result(self, reason):
        """The steps' results as one: every token written, the first step's
        prompt and the last one's end, or `reason`."""
        first, *rest = self.results
        last = self.results[-1]
        waited = sum(result.request_wall_ms for result in rest)
        return dataclasses.replace(
            first,
            reason=reason or last.reason,
            stop_sequence=None if reason else last.stop_sequence,
            bounded=last.bounded,
            completion_tokens=sum(r.completion_tokens for r in self.results),
            first_token_to_done_ms=first.first_token_to_done_ms + waited,
            request_wall_ms=first.request_wall_ms + waited,
            drafted_tokens=sum(r.drafted_tokens for r in self.results),
            accepted_draft_tokens=sum(r.accepted_draft_tokens for r in self.results),
            draft_cycles=sum(r.draft_cycles for r in self.results),
        )


def _read_call(call):
    """A call's name and arguments, {} where they are not an object."""
    function = call["function"]
    try:
        arguments = json_codec.loads(function["arguments"])
    except ValueError:
        arguments = {}
    return function["name"], arguments if isinstance(arguments, dict) else {}


def _step_messages(collected, answers, others):
    """The messages of one step: what the model wrote, its answered calls
    first, as templates pair calls and results by their order, and the
    answers. The results of `others` are the agent's to add."""
    answered = [call for call in collected.tool_calls if call["id"] in answers]
    message = {"role": "assistant", "content": collected.content}
    if collected.reasoning:
        message["reasoning_content"] = collected.reasoning
    if answered or others:
        message["tool_calls"] = [*answered, *others]
    return [message, *(tool_result(c["id"], answers[c["id"]]) for c in answered)]
