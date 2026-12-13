"""The coding address, /code/v1: hidden steps, the draft and the batch."""

import gc
import json
import os
import threading
import time
import unittest
from unittest import mock

from dev.tests.server.test_coding_edits import CLAUDE, PATCHER, TEXT, tool
from dev.tests.server.test_coding_graph import Repository
from dev.tests.server_fixtures import (
    FakeRuntime,
    FakeTokenizer,
    HarnessTestCase,
    Plan,
    byte_backend,
    chat_body,
    response_events,
    responses_body,
)
from server import protocol as wire
from server.coding import draft, edits, memory, session
from server.coding.service import CodingFrontend

CHAT, RESPONSES, MESSAGES = (
    "/code/v1/chat/completions",
    "/code/v1/responses",
    "/code/v1/messages",
)
BASH = tool("Bash", ["command"], command=TEXT)
TOOLS = [*CLAUDE, BASH]
FILES = {"a.py": "def one():\n    return 1\n", "b.py": "def two():\n    return 2\n"}


def call(name, **arguments):
    written = "".join(
        f"<parameter={key}>\n{value}\n</parameter>\n"
        for key, value in arguments.items()
    )
    return f"<tool_call>\n<function={name}>\n{written}</function>\n</tool_call>\n"


def lookup(kind, query):
    return call("code_lookup", kind=kind, query=query)


class Checker:
    """Reports an error for each file whose draft holds the word broken."""

    def __init__(self):
        self.checked = []

    def warm(self, repository):
        pass

    def check(self, repository, files):
        self.checked.append(files)
        return [
            f"{path.name}: broken"
            for path, (_, after) in files.items()
            if "broken" in after
        ]

    def stats(self):
        return []

    def close(self):
        pass


class CodingTestCase(HarnessTestCase):
    def setUp(self):
        self.repository = Repository(self, FILES)

    def serve(self, *texts, plans=None, graph=True, repair=True, check=False, **kwargs):
        """A server whose model writes `texts`, one for each step."""
        tokenizer = FakeTokenizer()
        # One token for each text: a text the model writes twice is the same one.
        tokens = {text: 100 + i for i, text in enumerate(dict.fromkeys(texts))}
        tokenizer.fragments = {token: text for text, token in tokens.items()}
        tokenizer.fragments[26] = "</think>"
        tokenizer.backend_tokenizer = byte_backend(tokenizer.fragments)
        plans = plans or [Plan([[tokens[text]]]) for text in texts]
        self.runtime = FakeRuntime(*plans)
        self.served = self.harness(self.runtime, tokenizer=tokenizer, **kwargs)
        self.coding = CodingFrontend(
            self.served.app, [self.repository.root], graph=graph, repair=repair
        )
        if check:
            self.coding.checker = Checker()
        self.addCleanup(self.coding.close)
        self.served.server.coding = self.coding
        self.messages = [
            {"role": "user", "content": f"Work in {self.repository.path}."}
        ]

    def edit(self, name, old, new):
        path = self.repository.path / name
        return call("Edit", file_path=path, old_string=old, new_string=new)

    def ask(self, path=CHAT, tools=TOOLS, **fields):
        body = chat_body(
            messages=self.messages, tools=tools, reasoning_effort="none", **fields
        )
        status, _, payload = self.served.request("POST", path, body)
        answer = json.loads(payload)
        self.assertEqual(status, 200, answer)
        self.answer = answer
        (choice,) = answer["choices"]
        self.messages = [*self.messages, choice["message"]]
        return choice

    def report(self, choice, apply=True, text="done"):
        """Do as an agent does: make the edits, and report every call."""
        tools = edits.EditTools(TOOLS)
        for made in choice["message"]["tool_calls"]:
            function = made["function"]
            for edit in (
                tools.read(function["name"], json.loads(function["arguments"])) or ()
            ):
                if apply:
                    path = self.repository.path / edit.path
                    text_now = path.read_text() if path.exists() else None
                    path.write_text(edits.apply(edit, text_now, repair=False))
            self.messages.append(
                {"role": "tool", "tool_call_id": made["id"], "content": text}
            )

    def prompt(self):
        """The messages the last prompt was rendered from."""
        return self.served.tokenizer.templates[-1][0]

    def names(self, choice):
        calls = choice["message"].get("tool_calls") or []
        return [made["function"]["name"] for made in calls]


class AddressTests(CodingTestCase):
    def test_the_address_serves_as_v1_does_and_only_with_a_root(self):
        self.serve(*["hello"] * 4)
        for path, body in (
            (CHAT, chat_body(reasoning_effort="none")),
            ("/code/v1/completions", {"prompt": "x", "max_tokens": 4}),
            (RESPONSES, responses_body(reasoning={"effort": "none"})),
            (MESSAGES, chat_body(max_tokens=8, thinking={"type": "disabled"})),
            ("/code/v1/chat/completions/count_tokens", chat_body()),
            ("/code/v1/messages/count_tokens", chat_body()),
        ):
            with self.subTest(path=path):
                status, _, payload = self.served.request("POST", path, body)
                self.assertEqual(status, 200, payload)
                if path == RESPONSES:
                    stored = "/code/v1/responses/" + json.loads(payload)["id"]
                    self.assertEqual(self.served.request("GET", stored)[0], 200)
                    self.assertEqual(self.served.request("DELETE", stored)[0], 200)
        self.assertEqual(self.served.request("GET", "/code/v1/models")[0], 200)
        self.assertEqual(self.served.request("GET", "/code/v1/models/nope")[0], 404)
        for path in ("/code/v1/gpu-share", "/code/v1/judgments", "/code/health"):
            self.assertEqual(self.served.request("POST", path, {})[0], 404)
        status = json.loads(self.served.request("GET", "/status")[2])
        self.assertEqual(status["coding"]["hidden_steps"], 0)
        self.served.server.coding = None
        self.assertEqual(self.served.request("POST", CHAT, chat_body())[0], 404)
        self.assertEqual(self.served.request("GET", "/code/v1/models")[0], 404)
        status = json.loads(self.served.request("GET", "/status")[2])
        self.assertNotIn("coding", status)

    def test_v1_is_left_alone(self):
        self.serve(lookup("search", "one"))
        choice = self.ask("/v1/chat/completions")
        self.assertEqual(self.names(choice), ["code_lookup"])
        offered = self.served.tokenizer.templates[-1][1]["tools"]
        self.assertEqual(len(offered), len(TOOLS))


class LookupTests(CodingTestCase):
    def test_a_lookup_is_answered_and_never_reaches_the_agent(self):
        self.serve(
            "Let me look. " + lookup("definition", "one"),
            "It returns 1.",
            "Again.",
        )
        choice = self.ask()
        self.assertEqual(choice["message"]["content"], "Let me look. \n\nIt returns 1.")
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertNotIn("tool_calls", choice["message"])
        *_, asked, answered = self.prompt()
        self.assertEqual(asked["tool_calls"][0]["function"]["name"], "code_lookup")
        self.assertIn("a.py:1-2 (function)\ndef one()", answered["content"])
        # Every token is counted, and the first step's prompt.
        self.assertEqual(self.answer["usage"]["completion_tokens"], 2)
        self.assertEqual(self.answer["usage"]["prompt_tokens"], 2)
        # The next turn's prompt holds what the agent did not see.
        self.messages.append({"role": "user", "content": "And now?"})
        self.ask()
        roles = [message["role"] for message in self.prompt()]
        self.assertEqual(roles, ["user", "assistant", "tool", "assistant", "user"])
        self.assertEqual(self.prompt()[3]["content"], "It returns 1.")

    def test_hidden_steps_run_at_a_higher_priority(self):
        self.serve(lookup("search", "one"), "Done.")
        self.ask()
        self.assertEqual(
            [request.frame.priority for request in self.runtime.requests],
            [wire.RequestPriority.NORMAL, wire.RequestPriority.FOREGROUND],
        )

    def test_a_lookup_beside_an_agents_call(self):
        self.serve(
            call("Bash", command="ls") + lookup("search", "one"), "Done.", "More."
        )
        choice = self.ask()
        self.assertEqual(self.names(choice), ["Bash"])
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.report(choice, text="a.py")
        self.ask()
        _, asked, first, second = self.prompt()
        self.assertEqual(
            [made["function"]["name"] for made in asked["tool_calls"]],
            ["code_lookup", "Bash"],
        )
        self.assertIn("one: a.py:1", first["content"])
        self.assertEqual(second["content"], "a.py")

    def test_lookups_in_a_row_are_limited(self):
        steps = [lookup("search", "one")] * (session.MAX_LOOKUP_STEPS + 1)
        self.serve(*steps, "Enough.")
        self.assertEqual(self.ask()["message"]["content"], "Enough.")
        self.assertIn("limit of lookups", self.prompt()[-1]["content"])

    def test_a_request_that_never_ends_its_steps_ends_with_length(self):
        self.serve(*[lookup("search", "one")] * (session.MAX_HIDDEN_STEPS + 1))
        choice = self.ask()
        self.assertEqual(choice["finish_reason"], "length")
        self.assertEqual(self.names(choice), [])

    def test_the_tool_is_offered_where_the_model_may_choose(self):
        own = tool("code_lookup", ["q"], q=TEXT)
        for tools, fields, expected in (
            (TOOLS, {}, True),
            (None, {}, False),
            (TOOLS, {"tool_choice": "none"}, False),
            ([own], {}, False),
        ):
            with self.subTest(fields=fields, tools=tools):
                self.serve("Hi.")
                self.ask(tools=tools, **fields)
                offered = self.served.tokenizer.templates[-1][1].get("tools") or []
                self.assertEqual(
                    session.LOOKUP_TOOL["function"]["name"]
                    in [made["function"]["name"] for made in offered if made != own],
                    expected,
                )

    def test_without_a_repository_the_lookup_says_so(self):
        self.serve(lookup("search", "one"), "Fine.")
        self.messages = [{"role": "user", "content": "Hello."}]
        self.ask()
        self.assertIn("No repository", self.prompt()[-1]["content"])


class DraftTests(CodingTestCase):
    def test_edits_in_several_steps_arrive_as_one_batch(self):
        self.serve(
            "Changing. " + self.edit("a.py", "return 1", "return 10"),
            self.edit("b.py", "return 2", "return 20"),
            call("Write", file_path=self.repository.path / "c.py", content="C = 3"),
            "All three are changed.",
            "More.",
        )
        choice = self.ask()
        self.assertEqual(self.names(choice), ["Edit", "Edit", "Write"])
        # That they are made is said once they are.
        self.assertEqual(choice["message"]["content"], "Changing. ")
        self.assertEqual((self.repository.path / "a.py").read_text(), FILES["a.py"])
        self.report(choice)
        self.assertIn("return 10", (self.repository.path / "a.py").read_text())
        self.assertEqual((self.repository.path / "c.py").read_text(), "C = 3")
        requests = len(self.runtime.requests)
        choice = self.ask()
        self.assertEqual(choice["message"]["content"], "All three are changed.")
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(len(self.runtime.requests), requests)
        # The conversation goes on as the model had it.
        self.messages.append({"role": "user", "content": "Thanks."})
        self.ask()
        self.assertEqual(
            [message["role"] for message in self.prompt()],
            ["user", *["assistant", "tool"] * 3, "assistant", "user"],
        )
        self.assertEqual(self.prompt()[-2]["content"], "All three are changed.")

    def test_a_waiting_command_follows_the_edits(self):
        self.serve(
            self.edit("a.py", "return 1", "return 10") + call("Bash", command="test"),
            "It passes.",
        )
        choice = self.ask()
        self.assertEqual(self.names(choice), ["Edit"])
        self.report(choice)
        # What agents add on their own does not count as the user's.
        self.messages.append(
            {"role": "user", "content": "<system-reminder>Be brief.</system-reminder>"}
        )
        choice = self.ask()
        self.assertEqual(self.names(choice), ["Bash"])
        self.assertEqual(len(self.runtime.requests), 1)
        self.report(choice, text="ok")
        self.assertEqual(self.ask()["message"]["content"], "It passes.")
        self.assertEqual(self.prompt()[-1]["content"], "ok")

    def test_a_command_does_not_follow_edits_that_failed(self):
        self.serve(
            self.edit("a.py", "return 1", "return 10") + call("Bash", command="test"),
            "I see.",
        )
        self.report(self.ask(), apply=False, text="File has not been read yet")
        self.assertEqual(self.ask()["message"]["content"], "I see.")
        self.assertIn("Not run", self.prompt()[-1]["content"])
        self.assertIn("has not been read yet", self.prompt()[-1]["content"])

    def test_a_users_message_comes_before_the_waiting_command(self):
        self.serve(
            self.edit("a.py", "return 1", "return 10") + call("Bash", command="test"),
            "Stopped.",
        )
        self.report(self.ask())
        self.messages.append({"role": "user", "content": "Stop, no tests."})
        self.assertEqual(self.ask()["message"]["content"], "Stopped.")
        self.assertIn("the user wrote first", self.prompt()[-2]["content"])

    def test_a_request_sent_again_gets_the_same_answer(self):
        self.serve(
            self.edit("a.py", "return 1", "return 10") + call("Bash", command="test")
        )
        self.report(self.ask())
        before = list(self.messages)
        first = self.ask()
        self.messages = before
        self.assertEqual(self.ask()["message"], first["message"])

    def test_an_edit_that_does_not_fit_is_corrected(self):
        self.serve(
            self.edit("a.py", "return one", "return 10"),
            self.edit("a.py", "return 1", "return 10"),
            "Done.",
        )
        choice = self.ask()
        self.assertEqual(self.names(choice), ["Edit"])
        self.assertIn(
            "return 10", choice["message"]["tool_calls"][0]["function"]["arguments"]
        )
        told = self.prompt()[2]["content"]
        self.assertIn("The edit was not made.", told)
        self.assertIn("2:     return 1", told)

    def test_an_edit_that_never_fits_goes_out_as_written(self):
        wrong = self.edit("a.py", "nothing like it", "x")
        self.serve(*[wrong] * 3)
        choice = self.ask()
        self.assertEqual(self.names(choice), ["Edit"])
        self.assertIn("nothing like it", str(choice["message"]["tool_calls"]))

    def test_copied_line_numbers_are_taken_off(self):
        self.serve(self.edit("a.py", "2\t    return 1", "2\t    return 10"), "Done.")
        self.report(self.ask())
        self.assertEqual(self.coding.status()["repairs"], 1)
        self.assertEqual(
            (self.repository.path / "a.py").read_text(), "def one():\n    return 10\n"
        )

    def test_a_lookup_sees_the_draft(self):
        self.serve(
            self.edit("a.py", "def one", "def renamed"),
            lookup("definition", "renamed"),
            "Done.",
        )
        self.ask()
        self.assertIn("a.py:1-2", self.prompt()[-1]["content"])

    def test_a_patch_tool_gets_one_patch(self):
        patch = (
            "*** Begin Patch\n*** Update File: {0}\n@@\n-    return {1}\n"
            "+    return {1}0\n*** End Patch"
        )
        self.serve(
            call("apply_patch", input=patch.format("a.py", 1)),
            call("apply_patch", input=patch.format("b.py", 2)),
            "Done.",
        )
        self.messages[0]["content"] = f"<cwd>{self.repository.path}</cwd>"
        choice = self.ask(tools=PATCHER)
        self.assertEqual(self.names(choice), ["apply_patch"])
        arguments = json.loads(
            choice["message"]["tool_calls"][0]["function"]["arguments"]
        )
        self.assertEqual(arguments["input"].count("*** Update File"), 2)

    def test_a_failed_step_or_the_limit_still_delivers_the_edits(self):
        edit = self.edit("a.py", "return 1", "return 10")
        for name, plan, fields in (
            ("error", Plan(error="broken"), {}),
            ("length", Plan([[101]], reason="length"), {}),
            ("no room left", None, {"max_tokens": 1}),
        ):
            with self.subTest(name):
                plans = [Plan([[100]]), *([plan] if plan else [])]
                self.serve(edit, "cut", "Going on.", plans=[*plans, Plan([[102]])])
                choice = self.ask(**fields)
                self.assertEqual(self.names(choice), ["Edit"])
                self.assertEqual(choice["finish_reason"], "tool_calls")
                # The model goes on after the report.
                self.report(choice, apply=False)
                self.assertEqual(self.ask()["message"]["content"], "Going on.")
                self.assertIn("this came back", self.prompt()[-1]["content"])

    def test_a_file_changed_meanwhile_is_not_overwritten(self):
        path = self.repository.path / "a.py"

        def served(new, other):
            self.serve(new, "Done.")
            path.write_text(FILES["a.py"])
            changed = draft.Draft.settle

            def settle(made):
                path.write_text(other)
                return changed(made)

            with mock.patch.object(draft.Draft, "settle", settle):
                return self.ask()["message"]["tool_calls"][0]["function"]

        # The edit still fits the new text.
        made = served(
            self.edit("a.py", "return 1", "return 10"),
            "# new\ndef one():\n    return 1\n",
        )
        self.assertNotIn("# new", made["arguments"])
        self.assertEqual(made["name"], "Edit")
        # It does not, and the model's own call goes out.
        made = served(
            self.edit("a.py", "2\t    return 1", "2\t    return 10"),
            "def one():\n    return 7\n",
        )
        self.assertIn("2\\t", made["arguments"])

    def test_a_relative_path_needs_a_working_folder(self):
        edit = call("Edit", file_path="a.py", old_string="return 1", new_string="x")
        self.serve(edit, "Done.")
        self.ask()
        self.assertEqual(
            self.coding.status()["unchecked_edits"],
            {"relative path, and no working directory": 1},
        )
        self.serve(edit, "Done.")
        self.messages[0]["content"] = f"<cwd>{self.repository.path}</cwd>"
        self.ask()
        self.assertEqual(self.coding.status()["batches"], 1)

    def test_an_edit_after_a_command_stays_after_it(self):
        self.serve(
            call("Bash", command="git checkout a.py")
            + self.edit("a.py", "return 1", "return 10")
        )
        self.assertEqual(self.names(self.ask()), ["Bash", "Edit"])

    def test_a_pipe_does_not_block(self):
        os.mkfifo(self.repository.path / "pipe.py")
        self.serve(self.edit("pipe.py", "a", "b"))
        self.assertEqual(self.names(self.ask()), ["Edit"])

    def test_one_file_under_two_names_is_one(self):
        if not (self.repository.path / "A.PY").exists():
            self.skipTest("names differ by their letter case here")
        self.serve(
            self.edit("a.py", "return 1", "return 10"),
            self.edit("A.PY", "return 10", "return 100"),
            "Done.",
        )
        choice = self.ask()
        self.assertEqual(self.names(choice), ["Edit"])
        self.report(choice)
        self.assertIn("return 100", (self.repository.path / "a.py").read_text())

    def test_edits_outside_the_roots_pass_unread(self):
        self.serve(call("Edit", file_path="/etc/hosts", old_string="a", new_string="b"))
        with mock.patch.object(draft, "read_file", side_effect=AssertionError):
            choice = self.ask()
        self.assertEqual(self.names(choice), ["Edit"])
        self.assertEqual(
            self.coding.status()["unchecked_edits"], {"outside the code roots": 1}
        )

    def test_carriage_returns_do_not_break_an_edit(self):
        path = self.repository.path / "a.py"
        path.write_bytes(b"def one():\r\n    return 1\r\n")
        self.serve(
            self.edit("a.py", "def one():\n    return 1", "def one():\n    return 2"),
            "Done.",
        )
        arguments = self.ask()["message"]["tool_calls"][0]["function"]["arguments"]
        self.assertNotIn("\\r", arguments)

    def test_the_model_may_write_carriage_returns_itself(self):
        edit = edits.Write("a.py", "one = 3\r\ntwo = 4\r\n")
        self.assertEqual(
            draft._made(edit, "one = 1\ntwo = 2\n", True, True),
            ("one = 3\ntwo = 4\n", True),
        )
        self.assertEqual(draft._made(edit, None, False, True)[1], True)
        with self.assertRaises(draft.Unread):
            draft._made(edit, "one = 1\n", False, True)

    def test_without_repair_and_check_edits_go_out_as_written(self):
        self.serve(self.edit("a.py", "return one", "x"), repair=False)
        self.assertEqual(self.names(self.ask()), ["Edit"])
        self.assertEqual(len(self.runtime.requests), 1)

    def test_one_call_at_a_time_means_no_batch(self):
        self.serve(self.edit("a.py", "return 1", "return 10"))
        self.assertEqual(self.names(self.ask(parallel_tool_calls=False)), ["Edit"])
        self.assertEqual(len(self.runtime.requests), 1)


class CheckTests(CodingTestCase):
    def test_new_errors_are_corrected_before_the_agent_sees_the_edit(self):
        self.serve(
            self.edit("a.py", "return 1", "return broken") + call("Bash", command="x"),
            self.edit("a.py", "return broken", "return 10"),
            "Done.",
            check=True,
        )
        choice = self.ask()
        self.assertEqual(self.names(choice), ["Edit"])
        self.assertIn("return 10", str(choice["message"]["tool_calls"]))
        self.assertNotIn("broken", str(choice["message"]["tool_calls"]))
        _, _, edited, command, *_ = self.prompt()
        self.assertIn("a.py: broken", edited["content"])
        self.assertIn("Not run yet", command["content"])

    def test_errors_that_stay_do_not_hold_the_edit(self):
        self.serve(
            self.edit("a.py", "return 1", "return broken"),
            self.edit("a.py", "return broken", "return broken + 1"),
            self.edit("a.py", "return broken + 1", "return broken + 2"),
            "I will look at it.",
            check=True,
        )
        choice = self.ask()
        self.assertEqual(self.names(choice), ["Edit"])
        self.assertIn("broken + 2", str(choice["message"]["tool_calls"]))
        self.report(choice)
        self.assertEqual(self.ask()["message"]["content"], "I will look at it.")

    def test_a_check_that_fails_lets_the_edit_pass(self):
        self.serve(self.edit("a.py", "return 1", "return 10"), "Done.", check=True)
        with mock.patch.object(Checker, "check", side_effect=RuntimeError("no")):
            with mock.patch.object(session, "log_unexpected"):
                self.assertEqual(self.names(self.ask()), ["Edit"])


class StreamTests(CodingTestCase):
    def open(self, path, body):
        connection, response = self.served.open_stream(path, body)
        self.addCleanup(connection.close)
        return response.read()

    def test_every_api_streams_the_batch_and_then_the_rest(self):
        steps = (
            "Look. " + lookup("definition", "one"),
            self.edit("a.py", "return 1", "return 10"),
            "Changed.",
        )
        for path in (CHAT, RESPONSES, MESSAGES):
            with self.subTest(path=path):
                self.serve(*steps)
                text = self.messages[0]["content"]
                if path == CHAT:
                    body = chat_body(
                        messages=self.messages, tools=TOOLS, reasoning_effort="none"
                    )
                elif path == RESPONSES:
                    body = responses_body(
                        input=text,
                        tools=[{"type": "function", **t["function"]} for t in TOOLS],
                        reasoning={"effort": "none"},
                    )
                else:
                    body = chat_body(
                        messages=self.messages,
                        max_tokens=64,
                        thinking={"type": "disabled"},
                        tools=[
                            {
                                "name": t["function"]["name"],
                                "input_schema": t["function"]["parameters"],
                            }
                            for t in TOOLS
                        ],
                    )
                payload = self.open(path, {**body, "stream": True}).decode()
                self.assertNotIn("code_lookup", payload)
                self.assertNotIn("Changed.", payload)
                self.assertIn("Look.", payload)
                self.assertIn("return 10", payload)
                path_on_disk = self.repository.path / "a.py"
                path_on_disk.write_text("def one():\n    return 10\n")
                follow = self.follow(path, body, payload)
                answer = self.open(path, {**follow, "stream": True}).decode()
                self.assertIn("Changed.", answer)
                self.assertEqual(len(self.runtime.requests), 3)
                path_on_disk.write_text(FILES["a.py"])

    def follow(self, path, body, payload):
        """The request that reports the batch, as an agent of that API."""
        if path == CHAT:
            chunks = [
                json.loads(line[6:])
                for line in payload.splitlines()
                if line.startswith("data: {")
            ]
            calls = [
                made
                for chunk in chunks
                for made in chunk["choices"][0]["delta"].get("tool_calls", [])
            ]
            arguments = "".join(c["function"].get("arguments", "") for c in calls)
            made = {
                **calls[0],
                "function": {**calls[0]["function"], "arguments": arguments},
            }
            result = {"role": "tool", "tool_call_id": made["id"], "content": "ok"}
            message = {"role": "assistant", "content": "Look.", "tool_calls": [made]}
            return {**body, "messages": [*body["messages"], message, result]}
        if path == RESPONSES:
            done = response_events(payload.encode())[-1]
            done = done[1] if isinstance(done, tuple) else done
            response = done["response"]
            (made,) = [i for i in response["output"] if i["type"] == "function_call"]
            return {
                **body,
                "previous_response_id": response["id"],
                "input": [
                    {
                        "type": "function_call_output",
                        "call_id": made["call_id"],
                        "output": "ok",
                    }
                ],
            }
        events = [
            json.loads(line[6:])
            for line in payload.splitlines()
            if line.startswith("data: {")
        ]
        (made,) = [
            event["content_block"]
            for event in events
            if event["type"] == "content_block_start"
            and event["content_block"]["type"] == "tool_use"
        ]
        arguments = "".join(
            event["delta"].get("partial_json", "")
            for event in events
            if event["type"] == "content_block_delta"
        )
        made = {**made, "input": json.loads(arguments)}
        result = {"type": "tool_result", "tool_use_id": made["id"], "content": "ok"}
        return {
            **body,
            "messages": [
                *body["messages"],
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Look."}, made],
                },
                {"role": "user", "content": [result]},
            ],
        }

    def test_an_agent_that_leaves_cancels_the_hidden_step(self):
        hidden = Plan([[101]], block=True)
        self.serve(lookup("search", "one"), "late", plans=[Plan([[100]]), hidden])
        connection, response = self.served.open_stream(
            CHAT,
            chat_body(
                messages=self.messages,
                tools=TOOLS,
                reasoning_effort="none",
                stream=True,
            ),
        )
        self.assertTrue(hidden.started.wait(2))
        response.close()
        connection.close()
        self.assertTrue(hidden.ended.wait(2))

    def test_the_stream_stays_alive_during_a_lookup(self):
        self.serve(lookup("search", "one"), "Done.")
        release = threading.Event()
        graph = self.coding.graphs.get(self.repository.path)

        def slow(*_):
            release.wait(2)
            return "found"

        with (
            mock.patch.object(graph, "lookup", slow),
            mock.patch("server.server.SSE_KEEPALIVE_SECONDS", 0.05),
        ):
            connection, response = self.served.open_stream(
                CHAT,
                chat_body(
                    messages=self.messages,
                    tools=TOOLS,
                    reasoning_effort="none",
                    stream=True,
                ),
            )
            self.addCleanup(connection.close)
            time.sleep(0.4)
            release.set()
            payload = response.read().decode()
        self.assertGreater(payload.count('"delta":{}'), 3)


class MemoryTests(CodingTestCase):
    def test_a_history_the_agent_changed_is_used_as_sent(self):
        self.serve(lookup("search", "one"), "It is there.", "Yes.")
        self.ask()
        self.messages = [
            {"role": "user", "content": "A summary instead."},
            *self.messages[1:],
            {"role": "user", "content": "Sure?"},
        ]
        self.ask()
        self.assertEqual(
            [message["role"] for message in self.prompt()],
            ["user", "assistant", "user"],
        )

    def test_a_users_picture_comes_before_the_waiting_command(self):
        edit = self.edit("a.py", "return 1", "return 10")
        picture = {"type": "image_url", "image_url": {"url": "data:,"}}
        only = memory._only_reminders
        self.assertFalse(only({"role": "user", "content": [picture]}))
        self.assertTrue(only({"role": "user", "content": " \n"}))
        self.serve(edit + call("Bash", command="deploy"), "I see.")
        self.report(self.ask())
        reminders = "<system-reminder>Be brief.</system-reminder>\n" * 50
        self.messages.append({"role": "user", "content": reminders + "Stop."})
        began = time.monotonic()
        self.assertEqual(self.ask()["message"]["content"], "I see.")
        self.assertLess(time.monotonic() - began, 2)

    def test_input_is_given_back_with_the_answer(self):
        self.serve("Hi.")
        self.messages[0]["content"] += " x" * 20000
        gc.collect()
        gc.disable()
        self.addCleanup(gc.enable)
        self.ask()
        # The fake engine keeps what it was asked.
        self.runtime.requests.clear()
        for kept in vars(self.runtime).values():
            if isinstance(kept, (list, dict)):
                kept.clear()
        deadline = time.monotonic() + 5
        while self.served.server.request_bodies.stats()["active"]:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)

    def test_another_cache_salt_shares_nothing(self):
        self.serve(lookup("search", "one"), "It is there.", "Yes.")
        self.ask(cache_salt="a")
        self.messages.append({"role": "user", "content": "Sure?"})
        self.ask(cache_salt="b")
        self.assertEqual(len(self.prompt()), 3)


if __name__ == "__main__":
    unittest.main()
