"""The code check, with a scripted language server and with the real ones."""

import dataclasses
import os
import re
import signal
import sys
import tempfile
import textwrap
import time
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from dev.tests.server.test_coding_graph import Repository
from server.coding import check
from server.coding.check import Checker

# Says each line with the word broken is an error, and does what other words
# of the text tell it to.
SERVER = textwrap.dedent(
    """
    import json, sys, time

    texts, disk = {}, []

    def send(message):
        data = json.dumps({"jsonrpc": "2.0", **message}).encode()
        sys.stdout.buffer.write(b"Content-Length: %d\\r\\n\\r\\n" % len(data) + data)
        sys.stdout.buffer.flush()

    while header := sys.stdin.buffer.readline():
        sys.stdin.buffer.readline()
        message = json.loads(sys.stdin.buffer.read(int(header.split(b":")[1])))
        method, params = message.get("method"), message.get("params")
        if method == "textDocument/didOpen":
            texts[params["textDocument"]["uri"]] = params["textDocument"]["text"]
        elif method == "textDocument/didClose":
            texts.pop(params["textDocument"]["uri"])
        elif method == "workspace/didChangeWatchedFiles":
            disk += [c["uri"].rpartition("/")[2] for c in params["changes"]]
        elif method == "textDocument/diagnostic":
            text = texts[params["textDocument"]["uri"]]
            if "crash" in text:
                sys.exit(1)
            if "sleep" in text:
                time.sleep(5)
            found = [
                (number, f"{line.strip()} is wrong")
                for number, line in enumerate(text.splitlines())
                if "broken" in line
            ]
            if "missing" in text:
                found.append((0, "Cannot find module `numpy`"))
            if "disk" in text:
                found.append((0, "changed: " + " ".join(disk)))
            place = lambda n: {"start": {"line": n, "character": 0}}
            items = [{"range": place(n), "severity": 1, "message": m} for n, m in found]
            items.append({"range": place(0), "severity": 2, "message": "a warning"})
            send({"id": message["id"], "result": {"kind": "full", "items": items}})
        elif "id" in message and method:
            send({"id": 900, "method": "workspace/configuration",
                  "params": {"items": [{}]}})
            send({"id": message["id"], "result": {}})
    """
)


def wait_until(test, condition, seconds=5):
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            test.fail("it did not happen in time")
        time.sleep(0.01)


class CheckerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        script = Path(folder.name) / "server.py"
        script.write_text(SERVER)
        python = check.LANGUAGES[-1]
        self.language = dataclasses.replace(
            python,
            command=(sys.executable, str(script)),
            missing=re.compile("Cannot find module"),
            alone=False,
        )
        for patch in (
            mock.patch.object(check, "LANGUAGES", (self.language,)),
            # What the Mac has left does not decide these.
            mock.patch.object(check, "memory_pressure", return_value=1),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.repository = Repository(self, {"a.py": "a = 1\n", "b.py": "b = 1\n"})
        self.reasons = Counter()
        self.checker = self.started(
            Checker(lambda reason: self.reasons.update([reason]))
        )

    def started(self, checker):
        self.addCleanup(checker.close)
        return checker

    def ready(self, repository=None):
        repository = repository or self.repository
        self.checker.warm(repository.path)
        wait_until(
            self,
            lambda: any(
                running["ready"] and running["folder"] == str(repository.path)
                for running in self.checker.stats()["running"]
            ),
        )

    def check(self, **files):
        """The new errors when files get the given texts, in place of what the
        disk holds."""
        changes = {}
        for name, text in files.items():
            path = self.repository.path / f"{name}.py"
            before = path.read_text() if path.exists() else None
            changes[path] = before, text
        return self.checker.check(self.repository.path, changes)

    def test_only_new_errors_count(self):
        self.repository.write("a.py", "old broken\n")
        self.ready()
        self.assertEqual(self.check(a="x\nold broken\n"), [])
        self.assertEqual(
            self.check(a="x\nold broken\nnew broken\n", c="broken = 1\n"),
            ["a.py:3: new broken is wrong", "c.py:1: broken = 1 is wrong"],
        )
        # A second one of the same is new.
        self.assertEqual(
            self.check(a="old broken\nold broken\n"), ["a.py:2: old broken is wrong"]
        )
        self.assertFalse(self.reasons)

    def test_at_most_ten_are_named(self):
        self.ready()
        found = self.check(a="broken\n" * 13)
        self.assertEqual(len(found), 11)
        self.assertEqual(found[-1], "(3 more errors)")

    def test_a_file_with_a_missing_dependency_is_not_judged(self):
        self.ready()
        self.assertEqual(
            self.check(a="missing\nbroken\n", b="broken\n"), ["b.py:1: broken is wrong"]
        )
        self.assertEqual(self.reasons, {"missing dependencies": 1})

    def test_the_server_hears_of_files_that_change(self):
        self.ready()
        self.repository.write("b.py", "b = 22\n")
        self.repository.write("c.py", "c = 1\n")
        (said,) = self.check(a="disk\n")
        self.assertIn("b.py", said)
        self.assertIn("c.py", said)
        self.assertNotIn("a.py ", said)

    def test_an_edit_passes_until_the_server_is_ready_and_where_it_fails(self):
        self.assertEqual(self.check(a="broken\n"), [])
        self.assertEqual(self.reasons, {"language server not ready": 1})
        self.ready()
        self.assertEqual(self.check(a="crash\n"), [])
        self.assertEqual(self.reasons["language server failed"], 1)
        # It is started again.
        wait_until(self, lambda: not self.checker.stats()["running"])
        self.check(a="x\n")
        self.ready()
        self.assertEqual(len(self.check(a="broken\n")), 1)

    def test_a_slow_check_is_given_up(self):
        self.ready()
        with mock.patch.object(check, "MAX_SECONDS", 0.3):
            began = time.monotonic()
            self.assertEqual(self.check(a="sleep\nbroken\n"), [])
        self.assertLess(time.monotonic() - began, 2)
        self.assertEqual(self.reasons, {"check too slow": 1})

    def test_a_kind_of_file_without_a_server_passes(self):
        path = self.repository.path / "a.txt"
        self.assertEqual(
            self.checker.check(self.repository.path, {path: ("", "x")}), []
        )
        self.assertEqual(self.reasons, {"no check for this kind of file": 1})

    def test_a_third_project_takes_the_place_of_an_idle_one(self):
        second, third = (Repository(self, {"a.py": "a = 1\n"}) for _ in range(2))
        self.ready()
        self.ready(second)
        change = {third.path / "a.py": ("a = 1\n", "broken\n")}
        self.assertEqual(self.checker.check(third.path, change), [])
        self.assertEqual(len(self.checker.stats()["running"]), 2)
        with mock.patch.object(check, "YIELD_SECONDS", 0):
            self.checker.check(third.path, change)
        self.assertEqual(
            {running["folder"] for running in self.checker.stats()["running"]},
            {str(second.path), str(third.path)},
        )

    def test_memory_and_idleness_stop_servers(self):
        for change in (
            mock.patch.object(check, "memory_pressure", return_value=4),
            mock.patch.object(check, "IDLE_SECONDS", -1),
            mock.patch.object(check, "MAX_SERVER_BYTES", 1),
        ):
            with self.subTest(change=change):
                self.checker = self.started(Checker(lambda reason: None))
                self.ready()
                (project,) = self.checker._projects.values()
                with change:
                    wait_until(self, lambda: not self.checker.stats()["running"])
                wait_until(self, lambda project=project: not project.server.alive)

    def test_none_starts_under_memory_pressure(self):
        with mock.patch.object(check, "memory_pressure", return_value=2):
            self.assertEqual(self.check(a="broken\n"), [])
            self.assertEqual(self.checker.stats()["running"], [])

    def test_a_server_past_its_memory_while_it_warms_up_goes_on(self):
        warmed = dataclasses.replace(self.language, warm={"WARM": "1"})
        with (
            mock.patch.object(check, "LANGUAGES", (warmed,)),
            mock.patch.object(check, "_WARM_BYTES", -1),
        ):
            self.repository.write("more/c.py", "c = 1\n")
            self.ready()
            self.assertEqual(len(self.check(a="broken\n")), 1)

    def test_memory_is_measured(self):
        self.ready()
        wait_until(self, lambda: self.checker.stats()["running"][0]["bytes"] > 1 << 20)

    def test_a_server_that_ended_can_be_stopped(self):
        self.ready()
        (project,) = self.checker._projects.values()
        os.kill(project.server.process.pid, signal.SIGKILL)
        project.stop()
        self.assertFalse(project.server.alive)


GO = {
    "go.mod": "module example.com/shop\n\ngo 1.21\n",
    "one/one.go": "package one\n\nfunc One() int { return 1 }\n",
    "two/two.go": 'package two\n\nimport "example.com/shop/one"\n\n'
    "func Two() int { return one.One() + 1 }\n",
}
TYPESCRIPT = {
    "tsconfig.json": '{"compilerOptions":{"strict":true,"noEmit":true,"types":[]}}',
    "one.ts": "export function one(): number { return 1 }\n",
    "two.ts": "import { one } from './one'\nexport const two: number = one() + 1\n",
}
PYTHON = {
    "pyproject.toml": "[project]\nname = 'shop'\n",
    "one.py": "def one() -> int:\n    return 1\n",
    "two.py": "from one import one\n\ntwo: int = one() + 1\n",
}


class RealServerTests(unittest.TestCase):
    """What the pinned servers say, where `make install` brought them."""

    def test_memory_pressure_is_read(self):
        self.assertIn(check.memory_pressure(), (1, 2, 4))

    def test_a_projects_settings_run_no_program(self):
        with tempfile.TemporaryDirectory() as folder:
            ran = Path(folder) / "ran"
            program = f"#!/bin/sh\ntouch '{ran}'\n"
            checker = self.started(
                check.LANGUAGES[2],
                {
                    "evil": program,
                    ".venv/bin/python": program,
                    ".venv/lib/python3.13/site-packages/lib.py": "def f(x: int): pass\n",
                    ".venv/lib/python3.13/site-packages/own.py": "",
                    "src/own.py": "def g(): pass\n",
                    "pyproject.toml": "[project]\nname = 'shop'\n"
                    "[tool.pyrefly]\npython-interpreter-path = './evil'\n",
                    "one.py": "from lib import f\n",
                },
                programs=("evil", ".venv/bin/python"),
            )
            # The packages are found all the same, after the project itself.
            (found,) = self.check(checker, one="from lib import f\nf('a')\n")
            self.assertTrue(found.startswith("one.py:2: "), found)
            self.assertFalse(ran.exists())
            self.assertEqual(self.check(checker, one="from own import g\ng()\n"), [])
            self.assertFalse(self.reasons)

    def started(self, language, files, programs=()):
        if reason := check.missing_tool(language):
            self.skipTest(reason)
        self.files, self.reasons = files, Counter()
        self.repository = Repository(self, files)
        for name in programs:
            (self.repository.path / name).chmod(0o755)
        checker = Checker(lambda reason: self.reasons.update([reason]))
        self.addCleanup(checker.close)
        checker.warm(self.repository.path)
        wait_until(
            self, lambda: any(r["ready"] for r in checker.stats()["running"]), 60
        )
        return checker

    def check(self, checker, **texts):
        """The new errors of edits to the files `one` and `two`."""
        changes = {}
        for stem, text in texts.items():
            (name,) = (name for name in self.files if Path(name).stem == stem)
            changes[self.repository.path / name] = self.files[name], text
        with mock.patch.object(check, "MAX_SECONDS", 30):
            return checker.check(self.repository.path, changes)

    def test_an_edit_over_two_files_is_judged_as_a_whole(self):
        for number, files, one, two, old, new, fixed, module, missing in (
            (
                *(0, GO, "one/one.go", "two/two.go"),
                *("One() int", "One(n int) int", ("one.One()", "one.One(2)")),
                *('"example.com/shop/one"', '"github.com/none/none"'),
            ),
            (
                *(1, TYPESCRIPT, "one.ts", "two.ts"),
                *("one()", "one(n: number)", ("one()", "one(2)")),
                *("'./one'", "'none'"),
            ),
        ):
            language = check.LANGUAGES[number]
            with self.subTest(language=language.name):
                checker = self.started(language, files)
                changed = files[one].replace(old, new)
                # The first file is right alone; the second no longer is.
                found = self.check(checker, one=changed, two=files[two] + "\n")
                self.assertTrue(found and found[0].startswith(two), found)
                self.assertEqual(
                    self.check(checker, one=changed, two=files[two].replace(*fixed)), []
                )
                self.assertFalse(self.reasons)
                # A dependency that is not installed is not the edit's error.
                lost = files[two].replace(module, missing)
                self.assertEqual(self.check(checker, two=lost), [])
                self.assertEqual(self.reasons, {"missing dependencies": 1})
                checker.close()

    def test_python_files_are_judged_one_at_a_time(self):
        checker = self.started(check.LANGUAGES[2], PYTHON)
        wrong = PYTHON["two.py"].replace("= one()", "= one(2)")
        (found,) = self.check(checker, two=wrong)
        self.assertTrue(found.startswith("two.py:3: "), found)
        self.assertFalse(self.reasons)
        lost = PYTHON["two.py"].replace("from one", "from none_such")
        self.assertEqual(self.check(checker, two=lost), [])
        self.assertEqual(self.reasons, {"missing dependencies": 1})
        self.assertEqual(
            self.check(checker, one=PYTHON["one.py"] + "\n", two=wrong), []
        )
        self.assertEqual(self.reasons["several Python files at once"], 1)


if __name__ == "__main__":
    unittest.main()
