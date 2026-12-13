"""Edits read from agents' calls, applied in memory and written as calls."""

import random
import time
import unittest

from server.coding import edits
from server.coding.edits import Delete, EditError, EditTools, Replace, Write


def tool(name, required, **properties):
    parameters = {"type": "object", "properties": properties, "required": required}
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


TEXT = {"type": "string"}
CLAUDE = [
    tool(
        "Edit",
        ["file_path", "old_string", "new_string"],
        file_path=TEXT,
        old_string=TEXT,
        new_string=TEXT,
        replace_all={"type": "boolean"},
    ),
    tool("Write", ["file_path", "content"], file_path=TEXT, content=TEXT),
    tool("Read", ["file_path"], file_path=TEXT),
]
OPENCODE = [
    tool(
        "edit",
        ["filePath", "oldString", "newString"],
        filePath=TEXT,
        oldString=TEXT,
        newString=TEXT,
        replaceAll={"type": "boolean"},
    ),
    tool("write", ["filePath", "content"], filePath=TEXT, content=TEXT),
]
PATCHER = [tool("apply_patch", ["input"], input=TEXT)]
LISTED = [
    tool(
        "multi_edit",
        ["path", "edits"],
        path=TEXT,
        edits={
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"old_text": TEXT, "new_text": TEXT},
            },
        },
    )
]
FILE = """package shop

func one() int {
	value := 1
	return value
}

func two() int {
	value := 2
	return value
}
"""


def replayed(tools, calls, files):
    """The files after the calls, applied one by one as an agent does."""
    files = dict(files)
    for name, arguments in calls:
        for edit in tools.read(name, arguments):
            if isinstance(edit, Replace):
                assert files[edit.path].count(edit.old) == 1
            files[edit.path] = edits.apply(edit, files.get(edit.path), repair=False)
    return files


class ReadingTests(unittest.TestCase):
    def test_every_shape(self):
        patch = "*** Begin Patch\n*** Add File: n.go\n+a\n*** Delete File: o.go\n"
        for tools, name, arguments, expected in (
            (
                CLAUDE,
                "Edit",
                {"file_path": "a", "old_string": "x", "new_string": "y"},
                [Replace("a", "x", "y")],
            ),
            (CLAUDE, "Write", {"file_path": "a", "content": "x"}, [Write("a", "x")]),
            (
                OPENCODE,
                "edit",
                {
                    "filePath": "a",
                    "oldString": "x",
                    "newString": "",
                    "replaceAll": True,
                },
                [Replace("a", "x", "", True)],
            ),
            (
                LISTED,
                "multi_edit",
                {"path": "a", "edits": [{"old_text": "x", "new_text": "y"}] * 2},
                [Replace("a", "x", "y")] * 2,
            ),
            (
                PATCHER,
                "apply_patch",
                {"input": patch + "*** End Patch"},
                [Write("n.go", "a\n"), Delete("o.go")],
            ),
            (CLAUDE, "Read", {"file_path": "a"}, None),
            (CLAUDE, "Edit", {"file_path": "a"}, None),
            (CLAUDE, "Bash", {"command": "ls"}, None),
            (PATCHER, "apply_patch", {"input": "nonsense"}, None),
            (
                PATCHER,
                "apply_patch",
                {
                    "input": "*** Begin Patch\n*** Update File: a\n*** Move to: b\n"
                    "@@\n-x\n+y\n*** End Patch"
                },
                None,
            ),
        ):
            with self.subTest(name=name, arguments=arguments):
                self.assertEqual(EditTools(tools).read(name, arguments), expected)

    def test_a_tool_that_only_looks_like_one_is_none(self):
        comment = tool("comment", ["path", "content"], path=TEXT, content=TEXT)
        strange = tool(
            "Edit",
            ["path", "old_string", "new_string", "reason"],
            path=TEXT,
            old_string=TEXT,
            new_string=TEXT,
            reason=TEXT,
        )
        self.assertFalse(EditTools([comment, strange]))
        self.assertFalse(EditTools(None))

    def test_an_argument_it_does_not_know_is_not_dropped(self):
        appending = tool("write_file", ["path", "content"], path=TEXT, content=TEXT)
        listed = LISTED[0]["function"]["parameters"]["properties"]["edits"]
        trying = tool("edit_file", ["path", "edits"], path=TEXT, edits=listed)
        tools = EditTools([*CLAUDE, appending, trying])
        pair = {"old_text": "a", "new_text": "b"}
        replacing = {"file_path": "a", "old_string": "b", "new_string": "c"}
        for name, arguments in (
            ("write_file", {"path": "a", "content": "b", "mode": "append"}),
            ("edit_file", {"path": "a", "edits": [pair], "dryRun": True}),
            ("edit_file", {"path": "a", "edits": [{**pair, "count": 2}]}),
            ("Edit", {**replacing, "replace_all": "yes"}),
        ):
            with self.subTest(name=name, arguments=arguments):
                self.assertIsNone(tools.read(name, arguments))


class ApplyingTests(unittest.TestCase):
    def test_an_exact_match(self):
        self.assertIn(
            "value := 3", edits.apply(Replace("a", "value := 1", "value := 3"), FILE)
        )
        twice = edits.apply(Replace("a", "return value", "return 0", True), FILE)
        self.assertEqual(twice.count("return 0"), 2)
        self.assertEqual(edits.apply(Replace("a", "", "new\n"), None), "new\n")

    def test_the_three_repairs(self):
        changed = FILE.replace("value := 1\n\treturn value", "value := 1\n\treturn 9")
        for old, new in (
            # Line numbers, as agents' read tools show them.
            ("4\t\tvalue := 1\n5\t\treturn value", "4\t\tvalue := 1\n5\t\treturn 9"),
            ("  4→\tvalue := 1\n  5→\treturn value", "\tvalue := 1\n\treturn 9"),
            # Trailing spaces.
            ("\tvalue := 1  \n\treturn value ", "\tvalue := 1\n\treturn 9"),
            # An even shift, and spaces for tabs.
            ("value := 1\nreturn value", "value := 1\nreturn 9"),
            ("\t\tvalue := 1\n\t\treturn value", "\t\tvalue := 1\n\t\treturn 9"),
            ("    value := 1\n    return value", "    value := 1\n    return 9"),
        ):
            with self.subTest(old=old):
                self.assertEqual(edits.apply(Replace("a", old, new), FILE), changed)
                with self.assertRaises(EditError):
                    edits.apply(Replace("a", old, new), FILE, repair=False)

    def test_a_shift_keeps_the_new_lines_shape(self):
        text = "class A:\n    def f(self):\n        return 1\n"
        edit = Replace(
            "a",
            "def f(self):\n    return 1",
            "def f(self):\n    if x:\n        return 2\n\n    return 1",
        )
        self.assertEqual(
            edits.apply(edit, text),
            "class A:\n    def f(self):\n        if x:\n            return 2\n\n"
            "        return 1\n",
        )

    def test_a_place_that_is_not_certain_is_refused(self):
        with self.assertRaisesRegex(EditError, "occurs 2 times in a, at lines 5, 10"):
            edits.apply(Replace("a", "return value", "return 0"), FILE)
        # Two places match but for their indentation.
        with self.assertRaisesRegex(EditError, "not in a"):
            edits.apply(Replace("a", "  return value\n}", "  return 0\n}"), FILE)
        with self.assertRaisesRegex(EditError, r"closest lines.*\n4: \tvalue := 1"):
            edits.apply(Replace("a", "\tvalue := 1\n\treturn valeu", "x"), FILE)
        for edit, text in (
            (Replace("a", "", "x"), FILE),
            (Replace("a", "x", "y"), None),
            (Replace("a", "one", "one"), FILE),
            (Replace("a", "\n \n", "y"), "a\n\nb"),
        ):
            with self.assertRaises(EditError):
                edits.apply(edit, text)

    def test_line_numbers_must_be_the_files_own(self):
        codes = "CODES = {\n    200: 'OK',\n    404: 'Lost',\n}\n"
        for old, new in (
            # Keys, not line numbers: the change is in what would be taken off.
            ("404: 'OK',", "405: 'OK',"),
            # They would name another line.
            ("    404: 'OK',", "    404: 'Not Found',"),
            # Some new lines have one: which are copied is not certain.
            ("2\t    200: 'OK',", "2\t    200: 'OK',\n    201: 'Made',"),
        ):
            with self.subTest(old=old, new=new), self.assertRaises(EditError):
                edits.apply(Replace("a", old, new), codes)
        self.assertEqual(
            edits.apply(Replace("a", "2\t    200: 'OK',", "    200: 'Fine',"), codes),
            codes.replace("OK", "Fine"),
        )

    def test_a_patch(self):
        patch = (
            "*** Begin Patch\n*** Update File: a\n@@ func two() int {\n"
            " \tvalue := 2\n-\treturn value\n+\treturn 0\n*** End Patch"
        )
        (edit,) = edits.read_patch(patch)
        self.assertEqual(
            edits.apply(edit, FILE),
            FILE.replace("value := 2\n\treturn value", "value := 2\n\treturn 0"),
        )
        with self.assertRaisesRegex(EditError, "lines to patch are not in a"):
            edits.apply(edit, FILE.replace("value := 2", "value := 5"))
        with self.assertRaisesRegex(EditError, "no line"):
            edits.apply(edit, "x\n")


class WritingTests(unittest.TestCase):
    def test_the_calls_make_the_change(self):
        after = FILE.replace("value := 1", "value := 7") + "\nfunc three() {}\n"
        changes = [("a.go", FILE, after), ("new/b.go", None, "package b\n")]
        files = {"a.go": FILE}
        for tools in (CLAUDE, OPENCODE, PATCHER):
            with self.subTest(tools=tools[0]["function"]["name"]):
                agent = EditTools(tools)
                calls = agent.calls(changes)
                self.assertEqual(len(calls), 1 if tools is PATCHER else 3)
                self.assertEqual(
                    replayed(agent, calls, files),
                    {"a.go": after, "new/b.go": "package b\n"},
                )
        agent = EditTools(LISTED)
        self.assertEqual(
            replayed(agent, agent.calls(changes[:1]), files), {"a.go": after}
        )

    def test_what_the_tools_cannot_make(self):
        self.assertIsNone(EditTools(LISTED).calls([("n", None, "x\n")]))
        self.assertIsNone(EditTools(CLAUDE).calls([("a", FILE, None)]))
        self.assertIsNone(EditTools(PATCHER).calls([("a", FILE, FILE + "end")]))
        calls = EditTools(PATCHER).calls([("a", FILE, None)])
        self.assertIn("*** Delete File: a", calls[0][1]["input"])

    def test_a_rewritten_file_goes_whole(self):
        (call,) = EditTools(CLAUDE).calls([("a", FILE, "package other\n")])
        self.assertEqual(call[0], "Write")

    def test_a_change_in_many_places(self):
        before = '{"a": 1,\n"b": 2},\n\n\n\n\n' * 2000
        after = before.replace('"a": 1', '"a": 3')
        tools = EditTools(CLAUDE)
        began = time.monotonic()
        # Not two thousand calls, and not after minutes.
        self.assertEqual([c[0] for c in tools.calls([("f", before, after)])], ["Write"])
        self.assertIsNone(EditTools(CLAUDE[:1]).calls([("f", before, after)]))
        self.assertLess(time.monotonic() - began, 5)
        edit = Replace("f", '"a": 1', '"a": 3', every=True)
        ((name, arguments),) = tools.calls(
            [("f", before, after)], everywhere={"f": edit}
        )
        self.assertEqual((name, arguments["replace_all"]), ("Edit", True))

    def test_a_whole_file_keeps_its_line_ends(self):
        ((name, arguments),) = EditTools(CLAUDE).calls(
            [("f", "a\nb\n", "c\nd\n")], windows={"f"}
        )
        self.assertEqual((name, arguments["content"]), ("Write", "c\r\nd\r\n"))

    def test_random_changes_survive_the_round_trip(self):
        # Few different lines, so that most texts stand in many places.
        chance = random.Random(8)
        words = ["a", "b", "}", "", "\treturn x", "  a", "if y {"]
        for number in range(300):
            before = [chance.choice(words) for _ in range(chance.randrange(1, 40))]
            after = list(before)
            for _ in range(chance.randrange(1, 5)):
                start = chance.randrange(len(after) + 1)
                end = min(len(after), start + chance.randrange(3))
                after[start:end] = [
                    chance.choice([*words, f"new {number}"])
                    for _ in range(chance.randrange(4))
                ]
            end = chance.choice(["\n", ""])
            before, after = "\n".join(before) + end, "\n".join(after) + end
            if before == after:
                continue
            for tools in (CLAUDE, [CLAUDE[0]], PATCHER, LISTED):
                agent = EditTools(tools)
                calls = agent.calls([("f", before, after)])
                if calls is None:
                    self.assertIsNot(tools, CLAUDE)
                    continue
                with self.subTest(number=number, tool=calls[0][0]):
                    self.assertEqual(
                        replayed(agent, calls, {"f": before}), {"f": after}
                    )
