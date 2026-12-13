"""The code graph and the repositories it may read."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from server.coding import graph, parse, repository
from server.coding.repository import Roots

GO = """package shop

const Limit = 3

type Cart struct{ Items []Item }

type Pricer interface {
	Price(item Item) int
}

func (c *Cart) Total() int {
	return sum(c.Items) // Total, in words
}

func sum(items []Item) int { return len(items) * Limit }
"""
TYPESCRIPT = """export interface Order { id: string }
export const rate = 2
export class Desk {
  open(order: Order) { return price(order) }
}
export function price(order: Order) { return rate }
"""
TSX = """import { price } from './order'
export const Row = (props: { n: number }) => <b>{price(props.n)}</b>
"""
PYTHON = """LIMIT = 3

class Till:
    def ring(self):
        return total([LIMIT])

def total(items):
    "total of the items"
    return sum(items)
"""


class Repository:
    def __init__(self, test, files):
        folder = tempfile.TemporaryDirectory()
        test.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.path = self.root / "shop"
        self.path.mkdir()
        subprocess.run(["git", "init", "-q", self.path], check=True)
        for name, text in files.items():
            self.write(name, text)

    def write(self, name, text):
        path = self.path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.repository = Repository(
            self,
            {
                "cart/cart.go": GO,
                "web/order.ts": TYPESCRIPT,
                "web/row.tsx": TSX,
                "till.py": PYTHON,
            },
        )
        self.graph = graph.Graph(self.repository.path)

    def test_a_definition_is_its_place_and_code(self):
        for query, place, code in (
            ("Total", "cart/cart.go:11-13 (method)", "return sum(c.Items)"),
            ("Cart.Total", "cart/cart.go:11-13 (method)", "func (c *Cart) Total"),
            ("Limit", "cart/cart.go:3-3 (constant)", "Limit = 3"),
            ("Price", "cart/cart.go:8-8 (interface method)", "Price(item Item) int"),
            ("Desk", "web/order.ts:3-5 (class)", "open(order: Order)"),
            ("rate", "web/order.ts:2-2 (variable)", "rate = 2"),
            ("Row", "web/row.tsx:2-2 (variable)", "<b>{price(props.n)}</b>"),
            ("ring", "till.py:4-5 (function)", "return total([LIMIT])"),
            ("LIMIT", "till.py:1-1 (variable)", "LIMIT = 3"),
        ):
            with self.subTest(query=query):
                answer = self.graph.lookup("definition", query)
                self.assertIn(place, answer)
                self.assertIn(code, answer)

    def test_references_name_the_function_around_each_use(self):
        answer = self.graph.lookup("references", "price")
        self.assertIn("web/order.ts:4 in open: open(order: Order)", answer)
        self.assertIn("web/row.tsx:2 in Row:", answer)
        self.assertIn("matched by name", answer)
        # Words in comments and strings are no uses.
        self.assertNotIn(":12", self.graph.lookup("references", "Total"))
        self.assertNotIn("till.py:8", self.graph.lookup("references", "total"))

    def test_outline_and_search(self):
        outline = self.graph.lookup("outline", "till.py")
        self.assertIn("3-5 class Till", outline)
        self.assertIn("7-9 function total", outline)
        absolute = os.fspath(self.repository.path / "till.py")
        self.assertEqual(outline, self.graph.lookup("outline", absolute))
        self.assertIn("web/order.ts", self.graph.lookup("outline", "order.ts"))
        found = self.graph.lookup("search", "tot").splitlines()
        self.assertEqual({line.split(":")[0] for line in found}, {"Total", "total"})

    def test_an_unknown_name_suggests_similar_ones(self):
        answer = self.graph.lookup("definition", "tota")
        self.assertIn("No definition of 'tota'", answer)
        self.assertIn("total", answer)
        self.assertIn("kind must be", self.graph.lookup("callers", "total"))

    def test_every_lookup_sees_the_disk_as_it_is(self):
        self.graph.refresh()
        self.repository.write("till.py", "def total_due():\n    pass\n")
        self.repository.write("new.go", "package shop\n\nfunc Fresh() {}\n")
        (self.repository.path / "web/row.tsx").unlink()
        self.assertIn("till.py:1-2", self.graph.lookup("definition", "total_due"))
        self.assertIn("No definition", self.graph.lookup("definition", "ring"))
        self.assertIn("new.go:3-3", self.graph.lookup("definition", "Fresh"))
        self.assertIn("No definition", self.graph.lookup("definition", "Row"))
        self.assertNotIn("row.tsx", self.graph.lookup("references", "price"))

    def test_the_draft_stands_for_the_disk(self):
        draft = {
            "till.py": "def drafted():\n    return price\n",
            "brand/new.ts": "export function made() { return 1 }\n",
            "gone.go": None,
        }
        self.assertIn("till.py:1-2", self.graph.lookup("definition", "drafted", draft))
        self.assertIn("No definition", self.graph.lookup("definition", "ring", draft))
        self.assertIn("brand/new.ts:1", self.graph.lookup("search", "made", draft))
        self.assertIn("till.py:2", self.graph.lookup("references", "price", draft))
        self.assertIn("till.py:4-5", self.graph.lookup("definition", "ring"))

    def test_files_left_out(self):
        outside = self.repository.root / "outside.py"
        outside.write_text("def secret():\n    pass\n")
        (self.repository.path / "link.py").symlink_to(outside)
        self.repository.write(".gitignore", "built/\n")
        self.repository.write("built/out.py", "def generated():\n    pass\n")
        self.repository.write(
            "big.py", "def big():\n    pass\n" + "#" * parse.MAX_FILE_BYTES
        )
        for name in ("secret", "generated", "big"):
            self.assertIn("No definition", self.graph.lookup("definition", name))

    def test_every_definition_of_a_name_is_given_and_long_answers_are_cut(self):
        for number in range(80):
            body = "    x = 1\n" * 40
            self.repository.write(f"p{number:02}.py", f"def same():\n{body}")
        answer = self.graph.lookup("definition", "same")
        self.assertIn("80 definitions have the name same", answer)
        self.assertIn("more definitions left out", answer)
        self.assertLess(len(answer), graph.MAX_ANSWER_CHARACTERS + 200)

    def test_workers_and_this_process_parse_alike(self):
        for number in range(graph._WORKER_FILES + 5):
            self.repository.write(f"many/f{number}.py", f"def made_{number}(): pass\n")
        self.graph.refresh()
        self.assertEqual(self.graph.stats()["files"], graph._WORKER_FILES + 9)
        self.assertIn("many/f7.py:1", self.graph.lookup("definition", "made_7"))

    def test_links_lead_nowhere(self):
        outside = self.repository.root / "outside"
        outside.mkdir()
        (outside / "secret.py").write_text("SECRET_KEY = 'hunter2'\n")
        self.repository.write("linked/secret.py", "def inside(): pass\n")
        git = ["git", "-C", self.repository.path]
        subprocess.run([*git, "add", "."], check=True)
        # A tracked folder that becomes a link, and a tracked link.
        (self.repository.path / "linked/secret.py").unlink()
        (self.repository.path / "linked").rmdir()
        (self.repository.path / "linked").symlink_to(outside)
        (self.repository.path / "link.py").symlink_to(outside / "secret.py")
        # A path out of the repository in a crafted index.
        listed = b"../outside/secret.py\0till.py\0link.py\0linked/secret.py\0"
        done = subprocess.CompletedProcess([], 0, stdout=listed)
        self.assertNotIn("hunter2", self.graph.lookup("definition", "SECRET_KEY"))
        with mock.patch.object(repository.subprocess, "run", return_value=done):
            names = repository.scan(self.repository.path, parse.language_of)
        self.assertEqual(list(names), ["till.py"])

    def test_a_repositorys_settings_run_no_program(self):
        ran = self.repository.root / "ran"
        program = self.repository.root / "program"
        program.write_text(f"#!/bin/sh\ntouch '{ran}'\n")
        program.chmod(0o755)
        for name, value in (
            ("core.fsmonitor", program),
            ("core.repositoryformatversion", "1"),
            ("extensions.partialClone", "origin"),
            ("remote.origin.url", self.repository.root / "nowhere"),
            ("remote.origin.promisor", "true"),
            ("remote.origin.uploadpack", program),
        ):
            subprocess.run(
                ["git", "-C", self.repository.path, "config", name, str(value)],
                check=True,
            )
        self.graph.lookup("search", "till")
        # What a partial clone lacks is not fetched.
        lacking = subprocess.run(
            ["git", "-C", self.repository.path, "cat-file", "-e", "1" * 40],
            env={**os.environ, **repository.GIT_ENVIRONMENT},
            capture_output=True,
        )
        self.assertNotEqual(lacking.returncode, 0)
        self.assertFalse(ran.exists())

    def test_a_folder_git_cannot_list_says_so(self):
        broken = graph.Graph(self.repository.root)
        self.assertIn("Use your other tools", broken.lookup("search", "x"))

    def test_the_graphs_used_last_are_kept(self):
        graphs = graph.Graphs()
        first = graphs.get(Path("/a"))
        for name in "bcd":
            graphs.get(Path(f"/{name}"))
        self.assertIs(graphs.get(Path("/a")), first)
        graphs.get(Path("/e"))
        self.assertEqual(
            [s["repository"] for s in graphs.stats()], ["/c", "/d", "/a", "/e"]
        )


class RootsTests(unittest.TestCase):
    def setUp(self):
        self.repository = Repository(self, {"a/b.go": "package a\n"})
        self.roots = Roots([self.repository.root])

    def test_the_latest_path_names_the_repository(self):
        other = self.repository.root / "other"
        subprocess.run(["git", "init", "-q", other], check=True)
        shop = self.repository.path
        system = {"role": "system", "content": f"Working directory: {shop}\n"}
        for messages, expected in (
            ([system], shop),
            ([{"role": "user", "content": "hi"}], None),
            ([system, {"role": "user", "content": f"see `{other}/x.py`."}], other),
            (
                [
                    system,
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "function": {
                                    "arguments": f'{{"path":"{other}/new/y.go"}}'
                                }
                            }
                        ],
                    },
                ],
                other,
            ),
            # A path in no repository leaves the one before it.
            ([system, {"role": "user", "content": f"{self.repository.root}/z"}], shop),
            (
                [{"role": "user", "content": [{"type": "text", "text": f"{shop}"}]}],
                shop,
            ),
        ):
            with self.subTest(messages=messages):
                self.assertEqual(self.roots.repository(messages), expected)

    def test_text_that_is_no_path_is_passed_over(self):
        root = self.repository.path
        for tail in ("x" * 300, "a" + chr(0) + "b", chr(0xD800)):
            with self.subTest(tail=ascii(tail[-5:])):
                messages = [{"role": "user", "content": f"{root}/{tail}"}]
                self.roots.repository(messages)
                self.assertIsNone(self.roots.resolve(root, tail + chr(0)))

    def test_the_working_folder_is_the_one_the_agent_names(self):
        (self.repository.path / "app").mkdir()
        path = self.repository.path

        def folder(*texts, role="system"):
            messages = [{"role": role, "content": text} for text in texts]
            return self.roots.working_folder(messages)

        self.assertEqual(
            folder(f"<env>\n  Working directory: {path}/app\n"), path / "app"
        )
        self.assertEqual(folder(f"<cwd>{path}</cwd>", f"cwd: {path}"), path)
        self.assertEqual(folder(f"<cwd>{path}</cwd>", role="user"), path)
        # Not certain: none, two, a file's or a user's words, or one that is
        # no folder inside the roots.
        self.assertIsNone(folder(f"Look at {path}."))
        self.assertIsNone(folder(f"cwd: {path}", f"cwd: {path}/app"))
        self.assertIsNone(folder(f"cwd: {path}", role="tool"))
        self.assertIsNone(folder(f"The log says: cwd: {path}", role="user"))
        for other in ("/usr", f"{path}/app, and {'so on ' * 80}", f"{path}/none"):
            with self.subTest(other=other[:40]):
                self.assertIsNone(folder(f"Working directory: {other}"))
                self.assertIsNone(folder(f"cwd: {path}", f"Working directory: {other}"))

    def test_nothing_outside_the_roots_resolves(self):
        shop = self.repository.path
        (shop / "out").symlink_to("/etc")
        self.assertEqual(self.roots.resolve(shop, "a/b.go"), shop / "a/b.go")
        self.assertEqual(self.roots.resolve(shop, "new/c.go"), shop / "new/c.go")
        for name in ("/etc/hosts", "out/hosts", "../../../etc/hosts"):
            self.assertIsNone(self.roots.resolve(shop, name))
        self.assertIsNone(self.roots.resolve(None, "a/b.go"))
        self.assertIsNone(self.roots.repository_of("/etc/hosts"))
