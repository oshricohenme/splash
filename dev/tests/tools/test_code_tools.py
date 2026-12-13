"""The installer of the code check's language servers, without the network."""

import contextlib
import hashlib
import io
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from dev.tools import code_tools


class CodeToolsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "code-tools"
        package = io.BytesIO()
        with tarfile.open(fileobj=package, mode="w:gz") as files:
            for name in ("package/lib/tsc", "package/LICENSE"):
                files.addfile(tarfile.TarInfo(name))
        wheel = io.BytesIO()
        with zipfile.ZipFile(wheel, "w") as files:
            files.writestr("pyrefly-1.data/scripts/pyrefly", "program")
            files.writestr("pyrefly-1.dist-info/licenses/LICENSE", "licence")
            files.writestr("../outside", "no")
        self.served = {"ts": package.getvalue(), "py": wheel.getvalue()}
        pins = {
            name: ("https://none.invalid/" + name, hashlib.sha256(data).hexdigest())
            for name, data in self.served.items()
        }
        self.fetched = []
        for patch in (
            mock.patch.object(code_tools, "TYPESCRIPT", pins["ts"]),
            mock.patch.object(code_tools, "PYREFLY", pins["py"]),
            mock.patch.object(code_tools.urllib.request, "urlopen", self.serve),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.tools = (
            ("typescript", pins["ts"], code_tools._typescript),
            ("pyrefly", pins["py"], code_tools._pyrefly),
        )

    def serve(self, url, timeout):
        self.fetched.append(url)
        return io.BytesIO(self.served[url.rpartition("/")[2]])

    def install(self, tools=None):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code_tools.install(self.root, tools or self.tools)
        return output.getvalue()

    def test_each_tool_is_fetched_once_with_its_licence(self):
        self.install()
        self.install()
        self.assertEqual(len(self.fetched), 2)
        self.assertEqual(
            {
                str(path.relative_to(self.root))
                for path in self.root.rglob("*")
                if path.is_file()
            },
            {
                "typescript/lib/tsc",
                "typescript/LICENSE",
                "typescript/.installed",
                "pyrefly/pyrefly",
                "pyrefly/LICENSE",
                "pyrefly/.installed",
            },
        )
        self.assertTrue((self.root / "pyrefly/pyrefly").stat().st_mode & 0o100)

    def test_a_changed_file_is_refused_and_the_earlier_tool_stays(self):
        self.install()
        self.served["py"] = b"something else"
        newer = ("pyrefly", ("https://none.invalid/py", "0" * 64), code_tools._pyrefly)
        with self.assertRaises(code_tools.ToolError):
            self.install((newer,))
        self.assertEqual((self.root / "pyrefly/pyrefly").read_text(), "program")
        self.assertEqual(len(list(self.root.iterdir())), 2)

    def test_go_is_left_out_where_it_is_not_installed(self):
        with mock.patch.object(code_tools.shutil, "which", return_value=None):
            said = self.install((("gopls", code_tools.GOPLS, code_tools._gopls),))
        self.assertIn("Go is not installed", said)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
