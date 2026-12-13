"""Bring the language servers of --code-check (server/coding/check.py): each is
pinned by version and checksum, and comes with its licence.

    python dev/tools/code_tools.py build/code-tools
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

TYPESCRIPT = (
    "https://registry.npmjs.org/@typescript/typescript-darwin-arm64/-/"
    "typescript-darwin-arm64-7.0.2.tgz",
    "902e2fe1cf0799198ef902c6b8c310a450fef629a6baba41d45641ef75c04ebd",
)
PYREFLY = (
    "https://files.pythonhosted.org/packages/0a/f3/a73b59215bfce2013b620aaa421f8c87dd5fcb91a3e5a9edfe47ff73751b/"
    "pyrefly-1.5.3-py3-none-macosx_11_0_arm64.whl",
    "7851870a932bac8d3db37ffc3da56ed3a817c9a577bbb3cd6a36d1ec3687b116",
)
# Built here: Go publishes no binary of it. The sum is the one go.sum would
# hold, and Go checks those of the modules it needs.
GOPLS = (
    "golang.org/x/tools/gopls@v0.25.0",
    "h1:BF5h3/yaq+++w+mMRlp1Iggdt7sgCRrCIXoWAcgises=",
)


class ToolError(Exception):
    pass


def _download(url, digest, path):
    with urllib.request.urlopen(url, timeout=60) as response, path.open("wb") as file:
        shutil.copyfileobj(response, file)
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ToolError(f"{url} is not the file Splash expects (SHA-256)")


def _typescript(folder):
    archive = folder / "archive"
    _download(*TYPESCRIPT, archive)
    with tarfile.open(archive) as files:
        files.extractall(folder, filter="data")
    archive.unlink()
    for path in (folder / "package").iterdir():
        path.rename(folder / path.name)
    (folder / "package").rmdir()


def _pyrefly(folder):
    archive = folder / "archive"
    _download(*PYREFLY, archive)
    with zipfile.ZipFile(archive) as files:
        for name in files.namelist():
            if name.endswith(("/scripts/pyrefly", "/licenses/LICENSE")):
                (folder / Path(name).name).write_bytes(files.read(name))
    archive.unlink()
    (folder / "pyrefly").chmod(0o755)


def _gopls(folder):
    module, digest = GOPLS

    def go(*arguments, **environment):
        # It may fetch the Go release gopls is written for. Nothing of a
        # project's own Go settings applies.
        return subprocess.run(
            ["go", *arguments],
            cwd=folder,
            env={**os.environ, "GOFLAGS": "", "GOWORK": "off", **environment},
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        ).stdout

    source = json.loads(go("mod", "download", "-json", module))
    if source["Sum"] != digest:
        raise ToolError(f"{module} is not the module Splash expects")
    go("install", "-trimpath", module, GOBIN=os.fspath(folder))
    shutil.copy(Path(source["Dir"]) / "LICENSE", folder / "LICENSE")
    (folder / "LICENSE").chmod(0o644)


TOOLS = (
    ("typescript", TYPESCRIPT, _typescript),
    ("pyrefly", PYREFLY, _pyrefly),
    ("gopls", GOPLS, _gopls),
)


def install(root, tools=TOOLS):
    """Bring each tool whose pin is not the one in place."""
    root.mkdir(parents=True, exist_ok=True)
    for name, (source, digest), bring in tools:
        stamp = root / name / ".installed"
        if stamp.is_file() and stamp.read_text() == digest:
            continue
        if name == "gopls" and shutil.which("go") is None:
            print("Go is not installed; --code-check leaves Go files unchecked.")
            continue
        print(f"Installing {source.rpartition('/')[2]}...", flush=True)
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            folder = Path(temporary) / name
            folder.mkdir()
            bring(folder)
            (folder / ".installed").write_text(digest)
            if (root / name).exists():
                (root / name).rename(Path(temporary) / "earlier")
            folder.rename(root / name)


if __name__ == "__main__":
    try:
        install(Path(sys.argv[1]).absolute())
    except (ToolError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"error: the code check's tools were not installed: {error}")
