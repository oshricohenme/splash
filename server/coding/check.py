"""The code check: whether an edit brings new errors, asked of each language's
own server before the agent gets the edit."""

import ctypes
import os
import re
import shutil
import subprocess
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ..diagnostics import log_unexpected
from .lsp import LanguageServer, ServerError
from .repository import GIT_ENVIRONMENT, RepositoryError, scan

# What a server may not do, whatever a repository's own settings ask of it:
# reach the network, write to the repository, read without end, or, but for
# Go's, which asks `go` about packages, run a program.
_SANDBOX = """(version 1)
(allow default)
(deny network*)
(deny file-write* (subpath (param "REPOSITORY")))
(deny file-read-data (literal "/dev/zero") (literal "/dev/random")
  (literal "/dev/urandom"))
"""
_NO_PROGRAMS = """(deny process-exec*)
(allow process-exec* (literal (param "PROGRAM")))
"""

TOOLS = Path(__file__).parents[2] / "build" / "code-tools"
MAX_SECONDS = 3.0
MAX_SERVERS = 2
MAX_SERVER_BYTES = 2 << 30
MAX_ERRORS = 10
IDLE_SECONDS = 600
# One idle this long gives its place to another repository's.
YIELD_SECONDS = 60
_START_SECONDS = 60
_WARM_SECONDS = 300
# A server that is warming up starts anew past this, with what it learned on
# the disk.
_WARM_BYTES = MAX_SERVER_BYTES * 3 // 5
_WATCH_SECONDS = 0.3
# Stopped past this while it warms up: it can grow by 200 MB between two looks.
_WARM_STOP_BYTES = MAX_SERVER_BYTES * 4 // 5


@dataclass(frozen=True, eq=False)
class Language:
    name: str
    # File suffixes, each with the protocol's name for its language.
    suffixes: dict
    # What marks the folder of a project.
    markers: tuple
    command: tuple
    # An error that says a dependency is not installed: the file cannot be
    # judged then.
    missing: re.Pattern
    # What it is started with, or a function of the repository and the project
    # folder that says.
    options: object = None
    environment: dict = field(default_factory=dict)
    # Set while the server first reads a project, where reading it all at once
    # would take more memory than it may.
    warm: dict | None = None
    # A program the server needs, which is not Splash's to bring.
    needs: str | None = None
    # The server sees a file's unsaved text in that file alone: other files
    # are judged against what the disk holds, so a draft of several files is
    # not for it.
    alone: bool = False


def _python_options(repository, folder):
    """Pyrefly's options: without the first a project that does not name
    Pyrefly gets few checks. It may not ask the project's Python where its
    packages are, so it is told, after the project's own folders: a copy of
    the project among the packages is an older one."""
    own = dict.fromkeys((folder / "src", folder, repository / "src", repository))
    packages = [os.fspath(path) for path in own if path.is_dir()]
    packages += [
        os.fspath(path)
        for place in dict.fromkeys((folder, repository))
        for name in (".venv", "venv")
        for path in sorted(place.glob(f"{name}/lib/python3*/site-packages"))
    ]
    return {"pyrefly": {"displayTypeErrors": "force-on", "extraPaths": packages}}


LANGUAGES = (
    Language(
        "Go",
        {".go": "go"},
        ("go.mod",),
        (os.fspath(TOOLS / "gopls" / "gopls"),),
        re.compile(r"could not import|no required module provides|is not in std"),
        options={"pullDiagnostics": True},
        # Nothing is fetched. On 1.3 million lines the two limits keep it at
        # 1.6 GB where it took 2.8, and its checks within the time.
        environment={
            "GOPROXY": "off",
            "GOTOOLCHAIN": "local",
            "GOMEMLIMIT": "1300MiB",
            "GOGC": "50",
        },
        warm={"GOMAXPROCS": "2", "GOMEMLIMIT": "900MiB", "GOGC": "25"},
        needs="go",
    ),
    Language(
        "TypeScript",
        {
            ".ts": "typescript",
            ".mts": "typescript",
            ".cts": "typescript",
            ".tsx": "typescriptreact",
            ".js": "javascript",
            ".mjs": "javascript",
            ".cjs": "javascript",
            ".jsx": "javascriptreact",
        },
        ("tsconfig.json", "jsconfig.json", "package.json"),
        (os.fspath(TOOLS / "typescript" / "lib" / "tsc"), "--lsp", "--stdio"),
        # A path that does not exist is the edit's own error.
        re.compile(r"(?:Cannot find module|type definition file for) '(?!\.|@/|~|#)"),
        environment={"npm_config_offline": "true"},
    ),
    Language(
        "Python",
        {".py": "python", ".pyi": "python"},
        ("pyproject.toml", "pyrefly.toml", "setup.py"),
        (os.fspath(TOOLS / "pyrefly" / "pyrefly"), "lsp"),
        re.compile(r"(?:Could not find import of|Cannot find module) `(?!\.)"),
        options=_python_options,
        alone=True,
    ),
)


def language_of(path):
    suffix = os.path.splitext(path)[1].lower()
    return next((found for found in LANGUAGES if suffix in found.suffixes), None)


def missing_tool(language):
    """What a language's check lacks on this Mac; None where it can run."""
    if shutil.which(language.command[0]) is None:
        return "its language server is not installed (make code-tools)"
    if language.needs is not None and shutil.which(language.needs) is None:
        return f"{language.needs} is not installed"
    return None


# What macOS says of memory.

_libc = ctypes.CDLL(None)


def memory_pressure():
    """1 while there is enough memory, 2 under pressure, 4 when critical."""
    level, size = ctypes.c_int(1), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
    _libc.sysctlbyname(
        b"kern.memorystatus_vm_pressure_level",
        ctypes.byref(level),
        ctypes.byref(size),
        None,
        ctypes.c_size_t(0),
    )
    return level.value


def footprint(group):
    """The memory of a process group's programs, as macOS counts it."""
    listed = subprocess.run(
        ["/usr/bin/pgrep", "-g", str(group)], capture_output=True, text=True
    )
    total = 0
    for process in listed.stdout.split():
        # rusage_info_v4: its UUID fills two of these, and ri_phys_footprint is
        # the tenth.
        usage = (ctypes.c_uint64 * 40)()
        if _libc.proc_pid_rusage(int(process), 4, ctypes.byref(usage)) == 0:
            total += usage[9]
    return total


class _Project:
    """A language's server for one project folder."""

    def __init__(self, language, repository, folder):
        self.language, self.repository, self.folder = language, repository, folder
        self.lock = threading.Lock()
        self.server = None
        self.ready = self.stopped = False
        self.used = time.monotonic()
        # When the check that runs began; None between checks.
        self.asked = None
        self.bytes = 0
        # The project's files as the server last heard of them, and the errors
        # files had before an edit, by path and text.
        self.marks, self.before = {}, {}

    def _scan(self, seconds=_START_SECONDS):
        return scan(
            self.repository,
            lambda name: (
                language_of(name) is self.language
                or os.path.basename(name) in (*self.language.markers, "go.sum")
            ),
            seconds,
        )

    def _launch(self, **environment):
        language = self.language
        options = language.options
        if callable(options):
            options = options(self.repository, self.folder)
        program = shutil.which(language.command[0]) or language.command[0]
        rules = _SANDBOX if language.needs else _SANDBOX + _NO_PROGRAMS
        server = LanguageServer(
            (
                "/usr/bin/sandbox-exec",
                f"-DREPOSITORY={self.repository}",
                f"-DPROGRAM={os.path.realpath(program)}",
                "-p",
                rules,
                program,
                *language.command[1:],
            ),
            self.folder,
            options=options,
            settings=options,
            env={**GIT_ENVIRONMENT, **language.environment, **environment},
        )
        self.server = server
        if self.stopped:
            # It was stopped while this one started.
            server.stop()
            raise ServerError("stopped")
        server.initialize(_START_SECONDS)

    def start(self):
        """Run the server and have it read the project. Edits pass unchecked
        meanwhile."""
        self.marks = self._scan()
        # A file for each folder: a package's files are read together.
        folders = {}
        for name in sorted(self.marks):
            path = self.repository / name
            if path.is_relative_to(self.folder) and language_of(name) is self.language:
                folders.setdefault(path.parent, path)
        if self.language.warm is None:
            self._launch()
            self._read(list(folders.values())[:1], _START_SECONDS)
        else:
            self._warm(list(folders.values()))
            self._launch()
        self.ready = True

    def _warm(self, paths):
        deadline = time.monotonic() + _WARM_SECONDS
        self._launch(**self.language.warm)
        for path in paths:
            if self.stopped or time.monotonic() > deadline:
                break
            if not self.server.alive or self.bytes > _WARM_BYTES:
                self.server.stop()
                self._launch(**self.language.warm)
            try:
                self._read([path], deadline - time.monotonic())
            except ServerError:
                # Stopped at the limit: the rest of the project can be read.
                continue
        self.server.stop()

    def _read(self, paths, seconds):
        for path in paths:
            try:
                text = path.read_text()
            except (OSError, UnicodeDecodeError):
                continue
            self.server.errors({path: text}, self._language_id, _in(seconds))

    def _language_id(self, path):
        return self.language.suffixes[os.path.splitext(path)[1].lower()]

    def _tell_changes(self, deadline):
        """The server watches no files itself."""
        marks = self._scan(max(0.001, deadline - time.monotonic()))
        known, self.marks = self.marks, marks
        changes = [
            (self.repository / name, 1 if name not in known else 2)
            for name, mark in marks.items()
            if known.get(name) != mark
        ]
        changes += [(self.repository / name, 3) for name in known.keys() - marks.keys()]
        self.server.files_changed(changes)
        if changes:
            # Another file's change can move the errors of any.
            self.before.clear()

    def new_errors(self, files, deadline):
        """The errors the texts after bring that the texts before lack, for
        each file that can be judged: {path: [(line, message)]}."""
        self._tell_changes(deadline)
        before = {path: old for path, (old, _) in files.items() if old is not None}
        unknown = any((path, old) not in self.before for path, old in before.items())
        if unknown:
            found = self.server.errors(before, self._language_id, deadline)
            self.before = {
                (path, before[path]): errors for path, errors in found.items()
            }
        after = {path: new for path, (_, new) in files.items() if new is not None}
        judged = {}
        for path, errors in self.server.errors(
            after, self._language_id, deadline
        ).items():
            if any(self.language.missing.search(message) for _, message in errors):
                continue
            old = Counter(
                message for _, message in self.before.get((path, before.get(path)), ())
            )
            judged[path] = fresh = []
            for line, message in errors:
                if old[message]:
                    old[message] -= 1
                else:
                    fresh.append((line, message))
        return judged

    def stop(self):
        self.stopped, self.ready = True, False
        if self.server is not None:
            self.server.stop()


def _in(seconds):
    return time.monotonic() + seconds


def project_folder(language, repository, path):
    """The nearest folder above `path` with one of the language's markers;
    the repository's where there is none."""
    folder = Path(path).parent
    while folder.is_relative_to(repository):
        if any((folder / marker).is_file() for marker in language.markers):
            return folder
        folder = folder.parent
    return repository


class Checker:
    """The language servers that run, at most MAX_SERVERS. `unchecked` is told
    why an edit passed unchecked."""

    def __init__(self, unchecked):
        self._unchecked = unchecked
        self._projects = {}
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._seen = set()
        self.checks = self.errors_found = 0
        threading.Thread(target=self._watch, daemon=True).start()

    def close(self):
        self._closed.set()
        self._stop(list(self._projects))

    def warm(self, repository):
        """Start on a repository first seen: on the languages most of its
        files are in."""
        with self._lock:
            if repository in self._seen:
                return
            self._seen.add(repository)
        threading.Thread(target=self._warm, args=(repository,), daemon=True).start()

    def _warm(self, repository):
        try:
            names = scan(repository, language_of)
        except RepositoryError:
            return
        counts = Counter(
            (
                language_of(name).name,
                project_folder(language_of(name), repository, repository / name),
            )
            for name in names
        )
        started = set()
        for (name, folder), _ in counts.most_common():
            if name not in started and len(started) < MAX_SERVERS:
                started.add(name)
                language = next(found for found in LANGUAGES if found.name == name)
                self._project(language, repository, folder)

    def _project(self, language, repository, folder):
        """The running project, started where there is room; None where there
        is none."""
        key = language.name, folder
        with self._lock:
            if self._closed.is_set():
                return None
            if (project := self._projects.get(key)) is not None:
                return project
            if missing_tool(language) is not None or memory_pressure() > 1:
                return None
            idle = None
            if len(self._projects) >= MAX_SERVERS:
                oldest = min(self._projects, key=lambda k: self._projects[k].used)
                if time.monotonic() - self._projects[oldest].used < YIELD_SECONDS:
                    return None
                idle = self._projects.pop(oldest)
            project = self._projects[key] = _Project(language, repository, folder)
        if idle is not None:
            idle.stop()
        threading.Thread(target=self._start, args=(key, project), daemon=True).start()
        return project

    def _start(self, key, project):
        try:
            project.start()
        except (ServerError, RepositoryError):
            self._stop([key])
        except Exception as error:
            log_unexpected(error)
            self._stop([key])

    def _stop(self, keys):
        with self._lock:
            stopped = [self._projects.pop(key, None) for key in keys]
        for project in stopped:
            if project is not None:
                try:
                    project.stop()
                except Exception as error:
                    # The others are stopped all the same.
                    log_unexpected(error)

    def _watch(self):
        """Stop servers that are idle or take too much memory, and all of them
        when the Mac runs out of it."""
        while not self._closed.wait(_WATCH_SECONDS):
            with self._lock:
                projects = dict(self._projects)
            try:
                if projects and memory_pressure() >= 4:
                    self._stop(projects)
                    continue
                for key, project in projects.items():
                    self._look_at(key, project)
            except Exception as error:
                log_unexpected(error)

    def _look_at(self, key, project):
        if (server := project.server) is None or not server.alive:
            if project.ready:
                self._stop([key])
            return
        asked = project.asked
        if asked is not None and time.monotonic() - asked > 2 * MAX_SECONDS:
            # It no longer reads what it is sent.
            self._stop([key])
            return
        project.bytes = footprint(server.process.pid)
        if time.monotonic() - project.used > IDLE_SECONDS:
            self._stop([key])
        elif project.ready and project.bytes > MAX_SERVER_BYTES:
            # It starts anew with the next edit.
            self._stop([key])
        elif not project.ready and project.bytes > _WARM_STOP_BYTES:
            # It goes on with the rest of its project (_Project._warm).
            server.stop()

    def check(self, repository, files):
        """The new errors of an edit, a line each: `files` gives each path its
        text before and after."""
        deadline = time.monotonic() + MAX_SECONDS
        groups = {}
        for path, texts in files.items():
            language = language_of(path)
            if language is None or not path.is_relative_to(repository):
                self._unchecked("no check for this kind of file")
                continue
            folder = project_folder(language, repository, path)
            groups.setdefault((language, folder), {})[path] = texts
        found = []
        for (language, folder), group in groups.items():
            project = self._project(language, repository, folder)
            if language.alone and len(group) > 1:
                self._unchecked(f"several {language.name} files at once")
                continue
            for path, errors in self._ask(project, group, deadline).items():
                name = path.relative_to(repository)
                found += [f"{name}:{line}: {message}" for line, message in errors]
        with self._lock:
            self.errors_found += len(found)
        if len(found) > MAX_ERRORS:
            more = len(found) - MAX_ERRORS
            found = [*found[:MAX_ERRORS], f"({more} more errors)"]
        return found

    def _ask(self, project, files, deadline):
        if project is None or not project.ready:
            self._unchecked("language server not ready")
            return {}
        project.used = time.monotonic()
        if not project.lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            self._unchecked("language server busy")
            return {}
        project.asked = time.monotonic()
        try:
            judged = project.new_errors(files, deadline)
        except (ServerError, RepositoryError):
            slow = time.monotonic() >= deadline
            self._unchecked("check too slow" if slow else "language server failed")
            return {}
        finally:
            project.asked = None
            project.lock.release()
        if len(judged) < sum(new is not None for _, new in files.values()):
            self._unchecked("missing dependencies")
        with self._lock:
            self.checks += 1
        return judged

    def stats(self):
        with self._lock:
            projects = list(self._projects.values())
            checks, errors = self.checks, self.errors_found
        return {
            "checks": checks,
            "errors_found": errors,
            "not_available": {
                language.name: reason
                for language in LANGUAGES
                if (reason := missing_tool(language)) is not None
            },
            "running": [
                {
                    "language": project.language.name,
                    "folder": os.fspath(project.folder),
                    "ready": project.ready,
                    "bytes": project.bytes,
                }
                for project in projects
            ],
        }
