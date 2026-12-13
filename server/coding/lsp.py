"""A language server: a program that checks code, run as a child process and
asked over its pipes in the Language Server Protocol."""

import contextlib
import json
import os
import queue
import signal
import subprocess
import threading
import time
from itertools import count
from pathlib import Path

_ERROR = 1
# One message at most: past it the stream is taken for broken.
_MAX_MESSAGE_BYTES = 64 << 20


class ServerError(Exception):
    """The server failed, left or did not answer in time."""


def _uri(path):
    return Path(path).as_uri()


class LanguageServer:
    """One program for one project folder. Its owner makes one call at a
    time, but for stop()."""

    def __init__(self, command, folder, *, options=None, settings=None, env=None):
        self.settings = settings or {}
        self._ids, self._answers = count(1), {}
        self._lock = threading.Lock()
        self._versions = count(1)
        try:
            self.process = subprocess.Popen(
                command,
                cwd=folder,
                env={**os.environ, **(env or {})},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                # A group of its own: its helpers end with it.
                start_new_session=True,
            )
        except OSError as error:
            raise ServerError(f"{command[0]} did not start") from error
        threading.Thread(target=self._read, daemon=True).start()
        self._folder, self._options = folder, options

    def initialize(self, timeout):
        folder = {"uri": _uri(self._folder), "name": self._folder.name}
        self.request(
            "initialize",
            {
                "processId": os.getpid(),
                "rootUri": folder["uri"],
                "workspaceFolders": [folder],
                "initializationOptions": self._options,
                "capabilities": {
                    "general": {"positionEncodings": ["utf-16"]},
                    "workspace": {
                        "configuration": True,
                        "workspaceFolders": True,
                        "didChangeWatchedFiles": {"dynamicRegistration": False},
                    },
                    "textDocument": {
                        "synchronization": {},
                        "publishDiagnostics": {},
                        "diagnostic": {"dynamicRegistration": False},
                    },
                },
            },
            timeout,
        )
        self.notify("initialized", {})

    @property
    def alive(self):
        return self.process.poll() is None

    def stop(self):
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            # It ended: macOS refuses the signal until it has been waited for.
            pass
        self.process.wait()
        # Who still wrote to it has failed by now; _read closes the other end.
        with self._lock, contextlib.suppress(OSError):
            self.process.stdin.close()

    # Messages.

    def _send(self, message):
        data = json.dumps({"jsonrpc": "2.0", **message}).encode()
        try:
            with self._lock:
                self.process.stdin.write(
                    b"Content-Length: %d\r\n\r\n%s" % (len(data), data)
                )
                self.process.stdin.flush()
        except (OSError, ValueError) as error:
            raise ServerError("the language server left") from error

    def notify(self, method, params):
        self._send({"method": method, "params": params})

    def request(self, method, params, timeout):
        identifier = next(self._ids)
        answer = self._answers[identifier] = queue.SimpleQueue()
        try:
            self._send({"id": identifier, "method": method, "params": params})
            try:
                message = answer.get(timeout=max(timeout, 0.001))
            except queue.Empty as error:
                self.notify("$/cancelRequest", {"id": identifier})
                raise ServerError("the language server did not answer") from error
        finally:
            del self._answers[identifier]
        if message is None:
            raise ServerError("the language server left")
        if "error" in message:
            raise ServerError(str(message["error"].get("message")))
        return message.get("result")

    def _read(self):
        stream = self.process.stdout
        try:
            while header := stream.readline():
                length = 0
                while header.strip():
                    name, _, value = header.partition(b":")
                    if name.lower() == b"content-length":
                        length = int(value)
                    header = stream.readline()
                if not 0 < length <= _MAX_MESSAGE_BYTES:
                    break
                self._take(json.loads(stream.read(length)))
        except (ValueError, ServerError):
            pass
        stream.close()
        # Whoever waits for an answer is told that none comes.
        for answer in list(self._answers.values()):
            answer.put(None)

    def _take(self, message):
        method = message.get("method")
        if method is None:
            if (answer := self._answers.get(message.get("id"))) is not None:
                answer.put(message)
        elif "id" in message:
            result = None
            if method == "workspace/configuration":
                result = [self.settings for _ in message["params"]["items"]]
            self._send({"id": message["id"], "result": result})

    # Documents.

    def files_changed(self, changes):
        """Tell of files that changed on disk: (path, 1 made, 2 changed or 3
        deleted)."""
        if changes:
            changes = [{"uri": _uri(path), "type": kind} for path, kind in changes]
            self.notify("workspace/didChangeWatchedFiles", {"changes": changes})

    def errors(self, texts, language_of, deadline):
        """The errors in each file of `texts`, by path, were these the texts
        on disk: lists of (line, message)."""
        for path, text in texts.items():
            document = {
                "uri": _uri(path),
                "languageId": language_of(path),
                "version": next(self._versions),
                "text": text,
            }
            self.notify("textDocument/didOpen", {"textDocument": document})
        try:
            return {
                path: self._errors_in(path, deadline - time.monotonic())
                for path in texts
            }
        finally:
            for path in texts:
                self.notify(
                    "textDocument/didClose", {"textDocument": {"uri": _uri(path)}}
                )

    def _errors_in(self, path, timeout):
        report = self.request(
            "textDocument/diagnostic", {"textDocument": {"uri": _uri(path)}}, timeout
        )
        return [
            (found["range"]["start"]["line"] + 1, found["message"])
            for found in (report or {}).get("items") or ()
            if found.get("severity", _ERROR) == _ERROR
        ]
