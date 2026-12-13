# Coding endpoint implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An OpenAI-compatible `/code/v1` address where Splash answers code lookups from an in-memory graph, collects and checks edits in a draft, and sends them to the agent as one batch.

**Architecture:** All three API dialects turn a request into one Chat body (`Frontend.chat_job`) and read the output in one place (`FrontendHandler.collect`). A `CodingFrontend`, a subclass sharing the Frontend's state, starts a `Session` in `chat_job`; the session rewrites the conversation going in and loops over `collect` coming out. Everything else lives in `server/coding`.

**Tech Stack:** Python 3.12 to 3.14, tree-sitter 0.27 with Go, TypeScript and Python grammars, LSP over pipes, `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-13-coding-endpoint-design.md`

## Global constraints

- With no `--code-root`, `/v1` and every existing test behave as before, and `/code/v1` answers 404.
- The server never writes to a repository and reads no source file outside the code roots, links resolved.
- A failure in anything here releases the draft or passes the model's own calls on. It never loses an edit.
- No field beyond OpenAI's standard ones is ever required.
- Limits: 8 lookup steps in a row, 2 correction steps in a row, 32 hidden steps; lookup answers 2,000 tokens; store 64 MB; graphs 4; files 1 MB; check 3 s; 2 language servers; 10 idle minutes; 10 errors.
- Small hooks only in Splash's files. No C++ change.
- Commit after each task, ending with the Claude-Session line.

## Review focus

1. A file with CRLF line ends or no final newline: edits must keep them. (Task 3)
2. Two edits to one file where the second depends on the first: the batch must reproduce the draft exactly. (Task 3)
3. The agent's file changed on disk between the edit and the release: nothing is overwritten. (Task 4)
4. The agent disconnects during a hidden step: the step's job is cancelled. (Task 4)
5. The agent rewrites or compacts its history: the store misses quietly. (Task 4)

---

### Task 1: The address and its options

**Files:** Create `server/coding/__init__.py`, `server/coding/service.py`. Modify `server/serve_options.py`, `server/server.py`, `server/backend.py` (one Job field), `dev/tools/package.py`. Test `dev/tests/server/test_coding_session.py`.

**Produces:** `CodingService(roots, graph=False, repair=False, check=False)` with `.frontend(app) -> CodingFrontend`, `.status() -> dict`, `.close()`; `CODING_ROUTES`, the `/v1` paths mirrored; `Job.coding`.

- [ ] Tests: `/code/v1/models`, `chat/completions` (streamed and not), `responses`, `messages` and the token counts answer as under `/v1` with a root; all 404 without one; `/code/v1/gpu-share` 404; `--code-graph` without `--code-root` is refused at start; `/status` has `coding` only with a root.
- [ ] Implement, run, commit.

### Task 2: The graph

**Files:** Create `server/coding/repository.py`, `server/coding/graph.py`. Modify `install/requirements.txt`. Test `dev/tests/server/test_coding_graph.py`.

**Produces:** `Roots(paths)` with `.repository(messages) -> Path | None`, `.repository_of(path) -> Path | None`, `.resolve(repository, name) -> Path | None`; `Graph(repository)` with `.lookup(kind, query, draft={}) -> str` and `.memory_bytes()`; `Graphs(4).get(repository)`.

- [ ] Tests: definition, references with the enclosing function, outline and search in Go, TypeScript, TSX and Python; changed, new and deleted files seen by the next lookup; draft text seen without touching disk; ignored files, files over 1 MB and links out of the root left out; a name with two definitions lists both; a long answer is cut and says so.
- [ ] Implement, run, commit.

### Task 3: Edits

**Files:** Create `server/coding/edits.py`. Test `dev/tests/server/test_coding_edits.py`.

**Produces:** `read_edit(arguments) -> list[Edit] | None`; `apply(edit, text) -> str` raising `EditError(message)`; `EditTools(tools)` with `.calls(changes) -> list[(name, arguments)] | None`, where `changes` is `[(path, before, after)]` and `before` is None for a new file.

- [ ] Tests: every argument shape (Claude Code, OpenCode, list of edits, whole file, patch); the three repairs, and their refusal when two places match; errors quote the closest lines or every matching line; calls written for a change, applied one by one, give exactly the new text, over 300 random edits; CRLF and missing final newline kept; a patch tool gets one patch; tools that can't express a change give None.
- [ ] Implement, run, commit.

### Task 4: Sessions, draft and store

**Files:** Create `server/coding/session.py`, `server/coding/memory.py`. Modify `server/server.py` (`collect`, `submit`). Test `dev/tests/server/test_coding_session.py`.

**Consumes:** Tasks 1 to 3. **Produces:** `Session.collect(exchange, job, **callbacks) -> Collected`; `Store(64 MB)`.

- [ ] Tests, through HTTP in all three dialects: a lookup is answered and never reaches the agent; three edits in three steps arrive as one batch equal to the draft; a failing edit is corrected; edits go before a waiting command, which follows without a model run once the files match, and doesn't if they don't; the next turn's prompt holds the hidden steps; a failed hidden step, the output limit and a changed file on disk each still deliver the edits; usage counts every step; the priority is raised; a disconnect cancels; an unknown call ID is left alone.
- [ ] Implement, run, commit.

### Task 5: Measure the language servers

- [ ] gopls, TypeScript 7 and Pyrefly on a large repository: time to ready, time per check after an edit, memory. Record the numbers in the design. A language goes on only with checks within 3 s and memory under 2 GB.

### Task 6: The code check

**Files:** Create `server/coding/lsp.py`, `server/coding/check.py`. Test `dev/tests/server/test_coding_check.py` with a scripted language server.

**Produces:** `Checker.check(repository, {path: (before, after)}) -> list[str] | None`, None when unchecked, with the reason counted.

- [ ] Tests: only new errors are reported, at most 10; missing dependencies don't count; a slow, crashed or missing server gives None; a third server takes the idlest one's place; none starts under memory pressure; idle ones stop.
- [ ] Implement, run, commit.

### Task 7: Installing, docs and the whole suite

- [ ] `make install` brings the tools that passed Task 5, pinned by version and SHA-256, with their licences. `docs/server.md` describes the options. The whole Python suite, the source checks and a real-model run pass.

### Task 8: The comparison

- [ ] The runner for the 20 tasks and the five configurations, then the run itself, when the Mac is free for it.
