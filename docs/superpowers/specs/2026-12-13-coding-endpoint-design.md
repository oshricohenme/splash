# Coding endpoint: design

Status: approved on 13 December 2026.

## Why

Splash serves every request the same way. Coding agents waste much of their
time on round trips: they ask where something is defined, get an answer, go
back in the queue, write an edit, find that it failed, and go back in the queue
again. With several agents on one Mac, each trip can wait many seconds.

This adds a coding address to Splash. The server answers code lookups and checks
edits itself, inside the same request, and sends the agent the finished result.
It works like React's virtual DOM: changes collect in a draft in memory, are
checked there, and come out as one batch.

## Goals

- Fewer agent turns and fewer failed edits, with the same or better results.
- Works with every model Splash serves. Tested first on Qwen4-35B-A3B.
- Each feature is a separate option at server start, so each can be measured
  alone.
- OpenAI compatible: an agent changes its base URL and nothing else.
- New Splash releases stay easy to merge.

## Not in this version

- Faster token generation, memory placement and KV on the SSD. Those change the
  C++ engine and get their own designs.
- Running tests or any project code.
- Project-wide renames, several attempts at once, autocomplete, adapters.
- The Mac app. The fork runs from the command line.
- Letting people add their own language servers or graph.

## What would make it a failure

- An agent gets stuck or loses an edit because of a check. When anything here
  fails or runs out of time, the model's own call goes through unchanged.
- The normal `/v1` address changes in any way.
- The server writes to a repository. Only the agent writes files, so its
  permission prompts and undo keep working.

## Decided by the owner

- A public fork, with `incoai/splash` as its upstream.
- The graph lives inside Splash, in its own memory. No MCP.
- Language servers check syntax and types in memory, before files are written.
- Changes collect in memory and go to the agent as one batch, which Splash writes
  itself, without the model.
- Everything is off by default and switched on when the server starts.
- The tools come with the fork. User-chosen downloads come later.
- A separate coding address is fine if it is OpenAI compatible.
- First languages: Go, TypeScript and Python.

## Approaches

Splash is two programs that start together: a Python server, which handles
requests, conversations and tool calls, and a C++ engine, which runs the model on
the GPU.

1. **Inside Splash's server (chosen).** It already turns the model's output into
   tool calls in one place, `collect()` in `server/server.py`, for all three API
   formats. A loop around it covers every agent, and it has the conversation and
   the files at hand.
2. **Inside the C++ engine.** No measurable gain: a lookup spends its time
   comparing file times, and the engine works on tokens, not files or tool calls. Its request and scheduling
   part is also exactly at the 36,384-line limit that Splash's source checks
   enforce, and it changes a lot between releases.
3. **A separate proxy in front.** Easiest to keep in step with Splash, but it is
   outside the engine, which the owner ruled out, and it adds a program to run.

For the graph:

| | In the server, with tree-sitter (chosen) | graft, bundled |
|---|---|---|
| Index 5,168 files (1.3 million lines) | 3.0 s with 4 workers, 8.8 s with 1 | 25 to 28 s |
| One lookup | about 0.13 s, nearly all of it comparing file times | 0.4 to 7 s |
| Memory | about 190 MB in total | 300 to 730 MB |
| Runs | in the server's process | as a separate Node program |

Measured on 13 December 2026 on an M5 Max that was also serving other work.

## How a request works

The coding address is `http://127.0.0.1:8000/code/v1`. It has the generation
routes of `/v1` and those that go with them: `chat/completions`, `responses`
(with reading and deleting a stored one), `completions`, `models`, `messages` for
Claude Code, and the token counts. Counts include the lookup tool and remembered
hidden steps, so an agent sees the true size of its context. Both addresses share
one loaded model. No field beyond the standard ones is ever required.

1. The server works out which repository the request is about.
2. With the graph on, it adds one tool, `code_lookup`, after the agent's own.
3. The model writes. Text and reasoning stream to the agent as usual. Tool calls
   are held until the reply ends. Keepalives and the check for a disconnected
   agent must also run during lookups and checks: today Splash does both only
   while it waits for the model.
4. The server looks at the held calls:
   - **Lookups** are answered from the graph, which includes the draft.
   - **Edits** go into the draft, and the model is told that they did, or what is
     wrong. It then writes only the fix, not the whole edit again.
   - If those were the only calls, the model continues.
   - **Any other call**, or a reply without calls, releases the draft (below).

Each time the model continues is a **hidden step**. It runs as a new engine
request with the conversation so far, so it reuses the saved state, at one
priority level above the original (at most the highest). All steps share the
request's deadline and its output limit. If the agent disconnects, the current
step is cancelled.

Limits per request: 8 lookup steps in a row, after which lookups answer "limit
reached, continue without"; 2 correction steps in a row, after which the draft is
released as it is; and 32 hidden steps in all, after which it is released too.

If a hidden step can't finish:

- **With edits in the draft:** the draft is released as it is, so no edit is lost.
- **With an empty draft:** the request ends as it would today, with `length` at a
  limit and Splash's own error for a deadline or an engine failure. The agent
  never receives a `code_lookup` call.

Usage counts every token written, hidden steps included, as it does for
reasoning. `prompt_tokens` is the first step's. Splash's log line for the request
shows its hidden steps, whichever API format was used.

### The draft

The draft is the edited files' new text, held for one request. It is released when
the model calls a tool of the agent's that isn't an edit, ends its reply, or
reaches a limit.

On release the server compares each file's draft with the file on disk and writes
the edit calls itself. No tokens are generated for this. It uses the edit tools
the agent sent with the request:

- with a patch tool, one patch that holds every change;
- otherwise one reply with an edit call for each changed region, or a whole-file
  call for a new file. Each old text is extended until it matches one place. The
  agent applies these one by one, so one can fail while others succeed.

One replacement of every match in a file stays one call. A change in more than 40
places goes out as the whole file, or as the model wrote it where the agent has no
tool for that.

A call with an argument the server doesn't know, such as one to append, is not read
as an edit. Edits the model writes after another call in the same reply stay after
it, unchecked.

If a file changed on disk since the draft read it, the model's edits are applied
again to the new text. Where one no longer fits, the model's own calls are sent.
The same happens if the agent's tools can't express a change.

When the model called another tool, such as one that runs tests, or ended with a
message, the edits go first and alone. Once the agent reports them and the files
hold the draft, the server sends the waiting call or message without running the
model. If an edit failed, or the user wrote something new, the model continues
with that instead. So a closing message that follows edits arrives whole, not
streamed.

Without `--code-repair` and `--code-check` there is no draft, and edits go to the
agent as the model wrote them.

### Remembering hidden steps

The agent never sees a hidden step, so its next request wouldn't contain it. The
model would lose the lookup answer, and Splash would have to read part of the
conversation again.

So the server keeps the full sequence (the model's calls, the answers, the final
message) in memory. When the agent sends the visible message back, the server
swaps in the full sequence before building the prompt. It finds it by the ID of
the first tool call, which Splash generates at random, or for a reply without
calls by a digest of its text and the conversation before it. A request's
`cache_salt` is part of the key.

This store holds at most 64 MB, least recently used first out, and is lost on
restart. Without an entry the agent's version is used: slower once, never wrong.

## The features

### Finding the repository

`--code-root DIR` names a folder whose repositories may be read, and can be given
more than once. The server takes the latest absolute path in the conversation
that is inside an allowed folder, and goes up to the nearest `.git`. Agents state
their working directory in their first message, so this needs nothing from them.
Relative paths in edits are read from the working directory the agent names; where
it names none, or several, those edits pass unchecked. With no match, lookups say
that no repository was found.

Links are resolved first. The server itself reads no source file outside the
allowed folders: a lookup that names one is refused, and an edit to one passes
unread and unchecked. Language servers also read what an editor would: the
language's own tools and installed dependencies.

### The graph (`--code-graph`)

An index of definitions and uses, held in the server's memory. tree-sitter parses
each file in worker processes, so answers don't stall. Files that git ignores and
files over 1 MB are left out.

It is built when a repository is first seen. Before each lookup the server
compares file times, about 0.13 s for 5,187 files, and parses only what changed:
about 1 ms for a typical file, 61 ms for the largest. It keeps the four most recently used repositories.

`code_lookup` takes a `kind` and a `query`:

| Kind | Query | Answer |
|---|---|---|
| `definition` | a name | its file, lines and code |
| `references` | a name | each use: file, line, enclosing function |
| `outline` | a file path | the names it defines, with lines |
| `search` | part of a name | matching names |

An answer is at most 2,000 tokens and says how much it left out. Uses are matched
by name. In the repository measured, 80% of names had one definition; for the
others, every candidate is listed and the answer says that it is by name.

The tool is added whenever the agent sends tools and leaves the choice of tool to
the model. If the agent has its own `code_lookup`, its own is used.

### Edit repair (`--code-repair`)

Edits are recognised by the shape of their arguments, not by the agent: a path
with old and new text, a list of those, a path with full content, or an
`apply_patch` patch sent as a tool call. That covers Claude Code and OpenCode, and
Codex where it has the patch tool. Files changed through shell commands, patches
included, are not seen in this version.

If the old text isn't in the file, the server tries three fixes: remove copied
line numbers, ignore trailing spaces and line endings, and shift the indentation
evenly, with the new text shifted the same way. A fix is used only if it matches
exactly one place. The agent then receives the call with the file's exact text.

Line numbers are taken off only where they are the file's own at that place.
Otherwise the model is told, with the closest lines or the line numbers of every
match. Patches are checked but not repaired.

### Code check (`--code-check`)

The language server checks every file in the draft together, so a change that
spans several files is judged as a whole. Language servers are separate programs by design, so
Splash starts them itself and talks to them directly through pipes.

| Language | Program | Licence |
|---|---|---|
| Go | gopls | BSD-3-Clause |
| TypeScript, JavaScript | TypeScript 7 | Apache-2.0 |
| Python | Pyrefly | MIT |

- Files are checked after each reply with edits. Only **new errors** in the edited
  files count. Errors already there, warnings
  and missing dependencies don't.
- The model gets at most 10 errors and may go on with other files first if a later
  change will fix them.
- A check may take 3 seconds. After that the edit goes through unchecked.
- A language server starts when its repository is first seen. Edits pass
  unchecked until it is ready.
- At most two run at once, as each can need a lot of memory. A third repository or
  language takes the place of the one idle longest, if that has been idle for a
  minute; otherwise its edits pass unchecked. Each stops after 10 idle minutes.
  None starts while macOS reports memory pressure, and all stop when it is
  critical.
- Each runs in a macOS sandbox, as a repository's own settings can name programs to
  run: no network, no writing to the repository and, but for gopls, which needs
  `go`, no other program. Git runs none for the server either. Pyrefly is told where
  a `.venv` or `venv` keeps its packages, as it may not ask the project's Python.
- Pyrefly judges each file against the others on disk, not against their drafts,
  so a draft that changes several Python files passes unchecked.

Measured on 13 December 2026 on an M5 Max, on a repository of 5,187 files (1.3
million lines of Go, with a TypeScript app), with an error planted at the end of
a file:

| | Ready after | One check | Most memory |
|---|---|---|---|
| gopls 0.25.0, first time | 70 s | 0.1 to 2 s | 1.7 GB getting ready, 1.8 GB after |
| TypeScript 7.0.2 | 0.6 s | 0.1 to 0.2 s | 0.4 GB |
| Pyrefly 1.5.3 (small files only) | 0.9 s | up to 0.2 s | 0.06 GB |

Two Go files of about 600 KB took longer than 3 seconds, so edits to them pass
unchecked. With its own settings gopls took up to 3.8 GB. Splash limits it through
Go's memory settings, has it read the project one package at a time on two cores,
and starts it anew when it grows past the limit; what it learned stays in its disk
cache (about 150 MB).

If repair is off, an edit whose old text doesn't match passes unchecked.

## Options

| Option | Default | Effect |
|---|---|---|
| `--code-root DIR` | none | Turns on `/code/v1` and allows this folder |
| `--code-graph` | off | Lookups from memory |
| `--code-repair` | off | Fixes edits that don't match |
| `--code-check` | off | Checks edits before they are sent |

A feature without `--code-root` is refused at start. `/status` gains a `coding`
part: lookups, repairs, checks, errors caught, batches and the edits in them,
edits passed unchecked and why, hidden steps, the size of each graph and the memory of
each language server.

## Where the code goes

A new package, `server/coding`, holds everything: finding the repository, the
graph, edits, the draft, checks and hidden steps. Splash's own files get small hooks only:

- `server/server.py`: the routes, and the loop around `collect()`.
- `server/frontend.py`: the swap before the prompt is built. It also has to pass
  the conversation on with the job, which today carries only tokens.
- `server/serve_options.py`: the options.
- `dev/tools/package.py`: the list of files that ship.

The C++ engine isn't touched.

In this version people get the fork by cloning it and running `make install`,
beside an official Splash if they have one. That command brings every tool, so
nobody installs any separately. A ready-made download, Homebrew and signing come
later, under a name of the fork's own.

tree-sitter and its three grammars are Python packages of about 4 MB in total. The
three language servers are pinned by version and SHA-256, and come with their
licences. gopls needs Go itself, which is too large to ship: the installed Go is
used, and without it Go checks are off and `/status` says so.

Each Splash release is merged on a branch, and goes live only once Splash's own
tests and ours pass.

## Order of work

1. The address, held calls, hidden steps and their store, with no features on.
2. The graph.
3. Edit repair and the draft.
4. Measure the three language servers on large repositories. The check goes ahead
   for a language only if it answers within 3 seconds and stays under 2 GB.
5. The code check.
6. The comparison below.
7. Installing the tools that earned their place with `make install`.

## How we'll know it works

- With no options, Splash's own tests pass as they do today.
- The official OpenAI client works against `/code/v1`, for Chat Completions and
  Responses, streamed and not.
- An edit with a planted type error reaches the agent corrected, in one request.
- Edits to three files, made in three steps, reach the agent as one batch, and the
  files it writes equal the draft.
- After a hidden step, the next turn reuses the saved state past that step.
- A failed or stopped language server never fails a request.
- A file outside `--code-root` is never read by the server, through links either:
  a lookup naming one is refused, and an edit to one passes unchecked.
- When a hidden step is made to fail, the agent still receives the edit.

**The comparison:** 20 fixed coding tasks in Go, TypeScript and Python, run with
everything off, each feature alone, and all on, three times each, on one Mac with
one agent program. Everything off and all on are also run with three agents at
once, as waiting in the queue is the main cost. We record agent turns, time to
finish, failed edits and whether the project's tests pass. A feature stays only
if the median task takes at least 10% fewer turns or 10% less time, and no fewer
tasks pass.

## A safetensors file of the repository

safetensors is a file format for lists of numbers. What matters is what would be
in the file:

- **The code as it is:** no gain. It is text, and reading it from disk is already
  fast.
- **The model's saved state after reading the repository:** useful, and Splash can
  already keep such states on the SSD across restarts with `--persistent-cache`.
  The limit is change: in Qwen4 every state depends on all text before it, so an
  edit early in the repository makes the rest of the file useless. It suits a short,
  stable summary at the start of the prompt, as a later experiment.
- **A small adapter trained on the repository:** this really is a safetensors file,
  and Splash loads one with `--lora`. It can teach style and habits, but not
  where things are today. It needs training, and one adapter serves the whole
  server until a restart. Also a later experiment.

The graph is the better first step because it is always current and takes seconds
to build.

## Left to the builder

Names and layout inside `server/coding`, the wording of tool descriptions and
error messages, the parsing queries, and the choice of the 20 tasks.
