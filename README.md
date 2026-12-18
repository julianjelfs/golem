# golem

An agent harness built from scratch, mostly to understand how they work.

A golem is clay brought to life by words written on it. It does exactly what it is told, which is the whole problem with it.

## Principles

- **Raw HTTP, no provider SDKs.** The SDKs handle retries, rate-limit headers, stream parsing and request shaping for you, and those are the parts worth learning.
- **One neutral message model** (`golem/messages.py`). Provider adapters translate at the edge and nowhere else.
- **Tool failures go back to the model**, not up the stack. The model is usually better at recovering than you'd expect.
- **Everything is testable without a network.** `ScriptedProvider` replays canned responses, and adapters take an injectable `httpx.AsyncClient`.

## Layout

```
src/golem/
  messages.py         neutral types: Message, blocks, Usage, Request, Response
  providers/          anthropic.py, openai.py (Chat Completions), openai_responses.py (Responses API),
                      all raw httpx and streamed; sse.py, scripted.py (tests)
  tools.py            registry: type hints -> JSON Schema, validation, timeouts, truncation
  agent.py            the loop, as a stream of events any UI can consume
  config.py           layered settings with provenance
  credentials.py      API keys: environment, then a .env file, then OS keyring
  redact.py           secret redaction for logs and errors
  app.py              builds an agent from config
  conversation.py     history that survives cancelled turns
  permissions.py      allow / ask / deny rules and the policy that applies them
  ui/                 terminal REPL, streaming markdown renderer, approval prompt;
                      web.py + web.html: the optional browser UI (`golem --web`)
  turns.py            what a turn does around the agent, shared by the REPL and the web UI
  builtin_tools.py    list_dir, glob, grep, read_file, edit_file, write_file (sandboxed)
  editing.py          exact-string edits, diffs, line-ending handling
  context.py          system prompt: prompts/system.md + GOLEM.md files + environment
  pricing.py          prices (pricing.toml) -> dollars, metered per call
  budget.py           spending limits per prompt and per session
  ratelimit.py        staying inside the providers' rate limits, before they refuse
  subagents.py        the task tool: research handed to a fresh agent, which returns only its report
  memory.py           notes kept across sessions: the remember, revise, forget and recall tools, /memory
  router.py           roles (main, fast, summarise) and falling back from one model to the next
  sessions.py         saving conversations as they happen; resuming them
  trace.py            recording raw API traffic, and reading it back
  window.py           keeping long conversations inside the context window
  shell.py            the shell tool, and splitting commands for permission rules
  mcp/                MCP client: stdio and Streamable HTTP, OAuth, tools, resources, prompts
  fs.py               sandbox, ignore-aware file listing, glob matching
  evaluate.py         `golem eval`: running the eval set, checking, saving and comparing results
  __main__.py         `golem "prompt"` CLI
evals/tasks/          the eval set: small realistic tasks, each with a repo and automatic checks
evals/                comparisons that need more than a unit test (context_strategies.py, budgets.py, effort.py)
```

## Running

```sh
uv sync                                  # add --extra keyring for OS keyring support
uv run pytest
export ANTHROPIC_API_KEY=...             # or OPENAI_API_KEY; or put it in .env, or `golem auth set anthropic`
uv run golem                             # interactive session
uv run golem "What's in this directory?" # one-shot; or pipe the prompt in
uv run golem config                      # effective settings and where each came from
uv run golem mcp                         # start the configured MCP servers and list what they offer
uv run --extra web golem --web           # the same session in a browser (see Web UI)
```

## In the REPL

Enter sends; Esc then Enter adds a newline. Ctrl-C cancels the running turn (the
conversation carries on, and the model is told it was interrupted); Ctrl-D exits.
`/help` lists commands: `/clear`, `/model` (with no argument: which models are
answering and which are benched), `/tools` (full output of the last
turn's tool calls), `/usage`, `/budget`, `/effort`, `/memory`.

## Configuration

Settings come from, lowest precedence first: defaults, `~/.config/golem/config.toml`,
`.golem/config.toml` in the project (or any parent directory), `GOLEM_*` environment
variables, then flags. For example:

```toml
provider = "anthropic"
model = "claude-opus-5-5"
max_turns = 25

[tools]
timeout = 60

[retry]
max_attempts = 6

[providers.anthropic]
base_url = "https://api.anthropic.com"   # user config only, never project config
```

### Permissions

Read-only tools run freely; anything that changes things asks first. Rules refine that:

```toml
[permissions]
deny  = ["shell(rm -rf*)", "read_file(.env*)"]
ask   = ["shell(git push*)"]
allow = ["shell(git status*)", "shell(uv run pytest*)"]   # user config only
```

A rule is `tool` or `tool(pattern)`; the pattern matches the command for shell-like
tools and the project-relative path for file tools. Deny beats ask beats allow, so you
can allow a tool broadly and still be asked about its dangerous corners. Lists from
user config, project config and `GOLEM_PERMISSIONS__*` (a JSON array) are combined;
project config can add `deny` and `ask` rules but not `allow`. When asked, you can
approve once, for that exact call for the session, or for the tool for the session.
`--yolo` skips the asking; deny rules still apply. `/permissions` shows what's in force.

### Sessions

Every conversation is saved as it happens to `~/.local/share/golem/sessions/<id>.jsonl`
(append-only JSON Lines, private to you), so closing the terminal or a crash loses at
most the turn in progress. `golem --resume` carries on with the latest session in this
directory, `golem --resume <id>` with a particular one (`golem --resume latest "prompt"`
to resume and ask in one go), and `golem sessions [--all]` lists them. If golem died
while tools were running, resuming gives those calls an error result saying they may
or may not have run. Closing the terminal mid-command cancels it properly, as Ctrl-C
does. Set `sessions.save = false` to keep nothing.

### Trace

`golem --trace` (or `trace = true`) records every API call to
`~/.local/share/golem/traces/<session id>.jsonl`: the request body exactly as sent, the
response status and headers, and each line of the stream with the time it arrived. API
keys are never written, and anything that looks like one is redacted from bodies.
Calls that fail, are cancelled or are cut off by a crash are recorded as such.

`golem trace` reads the latest one back: per call, the time to first token, the total
time, the messages that are new since the previous request (or a warning that the
history changed, which means a prompt cache miss), and the reply as golem's own parser
rebuilt it. `golem trace --full N` prints call N in full; `golem trace --raw N` prints its
response body exactly as received, which is a ready-made test fixture.

Traces are large, as every request carries the whole conversation so far, and they
hold everything the model saw. They're off by default for both reasons.

### Context window

The footer shows how full the context window is (`context 45k of 1M (5%)`), measured
from the last response's usage; `/context` breaks it down. Window sizes are in
`src/golem/models.toml`; add models in `~/.config/golem/models.toml`, or set `context.window`.

When a conversation passes `context.trigger` (150,000 tokens by default), golem acts,
according to `context.strategy`:

- `summarise` (the default, via `auto`): at the start of the next turn, a cheap model
  (the `summarise` role: Haiku 5.5 on Anthropic; see [Models and fallbacks](#models-and-fallbacks)) summarises the whole history, and the
  conversation carries on from the summary alone. If a single turn grows past halfway to
  the window, old tool results are cleared to keep it inside.
- `clear`: old tool results are replaced with a note saying how big they were, keeping the
  calls (and the last `context.keep_tool_results` results), in one batch at a time.
- `server` (Anthropic): the API clears old tool results itself, and compacts the history at
  the start of a turn if that isn't enough.
- `off`: nothing; the conversation fails when it no longer fits.

On current Anthropic models a thinking block is tied to the exact history before it, so
editing history client-side costs the thinking after the edit. golem never edits the middle
of a history and keeps the rest: clearing drops the thinking from the first cleared result
on, and summarising replaces the whole history. Every edit also restarts the prompt cache,
which is why edits are batched. `evals/context_strategies.py` compares the strategies:
offline against a simulated model, or with `--live` against the real API.

### Cost

Each turn's footer shows what it cost, and the session total; `/cost` breaks it down by
model and kind of token. Prices come from `src/golem/pricing.toml`, copied from the
providers' pricing pages (with the date). Add or override models in
`~/.config/golem/pricing.toml`, same layout. A model with no price has its tokens
counted and its cost shown as unknown, with a warning, rather than guessed. Calls that
fail or are cancelled part-way are counted from whatever usage the provider had
reported by then, and every retry attempt counts separately.

### Budgets

Limits on what one prompt (a run) or the whole session may spend, in dollars, tokens or
both:

```sh
golem --budget '$2' "fix the tests"          # this prompt: at most $2
golem --budget 200k --session-budget '$10'   # 200k tokens a prompt, $10 a session
```

or `budget.run_dollars`, `budget.run_tokens`, `budget.session_dollars`,
`budget.session_tokens` in config, or `/budget run $2` (`/budget session 1M`,
`/budget run off`) in the REPL. Tokens count what the model reads for the first time
(input and cache writes) and what it writes; cache reads are left out, since they're the
same history read again on every call. Dollars count everything, from the same meter as
`/cost`, so summaries, retries and cancelled calls are included.

Checks happen between model calls, never during one. At 80% a note is appended to the
message about to be sent, telling the model to finish its step and report where things
stand. At 100% golem stops before the next call and says why: the last call can take
spending a little past the limit, but every tool call already has its result, so the
history is valid and another prompt ("carry on") continues it with a fresh run budget.
A one-shot run stopped this way exits with status 3. A dollar limit can't be enforced on
a model with no price; golem says so once, rather than pretend.

Anthropic's task budgets (beta) are the model-side version: the API tells the model how
many tokens it has left, so it can pace itself. They're advisory, not a cap; they count
tokens differently (output plus tool results seen, not re-sent history), with a 20k
minimum. Set `providers.anthropic.task_budget = true` to send the run's token budget as
one as well; golem's own check still does the stopping. `evals/budgets.py` runs a task
that can't finish against a budget: offline to test the mechanics, `--live` to compare
the model with and without a task budget.

### Effort and thinking

Effort is how hard the model thinks and works: `low`, `medium`, `high`, `xhigh`
or `max`. Set it with `effort` in config, `--effort`, or `/effort high` in the
REPL. Unset, each model uses its own default, which varies by model (`medium`
on Opus 5.5, `high` on most others). Lower effort means fewer tokens, mostly
thinking tokens, which are billed as output even when you can't see them. It
also means fewer tool calls and shorter answers. Higher effort pays off on hard
problems and is wasted on easy ones.

On Anthropic, golem asks for adaptive thinking: the model decides how much to
think, steered by effort. Current models reject the older fixed
`budget_tokens`, and some earlier ones (Opus 4.7, 4.8) don't think at all
unless asked. Claude Haiku 4.5 has neither, so it gets neither.
`show_thinking = true` asks for summaries of the reasoning, shown dimmed above
the reply. Either way the model thinks the same amount and you pay the same.

Changing effort part-way through a conversation is where it gets interesting.
Changing the request's setting restarts the prompt cache, so the next request
pays full price for the whole history. golem instead records each change in
the history, at the start of the message it applies from. Models that support
it (Opus 5 and 5.5, Sonnet 5.5, Haiku 5.5, Fable and Mythos 5.1 and later)
receive it as a per-message effort change, which only adds to the end, so the
cache and preserved thinking both survive. Other Anthropic models, and OpenAI
(`reasoning_effort` on Chat Completions), get the latest level on the request.
`/effort` warns you when that will cost a cache restart. Recording it in the
history also means a resumed session carries on at the level it was left at.

`evals/effort.py` runs the same task at each level against the real API and
reports output tokens, cost and time.

### Stuck loops and stop reasons

A model stuck in a loop tends to make the same tool call over and over and get
the same error back. golem counts rounds of tool calls that match the round
before: the same calls with the same arguments, and the same results. On the
third (`max_repeats`), a note goes after the results telling the model to try
something else or say what's blocking it. If the fourth is the same again, the
run stops. The results have to match as well, so polling something that's making
progress doesn't count, and nor does re-reading a file after editing it.
`max_repeats = 0` turns this off.

Every stop reason gets handled, rather than just "tool calls or not":

- **max_turns.** The REPL asks whether to carry on for another `max_turns` model
  calls. It's still the same prompt, with the same budget.
- **max_tokens, part-way through text.** The REPL asks whether to continue the
  reply. Current Anthropic models don't allow prefilling a reply, so this is a
  short user message asking the model to carry on from where it stopped.
- **max_tokens, part-way through a tool call.** The call isn't run, since its
  arguments may be cut off. It gets an error result saying so, and the model has
  another go. Before this, the next request would have been rejected for having a
  tool call with no result.
- **refusal.** golem says who declined it and the category if the provider gave
  one (Anthropic: `cyber`, `bio`, ...). Any partial reply is dropped rather than
  built on. If the very first reply to a prompt was declined, the prompt is taken
  out of the conversation, so it isn't sent again with your next message.
- **Anthropic server-side fallbacks.** On by default
  (`providers.anthropic.fallbacks = "default"`, or `"off"`): when a model
  declines, the API answers with another model it picks by refusal category,
  inside the same call, and golem tells you which. Only sent to the models that
  take it. If the switch happens part-way through a reply, blocks the API won't
  accept back (the declined model's thinking and tool calls) are dropped before
  the reply joins the history.
- **pause_turn**, for server-side tools. The reply is sent straight back, which
  resumes it, up to 5 times in a row.
- **model_context_window_exceeded.** golem says so and stops. Any cut-off tool
  calls are answered so the history stays valid.
- **Anything else.** golem names the unrecognised stop reason and stops.

### Subagents

Exploring a codebase fills the context with files the model only needed
briefly. The `task` tool hands a research question to a subagent instead. The
subagent is a fresh agent with its own conversation, and it returns only its
final report, so the main context grows by a summary rather than by every file
the subagent read.

- **Read-only.** A subagent gets `list_dir`, `glob`, `grep` and `read_file`,
  plus any other tool the main agent has that only reads (`recall`, read-only
  MCP tools). It can't edit, run commands or start subagents of its own, and it
  can't ask you anything. Your permission rules apply to it too, so a deny rule
  still denies.
- **A cheaper model by default.** Subagents use the `subagent` role, which
  defaults to `fast` (Haiku 5.5 on Anthropic). Set `roles.subagent` to change
  it; see [Models and fallbacks](#models-and-fallbacks).
- **In parallel.** Several `task` calls in one response run at once, up to
  `subagents.max_parallel` (4). They share the rate limiter with everything
  else.
- **Costs are the session's.** Subagent calls show in `/cost` under their
  model, and count against the prompt's budget. If the budget runs out, the
  subagent stops, and so does the main run.
- **Progress without the flood.** While a subagent runs, the live area shows one
  line for it: `↳ task · find callers: 7 tool calls · grep(parse_)`. The line
  goes when it finishes, leaving the usual one-line result.
- **Limits.** Each subagent gets at most `subagents.max_turns` (40) model calls
  and `subagents.timeout` (900) seconds. If it stops early, its report says so.

`subagents.enabled = false` removes the tool.

### Memory

golem keeps notes across sessions, so you don't have to re-explain your
preferences or the project's quirks every time. There are two plain markdown
files:

```
~/.local/share/golem/memory/user.md                 about you: every project
~/.local/share/golem/memory/projects/NAME-HASH.md   about one project (the repository, wherever you start golem in it)
```

- **The model decides what to keep.** `remember` saves one short, dated note,
  such as a preference you stated, a correction you made, or how the tests
  actually run here. `recall` reads a file back,
  in parts if it's long.
- **It can correct itself.** `revise` replaces a note that turned out wrong or
  out of date, and `forget` deletes one. Both need the note's whole text, so a
  stray fragment can't remove the wrong one. Both ask first and show you the
  note that would go. `allow = ["remember"]` doesn't cover them.
- **Remembering asks first**, like any tool that changes something. A note is
  in every later system prompt, so this is your chance to stop a bad one,
  including one a web page or file talked the model into. To stop the asking,
  add `allow = ["remember"]`, or `allow = ["remember(project)"]` for project
  notes only.
- **Each file goes into the system prompt whole** at the start of a session,
  framed as background notes rather than instructions. Your instructions win
  where they conflict. The prompt is fixed for the session (prompt caching),
  so a note saved today shapes tomorrow's session; today's already has it in
  the conversation. Past 20,000 characters a file, the oldest notes are left out
  of the prompt. As a file nears that, the model is told to forget notes that no
  longer hold, or suggest you prune it.
- **The files stay out of the project.** A repository can't plant notes in your
  memory, and your notes don't end up committed. Anything the team should know
  belongs in `GOLEM.md`.
- **You can read and edit them:** `/memory` shows both files, and
  `/memory edit [project|user]` opens one in `$VISUAL`/`$EDITOR`. `golem memory
  [show|edit|path] [project|user]` does the same outside a session.
  `memory.enabled = false` turns the whole thing off. Evals never use it.

There's no retrieval or embeddings. Whole files fit in the prompt for a long
time yet.

### OpenAI: two APIs

golem talks to OpenAI through either API:

```toml
[providers.openai]
api = "responses"   # or "chat" (Chat Completions), the default
```

- **Chat Completions** treats a conversation as messages. Tool calls hang off
  the assistant message, and each result is a message of its own.
- **Responses** treats it as a list of items: messages, function calls,
  function call outputs, and reasoning. golem keeps the conversation itself
  (`store = false`), so the model's reasoning comes back encrypted, and golem
  sends it back unchanged on later requests. That keeps the model's train of
  thought across tool calls, which Chat Completions can't do.

Both adapters pass the same scripted conversations (`tests/test_openai_adapters.py`).
The neutral message model didn't quite cover Responses: its item ids and the
assistant message `phase` have nowhere to go in a `Text` or `ToolCall`, so they
travel in a provider-only block that the other adapters ignore.

### Models and fallbacks

Each call golem makes has a role, and each role is a chain of models: the one
to use, then the ones to fall back to.

```toml
[roles]
main = ["anthropic:claude-opus-5-5", "anthropic:claude-sonnet-5-5", "openai:gpt-6.2-sol"]
fast = ["anthropic:claude-haiku-5-5"]
summarise = ["claude-haiku-5-5"]   # no provider: the configured one
```

- `main` is the conversation. Its first entry is the model unless `model` (or
  `--model`) says otherwise, in which case that goes first and the list supplies
  the fallbacks.
- `fast` is quick, cheap work. By default Haiku 5.5 on Anthropic, and the main
  chain elsewhere.
- `summarise` writes summaries when the context window fills. By default `fast`;
  the older `context.summary_model` still works.

Roles are user config only: a project can't send your conversation to another
provider.

A call falls back to the next model when the current one:

- **can't be used at all**: a bad key (401/403), no such model (404), or no API
  key configured for its provider. Passed over for the rest of the session.
- **is overloaded** (529/503). With a fallback available, golem goes straight
  away rather than spend minutes in retries. Passed over for `router.cooldown`
  (300 seconds).
- **keeps failing**: 5xx, 429 or network errors, once its own retries give up.
  Passed over for the cooldown.
- **refuses**. Passed over for the cooldown, since the same conversation would
  probably be refused again.

A 400 doesn't fall back. The request is wrong, and would be wrong anywhere.

Every switch is shown, including the one back once the cooldown ends, because
switching isn't free. The prompt cache belongs to the model, so the first call
on the new one pays full price for the whole conversation. Anything the failed
model had already written is withdrawn, and the fallback starts again. Anthropic
thinking blocks are signed by the model that wrote them, so another model gets
the conversation without them. `/cost` lists each model's calls separately,
summaries included.

There is no cleverer routing, by difficulty or learned cost. That can wait until
the eval set shows it would help.

### Rate limits

Retries cope with a 429 after the event. golem also tries not to provoke one.
Providers limit requests and tokens per minute, per model, as token buckets
that refill continuously. golem keeps matching buckets and holds a call back
until it fits. That matters little with one conversation, but a lot once
several calls run at once (subagents, batch work).

- **The limits come from the response headers**, which report each limit and
  what's left, for everyone on the API key. So nothing is hard-coded, and other
  processes' use is noticed as soon as a reply arrives. Until the first reply,
  the limits are whatever `ratelimit.*_per_minute` says, or unknown.
- **`ratelimit.max_concurrent`** (8) covers the cold start. It caps how many
  calls are in flight while the limits are still unknown.
- **Input tokens are estimated before sending.** Anthropic doesn't count cache
  reads against the input limit, so most of a long conversation's prompt is
  free here. OpenAI counts it all. Rather than model either, golem scales its
  estimate by what actually counted last time for that model.
- **Output can't be known in advance**, and reserving `max_tokens` per call
  would stall everything. golem reserves what calls to that model have
  typically produced instead.
- **Every call is settled against the usage reported afterwards.** An
  underestimate is paid back by waiting longer next time.
- **A 429 that gets through anyway** pauses every call to that model until the
  server's retry-after.

Waits over a second are shown. `ratelimit.enabled = false` turns it off.

### Prompt caching

In an agent loop nearly every input token repeats the previous request. golem marks two
Anthropic cache breakpoints, at the end of the system prompt and on the conversation's
last block, so each request reads everything before its new turn from the cache, at a
twentieth of the input price on Opus 5.5. OpenAI caches automatically. Both depend on each
request starting with exactly the bytes of the one before, which `tests/test_caching.py`
checks across a realistic session. `/cost` shows the hit rate, and golem warns if three
sizeable calls in a row get no hits, since a broken cache otherwise fails silently. Turn it off with
`GOLEM_PROVIDERS__ANTHROPIC__PROMPT_CACHING=false`.

### Instructions

golem's own system prompt is in `src/golem/prompts/system.md`. To it are added, in order:
`~/.config/golem/GOLEM.md` (your preferences everywhere), then any `GOLEM.md` or
`AGENTS.md` from the repository root down to the current directory (so a monorepo can
have both top-level and per-service rules), then a snapshot of the environment:
directory, platform, date, git branch, status and recent commits. The prompt is fixed for
the session, so the provider's prompt cache keeps working; the snapshot says it's a
snapshot. `/context` in a session, or `golem context` outside one, shows exactly what
the model gets.

### Shell

`shell` runs `bash -c` in the project root with stdin closed, pagers off and `CI=1`;
stdout and stderr come back interleaved, with the exit code, keeping the first 4 KB
and last 12 KB of long output. It always asks unless a rule says otherwise. Ctrl-C or
the timeout (default 120s, at most 600s) kills the command's whole process tree.
golem's own API keys aren't passed to it.

Allow rules for the shell must vouch for every command in a line: with
`allow = ["shell(git status*)"]`, `git status; rm -rf ~` still asks. Lines allow rules
can't safely judge (`$(...)`, subshells, redirecting into files) always ask. Deny rules
match any part of a line, but treat them as guard rails, not a sandbox: there are always
ways to spell a command that a pattern won't spot.

### Editing

`edit_file` replaces one exact string (or every occurrence, with `replace_all`);
`write_file` creates or replaces a whole file. The model must have read a file before
changing it, and if the file has changed on disk since, the edit is refused rather than
trampling your work. You see the diff before approving; edits that wouldn't apply are
sent back to the model without asking you. Writes are atomic, keep the file's mode and
its line endings. `/clear` forgets what was read.

The environment variable for a nested key uses double underscores: `GOLEM_TOOLS__TIMEOUT=30`.

API keys never go in config files. Project config arrives with whatever repo you cloned,
so it isn't allowed to change where requests (and your key) are sent.

### MCP

MCP servers offer tools, resources and prompts over JSON-RPC: local ones on
their stdin and stdout, remote ones over HTTP. golem's client is written by
hand (`golem/mcp/`), to see what the protocol actually asks of a client.
Configure servers in your user config:

```toml
[mcp.servers.filesystem]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "/home/me/notes"]
read_only_hints = true          # believe it when it says a tool only reads

[mcp.servers.linear]
url = "https://mcp.linear.app/mcp"   # then: golem mcp login linear

[mcp.servers.github]
command = "github-mcp-server"
args = ["stdio"]
env = { GITHUB_PERSONAL_ACCESS_TOKEN = "${GITHUB_TOKEN}" }
```

Also per server: `timeout` (per tool call, else `tools.timeout`),
`startup_timeout` (default 60s, for npx to fetch the package) and `enabled`.
Local servers take `cwd`. Remote ones take `headers` (credentials as `${VAR}`
references, instead of logging in), `scopes`, and for authorization servers
that don't let clients register themselves, `client_id`, `client_secret` (a
`${VAR}` reference) and `callback_port`.

```sh
golem mcp                    # start each server, list its tools, resources and prompts, stop it
golem mcp login linear       # log in to a remote server (opens your browser)
golem mcp logout linear
```

- **Tools are named `mcp__<server>__<tool>`**, with the server's own schema
  and description. They go through permissions like any other tool, and ask by
  default. Allow some with rules (`mcp__filesystem__read_*`), or set
  `read_only_hints` to trust the server's read-only annotations. Rule patterns
  match the arguments as compact JSON, e.g. `mcp__filesystem__write_file(*"path":"/tmp/*)`.
- **Resources** are a server's data: files, pages, records. Mention one as
  `@server:uri` in a prompt and it's read and sent along with it (`/mcp
  resources` lists them). The model can list and read them too, with
  `mcp_list_resources` and `mcp_read_resource`.
- **Prompts** are a server's canned requests: `/mcp prompts` lists them, and
  `/mcp prompt SERVER NAME arg=value` fills one in and sends it.
- **Servers start at the first prompt**, all at once, so `golem config` and
  friends launch nothing. One that won't start is reported and left out; the
  rest carry on. `/mcp` shows each server's state, and `/mcp restart NAME`
  restarts one.
- **When a local server dies**, the call in flight fails and isn't retried,
  since it may already have done something. The next call starts the server
  again, up to three times in five minutes.
- **Giving up on a call** (timeout, Ctrl-C) sends `notifications/cancelled`,
  so the server can stop working on it.
- **A change to a server's tools** (`notifications/tools/list_changed`) is
  picked up straight away. The tool list is part of the cached prompt prefix,
  so the next call pays for a cache write.
- **At exit**, golem closes each local server's stdin, then sends SIGTERM,
  then SIGKILL, to the server's whole process group, so the `node` that `npx`
  starts goes too. Remote sessions are ended with a DELETE.
- **Local servers get a minimal environment** (PATH, HOME, locale, proxy and
  CA settings) plus their `env`, not golem's whole environment with your API
  keys in it. A variable or header whose name looks like a secret must be a
  `${VAR}` reference.
- **Only user config can add servers.** A server is a program golem runs, or
  somewhere it sends your prompts' contents, and project config arrives with
  whatever repo you cloned.

**Remote servers** speak Streamable HTTP: each message is a POST, answered
with JSON or with an event stream (the server's own requests and
notifications, then the answer). golem keeps the server's session id, opens a
GET stream for what the server says unprompted (if it offers one), resumes a
stream that ends early with `Last-Event-ID`, and starts a new session if the
server forgets ours.

**Logging in** follows the MCP authorization spec. A 401 points at the
server's protected-resource metadata, which names the authorization server.
golem registers itself there if it can (dynamic client registration), then
opens your browser with PKCE (it refuses servers that don't support S256) and
a `resource` parameter so the token is only good for that server. It listens on
127.0.0.1 for the redirect back. Tokens are refreshed before they expire, and
when a server refuses one. If a refresh fails, the server is marked as needing
a login: that never happens mid-turn, because it needs you and a browser.
Tokens live in `~/.local/share/golem/mcp-auth/`, one file per server,
readable only by you.

Not yet: resource subscriptions, and anything a server might ask of golem
(roots, sampling, elicitation), so the filesystem server uses the directories
in its arguments. Images in tool results are described to the model, not shown
to it. Servers that rely on a Client ID Metadata Document instead of
registration need a `client_id` configured, because publishing that document
means hosting it at an HTTPS URL.

### Web UI

`golem --web` runs the session in a browser tab instead of the terminal. It's
optional, and needs the extra: `pip install 'golem[web]'` or `uv sync --extra web`
(Starlette, uvicorn, websockets). It prints a URL and opens it; `--port` picks
the port (default: any free one) and `--no-browser` just prints it. Ctrl-C stops it.

The page is a view onto the same agent the REPL drives: the agent's events go
out over a websocket, prompts, approvals and cancels come back, and approvals go
through the same permission rules and the same `[y]es / [a]lways / always [t]ool
/ [n]o` choices. Esc cancels a turn. A reload picks up where it was, history and
any pending approval included. One tab at a time: opening a second closes the first.

It can run your shell, so it's locked down as a local service ought to be:

- it listens on 127.0.0.1 only;
- the URL carries a random token (as Jupyter's does), which the page swaps for
  an HttpOnly, SameSite=strict cookie and removes from the address bar;
- every request, websocket included, has to present the token, name
  `127.0.0.1:PORT` or `localhost:PORT` as its Host (which stops DNS rebinding),
  and, if it has an Origin, come from that same origin. A websocket must have one;
- the page has a strict Content-Security-Policy (nonce'd script, no framing),
  and model output is rendered as markdown with raw HTML switched off.

So a page on another site, or another port on localhost, can't open the
websocket or read anything, even with the cookie in the browser. It can still
send a blind request, which gets a 403.

The REPL's slash commands (`/model`, `/usage`, `/memory`, ...) aren't in the web
UI yet; nor is anything not covered above.

### Evals

Unit tests say the parts work; they can't say whether a change to the prompt, the
tools or the model made golem any better at the job. `golem eval` runs a fixed set of
small, realistic tasks and checks what's left behind:

```sh
uv run golem eval --dry-run                # the tasks, and what a run would cost
uv run golem eval                          # every task once; asks before spending
uv run golem eval --repeat 3 --task 'fix-*' --effort low
uv run golem eval --compare evals/results/OLD.json   # against the latest run since
uv run golem eval --check-solutions        # no model: do the checks themselves work?
```

There are 12 tasks in `evals/tasks/`: fixing a failing test or a traceback, a bug that
spans two files, renames, extracting a constant, removing dead code, adding a CLI flag,
writing a test (checked by putting a bug in and seeing the test catch it), updating a
README, and questions whose answer is checked and where nothing may be edited. Each is
a tiny Python project, copied fresh for every run, with a solution that `--check-solutions`
(and the test suite) uses to prove each task's checks fail as given and pass when solved.

Runs are unattended (as `--yolo`), in parallel (`--parallel`, default 4, all sharing one
rate limiter), each capped by `--budget` (default $1). Your own `~/.config/golem/GOLEM.md`
is left out so results don't depend on whose machine ran them. Before starting it prints
an estimate: from the last saved run on that model if there is one, otherwise a
deliberately pessimistic guess from the price table. The report gives pass/fail, cost,
tokens, calls and time per task (medians across repeats), and the results are saved to
`evals/results/` (not committed) with the model, effort and git commit.

`--compare` shows the change per task and overall, and says whether the change in pass
rate is more than twice its standard error. With 12 tasks run once it rarely is: one
task flipping is 8 points, well inside the noise. Use `--repeat` before believing a
small difference, and believe cost and token differences sooner: they vary much less.

## Roadmap

Tracked as [issues](https://github.com/julianjelfs/golem/issues), grouped into [milestones](https://github.com/julianjelfs/golem/milestones):
M1 makes it usable in a terminal, M2 makes it survive long sessions, M3 adds MCP, routing, memory and friends.

## Caveats

- Provider wire fixtures in `tests/test_providers.py` and `tests/test_streaming.py` are hand-written from the docs. Swap them for recorded responses (`golem --trace`, then `golem trace --raw N`) once keys are available.
- The web UI has been driven in a real browser (Chromium) against a fake API, not a real one.
- The Responses API adapter has only been tested against fakes built from the docs, not against OpenAI itself.
