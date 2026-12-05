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
  providers/          anthropic.py, openai.py (raw httpx, streamed), sse.py, scripted.py (tests)
  tools.py            registry: type hints -> JSON Schema, validation, timeouts, truncation
  agent.py            the loop, as a stream of events any UI can consume
  builtin_tools.py    list_dir, read_file (sandboxed to cwd)
  __main__.py         `golem "prompt"` CLI
```

## Running

```sh
uv sync
uv run pytest
export ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY
uv run golem "What's in this directory?"
uv run golem --provider openai --model <model> "..."
```

## Roadmap

Tracked as [issues](https://github.com/julianjelfs/golem/issues), grouped into [milestones](https://github.com/julianjelfs/golem/milestones):
M1 makes it usable in a terminal, M2 makes it survive long sessions, M3 adds MCP, routing, memory and friends.

## Caveats

- Provider wire fixtures in `tests/test_providers.py` are hand-written from the docs. Swap them for recorded responses once keys are available.
- The OpenAI adapter targets Chat Completions. OpenAI's newer Responses API is a separate adapter worth writing later, if only for the comparison.
