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
  providers/          anthropic.py, openai.py (raw httpx), scripted.py (tests)
  tools.py            registry: type hints -> JSON Schema, validation, timeouts, truncation
  agent.py            the loop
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

- [x] Neutral message model
- [x] Anthropic + OpenAI adapters (non-streaming)
- [x] Agent loop with parallel tool calls and max-turn guard
- [x] Tool registry: schema from type hints, validation, timeouts, output truncation
- [ ] Streaming (SSE parsing for both providers; the loop consumes events)
- [ ] Retries: exponential backoff with jitter, honour `retry-after`
- [ ] Rate limiting: token buckets for requests/min and tokens/min, per provider
- [ ] Cost tracking: pricing table in config, cost per call/run/session
- [ ] Budgets: per-run token and money limits, graceful wind-down
- [ ] Structured trace log (JSONL) and replay
- [ ] Prompt caching (Anthropic `cache_control` breakpoints; verify via `cache_read_tokens`)
- [ ] Context management: window tracking, tool-result clearing, summarisation, compaction
- [ ] Permissions: allow / deny / ask per tool
- [ ] MCP client: stdio, then streamable HTTP; tools into the registry
- [ ] Model router: rules first, fallback on overload/refusal
- [ ] Auth: key resolution per provider, secrets kept out of logs
- [ ] Memory: file-based first, retrieval only if earned
- [ ] Eval set: a handful of tasks to rerun after every change

## Caveats

- Provider wire fixtures in `tests/test_providers.py` are hand-written from the docs. Swap them for recorded responses once keys are available.
- The OpenAI adapter targets Chat Completions. OpenAI's newer Responses API is a separate adapter worth writing later, if only for the comparison.
