# Working on golem

- Python 3.12+, managed with uv. Run things with `uv run` (`uv run pytest -q`); never `pip install`.
- No SDKs: providers speak raw HTTP via httpx. Don't add the anthropic or openai packages.
- Tests live in `tests/`, use pytest with asyncio auto mode (plain `async def test_...`), and use `ScriptedProvider` rather than the network. Add or update tests with every change, and run the whole suite before saying you're done.
- Keep dependencies to the minimum: ask before adding one.
- Tool docstrings are what the model reads, so write them for the model.
- British spelling in prose, comments and messages.
