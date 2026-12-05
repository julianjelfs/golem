import asyncio

from golem import ToolCall, ToolRegistry


def test_schema_from_type_hints():
    reg = ToolRegistry()

    @reg.tool
    def search(query: str, limit: int = 10, tags: list[str] | None = None) -> str:
        """Search for things."""
        return ""

    (spec,) = reg.specs
    assert spec.description == "Search for things."
    assert spec.input_schema == {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["query"],
        "additionalProperties": False,
    }


async def test_validation_errors():
    reg = ToolRegistry()

    @reg.tool
    def f(n: int) -> str:
        """f"""
        return str(n)

    assert (await reg.execute(ToolCall("1", "f", {}))).content == "Missing required arguments: n"
    assert "Unknown arguments" in (await reg.execute(ToolCall("1", "f", {"n": 1, "x": 2}))).content
    assert "type integer" in (await reg.execute(ToolCall("1", "f", {"n": True}))).content
    assert "not valid JSON" in (await reg.execute(ToolCall("1", "f", {"__invalid_json__": "{"}))).content
    ok = await reg.execute(ToolCall("1", "f", {"n": 3}))
    assert (ok.content, ok.is_error) == ("3", False)


async def test_timeout_and_truncation():
    reg = ToolRegistry(timeout=0.05, max_output_chars=10)

    @reg.tool
    async def slow() -> str:
        """slow"""
        await asyncio.sleep(1)
        return ""

    @reg.tool
    def big() -> str:
        """big"""
        return "x" * 50

    assert "timed out" in (await reg.execute(ToolCall("1", "slow", {}))).content
    out = (await reg.execute(ToolCall("2", "big", {}))).content
    assert out.startswith("x" * 10) and "[truncated 40 characters]" in out
