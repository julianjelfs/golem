import pytest


@pytest.fixture(autouse=True)
def _run_in_an_empty_directory(monkeypatch, tmp_path_factory):
    # Code that defaults to Path.cwd() (key lookup in .env, config, memory) mustn't see the checkout it's run from.
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))
