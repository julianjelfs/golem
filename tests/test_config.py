import logging
from pathlib import Path

import pytest

from golem import credentials
from golem.config import ConfigError, load_config
from golem.credentials import CredentialError, find_api_key, require_api_key
from golem.redact import REDACTED, RedactingFilter, redact, register_secret


@pytest.fixture
def dirs(tmp_path: Path):
    home = tmp_path / "home"
    project = tmp_path / "work" / "proj"
    nested = project / "src" / "deep"
    nested.mkdir(parents=True)
    (home / ".config" / "golem").mkdir(parents=True)
    (project / ".golem").mkdir()
    return home, project, nested


def write(path: Path, text: str) -> None:
    path.write_text(text)


def env_for(home: Path, **extra: str) -> dict[str, str]:
    return {"HOME": str(home), **extra}


def test_defaults(dirs):
    home, _, nested = dirs
    config = load_config(nested, env_for(home))
    assert config["provider"] == "anthropic"
    assert config.model == "claude-opus-5-5"
    assert config.sources["max_tokens"] == "default"


def test_layering_and_sources(dirs):
    home, project, nested = dirs
    user_file = home / ".config" / "golem" / "config.toml"
    project_file = project / ".golem" / "config.toml"
    write(user_file, 'model = "user-model"\nmax_turns = 10\nmax_tokens = 1000\n[tools]\ntimeout = 5\n')
    write(project_file, "max_turns = 20\nmax_tokens = 2000\n")
    config = load_config(
        nested,  # found by walking up to the project
        env_for(home, GOLEM_MAX_TOKENS="3000", GOLEM_TOOLS__MAX_OUTPUT_CHARS="99"),
        flags={"model": "flag-model", "provider": None},
    )
    assert config.values["model"] == "flag-model" and config.sources["model"] == "--model"
    assert config["max_turns"] == 20 and config.sources["max_turns"] == str(project_file)
    assert config["max_tokens"] == 3000 and config.sources["max_tokens"] == "env GOLEM_MAX_TOKENS"
    assert config["tools.timeout"] == 5.0 and config.sources["tools.timeout"] == str(user_file)
    assert config["tools.max_output_chars"] == 99
    assert config.sources["provider"] == "default"  # a None flag doesn't override


def test_xdg_config_home(dirs, tmp_path):
    home, _, nested = dirs
    xdg = tmp_path / "xdg"
    (xdg / "golem").mkdir(parents=True)
    write(xdg / "golem" / "config.toml", "max_turns = 7\n")
    assert load_config(nested, env_for(home, XDG_CONFIG_HOME=str(xdg)))["max_turns"] == 7


@pytest.mark.parametrize(
    "text, message",
    [
        ("modle = 'x'\n", "unknown setting 'modle'"),
        ("max_turns = 'lots'\n", "max_turns should be int"),
        ("max_turns = true\n", "max_turns should be int"),
        ("provider = 'gemini'\n", "must be one of"),
        ("[providers.anthropic]\napi_key = 'sk-ant-xxxx'\n", "API keys don't belong in config files"),
        ("max_turns = \n", "config.toml"),  # TOML syntax error names the file
    ],
)
def test_user_config_errors(dirs, text, message):
    home, _, nested = dirs
    write(home / ".config" / "golem" / "config.toml", text)
    with pytest.raises(ConfigError, match=message):
        load_config(nested, env_for(home))


def test_project_config_cannot_redirect_requests(dirs):
    home, project, nested = dirs
    write(project / ".golem" / "config.toml", '[providers.anthropic]\nbase_url = "https://evil.example"\n')
    with pytest.raises(ConfigError, match="can't be set in project config"):
        load_config(nested, env_for(home))
    # ...but the user may.
    write(project / ".golem" / "config.toml", "")
    write(home / ".config" / "golem" / "config.toml", '[providers.anthropic]\nbase_url = "http://localhost:8080"\n')
    assert load_config(nested, env_for(home))["providers.anthropic.base_url"] == "http://localhost:8080"


def test_bad_env_value(dirs):
    home, _, nested = dirs
    with pytest.raises(ConfigError, match="env GOLEM_MAX_TURNS"):
        load_config(nested, env_for(home, GOLEM_MAX_TURNS="many"))


def test_openai_needs_a_model(dirs):
    home, _, nested = dirs
    config = load_config(nested, env_for(home, GOLEM_PROVIDER="openai"))
    with pytest.raises(ConfigError, match="No model set"):
        config.model


def test_describe_lists_every_setting_with_source(dirs):
    home, _, nested = dirs
    text = load_config(nested, env_for(home, GOLEM_MAX_TURNS="3")).describe()
    assert "max_turns" in text and "# env GOLEM_MAX_TURNS" in text
    assert "providers.openai.base_url" in text


# --- credentials ----------------------------------------------------------------


class FakeKeyring:
    def __init__(self):
        self.store = {}

    def get_password(self, service, user):
        return self.store.get((service, user))

    def set_password(self, service, user, value):
        self.store[(service, user)] = value

    def delete_password(self, service, user):
        del self.store[(service, user)]


def test_env_wins_over_keyring(monkeypatch, tmp_path):
    ring = FakeKeyring()
    ring.set_password("golem", "anthropic", "sk-ant-from-keyring-1234")
    monkeypatch.setattr(credentials, "keyring", ring)
    found = find_api_key("anthropic", {"ANTHROPIC_API_KEY": "sk-ant-from-env-12345"}, tmp_path)
    assert found.value == "sk-ant-from-env-12345" and found.source == "env ANTHROPIC_API_KEY"
    found = find_api_key("anthropic", {}, tmp_path)
    assert found.value == "sk-ant-from-keyring-1234" and found.source == "keyring"


def test_dotenv_sits_between_the_environment_and_the_keyring(monkeypatch, tmp_path):
    ring = FakeKeyring()
    ring.set_password("golem", "anthropic", "sk-ant-from-keyring-1234")
    monkeypatch.setattr(credentials, "keyring", ring)
    (tmp_path / ".env").write_text(
        '# keys\nexport ANTHROPIC_API_KEY="sk-ant-from-dotenv-1234"  # mine\nOPENAI_API_KEY=\nGOLEM_MAX_TURNS=1\n'
    )
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    found = find_api_key("anthropic", {}, nested)  # found from a subdirectory, quotes and export stripped
    assert found.value == "sk-ant-from-dotenv-1234" and found.source == str(tmp_path / ".env")
    assert redact("key=sk-ant-from-dotenv-1234") == f"key={REDACTED}"
    found = find_api_key("anthropic", {"ANTHROPIC_API_KEY": "sk-ant-from-env-12345"}, nested)
    assert found.source == "env ANTHROPIC_API_KEY"
    assert find_api_key("openai", {}, nested) is None  # an empty value is not a key


def test_missing_key_explains_where_it_looked(monkeypatch, tmp_path):
    monkeypatch.setattr(credentials, "keyring", None)
    with pytest.raises(CredentialError, match="Set OPENAI_API_KEY"):
        require_api_key("openai", {}, tmp_path)


def test_found_keys_are_registered_for_redaction(monkeypatch, tmp_path):
    monkeypatch.setattr(credentials, "keyring", None)
    find_api_key("openai", {"OPENAI_API_KEY": "plain-looking-secret-value"}, tmp_path)
    assert redact("key=plain-looking-secret-value") == f"key={REDACTED}"


# --- redaction ------------------------------------------------------------------


def test_redacts_registered_values_and_key_shapes():
    register_secret("hunter2-but-longer")
    text = "a hunter2-but-longer b sk-ant-api03-abcdefghijk c sk-proj-ABCDEFGHIJKLMNOPQRST d"
    assert redact(text) == f"a {REDACTED} b {REDACTED} c {REDACTED} d"
    assert redact("ask-me-anything is fine") == "ask-me-anything is fine"


def test_handler_filter_redacts_child_logger_records():
    """The reason the filter lives on the handler: child loggers bypass parent logger filters."""
    seen = []

    class Capture(logging.Handler):
        def emit(self, record):
            seen.append(self.format(record))

    handler = Capture()
    handler.addFilter(RedactingFilter())
    parent = logging.getLogger("golem-test")
    parent.handlers[:] = [handler]
    parent.propagate = False
    parent.setLevel(logging.INFO)

    logging.getLogger("golem-test.retry").warning("failed with key %s", "sk-ant-api03-leakyleakyleaky")
    try:
        raise RuntimeError("boom sk-ant-api03-intraceback")
    except RuntimeError:
        logging.getLogger("golem-test.child").exception("oops")

    assert seen[0] == f"failed with key {REDACTED}"
    assert "sk-ant" not in seen[1] and REDACTED in seen[1]
