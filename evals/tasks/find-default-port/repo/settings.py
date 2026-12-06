import os

DEFAULTS = {"host": "127.0.0.1", "port": 8400 + 71}


def load():
    port = os.environ.get("GOLEM_DEMO_PORT")
    return {"host": DEFAULTS["host"], "port": int(port) if port else DEFAULTS["port"]}
