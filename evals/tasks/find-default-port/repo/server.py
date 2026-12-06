from settings import load


def serve():
    config = load()
    print(f"listening on {config['host']}:{config['port']}")


if __name__ == "__main__":
    serve()
