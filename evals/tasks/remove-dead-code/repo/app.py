from export import to_csv


def download(rows):
    return to_csv(rows).encode()
