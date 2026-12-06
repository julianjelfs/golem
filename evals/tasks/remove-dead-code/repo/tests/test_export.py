from app import download


def test_download():
    assert download([{"b": 2, "a": 1}]) == b"a,b\r\n1,2\r\n"
