from basket import total


def test_total():
    assert total([("apple", 3), ("fig", 1)]) == 2.4
