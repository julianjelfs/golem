from prices import gross, net_from_gross, tax


def test_round_trip():
    assert gross(100) == 120.0
    assert tax(100) == 20.0
    assert net_from_gross(120) == 100.0
