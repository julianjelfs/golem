from durations import parse_duration


def test_hours():
    assert parse_duration("2h") == 7200


def test_combined():
    assert parse_duration("1h2m3s") == 3723
