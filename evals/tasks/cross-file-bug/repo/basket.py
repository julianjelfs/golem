from catalogue import price_of


def total(items):
    return round(sum(price_of(name) * qty for name, qty in items), 2)
