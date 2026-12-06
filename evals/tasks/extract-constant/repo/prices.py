def gross(net):
    return round(net * (1 + 0.2), 2)


def tax(net):
    return round(net * 0.2, 2)


def net_from_gross(gross_amount):
    return round(gross_amount / (1 + 0.2), 2)
