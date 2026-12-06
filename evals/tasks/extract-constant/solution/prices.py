VAT_RATE = 0.2

def gross(net):
    return round(net * (1 + VAT_RATE), 2)


def tax(net):
    return round(net * VAT_RATE, 2)


def net_from_gross(gross_amount):
    return round(gross_amount / (1 + VAT_RATE), 2)
