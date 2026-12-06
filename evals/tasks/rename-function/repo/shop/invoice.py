from shop.orders import calc_total


def invoice_line(customer, items):
    return f"{customer}: {calc_total(items):.2f}"
