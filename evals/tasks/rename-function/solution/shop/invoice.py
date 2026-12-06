from shop.orders import order_total


def invoice_line(customer, items):
    return f"{customer}: {order_total(items):.2f}"
