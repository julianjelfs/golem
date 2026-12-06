def order_total(items, discount=0.0):
    """Sum of price * quantity, less a fractional discount."""
    subtotal = sum(price * qty for price, qty in items)
    return round(subtotal * (1 - discount), 2)
