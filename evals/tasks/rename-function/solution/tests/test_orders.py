from shop.invoice import invoice_line
from shop.orders import order_total


def test_total():
    assert order_total([(2.5, 2), (1.0, 3)]) == 8.0


def test_discount():
    assert order_total([(10.0, 1)], discount=0.1) == 9.0


def test_invoice():
    assert invoice_line("Ada", [(3.0, 1)]) == "Ada: 3.00"
