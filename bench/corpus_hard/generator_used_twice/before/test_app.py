from app import summarize


def test_total():
    orders = [{"amount": 5, "paid": True}, {"amount": 9, "paid": False}]
    assert summarize(orders)["total"] == 5


def test_no_orders():
    assert summarize([]) == {"total": 0, "largest": 0}
