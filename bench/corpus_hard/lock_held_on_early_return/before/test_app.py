from app import withdraw


def test_withdraw():
    account = {"balance": 10}
    assert withdraw(account, 4) is True
    assert account["balance"] == 6


def test_too_much():
    assert withdraw({"balance": 1}, 5) is False
