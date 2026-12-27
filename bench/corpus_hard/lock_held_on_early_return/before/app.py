import threading

_lock = threading.Lock()


def withdraw(account, amount):
    with _lock:
        if account["balance"] < amount:
            return False
        account["balance"] -= amount
        return True
