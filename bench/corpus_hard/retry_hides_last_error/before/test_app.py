from app import call_with_retry


def test_succeeds_on_second_attempt():
    results = [ConnectionError("down"), "ok"]

    def func():
        value = results.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    assert call_with_retry(func) == "ok"
