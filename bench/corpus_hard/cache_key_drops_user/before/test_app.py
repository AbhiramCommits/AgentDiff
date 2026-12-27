from app import load_report


def test_second_call_is_cached():
    calls = []

    def fetch(user_id, month):
        calls.append((user_id, month))
        return "report"

    assert load_report(fetch, 1, "2026-01") == "report"
    assert load_report(fetch, 1, "2026-01") == "report"
    assert len(calls) == 1
