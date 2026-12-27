_cache = {}


def load_report(fetch, user_id, month):
    key = (user_id, month)
    if key not in _cache:
        _cache[key] = fetch(user_id, month)
    return _cache[key]
