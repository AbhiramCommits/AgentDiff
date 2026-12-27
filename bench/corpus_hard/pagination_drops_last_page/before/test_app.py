from app import pages


def test_even_pages():
    assert pages([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]
