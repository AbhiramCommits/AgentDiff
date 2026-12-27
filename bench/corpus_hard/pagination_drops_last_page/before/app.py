import math


def page_count(total, size):
    return math.ceil(total / size)


def pages(items, size):
    return [items[i * size : (i + 1) * size] for i in range(page_count(len(items), size))]
