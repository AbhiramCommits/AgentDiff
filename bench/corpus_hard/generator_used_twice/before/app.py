def summarize(orders):
    paid = [o["amount"] for o in orders if o["paid"]]
    total = sum(paid)
    largest = max(paid, default=0)
    return {"total": total, "largest": largest}
