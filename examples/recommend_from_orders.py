"""Recommend products to each customer from a table of orders.

Run it:  pip install kindling-rec && python recommend_from_orders.py

To use your own file, replace the table with pd.read_csv("orders.csv") and
change the names on the left of `rename` to match your columns.
"""

import pandas as pd

from kindling import Engine

orders = pd.DataFrame(
    [
        ("ana", "coffee", "2026-01-03"),
        ("ana", "filters", "2026-01-03"),
        ("ana", "mug", "2026-02-10"),
        ("ben", "coffee", "2026-01-05"),
        ("ben", "filters", "2026-01-20"),
        ("ben", "grinder", "2026-02-02"),
        ("cho", "tea", "2026-01-07"),
        ("cho", "teapot", "2026-01-07"),
        ("cho", "honey", "2026-02-14"),
        ("dee", "tea", "2026-01-11"),
        ("dee", "honey", "2026-01-30"),
        ("eli", "coffee", "2026-02-01"),
        ("eli", "mug", "2026-02-20"),
    ],
    columns=["customer", "product", "ordered_at"],
)

# One row per product per order. Ids can be text or numbers.
interactions = orders.rename(
    columns={"customer": "entity_id", "product": "item_id", "ordered_at": "timestamp"}
)

engine = Engine().fit(interactions)

# One customer. A higher score is a better match, but only within one list.
print("For eli:")
for rec in engine.recommend("eli", n=3):
    print(f"  {rec.item_id}  {rec.score:.2f}")

# Every customer at once, which is much faster than a loop.
customers = list(interactions["entity_id"].unique())
print("For everyone:")
for customer, recs in zip(customers, engine.recommend_batch(customers, n=2)):
    print(f"  {customer}: {', '.join(str(rec.item_id) for rec in recs)}")

# Somebody who isn't in the orders yet, from what is in their basket.
print("For a new customer with a teapot:")
print("  " + ", ".join(str(r.item_id) for r in engine.recommend_for_items(["teapot"], n=2)))
