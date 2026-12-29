"""Check whether Kindling beats a best-seller list on your orders.

You can't tell by looking whether recommendations are good, so measure it: hide
the most recent orders, recommend from the rest, and count how many people went
on to buy something from their list.

Run it:  pip install kindling-rec && python compare_with_best_sellers.py

The orders here are made up, with tastes built in, so the scores say nothing
about yours. Replace `made_up_orders()` with your own table: columns entity_id,
item_id and timestamp, and at least a few hundred people.
"""

import numpy as np
import pandas as pd

from kindling import Engine
from kindling.benchmarks.baselines import PopularityBaseline


def made_up_orders(n_people: int = 600, seed: int = 0) -> pd.DataFrame:
    """Each person buys mostly from one of six departments, over a year."""
    rng = np.random.default_rng(seed)
    popularity = 1 / np.arange(1, 41)  # in each department a few products sell most
    popularity /= popularity.sum()
    rows = []
    for person in range(n_people):
        favourite = rng.integers(6)
        for _ in range(12):
            department = favourite if rng.random() < 0.8 else rng.integers(6)
            product = rng.choice(40, p=popularity)
            day = pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(rng.integers(365)))
            rows.append((f"person-{person}", f"dept{department}-product{product}", day))
    return pd.DataFrame(rows, columns=["entity_id", "item_id", "timestamp"])


def hit_rate(recommended: dict[str, list], bought: dict[str, set]) -> float:
    """Share of people who bought at least one thing on their list."""
    return sum(bool(bought[p] & set(recommended[p])) for p in bought) / len(bought)


orders = made_up_orders()

# Keep each person's first purchase of a product, so both lists are judged only on
# finding something new. PopularityBaseline never repeats what a person has bought.
orders = orders.sort_values("timestamp").drop_duplicates(["entity_id", "item_id"])

# Split by date, not at random: a random split lets the model see the future.
cutoff = orders["timestamp"].quantile(0.8)
past, future = orders[orders["timestamp"] <= cutoff], orders[orders["timestamp"] > cutoff]

# Judge only people with a history to recommend from.
future = future[future["entity_id"].isin(past["entity_id"])]
bought = future.groupby("entity_id")["item_id"].agg(set).to_dict()
people = list(bought)

engine = Engine().fit(past)
batch = engine.recommend_batch(people, n=10)
kindling = {p: [rec.item_id for rec in recs] for p, recs in zip(people, batch)}

best_sellers = PopularityBaseline().fit(past)
popular = {p: best_sellers.recommend(p, n=10) for p in people}

ours, theirs = hit_rate(kindling, bought), hit_rate(popular, bought)
# A rough margin of error for one of these shares. Trust a gap well beyond it.
margin = 2 * (0.25 / len(people)) ** 0.5

print(f"People checked:  {len(people)}")
print(f"Kindling:        {ours:.0%} bought something on their list of 10")
print(f"Best sellers:    {theirs:.0%}")
print(f"Margin of error: about {margin:.0%} on each")
if ours - theirs > margin:
    print("Kindling is ahead.")
else:
    print("No clear win. A best-seller list is simpler, so use that.")
