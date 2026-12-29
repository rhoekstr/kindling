"""Fit once, save to disk, and answer requests without fitting again.

Run it:  pip install kindling-rec && python serve_recommendations.py

For an HTTP version, install 'kindling-rec[serve]' and see kindling.serving_app.
Load only files you saved yourself: they use pickle, which can run code.
"""

import tempfile

import pandas as pd

from kindling import Engine
from kindling.serving import KindlingServer

orders = pd.DataFrame(
    [
        ("ana", "coffee"),
        ("ana", "filters"),
        ("ana", "mug"),
        ("ben", "coffee"),
        ("ben", "filters"),
        ("ben", "grinder"),
        ("cho", "tea"),
        ("cho", "teapot"),
        ("cho", "honey"),
        ("dee", "tea"),
        ("dee", "honey"),
        ("eli", "coffee"),
        ("eli", "mug"),
    ],
    columns=["entity_id", "item_id"],
)

with tempfile.TemporaryDirectory() as folder:
    # Where you fit, for example in a nightly job.
    KindlingServer.from_engine(Engine().fit(orders)).save(folder)

    # Where you answer requests.
    server = KindlingServer.load(folder)

    print("Known customer:", [rec.item_id for rec in server.recommend("eli", n=2)])
    print("New visitor's basket:", [r.item_id for r in server.recommend_for_items(["tea"], n=2)])

    # Someone unknown gets best sellers here. Engine.recommend gives them an empty list.
    print("Unknown customer:", [rec.item_id for rec in server.recommend("zoe", n=2)])

    everyone = ["ana", "ben", "cho", "dee", "eli"]
    for customer, recs in zip(everyone, server.recommend_batch(everyone, n=2)):
        print(f"{customer}:", [rec.item_id for rec in recs])
