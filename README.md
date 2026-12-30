# kindling

A Python recommender system for orders, clicks, plays and ratings. It learns
from who bought what, with no training loop and no GPU.

[Project page](https://awrylabs.com/kindling.html) · [Documentation](https://github.com/rhoekstr/kindling/blob/master/docs/README.md) · [API reference](https://github.com/rhoekstr/kindling/blob/master/docs/REFERENCE.md) · [Results](https://github.com/rhoekstr/kindling/blob/master/docs/RESULTS.md) · [PyPI](https://pypi.org/project/kindling-rec/)

## Install

```bash
pip install kindling-rec
```

The package is **`kindling-rec`**, and you import it as `kindling`. Plain `kindling`
on PyPI is somebody else's unrelated package.

## From your own orders

One row per product per order. Ids can be text or numbers.

```python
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

# Kindling looks for these three names. Only timestamp is optional.
interactions = orders.rename(
    columns={"customer": "entity_id", "product": "item_id", "ordered_at": "timestamp"}
)

engine = Engine().fit(interactions)

for rec in engine.recommend("eli", n=3):
    print(rec.item_id, round(rec.score, 2))  # filters comes first

# Many people at once, which is much faster than a loop.
batches = engine.recommend_batch(["ana", "ben", "cho"], n=3)

# Somebody who isn't in the orders yet, from what is in their basket.
engine.recommend_for_items(["tea", "honey"], n=3)
```

For your own file, start from `orders = pd.read_csv("orders.csv")`. Add a numeric
`rating` column if you have real ratings.

## Does it beat best sellers?

You can't tell by looking, so measure it. Hide the most recent orders, recommend
from the rest, and count how many people went on to buy something on their list:

```python
from kindling.benchmarks.baselines import PopularityBaseline

# First purchases only, so both lists are judged on finding something new.
data = interactions.assign(timestamp=pd.to_datetime(interactions["timestamp"]))
data = data.sort_values("timestamp").drop_duplicates(["entity_id", "item_id"])

cutoff = data["timestamp"].quantile(0.8)  # split by date, never at random
past, future = data[data["timestamp"] <= cutoff], data[data["timestamp"] > cutoff]
future = future[future["entity_id"].isin(past["entity_id"])]
bought = future.groupby("entity_id")["item_id"].agg(set)

engine_past = Engine().fit(past)
best_sellers = PopularityBaseline().fit(past)

ours = [{r.item_id for r in recs} for recs in engine_past.recommend_batch(bought.index, n=10)]
theirs = [set(best_sellers.recommend(person, n=10)) for person in bought.index]

print("people:      ", len(bought))
print("Kindling:    ", sum(bool(a & b) for a, b in zip(ours, bought)) / len(bought))
print("best sellers:", sum(bool(a & b) for a, b in zip(theirs, bought)) / len(bought))
```

Use a few hundred people or more: the 13 rows above are far too few for the answer to
mean anything. If Kindling isn't clearly ahead, use the best sellers.

## Good to know

- **Things a person already bought can come back.** If at least 5% of your rows are
  repeat purchases, Kindling may recommend buying again. With dates, enough people (50 or
  more) and up to 20,000 products, it first checks on held-out orders that this helps.
  `Engine(repeat_recommend=False)` turns it off.
- **People who aren't in the data** get an empty list from `engine.recommend`. Use
  `recommend_for_items`, which leans on best sellers when it knows only one or two items
  and returns best sellers when it knows none.
- **Scores only rank one list.** They aren't probabilities or predicted ratings, can be
  negative, and don't compare between people.
- **Dates help.** With a `timestamp` column, recent trends count too.

**Use something else** when you have very little data (best sellers win there), when what
matters is the exact next step in a sequence, or when you need a predicted star rating.

Complete programs, run by the tests:
[recommend from orders](https://github.com/rhoekstr/kindling/blob/master/examples/recommend_from_orders.py) ·
[compare with best sellers](https://github.com/rhoekstr/kindling/blob/master/examples/compare_with_best_sellers.py) ·
[save, load and serve](https://github.com/rhoekstr/kindling/blob/master/examples/serve_recommendations.py)

## How it works

One fused base score per (user, item) built from EASE / wilson-cooccurrence plus
auto-gated z-normalized channels (trend, last-item, transitions, user-CF). It is served
end-to-end by the Rust core (`kindling_core`): a single recommend is sub-millisecond on
MovieLens-1M, and batches run in parallel with the GIL released.

**Design goals (learned the hard way — see [`docs/EXPERIMENTS.md`](https://github.com/rhoekstr/kindling/blob/master/docs/EXPERIMENTS.md)):**
1. **A wheel that imports is a wheel that works.** numpy / pandas / scipy
   only; the linear algebra that matters (the EASE inversion) runs on a
   pure-Rust core (`kindling_core`). No PyTorch, no BLAS system deps.
2. **Closed-form shallow models, gated per dataset, beat speculative
   complexity.** Every channel is closed-form or a counting statistic;
   every channel is activated by a measurable property of the data; every
   gate exists because the ungated version measurably hurt somewhere.

## Intelligent activation

Channels turn on by *regime*, not configuration. The base is EASE for
catalogs ≤ 20k items and wilson-normalized cooccurrence above that;
the trend channel needs timestamps; transitions additionally need the
data not to be a rating-burst; user-CF activates only on sparse-history
data; rating-weighting engages only when true ratings are present. Each
decision is made from the data at `fit()` time. See
[`docs/REFERENCE.md`](https://github.com/rhoekstr/kindling/blob/master/docs/REFERENCE.md) §2 for the gate table.

## Where it stands (full-ranking NDCG@10, engine defaults)

> Full results, including where it doesn't win, in [`docs/RESULTS.md`](https://github.com/rhoekstr/kindling/blob/master/docs/RESULTS.md).

| dataset | NDCG@10 | notes |
|---|---:|---|
| movielens-1m | 0.293 | rating-weighted EASE |
| amazon-beauty | 0.033 | + user-CF channel |
| steam (realistic tier) | 0.066 | open-catalog + cold slots |
| amazon-book-chrono | 0.032 | timestamps activate trend/transitions |

Against popularity, item-item kNN and implicit ALS on the same data, Kindling
scores highest on MovieLens-1M, Amazon Beauty and Steam. For books the comparison
uses a different split (`amazon-book-academic`), where it is about level with
item-item kNN and well ahead of ALS. It also leads for people with short histories
on Steam and Amazon Beauty. The full benchmark
record — including the negative results, which are half the value — is in
[`docs/EXPERIMENTS.md`](https://github.com/rhoekstr/kindling/blob/master/docs/EXPERIMENTS.md).

Where people buy the same things again (grocery, retail), Kindling can put those in
the same list as new finds, timed to when each is due: 0.48 NDCG@10 on Dunnhumby,
against about 0.05 for popularity, kNN and ALS, which never suggest something a person
already has. On Steam, where
"repeats" are replays rather than purchases, a held-out test turns repeats off. See
[`docs/REPEAT-GATE.md`](https://github.com/rhoekstr/kindling/blob/master/docs/REPEAT-GATE.md). An opt-in EASE+ (EDLAE) base is
available but off by default ([`docs/EASE-VARIANTS-ASSESSMENT.md`](https://github.com/rhoekstr/kindling/blob/master/docs/EASE-VARIANTS-ASSESSMENT.md)).

### Growth curves

How accuracy grows from cold to hot, against the standard baselines
(`bench/plot_growth_curves.py`):

![growth curves](https://raw.githubusercontent.com/rhoekstr/kindling/master/bench/reports/growth_curves_grid.png)

### Serving performance (native engine, `bench/final_state_perf.py`)

| dataset | fit | single recommend p50 | batch throughput | NDCG@10 |
|---|---:|---:|---:|---:|
| movielens-1m | 4.2 s | 0.17 ms | 15.4k recs/s | 0.2928 |
| amazon-beauty | 13.1 s | 1.21 ms | 3.0k recs/s | 0.0328 |
| steam | 110 s | 5.81 ms | 0.8k recs/s | 0.0659 |

The recommend path is pure Rust with the GIL released for the batch path —
single recommend dropped from ~200 ms (the earlier Python path) to
sub-millisecond, with byte-identical rankings.

Large-catalog **fit** got the same treatment (v1.0.4): the cooccurrence base is
built and returned across the Rust boundary as zero-copy numpy arrays (not
Python lists), and its pair accumulation is rayon-parallel over users — a fit
that previously swap-thrashed a 24 GB box now runs in stable memory, and a
250k-basket / 15M-interaction fit dropped 250 s → 35 s (7.2×), byte-identical.

### Serving

Persist a fit as a self-contained artifact and serve it with no re-fit:

```python
from kindling.serving import KindlingServer
KindlingServer.from_engine(engine).save("artifact/")
# ── in the serving process ──
server = KindlingServer.load("artifact/")
server.recommend("eli", n=10)
```

Load only artifacts you saved yourself: they use pickle, which can run code. Unlike
`engine.recommend`, the server answers an unknown person with best sellers.

A FastAPI example (`kindling.serving_app`) ships behind the optional
`serve` extra: `pip install 'kindling-rec[serve]'`.

## Working on Kindling

```bash
pip install -e ".[dev]"            # from source; needs a Rust toolchain
pip install -e ".[dev,bench]"      # + benchmark harness
```

The rules, checks and layout are in
[CONTRIBUTING.md](https://github.com/rhoekstr/kindling/blob/master/CONTRIBUTING.md).
What changed in each version is in the [changelog](https://github.com/rhoekstr/kindling/blob/master/CHANGELOG.md).

```
src/kindling/      library source (engine, serving, Rust bindings, loaders)
native/kindling_core/  Rust core (EASE, cooccurrence, channel blend, recommend)
bench/             regression gate (bench/verify.py) + frozen reports + plots
docs/              RESULTS.md (what it brings) · REFERENCE.md (architecture) ·
                   EXPERIMENTS.md (record) · LESSONS.md (what the build taught)
examples/          complete programs, run by the tests
tests/             unit, property, integration
```

## License

Apache 2.0.

---

**kindling** is an [Awry Labs](https://awrylabs.com) project — independent software, a little off on purpose.

Also from Awry Labs: **[Gravel](https://awrylabs.com/gravel.html)** — a C++/Python network-fragility library for measuring and stress-testing graph resilience. ([GitHub](https://github.com/rhoekstr/gravel))
