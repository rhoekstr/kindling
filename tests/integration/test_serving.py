"""KindlingServer — serving artifact round-trip + parity with the engine."""

from __future__ import annotations

import pandas as pd
import pytest

from kindling import Engine
from kindling._native import CORE_AVAILABLE
from kindling.loaders import synthetic
from kindling.serving import KindlingServer

pytestmark = pytest.mark.skipif(not CORE_AVAILABLE, reason="native extension not built")


@pytest.fixture(scope="module")
def fitted():
    s = synthetic.make_ratings(n_entities=120, n_items=80, ratings_per_entity=25, seed=0)
    return Engine(random_state=0).fit(s.train), s


def test_server_recommend_matches_engine(fitted):
    eng, s = fitted
    server = KindlingServer.from_engine(eng)
    ents = list(pd.Index(s.train["entity_id"].unique()))[:25]
    for e in ents:
        got = [r.item_id for r in server.recommend(e, 10)]
        want = [r.item_id for r in eng.recommend(e, 10)]
        assert got == want


def test_server_save_load_roundtrip(fitted, tmp_path):
    eng, s = fitted
    KindlingServer.from_engine(eng).save(tmp_path / "artifact")
    server = KindlingServer.load(tmp_path / "artifact")
    ents = list(pd.Index(s.train["entity_id"].unique()))[:25]
    # batch == per-user, and both match the original engine
    batch = server.recommend_batch(ents, 10)
    for e, recs in zip(ents, batch):
        loaded = [r.item_id for r in server.recommend(e, 10)]
        assert [r.item_id for r in recs] == loaded
        assert loaded == [r.item_id for r in eng.recommend(e, 10)]


def test_server_cold_and_seed_paths(fitted, tmp_path):
    eng, s = fitted
    server = KindlingServer.from_engine(eng)
    # unknown entity -> popularity fallback
    cold = server.recommend("__nobody__", 10)
    assert 0 < len(cold) <= 10
    assert all(r.base_kind == "cold_popularity" for r in cold)
    # anonymous seed-based serving is stateless and personalized
    seeds = list(pd.Index(s.train["item_id"].unique()))[:3]
    recs = server.recommend_for_items(seeds, 10)
    assert 0 < len(recs) <= 10
    # empty seeds -> popularity
    assert all(r.base_kind == "cold_popularity" for r in server.recommend_for_items([], 5))


class _CountingNative:
    """Forwards to the real native engine, counting the batch calls."""

    def __init__(self, native):
        self._native = native
        self.batch_calls = 0

    def recommend_batch(self, *args):
        self.batch_calls += 1
        return self._native.recommend_batch(*args)


def test_server_batch_makes_one_native_call(fitted):
    # The native call answers for everyone at once. Calling it per person gives the
    # same answers but makes a batch quadratic in the number of people.
    eng, s = fitted
    server = KindlingServer.from_engine(eng)
    counting = _CountingNative(server._native)
    server._native = counting
    ents = list(pd.Index(s.train["entity_id"].unique()))[:25]

    batch = server.recommend_batch([ents[0], "__nobody__", *ents[1:]], 10)

    assert counting.batch_calls == 1
    # A person with no history in the middle must not shift anyone else's result.
    assert all(r.base_kind == "cold_popularity" for r in batch[1])
    for e, recs in zip(ents, [batch[0], *batch[2:]]):
        assert [r.item_id for r in recs] == [r.item_id for r in eng.recommend(e, 10)]

    assert all(server.recommend_batch(["__nobody__"], 10))
    assert counting.batch_calls == 1  # nobody to score, so no native call
