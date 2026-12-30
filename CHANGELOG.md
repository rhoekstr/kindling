# Changelog

What changed in each version of `kindling-rec`. Dates are when the version was tagged.

## 1.0.5 (2026-12-29)

- Fixed: `KindlingServer.recommend_batch` recomputed the whole batch once per person, so
  large batches were very slow. The recommendations were right and haven't changed.
- Fixed: the MovieLens download works where the system's certificate list is out of date.
- Fixed: the messages about the `serve` extra name the right package, `kindling-rec`.
- Fixed: `LICENSE` holds the full Apache 2.0 text.
- Added: `examples/`, with complete programs for recommending from orders, comparing with
  best sellers, and saving, loading and serving. The tests run them and the README's code.
- Added: `help()` on `Engine`, `fit` and `recommend` explains the columns, the defaults
  that surprise and what a score means.
- Corrected: published results that claimed too much. Kindling is ahead of the standard
  models on three of four datasets, not all four, and level with item-item kNN on books.
  The repeat-purchase results now say that the other models can't suggest repeats.
- Corrected: the held-out test for repeats is skipped above 20,000 items, which
  REPEAT-GATE.md didn't say.
- Changed: the README starts with your own orders and a check against best sellers, and
  its links work on PyPI.

## 1.0.4 (2026-07-17)

- Faster fits on large catalogs, using far less memory: a fit of 250,000 baskets and 15
  million interactions went from 250 to 35 seconds. The recommendations are identical.

## 1.0.3 (2026-06-28)

- Project links and branding. No code changes. (1.0.2 had the same changes but never
  reached PyPI.)

## 1.0.1 (2026-06-27)

- Fixed: the source package includes the license.

## 1.0.0 (2026-06-27)

- First release on PyPI.
