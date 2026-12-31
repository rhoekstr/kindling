# Results — what kindling brings

kindling is a self-configuring, closed-form recommender (no training loop, no GPU)
with a Rust core that serves in **sub-millisecond** time. It earns its keep in two
distinct regimes: finding something new, and suggesting what to buy again.

## 1. Discovery — grows with the data

On standard "predict the held-out future, exclude already-seen" benchmarks,
kindling scores highest against popularity, item-item kNN and implicit ALS on
MovieLens-1M, Amazon Beauty and Steam. Its scores on the reference datasets:

| dataset | NDCG@10 | base |
|---|---:|---|
| movielens-1m | 0.2928 | rating-weighted EASE |
| amazon-beauty | 0.0336 | EASE + user-CF |
| steam | 0.0659 | wilson-cooc + cold slots |
| amazon-book-chrono | 0.0318 | wilson-cooc + trend/transitions |

The books comparison with other models
uses the academic split, where kindling and item-item kNN are about level: 0.0431 to
0.0397 on 600 people, 0.0382 to 0.0408 on 1,000. Both are well ahead of ALS (0.018).
On Amazon Beauty, tuned variants of plain EASE edge ahead of the defaults (0.034 to
0.032). Source: `bench/reports/warming_*`.

The design thesis is visible in the growth curves
([`bench/reports/growth_curves_grid.png`](../bench/reports/growth_curves_grid.png)):
at the very coldest data, plain popularity is competitive, and kindling *leans on
that prior*, then pulls away as signal accumulates — the channels turn themselves
on only when the data warrants. It wins the cold-*user* buckets (few interactions,
mature catalog) outright on cold-heavy catalogs.

## 2. Repeat regimes

On grocery/retail/check-in logs,
the most valuable recommendation is the thing the user is about to *re-buy* —
which the standard eval hides. With reorders credited and the
repeat module on by default:

| dataset | **kindling** | cooc | popularity | ALS | item-kNN | kindling vs best of these four |
|---|---:|---:|---:|---:|---:|---:|
| dunnhumby | **0.478** | 0.034 | 0.036 | 0.052 | 0.046 | **9×** |
| instacart | **0.372** | 0.017 | 0.023 | 0.015 | — | **16×** |
| gowalla | **0.173** | 0.010 | 0.004 | 0.013 | — | **13×** |
| tafeng | **0.140** | 0.049 | 0.083 | 0.013 | 0.068 | **1.7×** |
| retailrocket | **0.092** | 0.013 | 0.003 | 0.007 | — | **7×** |
| hm | **0.020** | 0.013 | 0.005 | 0.010 | 0.013 | **1.6×** |

**These scores count re-buying.** kindling suggests things the person already has as well
as new ones. The other four suggest only new ones, which is part of the gap. kindling puts
three things in one list: what the person re-buys, timing (hold back what they just bought,
bring up what is due), and new items.

### Deciding when to turn on

kindling's **held-out repeat gate** tests the module on a split built like the
benchmark's own (chronological, global) and keeps it only if it strictly helps. It
declines **steam**, where the "repeats" are re-logged game sessions and recommending
them lowers accuracy, even though steam has a higher duplicate rate than tafeng.
The test runs on data with timestamps and up to `ease_max_items` (20,000) items.
Elsewhere the repeat rate alone decides, as it does for the six datasets above. See [REPEAT-GATE.md](REPEAT-GATE.md).

## 3. Speed — closed-form fit, microsecond serving

- **Serving:** sub-millisecond single recommend (native Rust, GIL-released batch),
  e.g. ml1m 0.17 ms p50; persists to a self-contained artifact for re-fit-free
  serving (`KindlingServer` + a FastAPI example).
- **Fit:** one closed-form pass — no epochs, no learning rate. The slowest of the
  *classical* baselines, but vastly faster than a trained GCN: on ml1m, full fit
  is **9 s vs LightGCN's 1,860 s (~200×)** — and kindling is *more accurate* there
  (0.309 vs 0.276). LightGCN only leads on the cold/sparse end, at 100–200× the
  fit cost.

## 4. Where other models match or lead

- **Large catalogs without timestamps:** about level with item-item kNN on Amazon
  Books (academic split), and with kNN and ALS on Yelp2018.
- **Very small datasets:** popularity wins, and kindling leans on it there by design.
- **EASE+ (EDLAE):** a denoising base variant that beats plain EASE on 3 datasets
  and trails it on steam. It ships as an option (`ease_denoise`). See
  [EASE-VARIANTS-ASSESSMENT.md](EASE-VARIANTS-ASSESSMENT.md).

The full experiment record — including the many negative results, which are half
the value — is in [EXPERIMENTS.md](EXPERIMENTS.md) and [LESSONS.md](LESSONS.md).
