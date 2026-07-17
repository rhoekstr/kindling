//! Cooccurrence: the v2 base layer.
//!
//! Three operations:
//!
//! 1. `build_cooccurrence` — fit-time. Takes a (user, item, weight) triplet
//!    list plus optional timestamps, applies the configured kernel, and
//!    produces a symmetric item-item cooccurrence CSR matrix.
//! 2. `cooccurrence_signal` — recommend-time. Row-sum across owned items
//!    in the cooc matrix, then gather candidate columns. Pure scoring;
//!    no top-K logic.
//! 3. `cooccurrence_retrieve` — recommend-time. Row-sum + exclude-owned
//!    + partial top-K. Returns `(item_idx, score)` ordered descending.
//!
//! The kernel + decay knob come from `LayerPlan` per PRD §"Profile → Plan
//! contract". `pure_count` is the rating-burst-safe choice; `hybrid_temporal`
//! is the default for time-rich datasets.

use std::sync::Mutex;

use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

/// Kernel choice for cooccurrence weighting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kernel {
    /// `pure_count`: each (user, item) interaction contributes 1.0 to
    /// the user's owned set; cooc is `S.T @ S` over binary S. Used on
    /// rating-burst datasets where timestamp deltas are seconds-apart
    /// and a temporal kernel would amplify noise.
    PureCount,
    /// `hybrid_temporal`: weight pairs by `1 + alpha · logistic(dt /
    /// half_life)` where dt is the time difference between two of a
    /// user's items. The `1 +` term preserves the cooc baseline so
    /// distant pairs still register; the logistic term boosts pairs
    /// that co-occurred recently.
    HybridTemporal { alpha: f64, half_life_days: f64 },
}

impl Kernel {
    pub fn from_str(name: &str, alpha: f64, half_life_days: f64) -> PyResult<Self> {
        match name {
            "pure_count" => Ok(Kernel::PureCount),
            "hybrid_temporal" => Ok(Kernel::HybridTemporal { alpha, half_life_days }),
            other => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown kernel: {other:?}; expected 'pure_count' or 'hybrid_temporal'"
            ))),
        }
    }
}

/// Build an item-item cooccurrence CSR matrix from user-item interactions.
///
/// Inputs are parallel arrays of length `n_interactions`:
/// - `user_idx[k]`, `item_idx[k]` — internal indices (must be valid)
/// - `weights[k]` — per-interaction weight (1.0 for binary; rating /
///                  log1p(count) for weighted datasets)
/// - `timestamps[k]` — UNIX seconds (only used when kernel == hybrid_temporal)
///
/// Returns CSR components `(data, indices, indptr)` for an `(n_items,
/// n_items)` symmetric matrix. Self-pairs are excluded.
#[pyfunction]
#[pyo3(signature = (
    user_idx,
    item_idx,
    weights,
    n_users,
    n_items,
    kernel = "pure_count",
    alpha = 1.0,
    half_life_days = 30.0,
    timestamps = None,
))]
#[allow(clippy::too_many_arguments)]
fn build_cooccurrence<'py>(
    py: Python<'py>,
    user_idx: PyReadonlyArray1<'_, i64>,
    item_idx: PyReadonlyArray1<'_, i64>,
    weights: PyReadonlyArray1<'_, f32>,
    n_users: usize,
    n_items: usize,
    kernel: &str,
    alpha: f64,
    half_life_days: f64,
    timestamps: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<(
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
)> {
    let kernel = Kernel::from_str(kernel, alpha, half_life_days)?;
    let user_idx = user_idx.as_slice()?;
    let item_idx = item_idx.as_slice()?;
    let weights = weights.as_slice()?;

    if user_idx.len() != item_idx.len() || user_idx.len() != weights.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "user_idx, item_idx, weights must have equal length",
        ));
    }
    let timestamps = match (kernel, &timestamps) {
        (Kernel::HybridTemporal { .. }, Some(ts)) => Some(ts.as_slice()?),
        (Kernel::HybridTemporal { .. }, None) => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "kernel='hybrid_temporal' requires timestamps",
            ))
        }
        _ => None,
    };

    // Bucket interactions by user. Each bucket stores (item_idx, weight,
    // optional_timestamp). For pure_count we only need (item, weight).
    let mut by_user: Vec<Vec<(usize, f32, f64)>> = vec![Vec::new(); n_users];
    for k in 0..user_idx.len() {
        let u = user_idx[k] as usize;
        let i = item_idx[k] as usize;
        if u >= n_users || i >= n_items {
            continue;
        }
        let w = weights[k];
        let t = timestamps.map_or(0.0, |ts| ts[k]);
        by_user[u].push((i, w, t));
    }

    // Accumulate item pairs into a symmetric CSR. The O(Σ user_len²) pair
    // enumeration runs in parallel over users via a sharded concurrent
    // accumulator (`build_cooc_csr`); the GIL is released for the duration so
    // other Python threads keep running.
    let (data, indices, indptr) =
        py.allow_threads(|| build_cooc_csr(&by_user, n_items, kernel, half_life_days));
    // Return numpy arrays directly (zero-copy move) rather than Vec → Python
    // list. At MPD scale (~10^8+ nnz) the list conversion allocated tens of GB
    // and dominated fit time; this is the memory/thrash fix.
    Ok((
        data.into_pyarray_bound(py),
        indices.into_pyarray_bound(py),
        indptr.into_pyarray_bound(py),
    ))
}

/// Number of accumulator shards. Power of two so the shard index is a mask, not
/// a modulo. Far more shards than worker threads → lock contention is rare.
const COOC_SHARDS: usize = 1024;

/// Route a pair key to its accumulator shard. Multiplicative mix so both indices
/// influence the shard; caller masks to `COOC_SHARDS`.
#[inline]
fn shard_of(lo: u32, hi: u32) -> usize {
    let h =
        (lo as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (hi as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    (h >> 32) as usize & (COOC_SHARDS - 1)
}

/// Build the symmetric cooccurrence CSR from per-user item buckets.
///
/// The pair enumeration is parallelized over users with rayon. Each pair is
/// routed to one of `COOC_SHARDS` lock-guarded maps, so the accumulator uses
/// ~one map's worth of memory total (not one-per-thread, which would OOM at MPD
/// scale) while still scaling across cores.
///
/// Determinism: for `pure_count` with binary weights every pair's value is a sum
/// of `1.0`s — an exact integer in f64 (and in f32 for counts ≤ 2²⁴) regardless
/// of the order threads apply the updates — so the output is **bit-identical to a
/// serial build**. Weighted / `hybrid_temporal` kernels differ only at f32-ULP
/// (float summation is not associative). Row indices are sorted ascending, as
/// before; no downstream consumer depends on the order, but keeping it preserves
/// byte-for-byte equivalence.
fn build_cooc_csr(
    by_user: &[Vec<(usize, f32, f64)>],
    n_items: usize,
    kernel: Kernel,
    half_life_days: f64,
) -> (Vec<f32>, Vec<i32>, Vec<i32>) {
    let shards: Vec<Mutex<FxHashMap<(u32, u32), f64>>> =
        (0..COOC_SHARDS).map(|_| Mutex::new(FxHashMap::default())).collect();
    let half_life_seconds = half_life_days * 86_400.0;

    by_user.par_iter().for_each(|items| {
        for a in 0..items.len() {
            let (ia, wa, ta) = items[a];
            for b in (a + 1)..items.len() {
                let (ib, wb, tb) = items[b];
                if ia == ib {
                    continue;
                }
                let (lo, hi) = if ia < ib { (ia as u32, ib as u32) } else { (ib as u32, ia as u32) };
                let pair_weight = match kernel {
                    Kernel::PureCount => (wa * wb) as f64,
                    Kernel::HybridTemporal { alpha, .. } => {
                        let dt = (ta - tb).abs();
                        let x = -dt / half_life_seconds.max(1.0);
                        let logistic = 1.0 / (1.0 + (-x).exp());
                        (wa * wb) as f64 * (1.0 + alpha * logistic)
                    }
                };
                let mut m = shards[shard_of(lo, hi)].lock().expect("cooc shard poisoned");
                *m.entry((lo, hi)).or_insert(0.0) += pair_weight;
            }
        }
    });

    // Symmetric CSR assembly. Drain shards one at a time so their memory frees as
    // `rows` grows (the peak stays ~single-map, matching the serial build).
    let mut rows: Vec<Vec<(i32, f32)>> = vec![Vec::new(); n_items];
    for shard in shards {
        for ((lo, hi), v) in shard.into_inner().expect("cooc shard poisoned") {
            let value = v as f32;
            rows[lo as usize].push((hi as i32, value));
            rows[hi as usize].push((lo as i32, value));
        }
    }
    let mut indptr = Vec::with_capacity(n_items + 1);
    indptr.push(0i32);
    let mut indices: Vec<i32> = Vec::new();
    let mut data: Vec<f32> = Vec::new();
    for row in rows.iter_mut() {
        row.sort_by_key(|(c, _)| *c);
        for (c, v) in row.iter() {
            indices.push(*c);
            data.push(*v);
        }
        indptr.push(indices.len() as i32);
    }
    (data, indices, indptr)
}

/// Compute `adjacency[owned_indices].sum(axis=0)[candidate_indices]`
/// in one pass over the selected rows.
///
/// Returns a float64 array of length `candidate_indices.len()`.
#[pyfunction]
fn cooccurrence_signal<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f32>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i32>,
    owned_indices: Vec<usize>,
    candidate_indices: Vec<i64>,
) -> Bound<'py, PyArray1<f64>> {
    let data = data.as_slice().expect("data must be contiguous");
    let indices = indices.as_slice().expect("indices must be contiguous");
    let indptr = indptr.as_slice().expect("indptr must be contiguous");

    let n_cols = candidate_indices.len();
    let mut summed = vec![0.0_f64; indptr.len().saturating_sub(1)];
    for &row in &owned_indices {
        if row + 1 >= indptr.len() {
            continue;
        }
        let start = indptr[row] as usize;
        let end = indptr[row + 1] as usize;
        for k in start..end {
            let col = indices[k] as usize;
            summed[col] += data[k] as f64;
        }
    }

    let out = PyArray1::<f64>::zeros_bound(py, [n_cols], false);
    let out_slice = unsafe { out.as_slice_mut().unwrap() };
    for (i, &cid) in candidate_indices.iter().enumerate() {
        if cid >= 0 {
            let idx = cid as usize;
            if idx < summed.len() {
                out_slice[i] = summed[idx];
            }
        }
    }
    out
}

/// Full retriever kernel: row-sum + exclude-owned + partial top-k.
/// Returns two parallel vecs: (item_indices, scores) sorted descending
/// by score, length <= budget, with score > 0 and not in owned_indices
/// (unless `include_owned`).
#[pyfunction]
#[pyo3(signature = (data, indices, indptr, owned_indices, budget, include_owned=false))]
fn cooccurrence_retrieve(
    data: PyReadonlyArray1<'_, f32>,
    indices: PyReadonlyArray1<'_, i32>,
    indptr: PyReadonlyArray1<'_, i32>,
    owned_indices: Vec<usize>,
    budget: usize,
    include_owned: bool,
) -> (Vec<i64>, Vec<f64>) {
    if budget == 0 {
        return (Vec::new(), Vec::new());
    }
    let data = data.as_slice().expect("data contiguous");
    let indices = indices.as_slice().expect("indices contiguous");
    let indptr = indptr.as_slice().expect("indptr contiguous");

    let n_items = indptr.len().saturating_sub(1);
    let mut summed = vec![0.0_f64; n_items];
    for &row in &owned_indices {
        if row + 1 >= indptr.len() {
            continue;
        }
        let start = indptr[row] as usize;
        let end = indptr[row + 1] as usize;
        for k in start..end {
            let col = indices[k] as usize;
            summed[col] += data[k] as f64;
        }
    }
    if !include_owned {
        for &row in &owned_indices {
            if row < summed.len() {
                summed[row] = 0.0;
            }
        }
    }

    let effective_budget = budget.min(n_items);
    let mut positives: Vec<(f64, usize)> = summed
        .iter()
        .enumerate()
        .filter_map(|(idx, &s)| if s > 0.0 { Some((s, idx)) } else { None })
        .collect();
    let take = effective_budget.min(positives.len());
    if take < positives.len() && take > 0 {
        positives.select_nth_unstable_by(take - 1, |a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        positives.truncate(take);
    }
    positives.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    let ids: Vec<i64> = positives.iter().map(|(_, i)| *i as i64).collect();
    let scores: Vec<f64> = positives.into_iter().map(|(s, _)| s).collect();
    (ids, scores)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_cooccurrence, m)?)?;
    m.add_function(wrap_pyfunction!(cooccurrence_signal, m)?)?;
    m.add_function(wrap_pyfunction!(cooccurrence_retrieve, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a tiny graph by hand and verify the cooc matrix has the
    /// expected pattern. Two users:
    ///   user 0 owns items {0, 1, 2}
    ///   user 1 owns items {1, 2, 3}
    /// Pure-count cooc should have:
    ///   row 0: {1: 1, 2: 1}
    ///   row 1: {0: 1, 2: 2, 3: 1}
    ///   row 2: {0: 1, 1: 2, 3: 1}
    ///   row 3: {1: 1, 2: 1}
    #[test]
    fn pure_count_two_users() {
        let user_idx = vec![0i64, 0, 0, 1, 1, 1];
        let item_idx = vec![0i64, 1, 2, 1, 2, 3];
        let weights = vec![1.0f32; 6];

        // Manual call to the inner builder (skip pyo3 wrapping).
        let kernel = Kernel::PureCount;
        let n_users = 2;
        let _n_items = 4;

        let mut by_user: Vec<Vec<(usize, f32, f64)>> = vec![Vec::new(); n_users];
        for k in 0..user_idx.len() {
            by_user[user_idx[k] as usize].push((item_idx[k] as usize, weights[k], 0.0));
        }
        let mut pairs: FxHashMap<(u32, u32), f64> = FxHashMap::default();
        for items in &by_user {
            for a in 0..items.len() {
                for b in (a + 1)..items.len() {
                    let (ia, wa, _) = items[a];
                    let (ib, wb, _) = items[b];
                    let (lo, hi) = if ia < ib { (ia, ib) } else { (ib, ia) };
                    let pw = match kernel {
                        Kernel::PureCount => (wa * wb) as f64,
                        _ => 0.0,
                    };
                    *pairs.entry((lo as u32, hi as u32)).or_insert(0.0) += pw;
                }
            }
        }
        // Verify cells.
        assert_eq!(pairs.get(&(0, 1)), Some(&1.0));
        assert_eq!(pairs.get(&(0, 2)), Some(&1.0));
        assert_eq!(pairs.get(&(1, 2)), Some(&2.0));
        assert_eq!(pairs.get(&(1, 3)), Some(&1.0));
        assert_eq!(pairs.get(&(2, 3)), Some(&1.0));
        assert_eq!(pairs.get(&(0, 3)), None);
    }

    /// Deterministic pseudo-random buckets (small LCG, no rng crate): `n_users`
    /// users each owning a random distinct subset of `n_items` items.
    fn synth_by_user(n_users: usize, n_items: usize, seed: u64) -> Vec<Vec<(usize, f32, f64)>> {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state >> 33
        };
        let mut by_user = vec![Vec::new(); n_users];
        for bucket in by_user.iter_mut() {
            let len = 2 + (next() as usize % 12); // 2..=13 items
            let mut seen = std::collections::HashSet::new();
            for _ in 0..len {
                let it = next() as usize % n_items;
                if seen.insert(it) {
                    let ts = (next() % 1_000_000) as f64;
                    bucket.push((it, 1.0f32, ts));
                }
            }
        }
        by_user
    }

    /// Independent naive reference: dense symmetric accumulation, obviously correct.
    fn dense_reference(
        by_user: &[Vec<(usize, f32, f64)>],
        n_items: usize,
        kernel: Kernel,
        half_life_days: f64,
    ) -> Vec<Vec<f64>> {
        let hl = half_life_days * 86_400.0;
        let mut d = vec![vec![0.0f64; n_items]; n_items];
        for items in by_user {
            for a in 0..items.len() {
                let (ia, wa, ta) = items[a];
                for b in (a + 1)..items.len() {
                    let (ib, wb, tb) = items[b];
                    if ia == ib {
                        continue;
                    }
                    let pw = match kernel {
                        Kernel::PureCount => (wa * wb) as f64,
                        Kernel::HybridTemporal { alpha, .. } => {
                            let dt = (ta - tb).abs();
                            let logistic = 1.0 / (1.0 + (dt / hl.max(1.0)).exp());
                            (wa * wb) as f64 * (1.0 + alpha * logistic)
                        }
                    };
                    d[ia][ib] += pw;
                    d[ib][ia] += pw;
                }
            }
        }
        d
    }

    fn csr_to_dense(data: &[f32], indices: &[i32], indptr: &[i32], n_items: usize) -> Vec<Vec<f32>> {
        let mut d = vec![vec![0.0f32; n_items]; n_items];
        for (i, row) in d.iter_mut().enumerate() {
            for k in (indptr[i] as usize)..(indptr[i + 1] as usize) {
                row[indices[k] as usize] = data[k];
            }
        }
        d
    }

    /// pure_count: integer counts → the parallel sharded build is bit-identical
    /// to the naive dense reference (order-independent). Also locks the CSR
    /// invariants (indptr shape, strictly-ascending sorted rows).
    #[test]
    fn parallel_pure_count_matches_dense_reference_exactly() {
        let (n_users, n_items) = (400usize, 60usize);
        let by_user = synth_by_user(n_users, n_items, 0xC0FFEE);
        let (data, indices, indptr) = build_cooc_csr(&by_user, n_items, Kernel::PureCount, 30.0);

        assert_eq!(indptr.len(), n_items + 1);
        assert_eq!(indptr[0], 0);
        assert_eq!(*indptr.last().unwrap() as usize, indices.len());
        for i in 0..n_items {
            let row = &indices[indptr[i] as usize..indptr[i + 1] as usize];
            assert!(row.windows(2).all(|w| w[0] < w[1]), "row {i} not strictly sorted");
        }

        let got = csr_to_dense(&data, &indices, &indptr, n_items);
        let want = dense_reference(&by_user, n_items, Kernel::PureCount, 30.0);
        for i in 0..n_items {
            for j in 0..n_items {
                assert_eq!(got[i][j] as f64, want[i][j], "cell ({i},{j})");
            }
        }
    }

    /// hybrid_temporal: weighted sums differ only at f32-ULP from the reference
    /// (float addition is not associative under a different summation order).
    #[test]
    fn parallel_hybrid_temporal_matches_dense_reference() {
        let (n_users, n_items) = (300usize, 50usize);
        let by_user = synth_by_user(n_users, n_items, 0xBEEF);
        let kernel = Kernel::HybridTemporal { alpha: 1.0, half_life_days: 30.0 };
        let (data, indices, indptr) = build_cooc_csr(&by_user, n_items, kernel, 30.0);

        let got = csr_to_dense(&data, &indices, &indptr, n_items);
        let want = dense_reference(&by_user, n_items, kernel, 30.0);
        for i in 0..n_items {
            for j in 0..n_items {
                assert!(
                    (got[i][j] as f64 - want[i][j]).abs() < 1e-4,
                    "cell ({i},{j}): {} vs {}",
                    got[i][j],
                    want[i][j]
                );
            }
        }
    }
}
