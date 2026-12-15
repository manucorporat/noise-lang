//! Small pure-numeric helpers shared across the interpretive paths.
//!
//! These used to be copy-pasted in several modules (findings F4/F5). Collecting them here gives
//! each ONE home so the four interpreters can't silently drift:
//!
//! - [`fold_binop`] — the scalar `BinOp` kernel used by the bytecode VM (`bytecode::apply_bin`),
//!   the signal-tree folder (`signal::scalar_binop`), the `eval` constant-fold, and the
//!   graph-simplifier (`simplify::binary`). The WASM and WGSL emitters legitimately stay separate:
//!   they *emit* code, they don't compute, so their kernels live with their backends.
//! - [`floored_mod`] — floored modulo (the `%` operator), which was hand-spelled in several of the
//!   above.
//! - [`trim_float`] — the float-dust-trimming display shared by `value::format_num` and
//!   `flint::fmt_n` (they differ only in decimal places).
//! - [`quantile_sorted`] — the type-7 empirical quantile shared by `introspect` and the `Q` builtin.
//! - [`power_sums`] / [`power_sums_skip_nan`] — `Σx`, `Σx²` over a lane column, the kernels behind
//!   every moments fold (`reduce`'s reducers, `sampler::grid_moments`). Written with Rust's
//!   **algebraic** float operators so the compiler picks the accumulator layout.

use crate::ast::BinOp;

/// Floored modulo `a − b·floor(a/b)` (PLAN-COMPLEX §8): the result takes the **sign of `b`**, so
/// `x % n ∈ [0, n)` for `n > 0` — what modular/clock arithmetic wants (unlike Rust's `%`, which
/// truncates toward zero). IEEE edge cases follow `floor`: `x % 0` is `NaN` (no panic).
#[inline]
pub fn floored_mod(a: f64, b: f64) -> f64 {
    a - b * (a / b).floor()
}

/// The scalar binary kernel: apply `op` to two `f64`s, returning the numeric result. Comparisons
/// and logical ops yield `0.0`/`1.0` indicator values (the columnar representation of bools). This
/// is the single definition every interpretive path shares (finding F4), so `%`'s floored formula,
/// `^`'s `powf`, and the `!= 0.0` boolean convention are spelled exactly once.
#[inline]
pub fn fold_binop(op: BinOp, a: f64, b: f64) -> f64 {
    match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => a / b,
        BinOp::Mod => floored_mod(a, b),
        BinOp::Pow => a.powf(b),
        BinOp::Lt => (a < b) as i32 as f64,
        BinOp::Gt => (a > b) as i32 as f64,
        BinOp::Le => (a <= b) as i32 as f64,
        BinOp::Ge => (a >= b) as i32 as f64,
        BinOp::Eq => (a == b) as i32 as f64,
        BinOp::Ne => (a != b) as i32 as f64,
        // Logical ops over 0/1 indicator columns.
        BinOp::And => ((a != 0.0) && (b != 0.0)) as i32 as f64,
        BinOp::Or => ((a != 0.0) || (b != 0.0)) as i32 as f64,
    }
}

/// Floored modulo in f32 — [`floored_mod`]'s lane twin (PLAN-PREGPU Track B).
#[inline]
pub fn floored_mod_f32(a: f32, b: f32) -> f32 {
    a - b * (a / b).floor()
}

/// The scalar binary kernel over **lane values** (f32, PLAN-PREGPU Track B) — [`fold_binop`]'s
/// twin, and the single definition the columnar VM shares with both emitters.
///
/// `Pow` is the one op that is *not* a plain f32 operation: it computes in f64 and rounds
/// (`powf` has no correctly-rounded f32 form we can pin across backends). That is the shared
/// contract — the interpreter and the wasm module's `Math.pow` import do exactly the same
/// promote/call/demote — so all backends agree bit-for-bit. The same shape covers `atan`,
/// `round` and `exp` in [`crate::bytecode::apply_un`].
#[inline]
pub fn fold_binop_f32(op: BinOp, a: f32, b: f32) -> f32 {
    match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => a / b,
        BinOp::Mod => floored_mod_f32(a, b),
        BinOp::Pow => ((a as f64).powf(b as f64)) as f32,
        BinOp::Lt => (a < b) as i32 as f32,
        BinOp::Gt => (a > b) as i32 as f32,
        BinOp::Le => (a <= b) as i32 as f32,
        BinOp::Ge => (a >= b) as i32 as f32,
        BinOp::Eq => (a == b) as i32 as f32,
        BinOp::Ne => (a != b) as i32 as f32,
        BinOp::And => ((a != 0.0) && (b != 0.0)) as i32 as f32,
        BinOp::Or => ((a != 0.0) || (b != 0.0)) as i32 as f32,
    }
}

/// `(Σx, Σx²)` of a lane column, widened to f64 on the way in (Track B: narrow lanes, wide sums).
///
/// This is the naive `sum += x` loop on purpose. The ops are **algebraic** (`algebraic_add` /
/// `algebraic_mul`, stable since Rust 1.98): they tell LLVM it may treat the floats as real numbers
/// — reassociate the sum, fuse `x·x + acc` — which is exactly the licence the loop vectorizer needs
/// to split one serial dependency chain into as many parallel accumulators as the target's vector
/// units can feed. Strict IEEE `+` forbids that (float addition is not associative), which is why
/// this used to be eight hand-unrolled accumulator lanes. Measured on an M4 Pro over a 1024-lane
/// column (`bench_reduce_absorb`): naive strict 2.0 G elem/s, the hand-unrolled lanes 6.5 G, this
/// loop 11 G — and the compiler, not a `REDUCE_LANES` constant, now picks the lane count.
///
/// **What reassociation costs here: nothing we rely on.**
/// - *Accuracy.* More accumulators means *smaller* partial sums, i.e. the same kind of error
///   reduction pairwise summation buys; the widening to f64 leaves 29 bits of headroom over the
///   f32 lanes. `x·x` of a widened f32 is exact in f64 (48 ≤ 53 bits), so fusing it is a no-op
///   numerically. For 0/1 indicator and small-integer columns (`P(...)`, dice) every partial sum
///   is an exact integer, so the result is bit-identical under *any* association.
/// - *NaN/inf.* Algebraic ops set LLVM's `reassoc`/`contract`/`arcp`/`nsz` flags but not
///   `nnan`/`ninf`, so they do not assume finite inputs: a NaN lane still poisons the sum, in any
///   order, which is the documented [`crate::reduce::MomentsMode::All`] behaviour (and is tested
///   below — the docs only promise "some valid floating-point value").
/// - *Determinism.* The result is no longer specified by the source. Formally the std docs call
///   algebraic operations *non-deterministic*: two invocations with the same inputs may give
///   different results within one program run (in practice: each inlined copy of the code is
///   optimized on its own, and may be vectorized differently). The engine's guarantees are
///   *within one build* — bit-identical across thread counts, and staged == single run — and both
///   only need "same column in, same sums out". So the kernel is `#[inline(never)]`: ONE
///   machine-code copy, hence one association, for every caller. That is an engineering argument
///   about what the compiler emits, not a language guarantee; the bit-identity tests in `reduce`
///   are what actually hold it. What is given up outright is bit-equality of the low bits of
///   `Σx²` *across* targets, compiler versions and debug/release builds — which no test or
///   contract pinned (reported estimates are rounded to their standard error).
///
/// **Where the licence buys nothing: wasm32 without `simd128`.** "The compiler picks the lane
/// count" assumes there are vector units to fill. On the baseline wasm target there are none,
/// and LLVM does not interleave a *scalar* reduction on its own — so the naive algebraic loop
/// compiles to the same single serial chain as the strict one (1.9 G elem/s in V8) and is 0.47×
/// the hand-unrolled lanes (4.1 G), which spell eight independent scalar chains out. That target
/// therefore keeps [`power_sums_lanes8`]; with `+simd128` the two are equal (3.4 G) and the
/// algebraic loop is used.
#[inline(never)]
pub fn power_sums(col: &[f32]) -> (f64, f64) {
    #[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
    {
        power_sums_lanes8(col)
    }
    #[cfg(not(all(target_arch = "wasm32", not(target_feature = "simd128"))))]
    {
        let (mut sum, mut sum_sq) = (0.0f64, 0.0f64);
        for &x in col {
            let x = x as f64;
            sum = sum.algebraic_add(x);
            sum_sq = sum_sq.algebraic_add(x.algebraic_mul(x));
        }
        (sum, sum_sq)
    }
}

/// [`power_sums`] with **strict** IEEE ops over eight hand-unrolled accumulator lanes (element
/// `i` always lands in lane `i % 8`, lanes folded in order) — the pre-Rust-1.98 kernel. Still the
/// right one where the compiler has no vector units to spend an algebraic licence on (see
/// [`power_sums`]); elsewhere it is the baseline `bench_reduce_absorb` measures against.
#[cfg_attr(
    not(all(target_arch = "wasm32", not(target_feature = "simd128"))),
    allow(dead_code)
)]
#[inline]
pub fn power_sums_lanes8(col: &[f32]) -> (f64, f64) {
    const LANES: usize = 8;
    let (mut lane_sum, mut lane_sq) = ([0.0f64; LANES], [0.0f64; LANES]);
    let (chunks, remainder) = col.as_chunks::<LANES>();
    for c in chunks {
        for k in 0..LANES {
            let x = c[k] as f64;
            lane_sum[k] += x;
            lane_sq[k] += x * x;
        }
    }
    let (mut sum, mut sum_sq) = (0.0f64, 0.0f64);
    for &x in remainder {
        let x = x as f64;
        sum += x;
        sum_sq += x * x;
    }
    for k in 0..LANES {
        sum += lane_sum[k];
        sum_sq += lane_sq[k];
    }
    (sum, sum_sq)
}

/// `(count, Σx, Σx²)` over the **non-NaN** lanes of a column — [`power_sums`] for the conditioning
/// sentinel (`select(C, x, NaN)` roots; see [`crate::reduce::CondMomentsReducer`]).
///
/// The NaN test is a *select*, not a branch: a skipped lane contributes `0.0` to both sums and `0`
/// to the count. That alone removes the mispredictions (a 50/50 condition used to cost ~3 ns/lane
/// in flushes); making the sums algebraic then lets the now branch-free loop vectorize. The
/// `is_nan` test itself runs on the strict lane value — it is a comparison, not an algebraic op,
/// so the compiler cannot assume it away. Same determinism note as [`power_sums`].
#[inline(never)]
pub fn power_sums_skip_nan(col: &[f32]) -> (u64, f64, f64) {
    let (mut count, mut sum, mut sum_sq) = (0u64, 0.0f64, 0.0f64);
    for &x in col {
        let keep = !x.is_nan();
        let v = if keep { x as f64 } else { 0.0 };
        count += keep as u64;
        sum = sum.algebraic_add(v);
        sum_sq = sum_sq.algebraic_add(v.algebraic_mul(v));
    }
    (count, sum, sum_sq)
}

/// `Σ aᵢ·bᵢ` of two lane columns, widened to f64 — the cross-moment behind a correlation matrix
/// ([`crate::sampler::corr_matrix`]). [`power_sums`]' sibling, and the same argument applies: the
/// naive loop with algebraic ops, so the compiler may split the one serial chain of adds across
/// vector accumulators. The product of two widened f32s is exact in f64 (24 + 24 ≤ 53 bits), so
/// fusing it into the add changes nothing; only the order of the additions is relaxed.
/// `#[inline(never)]` for the same reason as [`power_sums`] (one copy, one association), and the
/// same wasm32-without-`simd128` fallback to hand-unrolled strict lanes.
#[inline(never)]
pub fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
    {
        const LANES: usize = 8;
        let n = a.len().min(b.len());
        let (ca, ra) = a[..n].as_chunks::<LANES>();
        let (cb, rb) = b[..n].as_chunks::<LANES>();
        let mut lanes = [0.0f64; LANES];
        for (x, y) in ca.iter().zip(cb) {
            for k in 0..LANES {
                lanes[k] += x[k] as f64 * y[k] as f64;
            }
        }
        let mut dot = 0.0f64;
        for (&x, &y) in ra.iter().zip(rb) {
            dot += x as f64 * y as f64;
        }
        for lane in lanes {
            dot += lane;
        }
        dot
    }
    #[cfg(not(all(target_arch = "wasm32", not(target_feature = "simd128"))))]
    {
        let mut dot = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            dot = dot.algebraic_add((x as f64).algebraic_mul(y as f64));
        }
        dot
    }
}

/// Format a finite `f64` without floating-point dust: print to `places` decimals, then trim
/// trailing zeros (and a lone `.`), so `1.0000000000000002` prints `1` and `0.0871` stays `0.0871`.
/// `0.0`/`-0.0` collapse to `"0"`; non-finite values (`inf`/`nan`) print via their default `Display`.
/// The shared core of `value::format_num` (12 places, full precision) and `flint::fmt_n` (4 places,
/// compact chart labels) — finding F5.
pub fn trim_float(x: f64, places: usize) -> String {
    if x == 0.0 {
        return "0".to_string(); // also collapses -0
    }
    if !x.is_finite() {
        return format!("{x}");
    }
    let s = format!("{x:.places$}");
    let t = s.trim_end_matches('0').trim_end_matches('.');
    if t.is_empty() || t == "-0" {
        "0".to_string()
    } else {
        t.to_string()
    }
}

/// Linear-interpolated empirical quantile of a **sorted, non-empty** sample (the type-7 rule,
/// numpy's default): position `q*(len-1)`, blended between its floor/ceil order statistics. Shared
/// by [`crate::introspect`] and the `Q` builtin (finding F5).
pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

/// Standard error of the sample `q`-quantile of a **sorted, non-empty** sample, density-free: the
/// rank of the true quantile among `n` draws is Binomial(n, q), sd `sqrt(n·q·(1−q))`, so the
/// half-width between the order statistics one rank-sd either side of the center is a ±1σ band for
/// the quantile — no density estimate needed. Degenerate cases collapse to 0 ("exact"): `q` at the
/// ends (the min/max draw is exactly itself) and plateaus of a discrete sample.
pub fn quantile_se_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n < 2 {
        return 0.0;
    }
    let rank_sd = (n as f64 * q * (1.0 - q)).sqrt();
    let center = q * (n - 1) as f64;
    let lo = (center - rank_sd).floor().max(0.0) as usize;
    let hi = ((center + rank_sd).ceil() as usize).min(n - 1);
    (sorted[hi] - sorted[lo]) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_binop_matches_hand_kernels() {
        // Floored mod takes the sign of b (PLAN-COMPLEX §8).
        assert_eq!(fold_binop(BinOp::Mod, 7.0, 3.0), 1.0);
        assert_eq!(fold_binop(BinOp::Mod, -1.0, 3.0), 2.0);
        assert_eq!(fold_binop(BinOp::Mod, 7.0, -3.0), -2.0);
        assert_eq!(fold_binop(BinOp::Mod, 5.5, 2.0), 1.5);
        assert!(fold_binop(BinOp::Mod, 1.0, 0.0).is_nan());
        // Comparisons and logicals are 0/1.
        assert_eq!(fold_binop(BinOp::Lt, 1.0, 2.0), 1.0);
        assert_eq!(fold_binop(BinOp::Ge, 1.0, 2.0), 0.0);
        assert_eq!(fold_binop(BinOp::And, 1.0, 0.0), 0.0);
        assert_eq!(fold_binop(BinOp::Or, 0.0, 3.0), 1.0);
        assert_eq!(fold_binop(BinOp::Pow, 2.0, 10.0), 1024.0);
    }

    #[test]
    fn trim_float_places() {
        assert_eq!(trim_float(1.000_000_000_000_2, 12), "1");
        assert_eq!(trim_float(0.0871, 4), "0.0871");
        assert_eq!(trim_float(0.0, 4), "0");
        assert_eq!(trim_float(-0.0, 12), "0");
        assert_eq!(trim_float(f64::NAN, 4), "NaN");
    }

    /// Reference: strict, in-order f64 accumulation (what the source of `power_sums` *says*).
    fn strict_sums(col: &[f32]) -> (f64, f64) {
        col.iter().fold((0.0, 0.0), |(s, q), &x| {
            let x = x as f64;
            (s + x, q + x * x)
        })
    }

    /// A deterministic pseudo-random column in `[0, scale)`.
    fn column(n: usize, scale: f32) -> Vec<f32> {
        let mut z = 0x1234_5678u64;
        (0..n)
            .map(|_| {
                z = z.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((z >> 40) as f32) * (1.0 / (1u32 << 24) as f32) * scale
            })
            .collect()
    }

    /// Integer-valued columns (indicators, dice) sum **exactly** in f64, so the algebraic kernel
    /// must agree with strict in-order accumulation bit for bit, whatever association the
    /// compiler picked — at every length, including the vector-remainder tails.
    #[test]
    fn power_sums_are_exact_on_integer_columns() {
        for n in [0usize, 1, 7, 8, 9, 63, 1000, 1024, 1027] {
            let col: Vec<f32> = column(n, 6.0).iter().map(|x| x.floor() + 1.0).collect();
            let (s, q) = power_sums(&col);
            let (rs, rq) = strict_sums(&col);
            assert_eq!(s.to_bits(), rs.to_bits(), "sum, n={n}");
            assert_eq!(q.to_bits(), rq.to_bits(), "sum_sq, n={n}");
        }
    }

    /// On a general column the reassociated sums may differ from in-order accumulation, but only
    /// in the last bits: a relative error bound far below anything a Monte-Carlo estimate reports.
    /// Holds for both kernels (the algebraic loop and the strict hand-unrolled lanes).
    #[test]
    fn power_sums_track_in_order_accumulation() {
        let col = column(1024, 12.0);
        let (rs, rq) = strict_sums(&col);
        for (s, q) in [power_sums(&col), power_sums_lanes8(&col)] {
            assert!(((s - rs) / rs).abs() < 1e-13, "sum {s} vs {rs}");
            assert!(((q - rq) / rq).abs() < 1e-13, "sum_sq {q} vs {rq}");
        }
    }

    /// The same column always gives the same bits (one machine-code copy, `#[inline(never)]`) —
    /// the property the thread-count-invariance and staged-fold guarantees rest on.
    /// `dot_f64` is the in-order dot product up to reassociation (last bits only), exact on
    /// integer columns, and `dot(a, a)` is the same quantity `power_sums` calls Σx².
    #[test]
    fn dot_tracks_the_in_order_dot_product() {
        let (a, b) = (column(1024, 12.0), column(1000, 3.0));
        let strict: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
        let d = dot_f64(&a, &b);
        assert!(((d - strict) / strict).abs() < 1e-13, "dot {d} vs {strict}");
        let (_, sq) = power_sums(&a);
        let aa = dot_f64(&a, &a);
        assert!(((aa - sq) / sq).abs() < 1e-13, "dot(a,a) {aa} vs Σx² {sq}");
        let dice: Vec<f32> = (0..1024).map(|i| (i % 6 + 1) as f32).collect();
        let faces: Vec<f32> = (0..1024).map(|i| (i % 4) as f32).collect();
        let exact: f64 = dice.iter().zip(&faces).map(|(&x, &y)| (x * y) as f64).sum();
        assert_eq!(dot_f64(&dice, &faces), exact);
        assert_eq!(
            dot_f64(&a, &b).to_bits(),
            d.to_bits(),
            "same build, same bits"
        );
    }

    #[test]
    fn power_sums_are_reproducible_within_a_build() {
        let col = column(1024, 12.0);
        let a = power_sums(&col);
        let b = power_sums(std::hint::black_box(&col));
        assert_eq!(
            (a.0.to_bits(), a.1.to_bits()),
            (b.0.to_bits(), b.1.to_bits())
        );
    }

    /// Algebraic ops don't assume finite inputs: a NaN or infinite lane still poisons the fold.
    #[test]
    fn power_sums_propagate_non_finite_lanes() {
        for at in [0usize, 5, 500, 1023] {
            let mut col = column(1024, 12.0);
            col[at] = f32::NAN;
            let (s, q) = power_sums(&col);
            assert!(
                s.is_nan() && q.is_nan(),
                "NaN at {at} must poison both sums"
            );
            col[at] = f32::INFINITY;
            let (s, q) = power_sums(&col);
            assert!(s == f64::INFINITY && q == f64::INFINITY, "inf at {at}");
        }
        // +inf and -inf in one column: NaN in any summation order.
        let mut col = column(64, 1.0);
        (col[3], col[40]) = (f32::INFINITY, f32::NEG_INFINITY);
        assert!(power_sums(&col).0.is_nan());
    }

    /// The NaN-skipping kernel counts and folds exactly the non-NaN lanes.
    #[test]
    fn power_sums_skip_nan_counts_only_real_lanes() {
        for n in [0usize, 1, 9, 1000, 1024] {
            // Integer-valued, every third lane NaN → exact reference.
            let col: Vec<f32> = column(n, 6.0)
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    if i % 3 == 0 {
                        f32::NAN
                    } else {
                        x.floor() + 1.0
                    }
                })
                .collect();
            let kept: Vec<f32> = col.iter().copied().filter(|x| !x.is_nan()).collect();
            let (c, s, q) = power_sums_skip_nan(&col);
            let (rs, rq) = strict_sums(&kept);
            assert_eq!(c, kept.len() as u64, "count, n={n}");
            assert_eq!(s.to_bits(), rs.to_bits(), "sum, n={n}");
            assert_eq!(q.to_bits(), rq.to_bits(), "sum_sq, n={n}");
        }
        // All-NaN column (a condition that never held): zero count, zero sums — never NaN.
        assert_eq!(power_sums_skip_nan(&[f32::NAN; 100]), (0, 0.0, 0.0));
    }

    #[test]
    fn quantile_type7() {
        let xs = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(quantile_sorted(&xs, 0.0), 1.0);
        assert_eq!(quantile_sorted(&xs, 1.0), 5.0);
        assert_eq!(quantile_sorted(&xs, 0.5), 3.0);
        assert_eq!(quantile_sorted(&[42.0], 0.9), 42.0);
    }
}
