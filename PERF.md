# Why Noise is fast

Noise is a Monte-Carlo language: almost every interesting program ends in "evaluate this
expression over a few million random draws" (`P(...)`, `E(...)`, `Var(...)`, `Q(...)`, a histogram).
The whole performance story is about making that one loop cheap — on native hardware *and* in the
browser — without ever sacrificing correctness or determinism.

This document explains what we built, why it's fast, and how it stacks up against hand-written
native Rust. All numbers were measured on an **Apple M4 Pro (10 performance + 4 efficiency cores),
rustc 1.96, release builds, Node 22 / V8 for the WASM figures**. They're a single machine and a
single run — read them as *ratios and orders of magnitude*, not benchmark-suite gospel. Reproduce
commands are at the end.

---

## TL;DR

- **The simplest possible program is already maximally optimized.** A one-line `P(...)` is
  automatically constant-folded, CSE'd, fused into a single machine-code kernel, given a latency-hidden
  multi-stream RNG, reduced with a vectorized power-sum pass, and **fanned out across every core** — no
  flags, no annotations, no rewrite. You'd have to hand-write a fused, SIMD-aware, multi-threaded
  Monte-Carlo kernel to match it, at which point you've reimplemented the backend.
- That one-liner sustains **~5.8 billion samples/sec** on a 14-core M4 Pro (`pi` Monte Carlo,
  generate + reduce, all cores) — and it scales **~9.6×** from one core to all of them.
- The hot loop never walks an AST. Random variables compile to a **graph IR** lowered several ways: a
  **columnar batch interpreter** (portable default + correctness oracle and the fallback floor), a
  **native WebGPU backend** (dispatches the fused kernel across GPU lanes — the native performance
  path), and a **WASM emitter** (the same fused kernel, for the browser).
- **vs native Rust:** per core, the generated kernel is within **~1.15× of hand-written,
  LLVM-compiled Rust** (~87% of "as fast as you could write it by hand"). But because Noise
  parallelizes the one-liner automatically and the typical hand-written kernel is single-threaded, the
  Noise program *beats* hand-written single-threaded Rust — and trounces the naive `rand`-crate loop a
  developer actually writes.
- **In the browser**, the emitted WASM kernel runs the *same* fused loop at **~0.5–0.75× of native
  codegen speed** in V8 — hundreds of millions of samples/sec from a sandbox, client-side.
- A profitability gate guarantees codegen is only used where it wins; otherwise the interpreter runs.
  **The backend choice only ever changes speed, never results**, and results are bit-identical across
  thread counts.

## The point: you write trivial code and get an expert kernel

The thing to internalize is *what you didn't have to do*. Write `X ~ unif(-1,1); Y ~ unif(-1,1); 4 *
P(X^2 + Y^2 < 1)` and the engine, with zero tuning, gives you:

| You'd otherwise hand-write… | Noise does it automatically |
|---|---|
| a fused kernel keeping intermediates in registers | graph → one machine-code/WASM loop |
| an inlined, fast, seedable PRNG | xoshiro256++ inlined into the kernel |
| latency hiding for the RNG dependency chain | 4 interleaved independent streams |
| a vectorized moment accumulator | power-sum reduction, vectorized by the compiler |
| a work-stealing thread pool + a deterministic merge | automatic, bit-identical across core counts |
| a SIMD-friendly data layout | columnar batches |

The honest framing of "slower than Rust" is narrow: it means **one Noise-generated core is ~13%
behind one core of hand-tuned, already-fused LLVM Rust**. But nobody writes that Rust for a one-off
estimate — they write a single-threaded loop with the `rand` crate. The Noise one-liner runs fused
*and* on all 14 cores, so in practice it is several times faster than the Rust a person actually
writes, and competitive with the Rust an expert spends an afternoon on.

---

## The problem

Interpreting an AST once per draw is pointer-chasing death: for `X^2 + Y^2 < 1` you'd re-walk the
tree, re-dispatch on every node, and re-box intermediate values a million times. The entire design
exists to avoid that.

## The architecture: one IR, several backends

`~` and the distribution constructors build an **`RvGraph`** — an append-only DAG of nodes (`Src`,
`ConstNum`, `Unary`, `Binary`, `Select`) with structural sharing (so `X + X` is *one* draw of `X`,
not two). That graph is the single portable representation. Everything downstream is a *lowering* of
it — not a re-interpretation, code generation:

| Backend | Target | Where it runs | Role |
|---|---|---|---|
| Columnar interpreter | flat bytecode over column registers | everywhere | default, correctness oracle, and fallback floor |
| WebGPU (`gpu` feature) | WGSL compute shader | native (via wgpu) | fused kernel across GPU lanes — native performance path |
| WASM emitter (`wasm_emit`) | WebAssembly bytes | browser (via JS host) | fused kernel, portable |

A shared module (`kernel.rs`) holds the one copy of *what the graph means* — the cost model, the
multi-stream policy, the RNG seeding layout — so the code generators are thin "how to spell it on
this target" layers (`f64.mul` vs WGSL's `*`; the same inlined RNG step either way) and can never
drift apart.

The default forcing path is `compile_root`: simplify the graph once, then pick the lowering for the
target (`wasm32` → WASM host; otherwise → interpreter). On native, the WebGPU backend hooks a level up
in `reduce` and takes the forcing when its cost gate accepts; every codegen path falls back to the
interpreter for anything it can't profitably emit.

> **History:** the native performance backend used to be a **Cranelift JIT** (the `jit` feature),
> which fused each expression into one native kernel. It has since been retired in favour of the
> WebGPU backend; the JIT benchmark numbers quoted later in this document are kept as *historical*
> measurements of that retired backend, and the "vs hand-written Rust" comparison it enabled.

---

## Why it's fast — the techniques, each with its measured win

### 1. Columnar batch evaluation (the interpreter baseline)

The graph compiles to flat bytecode over a register file of **columns** (`BATCH = 1024` lanes each).
The whole batch runs through one instruction before moving to the next, so the inner loop is a tight,
cache-friendly, auto-vectorizing pass over contiguous `f64`s — one `match` dispatch per *1024* draws
instead of per draw. This is already fast and is the floor everything else builds on.

### 2. Graph simplification (free, once per compile)

Before any backend, `simplify` constant-folds, applies finite-safe identities (`x+0`, `x*1`, `x^0`,
double `-`/`!`, …), and hash-conses common subexpressions (CSE) into a smaller DAG. Fewer nodes →
fewer hot-loop ops and (for the interpreter) fewer materialized columns. Node-count reduction scales
with redundancy: ~0% for `dice`, ~10% for a clean polynomial (a repeated `X*X`), up to ~67% for an
identity-laden expression. Risky identities (`x*0`, `x/x`) are deliberately *excluded* — they're
wrong for a non-finite lane a user could construct.

### 3. Kernel fusion (the codegen win)

The interpreter materializes every intermediate column to memory. The code generators don't: they
emit **one loop that draws its sources, computes the entire expression keeping intermediates in
registers, and stores only the root**. On arithmetic-dense graphs that eliminates almost all the
memory traffic — which is exactly where fusion pulls away (see `poly_deep` below).

### 4. Inlined PRNG *and transcendentals*

xoshiro256++ / SplitMix64 is **inlined directly into the generated code** — no per-lane call back
into Rust. The kernel's `next_u64` is a handful of shifts/xors/rotates with zero call overhead, on
native and in WASM alike (WASM even has a native `i64.rotl`).

The same logic applies to `ln`/`sin`/`cos` — the hot path of `normal` (Box–Muller is `ln`+`cos`),
`exp`/`geometric` (`ln`), and the signal trig. Those were `extern "C"` calls to libm; the code
generators emit them as **straight-line polynomial approximations** (`crate::approx`: an atanh series for
`ln`, fdlibm minimax kernels with Cody–Waite range reduction for `sin`/`cos`, all bit-for-bit
documented and ~1e-9 vs libm — far tighter than Monte-Carlo noise, so the draws stay
distribution-identical to the interpreter oracle). Dropping the call roughly **doubles** a
transcendental-bound kernel:

| `normal_poly` kernel (single thread, M samples/s) | s1 | s2 | s4 |
|---|---:|---:|---:|
| libm call | 53 | 52 | 50 |
| inlined polynomial | **105** | 106 | 107 |

The call *was* the bottleneck. The **WASM emitter inlines the same polynomials** (`crate::approx` is
the shared reference; the wasm kernel spells them in `f64.*`/`i64.*` with `i64.reinterpret_f64` for
the bit-surgery and `f64.nearest` for the range reduction), so the win reaches the browser too — and
there it's worth even more, since the call it replaces was a per-draw crossing of the JS boundary, not
just a libcall.

### 5. Multi-stream RNG (latency hiding — the non-obvious one)

xoshiro is a *serial dependency chain*: each `next_u64` waits on the previous one mutating the state,
and because the state threads through every loop iteration, the **whole loop is one chain**. On
RNG-bound graphs that latency — not the arithmetic — is the ceiling. So the kernel runs **4
independent xoshiro streams**, emitting 4 samples per iteration; the out-of-order core overlaps the
independent chains. This is the *scalar* form of SIMD, and it's the trick that actually won where a
hand-rolled `f64x2` NEON kernel lost.

Single-thread fused kernel, M samples/sec, by stream count:

| case | 1 stream | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| pi_indicator | 517 | 690 | **720** | 554 |
| dice_sum | 506 | 777 | **891** | 645 |
| poly_deep | 853 | 907 | **921** | 706 |
| normal_poly | 105 | 106 | **107** | 103 |

Multi-stream buys ~1.4× (pi) to ~1.75× (dice) on RNG-bound graphs; `poly_deep` is already
arithmetic-bound (one draw, deep math) so it barely moves. `normal_poly` is **flat** — and this is the
subtle part: even with `ln`/`cos` now inlined (no calls to serialize the lanes), the long polynomial
makes it *arithmetic-throughput*-bound, not RNG-*latency*-bound. The execution units are already
saturated, so extra streams just multiply the work with nothing to overlap. The stream count is
therefore **graph-aware**: multi-stream only for latency-bound graphs (pure `uniform`/`uniform_int` +
arithmetic); everything with a transcendental draw, ufunc, or call stays single-stream. 4 is the
sweet spot before register pressure bites (note the regression at 8).

### 6. Power-sum reduction (the hidden bottleneck)

Computing moments over the samples was secretly the slowest stage — a streaming Welford update has a
per-element divide that ran *slower than generation*. We rewrote it as raw power sums (count, Σx,
Σx²) across 8 unrolled lane accumulators, which removes the divide and auto-vectorizes: **~9.5× on
the reduction step**, turning it from the ceiling into a rounding error. Without this, none of the
codegen wins above would be visible end-to-end.

Since Rust 1.98 the eight hand-unrolled lanes are gone (except on wasm32 without SIMD): the fold
is the naive `sum += x` loop written with the **algebraic float operators**, which license the
compiler to reassociate the sum and pick the accumulator layout itself — another 1.6–1.8× on the
fold (see "Algebraic float operators" below).

### 7. Profitability gate (never lose)

A graph still dominated by a *real* per-draw call is faster on the interpreter's vectorized column
fill than as a fused kernel. So a cost model (`fusible > libcalls`) decides emit-vs-interpret per
graph; `Poisson` (a variable-length per-lane loop) always stays interpreted. The result: codegen is
used only where it wins, and correctness is never at stake.

The gate is **one cost function, parameterized by whether the backend inlines transcendentals** —
both backends now do (technique 4), so both pass `inline_trans = true` and `normal`/`exp`/trig graphs
are fusible on each. `atan`/`round`/non-integer `pow` remain real calls on both and still count
against codegen. (The parameter earns its keep as the honest seam: if a backend ever *couldn't*
inline a transcendental, it would pass `false` and the gate would correctly leave those graphs to the
interpreter rather than emit a per-draw call.)

### 8. Deterministic multicore (free, automatic)

Sampling fans out across cores with a work-stealing chunk loop, and the per-chunk accumulators merge
as an **exactly-associative monoid in chunk-index order** — so results are **bit-identical regardless
of thread count** (and reproducible across runs from a seed). Speed scales with cores; the answer
doesn't change. This is the part that makes a one-liner beat hand-written code: you get the whole
machine for free, deterministically, without writing a single line of concurrency.

End-to-end `moments(pi)` (generate + reduce), 1 thread vs all 14 cores, M samples/sec:

| backend | 1 thread | 14 threads | scaling |
|---|---:|---:|---:|
| interpreter | 151 | **1662** | 11.0× |
| JIT (retired, historical) | 605 | **5824** | 9.6× |

(Measured at a high sample count so per-call thread-spawn is negligible. At the default `P()` budget
of 1e6 samples the work is too small to amortize spawning 14 threads, so scaling there is modest — the
parallel win shows up on the high-precision queries that actually need it.)

---

## The 2026-12 CPU pass: the interpreter's loops, measured again

A measurement pass over the interpreter found that two statements above were not true of the code. Fixing them is the
largest CPU win since the fused kernels, and **changes no result**: every program prints the same
estimate *and the same standard error, bit for bit* (checked on the table below; the cross-backend
conformance suites pass unmodified).

**1. The VM's lane loops now actually vectorize.** Technique 1 describes "one `match` dispatch per
1024 draws". The code said `for k in 0..BATCH { regs[dst][k] = apply_bin(op, regs[a][k],
regs[b][k]) }`, and the compiler could not deliver that: `regs[dst]` may alias an operand, so it
reloaded both column pointers, re-checked both bounds and re-dispatched through a jump table **on
every lane** — scalar code, ~0.7 ns per lane per instruction (26 instructions per lane for one
`fadd`). The elementwise instructions now run per-op kernels over plain slices
(`bytecode::{un,bin,select}_column`), each a monomorphic loop LLVM vectorizes (12 instructions
per 16 lanes), writing a **spare column that is then swapped with `dst`** — a pointer swap, since
registers are boxed columns. (The first cut wrote a zeroed stack scratch and copied it into
`dst`: a 4 KiB `bzero` plus a 4 KiB `memcpy` per instruction, found in the disassembly and worth
another 1.5× on `poly_deep`.) `sin`/`cos` take a two-pass column (polynomial on every lane,
then a cold library fallback for the rare out-of-range ones) — a single guarded loop gets
if-converted into a libm call on *every* lane.

**2. Box–Muller was misprediction-bound, not latency-bound.** The quadrant fix-up of the inline
`sin`/`cos` compiled to a branch tree on a uniformly random quadrant, which no predictor can
learn. Two things put it there, and either fix alone removes it: `ln_f32` was recursive (its
subnormal path), hence never inlined, and with an opaque call in the loop LLVM kept the fix-up
as branches; and the fix-up was written as `if`s. `ln_f32` is now non-recursive and the
quadrant an explicit bit-blend (`approx::quadrant_f32`), which also lets the VM's `sin`/`cos`
column vectorize: `fill_normal` **126 → 350 M draws/s**. (A benchmark that re-fills the *same*
short column cannot see any of this: the predictor memorizes the quadrant sequence — up to ~16k
lanes on an M4 — and the mispredictions vanish. Measure fills over fresh lanes.)

**3. Conditional moments no longer branch per lane.** `P(A | C)` folds a NaN-sentinel column; the
skip is now a select that adds `+0.0` (an IEEE no-op, so the sums are the same bits). A 50/50
condition used to cost ~3 ns/lane in pipeline flushes.

Also: `rand::rotation`'s Gram–Schmidt borrows rows as slices instead of indexing `m[r*d + c]`
(no bounds checks, vectorized projection update; same ops in the same order).

End to end, whole programs through `noise_core::run`, all 14 cores, M4 Pro, rustc 1.98.1, best of
7 (ms):

| program | before | after | |
|---|---:|---:|---:|
| `4 * P(X*X + Y*Y < 1)`, 2²⁷ draws | 59.6 | 25.5 | **2.34×** |
| `E(A + B)` two dice, 2²⁷ | 54.2 | 45.9 | **1.18×** |
| `poly_deep`, 2²⁷ | 204.1 | 31.3 | **6.52×** |
| `poly_wide`, 2²⁶ | 114.5 | 44.4 | **2.58×** |
| `P(A \| C)`, 50% condition, 2²⁷ | 123.3 | 31.9 | **3.87×** |
| `E(X \| C)`, 10% condition, 2²⁷ | 57.3 | 30.6 | **1.87×** |
| `E(D \| D > 3)` die, 2²⁷ | 117.4 | 33.1 | **3.55×** |
| `E(Z \| Z > 1)` normal, 2²⁶ | 67.6 | 26.2 | **2.58×** |
| `E(X + Y)` two normals, 2²⁶ | 95.0 | 42.4 | **2.24×** |
| `normal_poly`, 2²⁶ | 145.2 | 30.2 | **4.81×** |
| `E(sin(X) * cos(X))`, 2²⁶ | 110.7 | 14.9 | **7.43×** |
| `P(X > 1)` exponential, 2²⁷ | 52.6 | 43.1 | **1.22×** |
| `rotation(8)`, 2²² | 368.3 | 180.8 | **2.04×** |
| `rotation(20)`, 2²⁰ | 672.0 | 418.8 | **1.60×** |
| `rotation(64)`, 2¹⁷ | 15908 | 11486 | **1.38×** |
| `corr` of 64 uniforms, 10⁵ | 104.2 | 105.6 | 0.99× |
| `corr` of 64 normals, 10⁵ | 147.4 | 121.0 | **1.22×** |
| TurboQuant D_mse (b=4), 2²⁰ | 932.7 | 470.5 | **1.98×** |
| TurboQuant D_prod (b=4), 2²⁰ | 1311 | 613.3 | **2.14×** |

## Algebraic float operators (Rust 1.98): where a reduction was the bottleneck

Rust 1.98 stabilized the **algebraic float operators** (`f32::algebraic_add` & co.): per-operation
permission for the compiler to treat floats as real numbers — reassociate, fuse a multiply into an
add, turn a division into a reciprocal multiply — without `-ffast-math`'s NaN/inf assumptions
(LLVM `reassoc contract arcp nsz`; *not* `nnan`/`ninf`).

They help exactly one shape: a **reduction**. IEEE addition is not associative, so a strict
`sum += x` loop is one serial dependency chain the compiler may not reorder — it can neither
split it across vector accumulators nor fuse into it. An elementwise op has no order to relax,
which is why the pass above owed them nothing. The engine has three reductions:

- the **moments fold** (`num::power_sums`): the naive loop with algebraic ops replaces eight
  hand-unrolled strict lanes and beats them **1.6–1.8×** (6.5 → 11 G elem/s; 5.5× the naive
  strict loop). The compiler picks 16 lanes per accumulator and fuses `x·x` into the add.
- the **conditional fold** (`num::power_sums_skip_nan`): the select-based loop of the previous
  pass, now vectorized — another **2×** (1.8 → 3.6 G elem/s) at any condition rate.
- **dot products**: `rand::rotation`'s Gram–Schmidt (`bytecode::gram_schmidt_rows`, NEON `fmla`
  over four f32 lanes) and the correlation matrix's cross-moments (`num::dot_f64`: 2.1 → 10.6
  G elem/s; `sampler::corr_matrix` was restructured from `k²` scalar updates per lane to one dot
  product per pair per batch so that it *is* a reduction).

What it costs: the low bits of `Σx²` are no longer pinned across targets, compiler versions and
debug/release builds (no test or contract pinned them; reported estimates are rounded to their
standard error). Within one build results stay bit-identical across thread counts and staged vs
single runs, because each algebraic kernel is `#[inline(never)]` — one machine-code copy, one
association. Indicator and integer columns (`P(...)`, dice) sum exactly under any association,
so those programs print bit-identical results before and after.

One target where the licence buys nothing: **wasm32 without `simd128`** (how the browser build
ships). With no vector units to fill, LLVM leaves the algebraic sum as the same single serial
chain as the strict one — 0.47× the hand-unrolled lanes in V8 — so that target keeps the manual
lanes (`num::power_sums_lanes8`, and the same fallback inside `dot_f64`).

End to end (same setup as above; "before" is the previous section's "after"):

| program | before | after | |
|---|---:|---:|---:|
| `4 * P(X*X + Y*Y < 1)`, 2²⁷ draws | 25.5 | 23.6 | 1.08× |
| `E(A + B)` two dice, 2²⁷ | 45.9 | 44.2 | 1.04× |
| `poly_deep`, 2²⁷ | 31.3 | 27.6 | **1.13×** |
| `poly_wide`, 2²⁶ | 44.4 | 43.8 | 1.01× |
| `P(A \| C)`, 50% condition, 2²⁷ | 31.9 | 28.0 | **1.14×** |
| `E(X \| C)`, 10% condition, 2²⁷ | 30.6 | 27.0 | **1.13×** |
| `E(D \| D > 3)` die, 2²⁷ | 33.1 | 28.7 | **1.15×** |
| `E(Z \| Z > 1)` normal, 2²⁶ | 26.2 | 24.0 | 1.09× |
| `E(X + Y)` two normals, 2²⁶ | 42.4 | 41.5 | 1.02× |
| `normal_poly`, 2²⁶ | 30.2 | 29.1 | 1.04× |
| `E(sin(X) * cos(X))`, 2²⁶ | 14.9 | 13.8 | 1.08× |
| `P(X > 1)` exponential, 2²⁷ | 43.1 | 41.3 | 1.04× |
| `rotation(8)`, 2²² | 180.8 | 159.2 | **1.14×** |
| `rotation(20)`, 2²⁰ | 418.8 | 318.7 | **1.31×** |
| `rotation(64)`, 2¹⁷ | 11486 | 4987 | **2.30×** |
| `corr` of 64 uniforms, 10⁵ | 105.6 | 24.1 | **4.38×** |
| `corr` of 64 normals, 10⁵ | 121.0 | 39.4 | **3.07×** |
| TurboQuant D_mse (b=4), 2²⁰ | 470.5 | 373.4 | **1.26×** |
| TurboQuant D_prod (b=4), 2²⁰ | 613.3 | 513.3 | **1.19×** |

Most programs barely move: once the fold costs ~0.1 ns per sample, generating the sample is 5–10×
that. The operators pay where the reduction *is* the program — conditional queries, `rotation(d)`
(growing with `d`, as the O(d³) orthogonalization takes over), and `corr` of a vector.

### Lenient RNG fills (native only)

The `normal` and `exponential` fills are polynomial chains (`ln`, `sin`/`cos`) — elementwise, so
nothing to reorder, but full of `a·x + b` steps an FMA would halve and a `/ rate` a reciprocal
would replace. Native builds now draw them in algebraic ("lenient") arithmetic
(`rng::FillArith`): `fill_normal` **344 → 459 M draws/s**, `fill_exp` **375 → 573**. `rand::rotation`'s
Gaussian seed draws the same way.

This is the one change in the pass that moves a draw. The **reference** draw stream stays the
strict op-for-op sequence the emitters transcribe; a native draw equals it to within a few f32
ULPs (3% of `normal(0,1)` draws, 5% of `exponential`, ~40% of `normal(2,3)` differ in their last
bit) — seven orders of magnitude under Monte-Carlo error, and the same kind of gap the GPU
backend has always had. Three things keep that honest:

- **wasm32 draws the reference.** wasm has no FMA, so strict costs nothing there — and the
  browser is the only place an emitted kernel and the interpreter hand a run over to each other
  (`wasm_host`'s fallback). In the browser the two stay bit-identical.
- **The bit-parity tests still test bits.** They run the interpreter on the reference stream
  (`rng::with_reference_fills`); a new test bounds lenient-vs-reference lane by lane.
- **Not everything may be lenient.** The Cody–Waite range reduction `(x − k·hi) − k·lo` is a
  compensated subtraction; reassociated to `x − k·(hi + lo)` it loses exactly the bits it
  exists to keep, so it is strict in every arithmetic (`approx::sin_cos_in`). Integer-valued
  draws (`geometric`) and every lane *operation* (`log(X)`, `sin(X)`) stay strict too.

| program | before | after | |
|---|---:|---:|---:|
| `4 * P(X*X + Y*Y < 1)`, 2²⁷ draws | 23.6 | 23.5 | 1.00× |
| `E(Z \| Z > 1)` normal, 2²⁶ | 24.0 | 18.3 | **1.31×** |
| `E(X + Y)` two normals, 2²⁶ | 41.5 | 29.6 | **1.40×** |
| `normal_poly`, 2²⁶ | 29.1 | 22.5 | **1.29×** |
| `P(X > 1)` exponential, 2²⁷ | 41.3 | 26.3 | **1.57×** |
| `rotation(8)`, 2²² | 159.2 | 118.3 | **1.35×** |
| `rotation(20)`, 2²⁰ | 318.7 | 255.4 | **1.25×** |
| `rotation(64)`, 2¹⁷ | 4987 | 4231 | **1.18×** |
| `corr` of 64 normals, 10⁵ | 39.4 | 33.4 | **1.18×** |
| TurboQuant D_mse (b=4), 2²⁰ | 373.4 | 308.1 | **1.21×** |
| TurboQuant D_prod (b=4), 2²⁰ | 513.3 | 408.5 | **1.26×** |

---

## End-to-end: interpreter vs the retired JIT (native, historical)

Full `P()`-style workload: 1,000,000 samples + moments reduction, multicore, median M samples/sec.
These figures were measured against the now-retired Cranelift JIT; they still illustrate *which graph
shapes* codegen wins on (the same shapes the WebGPU backend now targets), which is why they're kept.

| case | interpreter | JIT (retired) | speedup | notes |
|---|---:|---:|---:|---|
| pi_indicator | 167 | **1226** | 7.3× | RNG + arithmetic, fully fusible |
| poly_deep | 184 | **1061** | 5.8× | deep math, fusion kills column traffic |
| poly_wide | 188 | **483** | 2.6× | many draws, register-pressure-bound |
| normal_poly | 144 | **303** | 2.1× | normal feeding a deep chain — fusion beats the `ln`/`cos` |
| dice_sum | 1404 | 1494 | 1.06× | already RNG-bound; interpreter's column fill is excellent |
| normal_sum | 245 | 245 | — | transcendental-bound → gate keeps the interpreter |
| exp_tail | 656 | 656 | — | one `ln` + compare → gate keeps the interpreter |

The big wins are on exactly the graphs where fusion removes memory traffic; where the interpreter is
already optimal (RNG-bound `dice_sum`) or codegen wouldn't help (transcendental `normal_sum`,
`exp_tail`), the gate transparently leaves you on the interpreter, so there's no regression.

(This table isolates the *fusion* win at the 1e6 default budget, where multicore is spawn-limited —
so these are roughly the all-cores-but-overhead-bound figures. On the high-precision queries that run
many more samples, the multicore scaling above kicks in on top, which is how `pi` reaches ~5.8 G/s.)

---

## The other end of the spectrum: a 20,000-node fused kernel (TurboQuant)

`pi` is a tiny kernel. The opposite extreme is `examples/turboquant.noise`, which reproduces a
linear-algebra quantization paper by Monte Carlo: **every sample builds a fresh random orthonormal
rotation of a d=20 vector** (modified Gram–Schmidt over d² = 400 Gaussian draws), quantizes the
rotated coordinates, and rotates back.

This is where Noise's matrix story matters. `@`, `matvec`, `rotation`, `transpose` carry **no GEMM
loop** — they expand element-by-element into the same scalar `RvGraph`. So the entire d×d linear
algebra of one sample collapses into a single straight-line fused kernel:

| estimator | fused kernel | interpreter | JIT (retired) | speedup | estimate (paper) |
|---|---:|---:|---:|---:|---|
| D_mse  b=4 (rotate · quantize · rotate back) | 20,391 nodes | 0.12 | **0.63** | 5.3× | 0.0087 (0.009) |
| D_prod b=4 (MSE stage + 1-bit QJL residual) | 21,983 nodes | 0.12 | **0.31** | 2.6× | 0.0023 (0.0024) |

(The codegen column above is the retired JIT; the WebGPU backend now carries this workload on native.)

Two things to read here. First, the estimates land on the paper's table — the kernel is correct, not
just fast. Second, **a ~20,000-node kernel still fuses, compiles, and runs across all cores with zero
special-casing**: CSE collapses the shared Gram–Schmidt sub-expressions, the profitability gate emits
it, and the multicore reducer parallelizes it — the same pipeline as the two-node `pi` kernel.

The flip side is the honest caveat on the matmul question: because there is no loop, the kernel size
grows with the matrix (here O(d²)–O(d³) nodes for d=20). At small d this is *ideal* — everything lives
in registers, no cache traffic, no loop overhead, and you sample across cores for free. It is **not** a
cache-blocked GEMM and would not be the right tool for large dense matrix multiply, where data reuse
and tiling — an inner loop the straight-line kernel deliberately doesn't have — are the whole game.
Noise optimizes the *Monte-Carlo* axis (millions of independent samples of a fixed expression), not the
*linear-algebra* axis (reuse within one large matrix product).

Run it: `cargo test -p noise-core --features gpu --release -- --ignored --nocapture bench_turboquant`

---

## How the codegen compared to hand-written native Rust (historical, retired JIT)

This section measured the **retired Cranelift JIT**, kept because it establishes the codegen-quality
ceiling the project reached on native CPU. The honest ceiling: race the Cranelift kernel against a
hand-written, LLVM-compiled Rust loop computing the *identical* graph (same inlined xoshiro, same
arithmetic, both filling a column so the comparison is pure codegen quality):

```
fused poly_deep kernel, single thread, M samples/sec:
  cranelift (Noise JIT)  910      llvm (hand-written Rust)  1047      llvm/jit  1.15×
```

**Cranelift produces code within ~15% of hand-written Rust** — and you got there by typing
`X*X*X*X*X + 2*X*X*X*X - ...` instead of writing a SIMD-aware Monte-Carlo kernel by hand. The ~1.15×
gap is structural: Cranelift is a lightweight, fast-compiling, WASM-clean backend, not LLVM with its
heavyweight optimizer. For a teaching language that compiles kernels at runtime, that's the right
trade — which is why we did **not** pursue an LLVM JIT.

But "within 15% of Rust" understates the practical picture, because that race is **one core vs one
core**, against Rust that is *already fused and SIMD-aware*. Two things flip it in Noise's favour for
real code:

- **The comparison Rust isn't the Rust people write.** The hand-written baseline above is an expert
  kernel: manually inlined xoshiro, hand-unrolled polynomial, column-filling for cache behaviour. The
  Rust a developer reaches for is a `for` loop with the `rand` crate that allocates and boxes — far
  slower. Noise emits the expert version from one line.
- **Noise uses every core; the hand-written kernel above is single-threaded.** Folding in the measured
  9.6× multicore scaling, a one-line Noise `P()` runs at ~0.87 × 9.6 ≈ **~8× a hand-written
  single-threaded Rust kernel** — and to beat *that* you'd have to add a deterministic work-stealing
  reducer to your Rust too. At that point you've rebuilt Noise's backend by hand.

So: per-core, Noise is a hair behind hand-tuned Rust. Per *program you'd actually write*, the trivial
Noise version wins — that's the whole point of pushing the optimization into the language.

---

## WASM vs non-WASM (the browser story)

A WASM sandbox can't emit or run native machine code or reach the GPU, so the native performance
backend is native-only. The browser's equivalent is the **WASM emitter**: it walks the same graph and emits a WebAssembly module
(`kernel(out, n, state)` over its own linear memory, same multi-stream interleave, the same inlined
xoshiro/Box–Muller draws spelled in `f64.*`/`i64.*` — including the inlined `ln`/`sin`/`cos`
polynomials, so a `normal` kernel makes **no host calls at all**). A tiny JS host
`WebAssembly.instantiate`s it and drives it; only `atan`/`round`/`pow` are still imported from the
host (`Math.*`). Emitted kernels stay small — a single-stream `normal` kernel is ~940 bytes, well
under the 4 KB main-thread sync-compile limit.

The emitted kernel, timed in V8 (the browser's engine), single thread:

| case | WASM in V8 | native codegen (retired JIT) | WASM / native |
|---|---:|---:|---:|
| dice_sum | 587 | 890 | 0.66× |
| pi_indicator | 531 | 718 | 0.74× |
| poly_deep | 446 | 919 | 0.49× |

So the browser runs the *same fused, multi-stream kernel* at roughly **half to three-quarters of
the (then-JIT) native codegen speed** — hundreds of millions of samples/sec, entirely client-side,
from ~1.3–1.6 KB of generated WASM per program. The gap vs native was the cost of the WASM sandbox +
V8's JIT vs Cranelift's; it's remarkably small for what you get (no install, no server, runs in a tab).

Two practical notes:
- These WASM figures are **single-thread** (the host runs one instance on the main thread). Native
  end-to-end numbers above are multicore. A Web Worker pool would close much of that gap; it's the
  obvious next browser optimization.
- The host is **content-addressed** (instances are cached by kernel bytes with an LRU cap), so
  re-running the same program is free of recompilation, and it falls back to the interpreter if a
  module fails to instantiate (e.g. the main-thread 4 KB sync-compile limit — real kernels are well
  under it).

Either way, the same `Backend`/`Program`/`Runner` seam is used on every target, so the browser path
gets simplification, fusion, multi-stream RNG, the profitability gate, and the power-sum reduction
for free — the browser is not a second-class citizen.

### The emitted kernel is WebAssembly SIMD (2026-12)

Everything above describes a scalar kernel. Since 2026-12 the emitter writes **only SIMD**: every
node value is an `f32x4`, four lanes per vector instruction, eight lanes per loop trip. It is a
**hybrid** — the squares64 hash stays in scalar `i64` and only its output is packed into a vector:

- The hash is six 64-bit multiplies per draw, which a vector unit does no faster than the integer
  multiplier. Hashing in `i64x2` was measured too: 0.56× (pi) and 0.73× (a polynomial) of the
  scalar kernel.
- Keeping it scalar keeps it on the integer ports, off the vector pipes the float work now uses —
  exactly the contention the earlier all-vector probes lost to (see the next section).
- Two raw draws side by side in an `i64x2` are the four 24-bit uniforms of four lanes after ONE
  `i32x4.shr_u 8`. The scalar kernel spent five integer instructions per draw on that, on the
  ports that bound an RNG-bound kernel; moving it was worth 1.33× → 1.56× on pi by itself.
- `normal` evaluates one Box–Muller pair per SIMD lane: one `ln`, one `sqrt` and one trig
  reduction give both the cosine and the sine lane (the scalar kernel spelled the trig polynomial
  out twice per pair).

Lane for lane the arithmetic is the scalar kernel's, in the same order, so columns are
**byte-identical** to the kernel this replaced and to the interpreter (checked over 2M lanes per
program below, and by the whole-column parity tests in `wasm_emit`). What has no vector form runs
one lane at a time in the same loop and is packed back: the hash, `unif_int`'s multiply-high, a
table lookup's loads, and host calls (`atan`/`round`/`exp`/non-integer `^`).

Kernel only, V8 (Node 24) on an M4 Pro, single thread, M lanes/s:

| kernel | scalar | SIMD | speedup | bytes (scalar → SIMD) |
|---|---:|---:|---:|---:|
| `X^2 + Y^2 < 1` (pi) | 647 | **1008** | 1.56× | 863 → 1236 |
| degree-5 polynomial of a uniform | 719 | **1750** | 2.43× | 794 → 1042 |
| `X + Y`, two normals | 165 | **453** | 2.75× | 1746 → 2552 |
| `A + B == 7`, two dice (`unif_int`) | 301 | **377** | 1.25× | 861 → 2356 |
| `X * X`, an exponential | 444 | **1173** | 2.64× | 838 → 1162 |
| `sin(X) * cos(X)` | 166 | **711** | 4.28× | 1378 → 2374 |
| `sqrt(X*X + Y*Y)` | 656 | **1011** | 1.54× | 849 → 1198 |

Dice gain least: `unif_int` needs a full hash per lane and all of its work is 64-bit integer.

Whole programs (`packages/core/bench/examples.mjs`, the 32 files in `examples/`, median of 5, best
of two runs): **1.44× geometric mean over all 32, 1.61× over the 16 that take at least 5 ms**, none slower.
Excluding `prisoners` (19.4 s either way — it never leaves the interpreter) the suite goes from
2.96 s to 2.13 s. The examples that take at least 5 ms, `prisoners` aside:

| example | scalar kernels (ms) | SIMD kernels (ms) | speedup |
|---|---:|---:|---:|
| `secretary` | 6.8 | 1.3 | 5.16× |
| `turboquant` | 287.5 | 108.7 | 2.65× |
| `rare_event` | 5.7 | 2.4 | 2.40× |
| `qjl_scalar` | 24.5 | 10.9 | 2.24× |
| `birthday` | 12.5 | 5.7 | 2.17× |
| `am_vs_fm` | 507.7 | 278.5 | 1.82× |
| `barrier_option` | 207.8 | 137.5 | 1.51× |
| `pi` | 60.6 | 43.5 | 1.39× |
| `beta_bernoulli` | 33.1 | 24.1 | 1.37× |
| `st_petersburg` | 13.6 | 10.2 | 1.33× |
| `noise_colors` | 1316.1 | 1039.4 | 1.27× |
| `bootstrap` | 34.7 | 30.6 | 1.14× |
| `conditional_bayes` | 8.9 | 8.0 | 1.11× |
| `clt_normal` | 6.1 | 5.6 | 1.10× |
| `shor_period` | 402.2 | 396.3 | 1.01× |

**No scalar fallback kernel.** A browser without WebAssembly SIMD (before Chrome 91 and Firefox 89,
both mid-2021, or Safari 16.4, March 2023) refuses the module; `wasm_host` already treats a failed
instantiation as "run the interpreter", so those browsers get the same answers, slower. Simulated
by refusing every kernel compile: the 31 examples tried (all but `prisoners`) print identical
output. The engine itself (`noise-wasm`) is still
built *without* `+simd128`, so it loads everywhere and only the kernels need SIMD.

The same comparison in real browsers (both builds side by side in a worker, the 31 examples other
than `prisoners`; same machine): identical output and byte-identical kernels in both.

| | Chrome 158 (V8) | Safari 27.2 (JavaScriptCore) |
|---|---:|---:|
| whole programs, geometric mean | 1.45× | 1.46× |
| whole programs, total | 2.82 s → 2.04 s | 8.07 s → 3.92 s |
| pi kernel | 1.56× | 1.54× |
| polynomial kernel | 2.47× | 2.14× |
| two normals kernel | 2.80× | 3.83× |
| two dice kernel | 1.26× | 1.24× |
| exponential kernel | 2.70× | 2.73× |
| `sin * cos` kernel | 4.77× | 3.40× |
| square root kernel | 1.53× | 4.10× |

Safari gains most on the programs with very large kernels (`am_vs_fm` 2.67 s → 0.94 s,
`noise_colors` 3.91 s → 1.72 s). One caveat there: Safari takes longer to bring a large SIMD kernel
to its optimizing tier. `barrier_option` (an 81 KB kernel) runs at 360 ms for its first five runs
against the scalar kernel's 320 ms, then settles at 215 ms against 280 ms.

Not measured: Firefox, and x86.

---

## What we deliberately did *not* do (and why)

Honest negative results — each was implemented and/or measured, then rejected:

- **Vectorized SIMD codegen (`f64x2` / NEON).** Built it in Cranelift, measured it, *removed* it —
  then re-probed the question from scratch with a hand-written, correctly-instruction-selected NEON
  kernel (`crates/noise-core/tests/simd_probe.rs`) to be sure the removal wasn't just a
  backend-lowering artifact. The probe's finding is more nuanced than "scalar always wins": on Apple
  Silicon (M4 Pro), hand-written NEON *does* win at the extremes — **1.27× on pure RNG** (`rng_only`)
  and **1.15× on the FP-throughput-bound class** (`poly_thru`, the `normal_poly`-shaped regime) — but
  it **loses ~13–16%** on the RNG-bound and mixed graphs Noise actually runs (`pi` 0.87×, `dice`
  0.84×) and is flat on deep arithmetic (`poly_deep` 0.99×). The loss in the middle is a
  *port-contention* signature — the vector RNG and the vector FP work compete for the same four NEON
  pipes, while the scalar kernel runs its integer RNG and its FP on disjoint port sets that the
  out-of-order core overlaps for free — not "SIMD is slow". So on the graphs that dominate real
  programs, multi-stream *scalar* RNG (technique 5) wins, and the vector path stays removed. A vector
  path *would* buy up to ~1.15× on the transcendental/FP-bound class, but Cranelift can't currently
  emit the instruction selection that earns it and the prize is bounded to that one graph class — so
  vectorizing `approx::{ln, cos}` is a live but low-priority follow-up, not dormant headroom being
  left on the table everywhere.
  **The browser verdict was reversed in 2026-12** by a design neither probe tried: keep the RNG
  scalar and vectorize only the float work, which removes the port contention described above.
  The WASM emitter now emits that (see "The emitted kernel is WebAssembly SIMD"). The native
  result stands as measured — there is no native code generator to apply it to.
- **LLVM JIT.** Would close the ~1.15× codegen gap but is a heavy, slow-to-compile, non-WASM-clean
  dependency. Wrong trade for a teaching language that JITs at runtime and must also ship to the
  browser.
- **Lemire integer sampling on the critical path.** Replaced the float round-trip in `unif_int` with
  Lemire's multiply-high. It's cleaner, but measured *perf-neutral* — the kernel is xoshiro-latency-
  bound, so the float ops were already hidden by the out-of-order core. (The WASM emitter uses the
  float method anyway, since WASM lacks a 64×64→128 high-multiply; it's identical in distribution.)

---

## Reproduce

```sh
# End-to-end (sample + reduce, multicore) — samples/sec per case:
cargo bench -p noise-core --bench sampling             # interpreter (the floor)
cargo bench -p noise-core --features gpu --bench sampling  # with the WebGPU backend enabled

# Multicore scaling (1 thread vs all cores, generate + reduce) — the "uses every core for free" number:
cargo test -p noise-core --release -- --ignored --nocapture --test-threads=1 bench_parallel_scaling

# Reduction-pass A/B (power-sums vs streaming Welford):
cargo test -p noise-core --release -- --ignored --nocapture --test-threads=1 bench_reduce_absorb

# Large fused-kernel stress test (TurboQuant: a ~20k-node per-sample rotation kernel):
cargo test -p noise-core --features gpu --release -- --ignored --nocapture bench_turboquant

# WASM: dump an emitted kernel, then time it in V8 (see the dump_kernel test in wasm_emit.rs):
NOISE_KERNEL_OUT=/tmp/k.wasm NOISE_KERNEL_SRC='use rand; X ~ unif(0,1); X*X*X*X*X - 5*X + 6' \
  cargo test -p noise-core --release -- --ignored dump_kernel
# (drive /tmp/k.wasm through a JS host: instantiate, seed state at byte 0, call kernel(4096, N, 0),
#  read N f64s at byte 4096 — exactly what crates/noise-core/src/wasm_host.rs does in the browser.)
```

The single-thread fused-kernel micro-benches (`bench_streams`, `bench_cranelift_vs_llvm`) lived in the
retired JIT backend and no longer exist; their results are preserved above as historical context.

Numbers will vary with machine, thermal state, and load — the *ratios* (codegen vs interpreter, WASM
vs native) are the durable story.
