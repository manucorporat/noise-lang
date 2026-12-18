//! WASM-emitter backend (PLAN.md Phase 4 "Browser note") — the browser's native-code-free codegen.
//!
//! A WASM sandbox can't emit or run native code, so a native machine-code JIT is impossible here. What
//! *is* portable is the [`RvGraph`] IR. This module is the second lowering of that IR: it walks the
//! identical graph the identical post-order way and emits the identical fused counter-keyed kernel
//! (PLAN-PREGPU Track C) — only the per-node encoding differs (`f32x4.mul` instead of `mulps`, the
//! same inlined squares64 hash in either). The shared "what the graph means" lives in
//! [`crate::kernel`] (the cost/profitability gate); this file is just "how to spell it in wasm
//! bytes".
//!
//! **Output.** [`emit`] produces a complete WebAssembly module (`Vec<u8>`) exporting:
//!   * `memory` — one linear memory the host reads/writes.
//!   * `kernel(out: i32, n: i32, key_lo: i32, key_hi: i32, lane0: i32)` — fills `out[0..n]` with
//!     the root draws for global lanes `lane0 .. lane0 + n`, as **f32** (PLAN-PREGPU Track B).
//!     Stateless — same arguments, same column, bit-identical to the interpreter and the other
//!     codegen backends under the same seed. The one piece of ambient state is the **input
//!     region** ([`INPUT_SLOTS`]): a kernel whose cone carries `input::` sliders reads their
//!     current values from bytes `0..` of memory, which the host writes before each call
//!     (PLAN-UNIFORM-INPUTS P1 — the values are per-call data, never baked into the bytes).
//!
//! **SIMD, and only SIMD.** Every node value is an `f32x4` (a `v128` local): the kernel computes
//! four lanes per vector instruction, and the module needs the fixed-width SIMD proposal
//! (`simd128`). There is no scalar twin — a host without SIMD fails to instantiate the module and
//! [`crate::wasm_host`] falls back to the interpreter, the same path it takes for any other
//! instantiation failure. The split is **hybrid**: the squares64 hash stays in scalar `i64` (its
//! 64-bit multiplies have no cheap vector form, and a full `i64x2` hash measured *slower* than
//! scalar), and only its output is packed into a vector for the float work. Measured against the
//! scalar kernel this replaced (V8 on an M4 Pro, kernel only): pi 1.6×, a degree-5 polynomial
//! 2.4×, a sum of two normals 2.7× — with byte-identical columns (PERF.md has the table).
//!
//! Lane-for-lane the arithmetic is the scalar kernel's: the same operations in the same order, so
//! the columns are bit-identical to the interpreter. What is *not* a vector instruction runs one
//! lane at a time inside the same loop and is packed back with `replace_lane`: the hash, the
//! `unif_int` multiply-high, the const-table loads of a `Gather`, and the host calls.
//!
//! **f32 lanes.** One squares64 draw feeds a whole lane PAIR (48 consumed bits = two 24-bit
//! uniforms), so a four-lane group hashes twice for every source but `unif_int`. The
//! transcendental *imports* stay `f64` (that is what `Math.*` is): call sites promote and demote
//! around them, which is exactly the contract the interpreter's lane ops follow — so the fallback
//! paths agree bit-for-bit too.
//!
//! `ln`/`sin`/`cos` are **inlined as polynomials** ([`emit_ln`]/[`emit_trig`], the shared
//! [`crate::approx`] reference) — wasm has no native ones, and a host call would cross
//! the JS boundary per draw. The module imports `atan`/`round`/`pow` from module `"m"`, plus
//! `sin`/`cos` (the large-argument fallback past `approx::TRIG_MAX` — finding C3) and `exp`
//! (matched to the interpreter — finding C9); the browser supplies them via `Math.*` and the test
//! harness via Rust `f64` methods. The inline `sin`/`cos` polynomial handles every ordinary
//! argument, so those imports fire only on the rare huge-argument path. Because the
//! transcendentals are inlined, [`emit_for`] passes `inline_trans = true` to
//! [`kernel::profitable`] — the gate decision accounts for the inlined transcendentals, and the 2×
//! win reaches the browser.
//!
//! Supported scope: `unif`/`unif_int`/`normal`/`exp`/`geometric` sources, `+ - * /`,
//! integer-constant `^`, comparisons, `&& ||`, unary `- !` and the math ufuncs, lifted `if`, and
//! `Gather` — a const table becomes an active **data segment** after the output columns (indexed
//! load; the `empirical`/bootstrap shape), a small non-const one a compare/select chain
//! ([`crate::kernel::gather_class`]). `Poisson` and large non-const gathers stay interpreter-only
//! (rejected by the gate). `unif_int` computes the same 48-bit Lemire multiply-high as the
//! interpreter via a split multiply (wasm has no `mulhi`) — exact, hence bit-identical, for
//! `count < 2^39` (every post-Track-B count; the 2^24 cap is far below), with the old
//! float method (`lo + floor(u·count)`, identical in distribution) as the huge-count fallback.

// The emitter and its host-import indices are exercised on the wasm32 target and by the wasmi
// parity tests; on a native non-test build they read as dead. This module was previously `pub`,
// which masked the same warnings.
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};

use wasm_encoder::{
    BlockType, CodeSection, ConstExpr, DataSection, EntityType, ExportKind, ExportSection,
    Function, FunctionSection, Ieee32, ImportSection, InstructionSink, MemArg, MemorySection,
    MemoryType, Module, TypeSection, ValType,
};

use crate::ast::{BinOp, UnOp};
use crate::bytecode::BATCH;
use crate::dist::{RvGraph, RvId, RvNode, Source};
use crate::kernel::{cone_size_roots, const_int_exponent, gather_class, GatherClass};

// --- imported-function indices (declared in import order, before the local `kernel`) ---
// `ln` is inlined as a polynomial (`emit_ln`, the shared `approx` reference). `sin`/`cos` are inlined too, but
// the module re-imports them for the **large-argument fallback**: past `approx::TRIG_MAX` the 2-term
// reduction degrades, so `emit_trig` defers to the host's accurate `sin`/`cos` there (finding C3).
// `exp` is imported (rather than lowered as `pow(e, x)`) so it matches the interpreter's `exp`
// (finding C9). `sqrt` is NOT imported: it is the `f32x4.sqrt` instruction, correctly rounded and
// so bit-identical to the interpreter's `f32::sqrt`. The host (`wasm_host` / the test linker)
// supplies all of these via `Math.*`.
const ATAN: u32 = 0;
const ROUND: u32 = 1;
const POW: u32 = 2;
const SIN: u32 = 3;
const COS: u32 = 4;
const EXP: u32 = 5;
const N_IMPORTS: u32 = 6;

// --- fixed local indices (params occupy 0..4) ---
const OUT: u32 = 0; // param: output base pointer
const N: u32 = 1; // param: sample count
const K0: u32 = 2; // param: draw-key word 0
const K1: u32 = 3; // param: draw-key word 1
const LANE0: u32 = 4; // param: first global lane index
const I: u32 = 5; // loop counter (sample index)
const LANE: u32 = 6; // first global lane of this trip
const N_I32_LOCALS: u32 = 2; // I, LANE

/// Lanes per vector — one `f32x4`.
const GROUP: u32 = 4;

/// 4-byte aligned access into memory 0 at an absolute address already on the stack — an `f32`, or
/// a `v128` of four of them (the output pointer is only promised f32 alignment).
fn mem4(offset: u64) -> MemArg {
    MemArg {
        offset,
        align: 2,
        memory_index: 0,
    }
}

/// f32 literal as the `Ieee32` the encoder wants.
fn f32c(x: f32) -> Ieee32 {
    Ieee32::from(x)
}

/// `x` in all four lanes. (A splat of a constant, not a `v128.const`: 7 bytes instead of 18, and
/// kernels are instantiated once per program.)
fn vf(s: &mut InstructionSink, x: f32) {
    s.f32_const(f32c(x)).f32x4_splat();
}

/// Integer `x` in all four lanes.
fn vi(s: &mut InstructionSink, x: i32) {
    s.i32_const(x).i32x4_splat();
}

/// Turn the comparison mask on the stack (all ones / all zeros per lane) into the lane value a
/// boolean has: `1.0` / `0.0`. `1.0 & ones` is `1.0`, `1.0 & zeros` is `+0.0` — the same bits the
/// scalar `f32.convert_i32_u` of a 0/1 gives.
fn mask_to_bool(s: &mut InstructionSink) {
    vf(s, 1.0);
    s.v128_and();
}

/// Pick four 32-bit lanes out of the two vectors on the stack (`0..4` the first, `4..8` the second).
fn shuffle32(s: &mut InstructionSink, lanes: [u8; 4]) {
    let mut bytes = [0u8; 16];
    for (k, &l) in lanes.iter().enumerate() {
        for b in 0..4 {
            bytes[k * 4 + b] = l * 4 + b as u8;
        }
    }
    s.i8x16_shuffle(bytes);
}

/// Scratch locals: 6 i64 — 3 for the inlined squares64 draw, the persistent 64-bit key (`ti + 3`,
/// set once in the prologue), and this trip's pair and lane counters (`ti + 4`, `ti + 5`); 10 v128
/// — `ln`/trig scratch in `tv .. tv+6`, the Box–Muller radius at `tv + 7`, and two more for a
/// `normal`'s packed draws and its finished sin lanes (`tv + 8`, `tv + 9`).
const T_I64: u32 = 6;
const T_V128: u32 = 10;

/// Host-input slots the kernel can read (PLAN-UNIFORM-INPUTS P1): the host writes the current
/// input values — one f32 per manifest slot — at bytes `0 .. 4*INPUT_SLOTS` of linear memory
/// before each `kernel` call (the first page below the output columns at 4096, which was always
/// reserved and unused). An [`RvNode::Input`] is then one aligned load, and the value is never in
/// the module bytes — so the content-addressed instance cache stays warm across slider changes.
pub const INPUT_SLOTS: usize = 1024;

/// Cones at most this many nodes unroll the kernel loop to TWO four-lane groups per trip, so a
/// `Normal`'s `ln` and trig run on four distinct pairs per vector (one Box–Muller pair per SIMD
/// lane, its cos and sin interleaved across the two groups); larger ones keep one group per trip,
/// where a `Normal` evaluates each pair in two lanes — the unroll doubles the value-slot local
/// pool, and huge straight-line bodies are memory-bound anyway.
const PAIR_UNROLL_MAX_NODES: usize = 2048;

/// Which four-lane group of the trip is being emitted. Only `normal` cares: its Box–Muller pair
/// yields two lanes from one `ln` + one trig evaluation, so with two groups per trip it computes
/// four pairs at once in `First`, hands back lanes 0–3 and banks lanes 4–7 in a dedicated local
/// (`bank[id]`) for `Second` to read. Every other source just draws its own group's lanes.
enum Group {
    /// The only group of the trip (the non-unrolled loop): lanes `LANE .. LANE+4`.
    Single,
    /// Lanes `LANE .. LANE+4` of an eight-lane trip.
    First {
        bank: HashMap<RvId, u32>,
        next_bank: u32,
    },
    /// Lanes `LANE+4 .. LANE+8` of an eight-lane trip.
    Second(HashMap<RvId, u32>),
}

impl Group {
    /// This group's first lane, relative to `LANE`.
    fn base(&self) -> u32 {
        match self {
            Group::Single | Group::First { .. } => 0,
            Group::Second(_) => GROUP,
        }
    }
}

/// Per-emission constants shared across the whole kernel body.
struct Ctx<'g> {
    graph: &'g RvGraph,
    /// Base index of the v128 value-slot block; node memo locals live above this.
    fbase: u32,
    /// Distinct nodes in the cone (each group gets its own contiguous block of value slots).
    cone: u32,
    /// Base index of the [`T_I64`] i64 scratch locals.
    ti: u32,
    /// Base index of the [`T_V128`] v128 scratch locals.
    tv: u32,
    /// Absolute byte address of each const gather table ([`GatherClass::ConstTable`]) in linear
    /// memory — the data-segment region after the output columns (see [`collect_gather_tables`]).
    gather_tables: HashMap<RvId, u64>,
    /// Draw ordinal per node ([`crate::kernel::source_ordinals`]) — the `source` the RNG counters
    /// key on. Shared with every other backend, so the emitted kernel draws the interpreter's
    /// stream. (It used to be the `RvId` itself; a shaped draw is one node owning `n` ordinals, so
    /// it can't be.)
    ords: Vec<u32>,
}

impl Ctx<'_> {
    /// The draw ordinal of a source node — a scalar `Src`, or element `k` of a shaped `ArrDraw`.
    fn ord(&self, id: RvId) -> u32 {
        match self.graph.node(id) {
            RvNode::ArrElem { arr, k } => crate::kernel::elem_ordinal(&self.ords, *arr, *k),
            _ => self.ords[id.0 as usize],
        }
    }

    /// The persistent 64-bit draw key.
    fn key(&self) -> u32 {
        self.ti + 3
    }

    /// This trip's first pair index, `LANE >> 1`, as an i64 — the counter base of a pair draw.
    fn pair64(&self) -> u32 {
        self.ti + 4
    }

    /// This trip's first lane, `LANE`, as an i64 — the counter base of a per-lane draw.
    fn lane64(&self) -> u32 {
        self.ti + 5
    }

    /// v128 scratch local `k`.
    fn v(&self, k: u32) -> u32 {
        debug_assert!(k < T_V128);
        self.tv + k
    }

    /// The Box–Muller radius scratch local (must survive the trig evaluation and both tails).
    fn bm_r(&self) -> u32 {
        self.v(7)
    }
}

/// Collect the const gather tables in the union cone of `roots`: absolute byte address per gather
/// node (starting at `tables_base`, the first 8-aligned byte after the output columns) plus the
/// concatenated little-endian f64 bytes for ONE active data segment at `tables_base`. Deduped by
/// `RvId`, matching the emitters' per-node handling (a gather shared across streams/roots reads one
/// table). Traversal skips const-table elems exactly like [`cone_size_roots`] — they are leaves.
fn collect_gather_tables(
    graph: &RvGraph,
    roots: &[RvId],
    tables_base: u64,
) -> (HashMap<RvId, u64>, Vec<u8>) {
    let mut seen = HashSet::new();
    let mut stack: Vec<RvId> = roots.to_vec();
    let mut addrs = HashMap::new();
    let mut data = Vec::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        match graph.node(id) {
            RvNode::Gather { elems, index } => {
                if gather_class(graph, elems) == Some(GatherClass::ConstTable) {
                    addrs.insert(id, tables_base + data.len() as u64);
                    for &e in elems.iter() {
                        let RvNode::ConstNum(x) = graph.node(e) else {
                            unreachable!("ConstTable gather has only ConstNum elems");
                        };
                        // f32 lanes: the table holds the same `x as f32` the other backends bake in.
                        data.extend_from_slice(&(*x as f32).to_le_bytes());
                    }
                } else {
                    stack.extend(elems.iter().copied());
                }
                stack.push(*index);
            }
            RvNode::Src(_)
            | RvNode::ConstNum(_)
            | RvNode::ConstBool(_)
            // A host input reads the first-page input region (P1), not a gather table — a leaf here.
            | RvNode::Input { .. }
            | RvNode::ArrDraw { .. }
            | RvNode::ArrElem { .. } => {}
            RvNode::Unary(_, a) => stack.push(*a),
            RvNode::Binary(_, a, b) => {
                stack.push(*a);
                stack.push(*b);
            }
            RvNode::Select { cond, a, b } => {
                stack.push(*cond);
                stack.push(*a);
                stack.push(*b);
            }
            // Interpreter-only (the gate rejects these cones before emission); keep the walk total.
            RvNode::Permutation { .. } | RvNode::Rotation { .. } => {}
            RvNode::ArrIndex { arr, index } => {
                stack.push(*arr);
                stack.push(*index);
            }
            // A Scan is interpreter-only (walk_cost declines), so this table-collection walk is never
            // run on a graph the wasm backend will emit; keep it total over the carried inits.
            RvNode::Scan { body } => stack.extend(body.inits.iter().copied()),
            RvNode::ScanOut { scan, .. } => stack.push(*scan),
            RvNode::Placeholder { .. } => {}
        }
    }
    (addrs, data)
}

/// Emit a complete WASM module computing `root`. The graph must be codegen-supported (no
/// `Poisson`); it **panics** (assert / `unreachable!`) on an ungated graph, so it is `pub(crate)`
/// — the public entry point is the gate-honoring [`emit_for`] (finding C10).
pub(crate) fn emit(graph: &RvGraph, root: RvId) -> Vec<u8> {
    emit_roots(graph, &[root])
}

/// Multi-root [`emit`]: ONE kernel computing every root per lane from a shared per-lane memo
/// (shared sources drawn once per lane — the roots stay *jointly* sampled), writing root `r`'s
/// draws into its own BATCH-strided output column at `out + r*BATCH*4`. A single root emits
/// exactly the module [`emit`] always emitted. Memory is sized for `k` columns after the first
/// page (host convention: columns at/after 4096; the counter kernel keeps no state region).
pub(crate) fn emit_roots(graph: &RvGraph, roots: &[RvId]) -> Vec<u8> {
    let unroll = cone_size_roots(graph, roots) <= PAIR_UNROLL_MAX_NODES;
    emit_module(graph, roots, unroll)
}

/// [`emit_roots`] with the loop shape spelled out: `unroll` picks two four-lane groups per trip
/// over one (see [`PAIR_UNROLL_MAX_NODES`]). Both shapes write the same columns.
fn emit_module(graph: &RvGraph, roots: &[RvId], unroll: bool) -> Vec<u8> {
    let cone = cone_size_roots(graph, roots) as u32;

    // --- types: (f64)->f64 for the unary shims, (f64,f64)->f64 for pow, kernel sig ---
    // The imports stay f64 — they ARE `Math.*` — and the f32 call sites promote/demote around
    // them. That is the shared contract (the interpreter computes these in f64 and rounds too).
    let mut types = TypeSection::new();
    types.ty().function([ValType::F64], [ValType::F64]); // 0: unary math
    types
        .ty()
        .function([ValType::F64, ValType::F64], [ValType::F64]); // 1: pow
    types.ty().function(
        [
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
            ValType::I32,
        ],
        [],
    ); // 2: kernel(out, n, key_lo, key_hi, lane0)

    // --- imports from module "m": unary `atan`/`round`/`sin`/`cos`/`exp` (type 0) + `pow`
    // (type 1). `sin`/`cos` are the large-argument fallback (finding C3); `exp` matches the
    // interpreter (C9). The declaration order fixes the indices `ATAN..EXP` above — keep them in
    // sync.
    let mut imports = ImportSection::new();
    for name in ["atan", "round"] {
        imports.import("m", name, EntityType::Function(0));
    }
    imports.import("m", "pow", EntityType::Function(1));
    for name in ["sin", "cos", "exp"] {
        imports.import("m", name, EntityType::Function(0));
    }

    // --- the local kernel function (index N_IMPORTS, type 2) ---
    let mut functions = FunctionSection::new();
    functions.function(2);

    // --- one linear memory: one BATCH-f32 column per root at/after 4096, then gather tables ---
    // Host convention: columns at/after 4096; the first page below them holds the host-written
    // input values at bytes 0..4*INPUT_SLOTS (PLAN-UNIFORM-INPUTS P1 — zero until the host writes,
    // and only Input-carrying kernels read it). Const gather tables live after the columns —
    // `cols_end` is 4-aligned by construction — initialized by an active data segment, so the host
    // needs no wiring at all.
    let mut memories = MemorySection::new();
    let cols_end = 4096 + roots.len() * BATCH * 4;
    let (gather_tables, table_data) = collect_gather_tables(graph, roots, cols_end as u64);
    let bytes = cols_end + table_data.len();
    let pages = bytes.div_ceil(64 * 1024).max(1) as u64;
    memories.memory(MemoryType {
        minimum: pages,
        maximum: None,
        memory64: false,
        shared: false,
        page_size_log2: None,
    });

    let mut exports = ExportSection::new();
    exports.export("memory", ExportKind::Memory, 0);
    exports.export("kernel", ExportKind::Func, N_IMPORTS);

    // --- code: declare locals, then emit the loop body ---
    // Unrolled kernels need two value-slot pools (one per four-lane group) plus a bank pool for
    // the second group's Normal values (≤ one per node) — 3×cone stays far under engine local
    // limits at the unroll cap.
    let slots = if unroll { 3 * cone } else { cone };
    let mut func = Function::new([
        (N_I32_LOCALS, ValType::I32),    // I, LANE
        (T_I64, ValType::I64),           // draw scratch, the 64-bit key, the trip's counters
        (T_V128 + slots, ValType::V128), // transcendental scratch + node value slots
    ]);
    // Layout (indices): params 0..4, then the i32 block (I, LANE), then the i64 block, then the
    // v128 block: `T_V128` scratch, then the node value slots. Each group is contiguous in
    // declaration order.
    let ti = LANE0 + 1 + N_I32_LOCALS;
    let tv = ti + T_I64;
    let ctx = Ctx {
        ords: crate::kernel::source_ordinals(graph),
        graph,
        fbase: tv + T_V128,
        cone,
        ti,
        tv,
        gather_tables,
    };
    {
        let mut s = func.instructions();
        emit_kernel(&mut s, &ctx, roots, unroll);
    }

    let mut code = CodeSection::new();
    code.function(&func);

    let mut module = Module::new();
    module
        .section(&types)
        .section(&imports)
        .section(&functions)
        .section(&memories)
        .section(&exports)
        .section(&code);
    // Const gather tables as ONE active data segment after the columns (binary section order puts
    // data after code). Instantiation copies it in; the kernel only ever reads it.
    if !table_data.is_empty() {
        let mut data = DataSection::new();
        data.active(
            0,
            &ConstExpr::i32_const(cols_end as i32),
            table_data.iter().copied(),
        );
        module.section(&data);
    }
    module.finish()
}

/// Gate-honoring module emission. Returns `None` for a graph the backend won't emit (e.g.
/// `Poisson`); the browser keeps the interpreter for those, exactly like the native gate.
///
/// `inline_trans = true`: this emitter inlines `ln`/`sin`/`cos` as polynomials (`emit_ln`/`emit_trig`,
/// the same `crate::approx` reference the interpreter checks against), so `normal`/`exp`/trig graphs are fusible here too and
/// the 2× transcendental win reaches the browser — the gate decision now accounts for the inlined transcendentals.
pub fn emit_for(graph: &RvGraph, root: RvId, draws: usize) -> Option<Vec<u8>> {
    emit_for_roots(graph, &[root], draws)
}

/// Multi-root [`emit_for`] — the gate-honoring entry point behind the joint drivers
/// (`scatter`/`describe`/`corr`/`fan`). One gate decision over the *union* cone, then one
/// multi-column kernel ([`emit_roots`]).
pub fn emit_for_roots(graph: &RvGraph, roots: &[RvId], draws: usize) -> Option<Vec<u8>> {
    // `draws` gates emit-vs-interpret the same way it does natively: emitting + instantiating a
    // module is a fixed cost, fusion is a per-draw saving, so a short query is faster interpreted.
    //
    // The threshold is the browser's own (`MIN_DRAWS_WASM`), far below a native machine-code compile's:
    // instantiating a ~1 KB kernel is far cheaper than compiling native code, so emission pays back
    // sooner here. Same rule, each backend's measured constant.
    if !crate::kernel::profitable_roots(
        graph,
        roots,
        /* inline_trans */ true,
        draws,
        crate::kernel::MIN_DRAWS_WASM,
    ) {
        return None;
    }
    Some(emit_roots(graph, roots))
}

/// The kernel skeleton: a counted loop over four-lane groups (each computing every root from one
/// shared memo — joint draws — into its BATCH-strided column). Stateless — nothing to load or
/// store around the loop. Small cones emit TWO groups (eight lanes) per trip so a `Normal`
/// evaluates four distinct Box–Muller pairs per vector; large cones keep one group per trip — same
/// draws.
///
/// The loop writes whole groups: `n` is rounded up to the trip size, which stays inside the
/// BATCH-long column because every runner asks for the full `BATCH` (a multiple of eight). `lane0`
/// must be even, as it always was (a pair is lanes `2p` and `2p + 1`); the runners advance it by
/// `BATCH`.
fn emit_kernel(s: &mut InstructionSink, ctx: &Ctx, roots: &[RvId], unroll: bool) {
    // Reassemble the squares key: two u32 params → one persistent i64 local.
    s.local_get(K1)
        .i64_extend_i32_u()
        .i64_const(32)
        .i64_shl()
        .local_get(K0)
        .i64_extend_i32_u()
        .i64_or()
        .local_set(ctx.key());
    s.i32_const(0).local_set(I);
    s.local_get(LANE0).local_set(LANE);
    let step = if unroll { 2 * GROUP } else { GROUP } as i32;

    // block { loop { if I >= N: break; <body>; I += step; LANE += step; continue } }
    s.block(BlockType::Empty);
    s.loop_(BlockType::Empty);
    s.local_get(I).local_get(N).i32_ge_s().br_if(1); // break to the block end

    // The trip's draw-counter bases, widened once: every hash below adds a constant to one of them.
    s.local_get(LANE)
        .i32_const(1)
        .i32_shr_u()
        .i64_extend_i32_u()
        .local_set(ctx.pair64());
    s.local_get(LANE).i64_extend_i32_u().local_set(ctx.lane64());

    // Store one group's roots: address of out[I] pushed before the value so the store sees both;
    // root `r`'s column stride and the group's lane offset are the constant store offset.
    let emit_group = |s: &mut InstructionSink,
                      memo: &mut HashMap<RvId, u32>,
                      slot: &mut u32,
                      group: &mut Group| {
        let lane_off = u64::from(group.base());
        for (r, &root) in roots.iter().enumerate() {
            s.local_get(OUT)
                .local_get(I)
                .i32_const(4)
                .i32_mul()
                .i32_add();
            let lroot = emit_node(s, ctx, root, memo, slot, group);
            s.local_get(lroot)
                .v128_store(mem4((r * BATCH) as u64 * 4 + lane_off * 4));
        }
    };

    let mut slot = 0u32;
    if unroll {
        // First group: fresh memo; Normal nodes bank the second group's lanes (bank pool sits
        // above the two value-slot pools).
        let mut memo: HashMap<RvId, u32> = HashMap::new();
        let mut group = Group::First {
            bank: HashMap::new(),
            next_bank: ctx.fbase + 2 * ctx.cone,
        };
        emit_group(s, &mut memo, &mut slot, &mut group);
        // Second group: fresh memo (slots continue into the second pool), Normal nodes read the
        // bank.
        let Group::First { bank, .. } = group else {
            unreachable!()
        };
        let mut group = Group::Second(bank);
        let mut memo: HashMap<RvId, u32> = HashMap::new();
        emit_group(s, &mut memo, &mut slot, &mut group);
    } else {
        let mut memo: HashMap<RvId, u32> = HashMap::new();
        let mut group = Group::Single;
        emit_group(s, &mut memo, &mut slot, &mut group);
    }

    s.local_get(I).i32_const(step).i32_add().local_set(I);
    s.local_get(LANE).i32_const(step).i32_add().local_set(LANE);
    s.br(0); // continue the loop
    s.end(); // end loop
    s.end(); // end block
    s.end(); // end function
}

/// Emit node `id` for one four-lane group, memoizing each `RvId` into its own v128 local so a
/// shared sub-RV is computed once (the CSE guarantee the interpreter also gives — and, with
/// counter keying, the same *draw*: one hash per node per pair). Children are emitted first (each
/// `local.set`s its slot and leaves the stack untouched); the parent then `local.get`s them.
/// Returns the local index holding this node's four lanes.
fn emit_node(
    s: &mut InstructionSink,
    ctx: &Ctx,
    id: RvId,
    memo: &mut HashMap<RvId, u32>,
    slot: &mut u32,
    group: &mut Group,
) -> u32 {
    if let Some(&l) = memo.get(&id) {
        return l;
    }
    // Each branch leaves exactly one v128 on the stack; we `local.set` it into this node's slot below.
    match ctx.graph.node(id) {
        RvNode::Src(src) => emit_source(s, ctx, id, ctx.ord(id), src, group),
        RvNode::Permutation { .. } | RvNode::Rotation { .. } | RvNode::ArrIndex { .. } => {
            unreachable!("profitable() excludes the array-valued draw nodes")
        }
        // A Scan is interpreter-only (walk_cost declines), so the wasm codegen path is never taken
        // for a cone containing one — the interpreter unrolls it instead.
        RvNode::Scan { .. } | RvNode::ScanOut { .. } | RvNode::Placeholder { .. } => {
            unreachable!("walk_cost excludes Scan from wasm codegen (G4c: interpreter unrolls it)")
        }
        // A shaped draw emits nothing — it owns an ordinal block, and only its readers draw. It is
        // never reached: `ArrElem` takes its recipe from the graph, not from an emitted parent.
        RvNode::ArrDraw { .. } => {
            unreachable!("ArrDraw emits no code; only its ArrElem readers do")
        }
        // Element `k` of a shaped draw: emitted as EXACTLY the scalar source it replaced, at
        // ordinal `base + k`. That is the whole point — `~[n] d` and n separate `~ d` draws produce
        // the same kernel and the same bits; only the graph got smaller.
        RvNode::ArrElem { arr, .. } => {
            let src = crate::kernel::elem_source(ctx.graph, *arr);
            emit_source(s, ctx, id, ctx.ord(id), &src, group);
        }
        RvNode::Gather { elems, index } => {
            let lx = emit_node(s, ctx, *index, memo, slot, group);
            match ctx.gather_tables.get(&id) {
                // Const table (strategy A): round ties-away, clamp to [0, last], one indexed
                // 4-byte load per lane from the data segment — bit-identical to the interpreter's
                // `Inst::Gather`. The gather edge-case reasoning
                // (ties-away via `nearest` + `d == 0.5` correction; ±inf clamp to the ends;
                // `trunc_sat` maps NaN to 0, and the final `x != x` select restores
                // NaN-index → NaN, never element 0).
                Some(&addr) => {
                    let last = (elems.len() - 1) as f32; // table never empty (eval rejects [])
                    let (r0, off) = (ctx.v(0), ctx.v(1)); // scratch (free — no nested emission here)
                    vf(s, f32::NAN); // NaN-guard arm (bitselect pops a, b, mask)
                    s.local_get(lx).f32x4_nearest().local_set(r0);
                    // r = r0 + ((x - r0 == 0.5) ? 1 : 0) — ties-away correction
                    s.local_get(r0);
                    s.local_get(lx).local_get(r0).f32x4_sub();
                    vf(s, 0.5);
                    s.f32x4_eq();
                    mask_to_bool(s);
                    s.f32x4_add();
                    // clamp to [0, last] (f32x4.min/max propagate NaN; trunc_sat then yields 0)
                    vf(s, 0.0);
                    s.f32x4_max();
                    vf(s, last);
                    s.f32x4_min();
                    // byte offsets into the table, then one scalar load per lane (wasm SIMD has
                    // no gather)
                    s.i32x4_trunc_sat_f32x4_s()
                        .i32_const(2)
                        .i32x4_shl()
                        .local_set(off);
                    for k in 0..GROUP as u8 {
                        s.local_get(off).i32x4_extract_lane(k).f32_load(mem4(addr));
                        pack_lane(s, k);
                    }
                    // result = (x != x) ? NaN : loaded
                    s.local_get(lx).local_get(lx).f32x4_ne();
                    s.v128_bitselect();
                }
                // Small non-const table (strategy B): compare/select chain, no rounding.
                // The condition is flipped (`x >= i+0.5 ? acc : e[i]`)
                // so the accumulator stays below the operand on the stack; for non-NaN `x` that
                // is the same chain, and NaN lanes (which fail every compare and would fall
                // through to e[0] here) are overridden by the final NaN guard anyway.
                None => {
                    let les: Vec<u32> = elems
                        .iter()
                        .map(|&e| emit_node(s, ctx, e, memo, slot, group))
                        .collect();
                    let last = les.len() - 1;
                    vf(s, f32::NAN); // NaN-guard arm
                    s.local_get(les[last]); // acc = e[last]
                    for i in (0..last).rev() {
                        s.local_get(les[i]);
                        s.local_get(lx);
                        vf(s, i as f32 + 0.5);
                        s.f32x4_ge();
                        s.v128_bitselect(); // acc = (x >= i+0.5) ? acc : e[i]
                    }
                    s.local_get(lx).local_get(lx).f32x4_ne();
                    s.v128_bitselect(); // result = (x != x) ? NaN : acc
                }
            }
        }
        // Graph constants are f64; a lane holds `x as f32` (the same rounding the interpreter
        // applies).
        RvNode::ConstNum(x) => vf(s, *x as f32),
        RvNode::ConstBool(b) => vf(s, if *b { 1.0 } else { 0.0 }),
        // A host input uniform (PLAN-UNIFORM-INPUTS P1): one aligned load from the first-page
        // input region the host wrote before this call ([`INPUT_SLOTS`]), copied to every lane.
        // The value never enters the module bytes, so the content-addressed instance cache holds
        // across slider changes.
        RvNode::Input { idx } => {
            s.i32_const(0);
            s.v128_load32_splat(mem4(u64::from(*idx) * 4));
        }
        RvNode::Unary(op, a) => {
            let la = emit_node(s, ctx, *a, memo, slot, group);
            emit_unary(s, ctx, *op, la);
        }
        RvNode::Binary(BinOp::Pow, a, b) => {
            let la = emit_node(s, ctx, *a, memo, slot, group);
            match const_int_exponent(ctx.graph, *b) {
                Some(k) => emit_pow(s, la, k), // repeated multiply, no call
                None => {
                    let lb = emit_node(s, ctx, *b, memo, slot, group);
                    emit_pow_call(s, la, lb);
                }
            }
        }
        RvNode::Binary(op, a, b) => {
            let la = emit_node(s, ctx, *a, memo, slot, group);
            let lb = emit_node(s, ctx, *b, memo, slot, group);
            emit_binary(s, *op, la, lb);
        }
        RvNode::Select { cond, a, b } => {
            let lc = emit_node(s, ctx, *cond, memo, slot, group);
            let la = emit_node(s, ctx, *a, memo, slot, group);
            let lb = emit_node(s, ctx, *b, memo, slot, group);
            // `bitselect` pops [a, b, mask] → a where the mask is set, else b.
            s.local_get(la).local_get(lb).local_get(lc);
            vf(s, 0.0);
            s.f32x4_ne().v128_bitselect();
        }
    }
    let l = ctx.fbase + *slot;
    *slot += 1;
    s.local_set(l);
    memo.insert(id, l);
    l
}

/// Fold the scalar f32 on top of the stack into lane `k` of the vector being assembled beneath it
/// (lane 0 starts the vector). The way everything computed one lane at a time gets back into SIMD.
fn pack_lane(s: &mut InstructionSink, k: u8) {
    if k == 0 {
        s.f32x4_splat();
    } else {
        s.f32x4_replace_lane(k);
    }
}

/// One source's four lanes for `group`, left on the stack. `id` keys the bank a `normal` uses to
/// hand its second group's lanes across; `ord` is the draw ordinal its counters key on.
fn emit_source(
    s: &mut InstructionSink,
    ctx: &Ctx,
    id: RvId,
    ord: u32,
    src: &Source,
    group: &mut Group,
) {
    let base = group.base();
    match *src {
        Source::Uniform(u) => emit_uniform(s, ctx, ord, u.lo, u.hi, base),
        // The one source that is NOT pair-shared: a full draw per lane.
        Source::UniformInt { lo, hi } => emit_uniform_int(s, ctx, ord, lo, hi, base),
        Source::Normal { mu, sigma } => match group {
            Group::Single => emit_normal_single(s, ctx, ord, mu, sigma),
            Group::First { bank, next_bank } => {
                let bank_local = *next_bank;
                *next_bank += 1;
                bank.insert(id, bank_local);
                emit_normal_first(s, ctx, ord, mu, sigma, bank_local);
            }
            Group::Second(bank) => {
                s.local_get(bank[&id]);
            }
        },
        Source::Exp { rate } => emit_exp(s, ctx, ord, rate, base),
        Source::Geometric { p } => emit_geometric(s, ctx, ord, p, base),
        Source::Poisson { .. } => unreachable!("profitable() excludes Poisson"),
    }
}

/// One squares64 draw at the counter already on the stack (an i64) — the wasm transcription of
/// `rng::squares64` (bit-identical): five middle-square rounds, leaving the raw 64-bit output `w`
/// on the stack. The 48 bits the contract consumes are the top 24 of each 32-bit half:
/// `rng::lo24` (the even lane's) is `(w >> 8) & 0xFFFFFF`, `rng::hi24` (the odd lane's) is
/// `w >> 40`. Computes through the `X/Y/Z` i64 scratch (`ti .. ti+2`). Scalar on purpose: see the
/// module doc.
fn emit_draw(s: &mut InstructionSink, ctx: &Ctx) {
    let (x, y, z) = (ctx.ti, ctx.ti + 1, ctx.ti + 2);
    let k64 = ctx.key();
    // x = ctr * key; y = x; z = x + key.
    s.local_get(k64).i64_mul().local_tee(x).local_set(y);
    s.local_get(x).local_get(k64).i64_add().local_set(z);
    // Three rounds: x = rotl32(x*x + {y, z, y}).
    for w in [y, z, y] {
        s.local_get(x)
            .local_get(x)
            .i64_mul()
            .local_get(w)
            .i64_add()
            .i64_const(32)
            .i64_rotl()
            .local_set(x);
    }
    // t = x*x + z (stashed in z — its last use); x = rotl32(t); w = t ^ ((x*x + y) >> 32).
    s.local_get(x)
        .local_get(x)
        .i64_mul()
        .local_get(z)
        .i64_add()
        .local_set(z);
    s.local_get(z).i64_const(32).i64_rotl().local_set(x);
    s.local_get(z);
    s.local_get(x)
        .local_get(x)
        .i64_mul()
        .local_get(y)
        .i64_add()
        .i64_const(32)
        .i64_shr_u()
        .i64_xor();
}

/// The pair draws of `pairs` consecutive pairs starting at this group's first (`rng::pair_bits`:
/// counter `(src << 36) + (lane >> 1)`, so both lanes of a pair hash the same cell), packed two
/// per vector as `i32x4 [lo24, hi24, lo24', hi24']` — which IS lane order for the group, each
/// pair's low half feeding its even lane and its high half the odd one. Leaves `pairs / 2` vectors
/// on the stack.
///
/// Two raw draws side by side in an `i64x2` are four 32-bit halves, and the 24 bits each lane
/// consumes are the top 24 of its half — so ONE `i32x4.shr_u 8` extracts all four, where the
/// scalar kernel spent five integer instructions per draw. That keeps the integer ports for the
/// hash, which is what bounds an RNG-bound kernel.
fn emit_pair_draws(s: &mut InstructionSink, ctx: &Ctx, src: u32, base: u32, pairs: u32) {
    for j in 0..pairs {
        let ctr = ((src as u64) << 36) + u64::from(base / 2 + j);
        s.local_get(ctx.pair64()).i64_const(ctr as i64).i64_add();
        emit_draw(s, ctx);
        if j % 2 == 0 {
            s.i64x2_splat();
        } else {
            s.i64x2_replace_lane(1).i32_const(8).i32x4_shr_u();
        }
    }
}

/// Uniform f32s in `[0, 1)` from the four 24-bit draws on the stack — `rng::unit24`
/// (`bits · 2⁻²⁴`, exact).
fn emit_unit24(s: &mut InstructionSink) {
    s.f32x4_convert_i32x4_s();
    vf(s, 1.0 / ((1u32 << 24) as f32));
    s.f32x4_mul();
}

/// The group's four uniforms in `[0, 1)`: two pair draws, already in lane order.
fn emit_pair_units(s: &mut InstructionSink, ctx: &Ctx, src: u32, base: u32) {
    emit_pair_draws(s, ctx, src, base, 2);
    emit_unit24(s);
}

/// `unif(lo, hi)` for one group: `lo + (hi - lo) · u`. The constants are the f64 bounds rounded
/// ONCE, exactly as `rng::fill_uniform` rounds them.
fn emit_uniform(s: &mut InstructionSink, ctx: &Ctx, src: u32, lo: f64, hi: f64, base: u32) {
    emit_pair_units(s, ctx, src, base);
    vf(s, (hi - lo) as f32);
    s.f32x4_mul();
    vf(s, lo as f32);
    s.f32x4_add();
}

/// Below this count, `unif_int` computes the exact 48-bit Lemire multiply-high (bit-identical to
/// the interpreter); at or above it — unreachable under Track B's 2^24 range cap — it falls
/// back to the float method (`lo + min(floor(u·count), count-1)`, identical in distribution).
/// The bound keeps the split multiply's `b_hi·count` term under 2^63.
const LEMIRE_MAX_COUNT: u64 = 1 << 39;

/// `unif_int(lo, hi)` via the same 48-bit Lemire multiply-high as the interpreter — the one
/// source that is NOT pair-shared (24 bits would put the bias at `count / 2^24`), so each lane
/// hashes its own counter (`rng::scalar_ctr`: `(src << 36) + lane`). Wasm has no `mulhi`, so with
/// `bits = b_hi·2^24 + b_lo` use `(bits·count) >> 48 = (b_hi·count + ((b_lo·count) >> 24)) >> 24`
/// — exact (standard nested-floor identity), and every term fits i64 for `count < 2^39`. All of
/// that is 64-bit integer work, so it runs one lane at a time and only the `+ lo` is a vector op.
fn emit_uniform_int(s: &mut InstructionSink, ctx: &Ctx, src: u32, lo: f64, hi: f64, base: u32) {
    let count = (hi - lo + 1.0).max(1.0);
    let lemire = (count as u64) < LEMIRE_MAX_COUNT;
    // The draw's own scratch (`ti..ti+2`) is free once the bits are on the stack.
    let bits = ctx.ti;
    for k in 0..GROUP {
        let ctr = ((src as u64) << 36) + u64::from(base + k);
        s.local_get(ctx.lane64()).i64_const(ctr as i64).i64_add();
        emit_draw(s, ctx);
        s.local_set(bits);
        if lemire {
            s.local_get(bits)
                .i64_const(40)
                .i64_shr_u()
                .i64_const(count as u64 as i64)
                .i64_mul(); // b_hi * count
            s.local_get(bits)
                .i64_const(8)
                .i64_shr_u()
                .i64_const(0xFF_FFFF)
                .i64_and()
                .i64_const(count as u64 as i64)
                .i64_mul()
                .i64_const(24)
                .i64_shr_u(); // (b_lo * count) >> 24
            s.i64_add().i64_const(24).i64_shr_u().f32_convert_i64_u();
        } else {
            // u = bits48 · 2⁻²⁴ (`bits48 = hi24·2^24 + lo24`), then the float method.
            s.local_get(bits)
                .i64_const(40)
                .i64_shr_u()
                .i64_const(24)
                .i64_shl()
                .local_get(bits)
                .i64_const(8)
                .i64_shr_u()
                .i64_const(0xFF_FFFF)
                .i64_and()
                .i64_or();
            s.f32_convert_i64_u()
                .f32_const(f32c(1.0 / ((1u32 << 24) as f32)))
                .f32_mul()
                .f32_const(f32c(count as f32))
                .f32_mul()
                .f32_floor()
                .f32_const(f32c((count - 1.0) as f32))
                .f32_min();
        }
        pack_lane(s, k as u8);
    }
    vf(s, lo as f32);
    s.f32x4_add();
}

/// Horner `Σ c[i]·z^i` (coeffs low→high) with `z` already in a local — mirrors
/// `crate::approx::horner_f32`. Leaves the polynomial value on the stack.
fn emit_horner(s: &mut InstructionSink, z: u32, coeffs: &[f32]) {
    vf(s, *coeffs.last().unwrap());
    for &c in coeffs.iter().rev().skip(1) {
        s.local_get(z).f32x4_mul();
        vf(s, c);
        s.f32x4_add();
    }
}

/// Inlined f32 `ln(x)` for `x > 0` — wasm transcription of [`crate::approx::ln_f32`].
/// Consumes the vector on top of the stack and leaves `ln(x)`, computing through
/// the shared scratch `v(0) .. v(6)` (so the surrounding stack is untouched).
fn emit_ln(s: &mut InstructionSink, ctx: &Ctx) {
    use crate::approx::LN_COEFFS_F32;
    use std::f32::consts::{LN_2, SQRT_2};
    // `bits` then (once the fields are out) the `m0 > √2` mask; the i32 exponent; f32 scratch.
    let (bits, e0) = (ctx.v(0), ctx.v(1));
    let (m0, m, ef, f, f2) = (ctx.v(2), ctx.v(3), ctx.v(4), ctx.v(5), ctx.v(6));
    let big = bits;
    // bits = the input's bit pattern (a v128 has no type to reinterpret)
    s.local_set(bits);
    // e0 = (bits >> 23 & 0xff) - 127
    s.local_get(bits).i32_const(23).i32x4_shr_u();
    vi(s, 0xff);
    s.v128_and();
    vi(s, 127);
    s.i32x4_sub().local_set(e0);
    // m0 = (bits & MANT) | EXP_ONE  ∈ [1, 2)
    s.local_get(bits);
    vi(s, 0x007f_ffff);
    s.v128_and();
    vi(s, 0x3f80_0000);
    s.v128_or().local_set(m0);
    // big = m0 > √2
    s.local_get(m0);
    vf(s, SQRT_2);
    s.f32x4_gt().local_set(big);
    // m = big ? m0*0.5 : m0   (bitselect pops a, b, mask)
    s.local_get(m0);
    vf(s, 0.5);
    s.f32x4_mul();
    s.local_get(m0).local_get(big).v128_bitselect().local_set(m);
    // ef = (big ? e0+1 : e0) as f32
    s.local_get(e0);
    vi(s, 1);
    s.i32x4_add();
    s.local_get(e0)
        .local_get(big)
        .v128_bitselect()
        .f32x4_convert_i32x4_s()
        .local_set(ef);
    // f = (m-1)/(m+1); f2 = f*f
    s.local_get(m);
    vf(s, 1.0);
    s.f32x4_sub();
    s.local_get(m);
    vf(s, 1.0);
    s.f32x4_add();
    s.f32x4_div().local_set(f);
    s.local_get(f).local_get(f).f32x4_mul().local_set(f2);
    // ln(x) = 2·f·Σ cₖf²ᵏ + e·ln2
    vf(s, 2.0);
    s.local_get(f).f32x4_mul();
    emit_horner(s, f2, &LN_COEFFS_F32);
    s.f32x4_mul();
    s.local_get(ef);
    vf(s, LN_2);
    s.f32x4_mul();
    s.f32x4_add();
}

/// Call an f64 host import on an f32 value already on the stack: promote, call, demote. The whole
/// f32/f64 seam of this backend, in one place — and the exact shape `bytecode::apply_un`
/// computes, so both agree bit-for-bit.
fn call_f64_import(s: &mut InstructionSink, func: u32) {
    s.f64_promote_f32().call(func).f32_demote_f64();
}

/// A unary host import over the four lanes of local `a`, one call per lane.
fn call_f64_import_lanes(s: &mut InstructionSink, a: u32, func: u32) {
    for k in 0..GROUP as u8 {
        s.local_get(a).f32x4_extract_lane(k);
        call_f64_import(s, func);
        pack_lane(s, k);
    }
}

/// Range-guarded `cos`/`sin` of local `a` — the inline polynomial for `|x| < TRIG_MAX_F32`, else
/// the imported library `sin`/`cos` in f64, rounded back (finding C3's f32 twin), mirroring
/// [`crate::approx::sin_f32`]. Leaves the result on the stack. All four lanes take the polynomial
/// (it cannot trap); only if some lane is out of range — almost never — are those lanes recomputed
/// by the host, one call each. (The Box–Muller draw path skips the guard — its argument is always
/// `< 2π`.)
fn emit_trig(s: &mut InstructionSink, ctx: &Ctx, a: u32, is_cos: bool) {
    use crate::approx::TRIG_MAX_F32;
    let res = ctx.v(7);
    emit_trig_reduce(s, ctx, a);
    emit_trig_pick(s, ctx, is_cos);
    s.local_set(res);
    // if any |x| >= TRIG_MAX_F32 { patch those lanes with the host's sin/cos }
    s.local_get(a).f32x4_abs();
    vf(s, TRIG_MAX_F32);
    s.f32x4_ge().v128_any_true();
    s.if_(BlockType::Empty);
    for k in 0..GROUP as u8 {
        s.local_get(a)
            .f32x4_extract_lane(k)
            .f32_abs()
            .f32_const(f32c(TRIG_MAX_F32))
            .f32_ge();
        s.if_(BlockType::Empty);
        s.local_get(res);
        s.local_get(a).f32x4_extract_lane(k);
        call_f64_import(s, if is_cos { COS } else { SIN });
        s.f32x4_replace_lane(k).local_set(res);
        s.end();
    }
    s.end();
    s.local_get(res);
}

/// The shared front of the inline f32 `cos`/`sin` — wasm transcription of
/// [`crate::approx::cos_f32`]/`sin_f32` on the angle in local `x` (read, not consumed): Cody–Waite
/// reduce to `[-π/4, π/4]` and evaluate both reduced kernels. Leaves `sin(r)` in `v(4)`, `cos(r)`
/// in `v(5)` and the quadrant `k & 3` (as i32 lanes) in `v(6)` for [`emit_trig_pick`], which can
/// then be asked for the sine, the cosine, or — a Box–Muller pair — both.
fn emit_trig_reduce(s: &mut InstructionSink, ctx: &Ctx, x: u32) {
    use crate::approx::{COS_COEFFS_F32, PIO2_HI_F32, PIO2_LO_F32, SIN_COEFFS_F32};
    use std::f32::consts::FRAC_2_PI;
    let (kf, r, z, sinr, cosr, ki) = (ctx.v(1), ctx.v(2), ctx.v(3), ctx.v(4), ctx.v(5), ctx.v(6));
    // kf = round(x·2/π); r = (x - kf·π/2_hi) - kf·π/2_lo
    s.local_get(x);
    vf(s, FRAC_2_PI);
    s.f32x4_mul().f32x4_nearest().local_set(kf);
    s.local_get(x).local_get(kf);
    vf(s, PIO2_HI_F32);
    s.f32x4_mul().f32x4_sub().local_get(kf);
    vf(s, PIO2_LO_F32);
    s.f32x4_mul().f32x4_sub().local_set(r);
    s.local_get(r).local_get(r).f32x4_mul().local_set(z);
    // sin(r) = r + r·z·P_sin(z)
    s.local_get(r);
    s.local_get(r).local_get(z).f32x4_mul();
    emit_horner(s, z, &SIN_COEFFS_F32);
    s.f32x4_mul().f32x4_add().local_set(sinr);
    // cos(r) = 1 - z/2 + z²·P_cos(z)
    vf(s, 1.0);
    s.local_get(z);
    vf(s, 0.5);
    s.f32x4_mul().f32x4_sub();
    s.local_get(z).local_get(z).f32x4_mul();
    emit_horner(s, z, &COS_COEFFS_F32);
    s.f32x4_mul().f32x4_add().local_set(cosr);
    // kq = (kf as i32) & 3 — the quadrant.
    s.local_get(kf).i32x4_trunc_sat_f32x4_s();
    vi(s, 3);
    s.v128_and().local_set(ki);
}

/// Pick the reduced kernel and sign per quadrant from what [`emit_trig_reduce`] left behind,
/// leaving `cos(x)` or `sin(x)` on the stack. Reads its inputs without disturbing them, so it can
/// be called for both.
fn emit_trig_pick(s: &mut InstructionSink, ctx: &Ctx, is_cos: bool) {
    let (sinr, cosr, ki) = (ctx.v(4), ctx.v(5), ctx.v(6));
    // (kernel, negate) for quadrants 0..3.  cos: c,-s,-c,s   sin: s,c,-s,-c
    let q = if is_cos {
        [(cosr, false), (sinr, true), (cosr, true), (sinr, false)]
    } else {
        [(sinr, false), (cosr, false), (sinr, true), (cosr, true)]
    };
    // res = q0; for n in 1..4 { res = (kq == n) ? qn : res } — as one stack of nested bitselects
    // (each pops [qn, res, mask]), so push q3, q2, q1, q0 and fold from the top.
    for &(l, neg) in q.iter().rev() {
        s.local_get(l);
        if neg {
            s.f32x4_neg();
        }
    }
    for n in 1..4 {
        s.local_get(ki);
        vi(s, n);
        s.i32x4_eq().v128_bitselect();
    }
}

/// The shared middle of a Box–Muller draw — mirrors `rng::normal_pair` bit-for-bit. The two
/// vectors on the stack hold packed pair draws; `lo`/`hi` say which of their i32 lanes are the low
/// and high halves to use, in output order (`u1` comes from the low 24 bits, `u2` from the high).
/// Leaves `r = sqrt(-2·ln(1 - u1))` in [`Ctx::bm_r`] and the trig kernels of the angle `TAU·u2`
/// ready for [`emit_trig_pick`].
fn emit_normal_core(s: &mut InstructionSink, ctx: &Ctx, lo: [u8; 4], hi: [u8; 4]) {
    use std::f32::consts::TAU;
    let (da, db) = (ctx.v(8), ctx.v(9));
    s.local_set(db).local_set(da);
    // r = sqrt(-2 * ln(1 - u1)),  u1 = lo24 · 2^-24  (1 - u1 ∈ [2^-24, 1], exact — no ln(0)).
    vf(s, 1.0);
    s.local_get(da).local_get(db);
    shuffle32(s, lo);
    emit_unit24(s);
    s.f32x4_sub();
    emit_ln(s, ctx);
    vf(s, -2.0);
    s.f32x4_mul().f32x4_sqrt().local_set(ctx.bm_r());
    // Angle TAU * u2 ∈ [0, 2π) — u2 = hi24 · 2^-24. Always inside the polynomial's range, so no
    // large-argument guard.
    let ang = ctx.v(0);
    s.local_get(da).local_get(db);
    shuffle32(s, hi);
    emit_unit24(s);
    vf(s, TAU);
    s.f32x4_mul().local_set(ang);
    emit_trig_reduce(s, ctx, ang);
}

/// `mu + sigma * (r * <branch on stack>)` — the tail both branches share.
fn emit_normal_tail(s: &mut InstructionSink, ctx: &Ctx, mu: f64, sigma: f64) {
    s.local_get(ctx.bm_r()).f32x4_mul();
    vf(s, sigma as f32);
    s.f32x4_mul();
    vf(s, mu as f32);
    s.f32x4_add();
}

/// Both finished branches of the Box–Muller draws set up by [`emit_normal_core`]: the sin lanes
/// (`mu + sigma·r·sin θ`, the odd lanes' values) into `v(8)`, the cos lanes (the even lanes') into
/// `v(9)`. One trig evaluation serves both.
fn emit_normal_branches(s: &mut InstructionSink, ctx: &Ctx, mu: f64, sigma: f64) {
    emit_trig_pick(s, ctx, false);
    emit_normal_tail(s, ctx, mu, sigma);
    s.local_set(ctx.v(8));
    emit_trig_pick(s, ctx, true);
    emit_normal_tail(s, ctx, mu, sigma);
    s.local_set(ctx.v(9));
}

/// `N(mu, sigma^2)` for the one-group loop (cones too big to unroll): the group's two pairs, each
/// evaluated in two SIMD lanes, cos kept in the even lane and sin in the odd — the same values the
/// unrolled loop computes, at twice the per-lane transcendental cost.
fn emit_normal_single(s: &mut InstructionSink, ctx: &Ctx, src: u32, mu: f64, sigma: f64) {
    emit_pair_draws(s, ctx, src, 0, 2);
    s.local_tee(ctx.v(8)).local_get(ctx.v(8)); // the one vector, as both shuffle operands
    emit_normal_core(s, ctx, [0, 0, 2, 2], [1, 1, 3, 3]);
    emit_normal_branches(s, ctx, mu, sigma);
    s.local_get(ctx.v(9)).local_get(ctx.v(8));
    shuffle32(s, [0, 5, 2, 7]); // cos, sin, cos', sin'
}

/// `N(mu, sigma^2)` for the unrolled loop's FIRST group: hash the trip's four pairs, evaluate one
/// pair per SIMD lane, interleave cos/sin into lane order, bank lanes 4–7 into `bank_local` for
/// the second group and leave lanes 0–3 on the stack.
fn emit_normal_first(
    s: &mut InstructionSink,
    ctx: &Ctx,
    src: u32,
    mu: f64,
    sigma: f64,
    bank_local: u32,
) {
    emit_pair_draws(s, ctx, src, 0, 4);
    emit_normal_core(s, ctx, [0, 2, 4, 6], [1, 3, 5, 7]);
    emit_normal_branches(s, ctx, mu, sigma);
    let (sin, cos) = (ctx.v(8), ctx.v(9));
    s.local_get(cos).local_get(sin);
    shuffle32(s, [2, 6, 3, 7]); // pairs 2 and 3: lanes 4–7
    s.local_set(bank_local);
    s.local_get(cos).local_get(sin);
    shuffle32(s, [0, 4, 1, 5]); // pairs 0 and 1: lanes 0–3
}

/// `Exp(rate)` via inverse-CDF `-ln(1 - u) / rate` — mirrors `rng::fill_exp` bit-for-bit
/// (`1 - u ∈ [2⁻²⁴, 1]`, exact on the f32 uniform grid).
fn emit_exp(s: &mut InstructionSink, ctx: &Ctx, src: u32, rate: f64, base: u32) {
    vf(s, 1.0);
    emit_pair_units(s, ctx, src, base);
    s.f32x4_sub();
    emit_ln(s, ctx);
    s.f32x4_neg();
    vf(s, rate as f32);
    s.f32x4_div();
}

/// `Geometric(p)` via `floor(ln(1 - u) / ln(1 - p))` — mirrors `rng::fill_geometric` bit-for-bit.
/// `ln(1 - p)` is a compile-time constant (the f64 `ln` rounded to f32, as the interpreter rounds
/// it); `p == 1` makes it `-inf`, so every draw floors to `0` (the point mass).
fn emit_geometric(s: &mut InstructionSink, ctx: &Ctx, src: u32, p: f64, base: u32) {
    let denom = (1.0 - p).ln() as f32;
    vf(s, 1.0);
    emit_pair_units(s, ctx, src, base);
    s.f32x4_sub();
    emit_ln(s, ctx);
    vf(s, denom);
    s.f32x4_div().f32x4_floor();
}

/// `base ^ k` for a small non-negative integer `k`, as repeated multiply (`k == 0` → `1.0`).
fn emit_pow(s: &mut InstructionSink, base: u32, k: u32) {
    if k == 0 {
        vf(s, 1.0);
        return;
    }
    s.local_get(base);
    for _ in 1..k {
        s.local_get(base).f32x4_mul();
    }
}

fn emit_unary(s: &mut InstructionSink, ctx: &Ctx, op: UnOp, a: u32) {
    match op {
        UnOp::Neg => {
            s.local_get(a).f32x4_neg();
        }
        UnOp::Not => {
            // logical not of a 0/1 value: (a == 0) ? 1 : 0
            s.local_get(a);
            vf(s, 0.0);
            s.f32x4_eq();
            mask_to_bool(s);
        }
        UnOp::Sin => emit_trig(s, ctx, a, false),
        UnOp::Cos => emit_trig(s, ctx, a, true),
        // `atan`/`round`/`exp` have no pinnable f32 form, so all three backends compute them in
        // f64 and round: here that is promote → `Math.*` → demote, per lane (see
        // `call_f64_import`).
        UnOp::Atan => call_f64_import_lanes(s, a, ATAN),
        UnOp::Round => call_f64_import_lanes(s, a, ROUND),
        UnOp::Floor => {
            s.local_get(a).f32x4_floor();
        }
        UnOp::Ceil => {
            s.local_get(a).f32x4_ceil();
        }
        UnOp::Sqrt => {
            // IEEE correctly rounded, so bit-identical to the interpreter's `f32::sqrt`. Never
            // `pow(x, 0.5)`, which disagrees at -0.0 and -inf (PLAN-PERF-2 §5).
            s.local_get(a).f32x4_sqrt();
        }
        UnOp::Ln => {
            use crate::approx::{LN_SUBNORMAL_CORR_F32, LN_SUBNORMAL_SCALE_F32};
            // Full-domain ln: the inlined poly (positive finite inputs only) behind guards that
            // match `f32::ln` — x > 0 → poly, 0 → -inf, negative/NaN → NaN, +inf → +inf (the
            // poly's exponent bit-surgery would misread ±inf/NaN/negatives). Matches the shared
            // full-domain `ln_guarded` shape.
            //
            // Subnormal positive inputs are first scaled into the normal range (their zero exponent
            // field would corrupt the mantissa bit-surgery) and corrected by `25·ln2`:
            //   a_in = (a < MIN_POSITIVE) ? a * SCALE : a
            let poly = ctx.v(0);
            let tiny = |s: &mut InstructionSink| {
                s.local_get(a);
                vf(s, f32::MIN_POSITIVE);
                s.f32x4_lt();
            };
            s.local_get(a);
            vf(s, LN_SUBNORMAL_SCALE_F32);
            s.f32x4_mul();
            s.local_get(a);
            tiny(s);
            s.v128_bitselect(); // a_in
            emit_ln(s, ctx); // poly_raw (consumes a_in)
            s.local_set(poly); // stash poly_raw (transcendental scratch is dead after emit_ln)
                               //   poly = (a < MIN_POSITIVE) ? poly_raw - 25·ln2 : poly_raw
            s.local_get(poly);
            vf(s, LN_SUBNORMAL_CORR_F32);
            s.f32x4_sub();
            s.local_get(poly);
            tiny(s);
            s.v128_bitselect(); // stack: poly
                                // non_pos = (a == 0) ? -inf : NaN
            vf(s, f32::NEG_INFINITY);
            vf(s, f32::NAN);
            s.local_get(a);
            vf(s, 0.0);
            s.f32x4_eq();
            s.v128_bitselect(); // stack: poly, non_pos
                                // r = (a > 0) ? poly : non_pos
            s.local_get(a);
            vf(s, 0.0);
            s.f32x4_gt();
            s.v128_bitselect(); // stack: r
                                // (a != +inf) ? r : +inf — patch the poly's mangled +inf back.
            vf(s, f32::INFINITY);
            s.local_get(a);
            vf(s, f32::INFINITY);
            s.f32x4_ne();
            s.v128_bitselect();
        }
        UnOp::Exp => call_f64_import_lanes(s, a, EXP),
        UnOp::Sign => {
            // (a > 0) - (a < 0): -1 / 0 / +1, exactly 0 at 0 (matches `apply_un`, unlike signum).
            s.local_get(a);
            vf(s, 0.0);
            s.f32x4_gt();
            mask_to_bool(s);
            s.local_get(a);
            vf(s, 0.0);
            s.f32x4_lt();
            mask_to_bool(s);
            s.f32x4_sub();
        }
    }
}

fn emit_binary(s: &mut InstructionSink, op: BinOp, a: u32, b: u32) {
    // `&&`/`||` use the interpreter's `(a != 0) & (b != 0)` semantics — NOT `f32x4.min`/`max`,
    // which return NaN if either operand is NaN whereas `(NaN != 0)` is `true` (finding C8). Both
    // operands are 0/1 events and the result is 0/1, so this is exact and branch-free.
    if matches!(op, BinOp::And | BinOp::Or) {
        s.local_get(a);
        vf(s, 0.0);
        s.f32x4_ne(); // (a != 0) : mask
        s.local_get(b);
        vf(s, 0.0);
        s.f32x4_ne(); // (b != 0) : mask
        if matches!(op, BinOp::And) {
            s.v128_and();
        } else {
            s.v128_or();
        }
        mask_to_bool(s);
        return;
    }
    // Floored modulo needs both operands twice (`a − b·floor(a/b)`), so it builds its own stack.
    if matches!(op, BinOp::Mod) {
        s.local_get(a);
        s.local_get(b);
        s.local_get(a).local_get(b).f32x4_div().f32x4_floor();
        s.f32x4_mul();
        s.f32x4_sub();
        return;
    }
    s.local_get(a).local_get(b);
    match op {
        BinOp::Add => {
            s.f32x4_add();
        }
        BinOp::Sub => {
            s.f32x4_sub();
        }
        BinOp::Mul => {
            s.f32x4_mul();
        }
        BinOp::Div => {
            s.f32x4_div();
        }
        BinOp::Lt => {
            s.f32x4_lt();
            mask_to_bool(s);
        }
        BinOp::Gt => {
            s.f32x4_gt();
            mask_to_bool(s);
        }
        BinOp::Le => {
            s.f32x4_le();
            mask_to_bool(s);
        }
        BinOp::Ge => {
            s.f32x4_ge();
            mask_to_bool(s);
        }
        BinOp::Eq => {
            s.f32x4_eq();
            mask_to_bool(s);
        }
        BinOp::Ne => {
            s.f32x4_ne();
            mask_to_bool(s);
        }
        BinOp::And | BinOp::Or => {
            unreachable!("And/Or are handled before the generic two-operand path")
        }
        BinOp::Mod => unreachable!("Mod is handled before the generic two-operand path"),
        BinOp::Pow => unreachable!("Pow is handled before emit_binary"),
    }
}

/// Non-integer `^`: the f64 `Math.pow` import over two promoted operands, demoted back — the same
/// promote/call/demote contract as the unary shims (`num::fold_binop_f32`'s `Pow` arm) — one call
/// per lane.
fn emit_pow_call(s: &mut InstructionSink, a: u32, b: u32) {
    for k in 0..GROUP as u8 {
        s.local_get(a).f32x4_extract_lane(k).f64_promote_f32();
        s.local_get(b).f32x4_extract_lane(k).f64_promote_f32();
        s.call(POW).f32_demote_f64();
        pack_lane(s, k);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// These tests exercise the *emitted kernel itself*, so they must compile regardless of the
    /// amortization gate (`kernel::break_even_draws`), which would otherwise interpret a short run.
    /// A draw count this large always clears it.
    const ENOUGH_DRAWS: usize = usize::MAX;

    use crate::backend::{Backend, InterpBackend};
    use crate::kernel::supported;
    use crate::rng::Key;
    use crate::sampler::moments;
    use wasmi::{Engine, Linker, Module as WasmModule, Store};

    // The shared cross-backend conformance corpus (finding C2), also consumed by the other backends.
    use crate::conformance;

    /// Instantiate an emitted kernel in `wasmi`, run one batch at lane 0, and return `out[0]`. For
    /// an RNG-free graph every lane is identical, so `[0]` fully characterizes the backend's output.
    fn first_emitted(bytes: &[u8], seed: u64) -> f32 {
        first_batch_emitted(bytes, seed)[0]
    }

    /// Full first batch of an emitted kernel (lane 0), for whole-column bitwise parity checks —
    /// the even/odd lanes take different paths in the pair-unrolled loop, so `out[0]` alone
    /// would only ever exercise the cos branch.
    fn first_batch_emitted(bytes: &[u8], seed: u64) -> Vec<f32> {
        first_batch_emitted_with_inputs(bytes, seed, &[])
    }

    /// [`first_batch_emitted`] with host input values written into the first-page input region
    /// before the call — exactly what `nz_kernel_run` does in the browser (P1).
    fn first_batch_emitted_with_inputs(bytes: &[u8], seed: u64, inputs: &[f32]) -> Vec<f32> {
        let engine = Engine::default();
        let module = WasmModule::new(&engine, bytes).expect("emitted module must validate");
        let mut store = Store::new(&engine, ());
        let mut linker = <Linker<()>>::new(&engine);
        linker.func_wrap("m", "atan", |x: f64| x.atan()).unwrap();
        linker.func_wrap("m", "round", |x: f64| x.round()).unwrap();
        linker
            .func_wrap("m", "pow", |a: f64, b: f64| a.powf(b))
            .unwrap();
        linker.func_wrap("m", "sin", |x: f64| x.sin()).unwrap();
        linker.func_wrap("m", "cos", |x: f64| x.cos()).unwrap();
        linker.func_wrap("m", "exp", |x: f64| x.exp()).unwrap();
        linker.func_wrap("m", "sqrt", |x: f64| x.sqrt()).unwrap();
        let instance = linker.instantiate_and_start(&mut store, &module).unwrap();
        let memory = instance.get_memory(&store, "memory").unwrap();
        let kernel = instance
            .get_typed_func::<(i32, i32, i32, i32, i32), ()>(&store, "kernel")
            .unwrap();
        let out_ptr = 4096i32;
        let key = Key::from_seed(seed);
        // The host convention P1 adds: current input values at bytes 0.., written before the call.
        if !inputs.is_empty() {
            let bytes: Vec<u8> = inputs.iter().flat_map(|v| v.to_le_bytes()).collect();
            memory.write(&mut store, 0, &bytes).unwrap();
        }
        kernel
            .call(
                &mut store,
                (out_ptr, BATCH as i32, key.k0 as i32, key.k1 as i32, 0),
            )
            .unwrap();
        let mut b = vec![0u8; BATCH * 4];
        memory.read(&store, out_ptr as usize, &mut b).unwrap();
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// **Const-graph exact-equality suite (finding C2).** For every RNG-free program the emitted WASM
    /// kernel (run through `wasmi`) must be **bit-identical** to the interpreter oracle — no
    /// Monte-Carlo noise to hide a divergence. Pins the C3 (large-arg trig), C8 (`&&`/`||` relowering),
    /// and C9 (`exp`) fixes at the bit level; the WGSL suite checks its backend against the
    /// interpreter the same way, so all three backends agree.
    #[test]
    fn conformance_const_graphs_bit_identical_interp_vs_wasm() {
        for (label, src) in conformance::CONST_CASES {
            let (eng, id) = graph_of(src);
            let g = eng.graph();
            let mut ir = InterpBackend
                .compile(g, id, ENOUGH_DRAWS)
                .runner(std::sync::Arc::from(&[] as &[f64]));
            ir.position(0, 0);
            let cap = ir.batch_cap();
            let interp = ir.next_batch(cap)[0];
            let wasm = first_emitted(&emit(g, id), 0);
            assert_eq!(
                interp.to_bits(),
                wasm.to_bits(),
                "{label}: interp {interp} ({:#010x}) != wasm {wasm} ({:#010x})",
                interp.to_bits(),
                wasm.to_bits()
            );
        }
    }

    /// A host-input cone (PLAN-UNIFORM-INPUTS P1): the kernel reads the value the host wrote into
    /// the first-page input region, bit-identically to the interpreter runner given the same
    /// values — and the module BYTES are identical across values, which is what keeps the browser's
    /// content-addressed instance cache warm across slider drags.
    #[test]
    fn an_input_cone_reads_the_host_written_region_bit_identically() {
        let src = "use rand; X ~ unif(0, 1); d = input::real(default: 0.5, name: \"d\"); X < d";
        let mut modules = Vec::new();
        for d in [0.25f64, 0.75] {
            let (eng, id) = graph_of(src);
            let graph = eng.graph();
            assert!(
                supported(graph, id),
                "an input cone must be codegen-supported"
            );
            let bytes = emit(graph, id);

            let mut ir = InterpBackend
                .compile(graph, id, ENOUGH_DRAWS)
                .runner(std::sync::Arc::from(&[d][..]));
            ir.position(0, 0);
            let interp_col: Vec<f32> = ir.next_batch(BATCH).to_vec();
            let wasm_col = first_batch_emitted_with_inputs(&bytes, 0, &[d as f32]);
            assert_eq!(interp_col, wasm_col, "d = {d}: kernel must read the region");
            let mean = wasm_col.iter().map(|&v| f64::from(v)).sum::<f64>() / wasm_col.len() as f64;
            assert!(
                (mean - d).abs() < 0.1,
                "d = {d}: P(X < d) must track the written value, got {mean}"
            );
            modules.push(bytes);
        }
        assert_eq!(
            modules[0], modules[1],
            "the module bytes must be identical across input values — they are the instance-cache key"
        );
    }

    /// The RNG half of the shared corpus: the emitted WASM kernel must agree with the interpreter in
    /// distribution on every case (mean within tolerance) — the same corpus the other backends run (C2).
    #[test]
    fn conformance_rng_cases_match_interp() {
        for (_label, src, seed) in conformance::RNG_CASES {
            assert_wasm_matches_interp(src, *seed);
        }
    }

    /// Run an emitted kernel through the `wasmi` interpreter for `batches` batches, returning the
    /// mean of every sample produced. The host supplies the transcendental imports (Rust `f64`
    /// methods) and advances the lane cursor across calls — the kernel itself is stateless —
    /// exactly as a browser host would drive it.
    fn run_emitted(bytes: &[u8], seed: u64, batches: usize) -> (f64, u64) {
        let engine = Engine::default();
        let module = WasmModule::new(&engine, bytes).expect("emitted module must validate");
        let mut store = Store::new(&engine, ());
        let mut linker = <Linker<()>>::new(&engine);
        // `ln` is inlined; `sin`/`cos` are inlined for `|x| < TRIG_MAX` but imported for the
        // large-argument fallback (finding C3); `exp` is imported to match the interpreter (C9).
        // These are Rust `f64` methods so the in-test kernel is bit-identical to the interpreter
        // oracle; the browser supplies the same names via `Math.*`.
        linker.func_wrap("m", "atan", |x: f64| x.atan()).unwrap();
        linker.func_wrap("m", "round", |x: f64| x.round()).unwrap();
        linker
            .func_wrap("m", "pow", |a: f64, b: f64| a.powf(b))
            .unwrap();
        linker.func_wrap("m", "sin", |x: f64| x.sin()).unwrap();
        linker.func_wrap("m", "cos", |x: f64| x.cos()).unwrap();
        linker.func_wrap("m", "exp", |x: f64| x.exp()).unwrap();
        linker.func_wrap("m", "sqrt", |x: f64| x.sqrt()).unwrap();
        let instance = linker.instantiate_and_start(&mut store, &module).unwrap();
        let memory = instance.get_memory(&store, "memory").unwrap();
        let kernel = instance
            .get_typed_func::<(i32, i32, i32, i32, i32), ()>(&store, "kernel")
            .unwrap();

        // Host memory convention: output column at 4096.
        let out_ptr: i32 = 4096;
        let cap = BATCH;
        let key = Key::from_seed(seed);

        let mut sum = 0.0f64;
        let mut count = 0u64;
        let mut out_bytes = vec![0u8; cap * 4];
        for b in 0..batches {
            let lane0 = (b * cap) as u32;
            kernel
                .call(
                    &mut store,
                    (
                        out_ptr,
                        cap as i32,
                        key.k0 as i32,
                        key.k1 as i32,
                        lane0 as i32,
                    ),
                )
                .unwrap();
            memory
                .read(&store, out_ptr as usize, &mut out_bytes)
                .unwrap();
            for chunk in out_bytes.chunks_exact(4) {
                sum += f32::from_le_bytes(chunk.try_into().unwrap()) as f64;
                count += 1;
            }
        }
        (sum / count as f64, count)
    }

    fn graph_of(src: &str) -> (crate::Engine, RvId) {
        let mut eng = crate::Engine::new();
        let id = match eng.run_rv(src).unwrap() {
            crate::Value::Dist(id) => id,
            other => panic!("expected a dist, got {other:?}"),
        };
        (eng, id)
    }

    /// The emitted WASM kernel and the interpreter must agree DRAW-FOR-DRAW (counter keying makes
    /// the streams bit-identical — the PLAN-PREGPU parity contract), plus a mean check over a
    /// longer run to guard the host-side lane advance.
    fn assert_wasm_matches_interp(src: &str, seed: u64) {
        let (eng, id) = graph_of(src);
        let graph = eng.graph();
        assert!(
            supported(graph, id),
            "case must be codegen-supported: {src}"
        );
        let bytes = emit(graph, id);

        // Bitwise: the whole first batch against the interpreter oracle (both branches of the
        // pair-unrolled loop get exercised, not just lane 0's cos arm). The oracle draws the
        // strict REFERENCE stream here — what the interpreter draws on wasm32, where this
        // kernel actually runs beside it; a native interpreter's `normal`/`exponential` draws
        // are within a few ULPs of it instead (`rng::FillArith`).
        let mut ir = InterpBackend
            .compile(graph, id, ENOUGH_DRAWS)
            .runner(std::sync::Arc::from(&[] as &[f64]));
        ir.position(seed, 0);
        let interp_col: Vec<f32> =
            crate::rng::with_reference_fills(|| ir.next_batch(BATCH).to_vec());
        let wasm_col = first_batch_emitted(&bytes, seed);
        for (lane, (a, b)) in interp_col.iter().zip(wasm_col.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{src}: lane {lane}: interp {a} ({:#010x}) != wasm {b} ({:#010x})",
                a.to_bits(),
                b.to_bits()
            );
        }

        let (wasm_mean, count) = run_emitted(&bytes, seed, 16);
        let interp_mean = moments(graph, id, count as usize, seed).unwrap().mean;
        assert!(
            (wasm_mean - interp_mean).abs() < 0.05 + 0.05 * interp_mean.abs(),
            "{src}: wasm_mean={wasm_mean} interp_mean={interp_mean}"
        );
    }

    #[test]
    fn wasm_uniform_arithmetic_matches_interp() {
        assert_wasm_matches_interp("use rand; X ~ unif(0,1); 2*X + 3", 1);
        assert_wasm_matches_interp("use rand; X ~ unif(-1,1); X*X*X + X", 2);
    }

    #[test]
    fn wasm_dice_and_indicator_match_interp() {
        assert_wasm_matches_interp("use rand; A ~ unif_int(1,6); B ~ unif_int(1,6); A + B", 3);
        assert_wasm_matches_interp("use rand; X ~ unif(-1,1); Y ~ unif(-1,1); X^2 + Y^2 < 1", 4);
    }

    #[test]
    fn wasm_continuous_sources_match_interp() {
        assert_wasm_matches_interp("use rand; Z ~ normal(2,3); Z", 5);
        assert_wasm_matches_interp("use rand; X ~ exponential(2); X", 6);
        assert_wasm_matches_interp("use rand; G ~ geometric(0.25); G", 7);
        assert_wasm_matches_interp("use rand; Z ~ normal_int(10,3); Z", 8);
        // Second moment of N(0,1) must be ≈1 — a far tighter probe of the inlined `ln`/`cos` than the
        // mean: it pins the Box–Muller *spread* (radius from `ln`, angle from `cos`), so a biased
        // approximation shows up here even though E[Z]=0 hides it.
        assert_wasm_matches_interp("use rand; Z ~ normal(0,1); Z*Z", 15);
        assert_wasm_matches_interp("use rand; Z ~ normal(0,1); Z*Z*Z*Z", 16); // 4th moment ≈ 3
    }

    #[test]
    fn wasm_ufuncs_and_nonconst_pow_match_interp() {
        assert_wasm_matches_interp("use rand; use math; X ~ unif(0,1); sin(X) + cos(X)", 9);
        assert_wasm_matches_interp("use rand; use math; X ~ unif(-1,1); atan(X)", 10);
        assert_wasm_matches_interp("use rand; use math; X ~ unif(-1,1); sign(X)", 11);
        assert_wasm_matches_interp("use rand; A ~ unif(1,2); B ~ unif(1,2); A ^ B", 12);
        // Trig over a wide argument range (multiple periods) — exercises the Cody–Waite range
        // reduction and quadrant selection, not just the small-angle kernel. E[sin²]=0.5.
        assert_wasm_matches_interp("use rand; use math; X ~ unif(-8,8); sin(X)*sin(X)", 17);
        assert_wasm_matches_interp("use rand; use math; X ~ unif(-8,8); cos(X)*cos(X)", 18);
    }

    /// Lanes of one vector on both sides of the large-argument guard (`approx::TRIG_MAX_F32` is
    /// 1024): the polynomial lanes and the host-patched lanes must each match the interpreter, in
    /// the same group.
    #[test]
    fn wasm_trig_mixes_polynomial_and_host_lanes() {
        assert_wasm_matches_interp("use rand; use math; X ~ unif(0,2048); sin(X)", 21);
        assert_wasm_matches_interp("use rand; use math; X ~ unif(-2048,2048); cos(X)", 22);
        assert_wasm_matches_interp(
            "use rand; use math; X ~ unif(1000,1050); sin(X) + cos(X)",
            23,
        );
    }

    /// Table lookups whose index differs from lane to lane (the shared corpus only has
    /// constant-index ones, where every lane loads the same element): a const table is four
    /// scalar loads packed back into a vector, a small non-const one a select chain.
    #[test]
    fn wasm_gathers_match_interp_per_lane() {
        assert_wasm_matches_interp("use rand; I ~ unif_int(0,3); [10, 20, 30, 40][I]", 24);
        assert_wasm_matches_interp("use rand; X ~ unif(-1,5); [10, 20, 30, 40][X]", 25);
        assert_wasm_matches_interp(
            "use rand; I ~ unif_int(0,2); A ~ unif(0,1); B ~ normal(0,1); [A, B, A + B][I]",
            26,
        );
    }

    /// The two loop shapes — two four-lane groups per trip (small cones) and one (cones past
    /// [`PAIR_UNROLL_MAX_NODES`], which no test program is big enough to reach) — must write the
    /// same column, bit for bit, for every kind of source. `normal` is the one that differs in how
    /// it gets there: one Box–Muller pair per SIMD lane when unrolled, two lanes per pair when not.
    #[test]
    fn both_loop_shapes_write_the_same_column() {
        for (src, seed) in [
            ("use rand; X ~ normal(0,1); Y ~ normal(3,2); X * Y", 31u64),
            (
                "use rand; X ~ unif(-1,1); Y ~ unif(-1,1); X^2 + Y^2 < 1",
                32,
            ),
            ("use rand; A ~ unif_int(1,6); B ~ unif_int(1,6); A + B", 33),
            (
                "use rand; X ~ exponential(2); G ~ geometric(0.3); X + G",
                34,
            ),
            (
                "use rand; use math; X ~ normal(0,400); sin(X) + sqrt(X * X)",
                35,
            ),
            (
                "use rand; I ~ unif_int(0,3); N ~ normal(0,1); [1, 2, 3, 4][I] + N",
                36,
            ),
        ] {
            let (eng, id) = graph_of(src);
            let graph = eng.graph();
            let unrolled = first_batch_emitted(&emit_module(graph, &[id], true), seed);
            let single = first_batch_emitted(&emit_module(graph, &[id], false), seed);
            for (lane, (a, b)) in unrolled.iter().zip(single.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{src}: lane {lane}: unrolled {a} != single {b}"
                );
            }
        }
    }

    /// The kernel is fixed-width SIMD and nothing else: a host without it rejects the module (and
    /// `wasm_host` then runs the interpreter). Pin that the module really is rejected rather than
    /// quietly validating — i.e. that no scalar-only kernel can come out of this emitter.
    #[test]
    fn the_kernel_needs_simd() {
        let (eng, id) = graph_of("use rand; X ~ unif(0,1); 2*X + 3");
        let bytes = emit(eng.graph(), id);
        let mut config = wasmi::Config::default();
        config.wasm_simd(false);
        let engine = Engine::new(&config);
        assert!(
            WasmModule::new(&engine, &bytes[..]).is_err(),
            "a host without SIMD must refuse the kernel"
        );
    }

    #[test]
    fn wasm_mod_floor_ceil_match_interp() {
        // BinOp::Mod (a − b·floor(a/b)) and UnOp::Floor/Ceil (native f64.floor/f64.ceil) must match
        // the interpreter — the wasm `Mod` builds its own stack (both operands twice).
        assert_wasm_matches_interp("use rand; X ~ unif(0,10); X % 3", 19);
        assert_wasm_matches_interp("use rand; X ~ unif(-5,5); X % 4", 20);
        assert_wasm_matches_interp("use rand; use math; X ~ unif(-3,3); math::floor(X)", 21);
        assert_wasm_matches_interp("use rand; use math; X ~ unif(-3,3); math::ceil(X)", 22);
    }

    #[test]
    fn wasm_exp_ln_match_interp() {
        // exp lowers to the imported pow(e, x): E[e^X] over N(0,1) = e^0.5 (the lognormal mean).
        assert_wasm_matches_interp("use rand; use math; X ~ normal(0,1); exp(X)", 23);
        assert_wasm_matches_interp("use rand; use math; X ~ unif(-1,1); exp(X)", 24);
        // ln of a strictly positive draw hits the inlined poly (guard's x > 0 arm only).
        assert_wasm_matches_interp("use rand; use math; X ~ unif(0.5, 3); log(X)", 25);
        // Domain guard, negative lanes: log(x<0) is NaN and NaN == NaN is false, so the indicator
        // mean is P(X > 0) = 0.6 — matching the interpreter's f64::ln lane-for-lane.
        assert_wasm_matches_interp("use rand; use math; X ~ unif(-2, 3); log(X) == log(X)", 26);
        // Domain guard, zero lanes: log(0) = -inf < -100, P = 1/5 over unif_int(0,4).
        assert_wasm_matches_interp(
            "use rand; use math; X ~ unif_int(0, 4); log(X) < 0 - 100",
            27,
        );
        // Domain guard, +inf: X/0 = +inf per lane; log(+inf) = +inf > 100 surely.
        assert_wasm_matches_interp("use rand; use math; X ~ unif(1, 2); log(X / 0) > 100", 28);
    }

    #[test]
    fn wasm_shared_draw_is_cse_not_independent() {
        // X + X reuses ONE draw per lane (mean 2*E[X]=1), proving the emitter memoizes shared nodes
        // rather than drawing twice. (Two draws would still give mean 1 but the structure differs;
        // the X - X == 0 check below is the decisive one.)
        assert_wasm_matches_interp("use rand; X ~ unif(0,1); X + X", 13);
        // X - X must be exactly 0 everywhere — only true if both references are the same draw.
        let (eng, id) = graph_of("use rand; X ~ unif(0,1); X - X");
        let (mean, _) = run_emitted(&emit(eng.graph(), id), 14, 8);
        assert_eq!(mean, 0.0, "X - X must be identically zero (shared draw)");
    }

    /// The gate-honoring [`emit_for`] emits every supported graph shape — RNG-bound, inlined
    /// transcendentals, call-bearing `pow` — and each must match the interpreter's mean.
    #[test]
    fn gate_and_distribution() {
        for (label, src) in [
            (
                "dice-sum",
                "use rand; A ~ unif_int(1,6); B ~ unif_int(1,6); A + B",
            ),
            (
                "normal-sum",
                "use rand; X ~ normal(0,1); Y ~ normal(0,1); X + Y",
            ),
            ("pow", "use rand; A ~ unif(1,2); B ~ unif(1,2); A ^ B"),
        ] {
            let (eng, id) = graph_of(src);
            let bytes = emit_for(eng.graph(), id, ENOUGH_DRAWS).expect("graph should emit");
            let (wasm_mean, count) = run_emitted(&bytes, 0xABCDEF, 64);
            let interp = moments(eng.graph(), id, count as usize, 0xABCDEF)
                .unwrap()
                .mean;
            assert!(
                (wasm_mean - interp).abs() < 0.05,
                "{label}: wasm={wasm_mean} interp={interp}"
            );
        }
    }

    /// Drive a multi-column joint kernel ([`emit_roots`]) through `wasmi`: run `batches` batches
    /// (advancing the lane cursor), return the `k` concatenated columns. The kernel writes column
    /// `r` at `out + r*BATCH*8` — the same layout `wasm_host::nz_kernel_run_cols` copies out.
    fn run_emitted_joint(bytes: &[u8], k: usize, seed: u64, batches: usize) -> Vec<Vec<f64>> {
        let engine = Engine::default();
        let module = WasmModule::new(&engine, bytes).expect("emitted module must validate");
        let mut store = Store::new(&engine, ());
        let mut linker = <Linker<()>>::new(&engine);
        linker.func_wrap("m", "atan", |x: f64| x.atan()).unwrap();
        linker.func_wrap("m", "round", |x: f64| x.round()).unwrap();
        linker
            .func_wrap("m", "pow", |a: f64, b: f64| a.powf(b))
            .unwrap();
        linker.func_wrap("m", "sin", |x: f64| x.sin()).unwrap();
        linker.func_wrap("m", "cos", |x: f64| x.cos()).unwrap();
        linker.func_wrap("m", "exp", |x: f64| x.exp()).unwrap();
        linker.func_wrap("m", "sqrt", |x: f64| x.sqrt()).unwrap();
        let instance = linker.instantiate_and_start(&mut store, &module).unwrap();
        let memory = instance.get_memory(&store, "memory").unwrap();
        let kernel = instance
            .get_typed_func::<(i32, i32, i32, i32, i32), ()>(&store, "kernel")
            .unwrap();
        let out_ptr = 4096i32;
        let key = Key::from_seed(seed);
        let mut cols = vec![Vec::new(); k];
        let mut out_bytes = vec![0u8; k * BATCH * 4];
        for b in 0..batches {
            let lane0 = (b * BATCH) as u32;
            kernel
                .call(
                    &mut store,
                    (
                        out_ptr,
                        BATCH as i32,
                        key.k0 as i32,
                        key.k1 as i32,
                        lane0 as i32,
                    ),
                )
                .unwrap();
            memory
                .read(&store, out_ptr as usize, &mut out_bytes)
                .unwrap();
            for (j, col) in cols.iter_mut().enumerate() {
                for chunk in out_bytes[j * BATCH * 4..(j + 1) * BATCH * 4].chunks_exact(4) {
                    col.push(f32::from_le_bytes(chunk.try_into().unwrap()) as f64);
                }
            }
        }
        cols
    }

    /// THE joint invariant, on the emitted multi-column kernel: roots sharing a source read the
    /// same per-lane draw.
    #[test]
    fn joint_kernel_shares_draws() {
        let mut g = RvGraph::default();
        let x = g.push(
            RvNode::Src(Source::Uniform(crate::dist::Uniform { lo: 0.0, hi: 1.0 })),
            crate::dist::RvKind::Num,
        );
        let two = g.push(RvNode::ConstNum(2.0), crate::dist::RvKind::Num);
        let x2 = g.push(RvNode::Binary(BinOp::Mul, x, two), crate::dist::RvKind::Num);
        let bytes =
            emit_for_roots(&g, &[x, x2], ENOUGH_DRAWS).expect("pure-unif joint cone should emit");
        let cols = run_emitted_joint(&bytes, 2, 11, 4);
        for i in 0..cols[0].len() {
            let (a, b) = (cols[0][i], cols[1][i]);
            assert!(
                (0.0..1.0).contains(&a),
                "lane {i}: unif draw out of range: {a}"
            );
            assert_eq!(b, 2.0 * a, "lane {i}: columns must pair on one shared draw");
        }
        assert!(cols[0].windows(2).any(|w| w[0] != w[1]), "draws must vary");
    }

    /// Joint kernel with a transcendental cone (single-stream) must match the interpreter in
    /// distribution per column — the multi-column twin of `assert_wasm_matches_interp`.
    #[test]
    fn joint_kernel_matches_interp_marginals() {
        let mut g = RvGraph::default();
        let z = g.push(
            RvNode::Src(Source::Normal {
                mu: 1.0,
                sigma: 2.0,
            }),
            crate::dist::RvKind::Num,
        );
        let one = g.push(RvNode::ConstNum(1.0), crate::dist::RvKind::Num);
        let z1 = g.push(RvNode::Binary(BinOp::Add, z, one), crate::dist::RvKind::Num);
        let bytes =
            emit_for_roots(&g, &[z, z1], ENOUGH_DRAWS).expect("normal joint cone should emit");
        let cols = run_emitted_joint(&bytes, 2, 12, 32);
        let n = cols[0].len() as f64;
        let (m0, m1) = (
            cols[0].iter().sum::<f64>() / n,
            cols[1].iter().sum::<f64>() / n,
        );
        assert!((m0 - 1.0).abs() < 0.05, "E[Z]≈1, got {m0}");
        assert!((m1 - 2.0).abs() < 0.05, "E[Z+1]≈2, got {m1}");
        for i in 0..cols[0].len() {
            // The pairing identity holds in the LANE type: `z + 1` is one f32 add (Track B), so
            // comparing against an f64 add of the widened draw would be off by a rounding step.
            assert_eq!(
                cols[1][i] as f32,
                cols[0][i] as f32 + 1.0f32,
                "lane {i} must pair"
            );
        }
    }

    /// The joint gate rejects an unsupported node anywhere in the union cone (here `Poisson` in the
    /// second root), exactly like the single-root gate.
    #[test]
    fn joint_gate_rejects_unsupported_union() {
        let mut g = RvGraph::default();
        let x = g.push(
            RvNode::Src(Source::Uniform(crate::dist::Uniform { lo: 0.0, hi: 1.0 })),
            crate::dist::RvKind::Num,
        );
        let p = g.push(
            RvNode::Src(Source::Poisson { lambda: 3.0 }),
            crate::dist::RvKind::Num,
        );
        assert!(
            emit_for_roots(&g, &[x, p], ENOUGH_DRAWS).is_none(),
            "a Poisson root must keep the whole joint pass on the interpreter"
        );
    }

    /// A const-table gather is a LEAF over its elems ([`crate::kernel::gather_class`]): a 10k-point
    /// `empirical`-shaped table takes no value slots and doesn't trip `MAX_CODEGEN_NODES` — the gate
    /// emits it, the table rides the active data segment after the output columns, the cone stays
    /// latency-bound (multi-stream), and the kernel reproduces the uniform-over-the-data mean.
    #[test]
    fn const_table_gather_emits_as_leaf() {
        let mut g = RvGraph::default();
        let elems: Vec<RvId> = (0..10_000)
            .map(|i| g.push(RvNode::ConstNum(i as f64), crate::dist::RvKind::Num))
            .collect();
        let idx = g.push(
            RvNode::Src(Source::UniformInt {
                lo: 0.0,
                hi: 9999.0,
            }),
            crate::dist::RvKind::Num,
        );
        let root = g.push(
            RvNode::Gather {
                elems: elems.into_boxed_slice(),
                index: idx,
            },
            crate::dist::RvKind::Num,
        );
        // The counted cone (= the wasm value-slot pool) is just {gather, index}.
        assert_eq!(crate::kernel::cone_size(&g, root), 2);
        let bytes = emit_for(&g, root, ENOUGH_DRAWS).expect("const-table gather should emit");
        let (mean, _) = run_emitted(&bytes, 42, 16);
        // E over unif_int(0, 9999) of table[i] = i is 4999.5; fixed seed, generous tolerance.
        assert!((mean - 4999.5).abs() < 100.0, "mean={mean}");
    }

    #[test]
    fn poisson_is_not_emitted() {
        // Poisson stays interpreter-only: the gate returns None (the browser would keep the interp).
        let (eng, id) = graph_of("use rand; K ~ poisson(3); K");
        assert!(!supported(eng.graph(), id));
        assert!(
            emit_for(eng.graph(), id, ENOUGH_DRAWS).is_none(),
            "Poisson must not be emitted"
        );
    }

    /// Dump an emitted kernel to disk so the JS host protocol can be validated against real bytes in
    /// a JS engine (see `packages/www`/the Node check). Ignored — run with an explicit out path:
    /// `NOISE_KERNEL_OUT=/tmp/k.wasm cargo test -p noise-core --release -- --ignored dump_kernel`
    #[test]
    #[ignore]
    fn dump_kernel() {
        let path = std::env::var("NOISE_KERNEL_OUT").unwrap_or_else(|_| "/tmp/kernel.wasm".into());
        let src = std::env::var("NOISE_KERNEL_SRC")
            .unwrap_or_else(|_| "use rand; A ~ unif_int(1,6); B ~ unif_int(1,6); A + B".into());
        let (eng, id) = graph_of(&src);
        let bytes = emit_for(eng.graph(), id, ENOUGH_DRAWS).expect("should emit");
        std::fs::write(&path, &bytes).unwrap();
        eprintln!("wrote {} bytes to {path}", bytes.len());
    }
}
