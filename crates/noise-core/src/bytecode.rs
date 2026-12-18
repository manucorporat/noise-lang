//! Lowering (sample-DAG → flat bytecode with CSE) and the columnar VM (PLAN.md
//! "Performance thesis").
//!
//! The RV expression compiles ONCE to a flat list of [`Inst`] over column registers. A
//! register is a contiguous `[f32; BATCH]` buffer (PLAN-PREGPU Track B: **lanes are f32**,
//! aggregation stays f64 — see [`crate::reduce`]). `run_batch` walks the instruction list,
//! filling each instruction's whole `dst` column before moving on — so one pass evaluates
//! `BATCH` draws, never tree-walking per draw. CSE via `HashMap<RvId, Reg>` guarantees a
//! shared sub-RV (e.g. `X` in `X + X`) compiles to ONE register/instruction, so both lanes
//! read the SAME per-batch draw.

use std::collections::HashMap;

use crate::ast::{BinOp, UnOp};
use crate::dist::{RvGraph, RvId, RvNode, Source};

/// Batch / column width. 4 KiB per f32 column (8 KiB before Track B halved the lane type):
/// small enough to stay in cache, large enough to amortize dispatch and give the autovectorizer
/// long runs. Always EVEN — the pair-shared draws (`rng::pair_ctr`) need every fill range to
/// start on an even lane, and every real range start is a multiple of this.
pub const BATCH: usize = 1024;

/// Register index into the column file.
pub type Reg = u32;

/// Register index into the **array** column file (`Program::arrays` gives each register's element
/// count; a runner allocates `n × BATCH` f64s per register). A separate namespace from [`Reg`] so
/// `Inst` stays `Copy` and the scalar file stays homogeneous.
pub type ArrReg = u32;

#[derive(Debug, Clone, Copy)]
pub enum Inst {
    Uniform {
        dst: Reg,
        src: u32,
        lo: f64,
        hi: f64,
    },
    UniformInt {
        dst: Reg,
        src: u32,
        lo: f64,
        hi: f64,
    },
    Normal {
        dst: Reg,
        src: u32,
        mu: f64,
        sigma: f64,
    },
    Exp {
        dst: Reg,
        src: u32,
        rate: f64,
    },
    Poisson {
        dst: Reg,
        src: u32,
        /// Per-program cell-stream ordinal (the Knuth loop's counter region).
        stream: u32,
        lambda: f64,
    },
    Geometric {
        dst: Reg,
        src: u32,
        p: f64,
    },
    ConstNum {
        dst: Reg,
        val: f64,
    },
    ConstBool {
        dst: Reg,
        val: f64,
    }, // 0.0 / 1.0
    /// Fill `dst` with host input slot `idx` — `input_values[idx] as f32` per lane. A uniform
    /// (PLAN-UNIFORM-INPUTS): the value is NOT baked into the program (so the compiled artifact is
    /// stable across input values), it is read from the runner's `input_values` slice at run time.
    Input {
        dst: Reg,
        idx: u32,
    },
    Un {
        dst: Reg,
        op: UnOp,
        a: Reg,
    },
    Bin {
        dst: Reg,
        op: BinOp,
        a: Reg,
        b: Reg,
    },
    /// Per-lane select: `dst = cond ? a : b` (lifted `if`).
    Select {
        dst: Reg,
        cond: Reg,
        a: Reg,
        b: Reg,
    },
    /// Per-lane gather: `dst = table[round(clamp(index))]`. `table` indexes `Program::gathers`
    /// (the element registers); `index` is the register holding the per-lane index. Kept out of
    /// `Inst` itself so the enum stays `Copy`.
    Gather {
        dst: Reg,
        table: u32,
        index: Reg,
    },
    /// Per-lane Fisher–Yates: fill array register `dst` (element count `n`) with an independent
    /// uniform permutation of `0..n` per lane. A SOURCE: consumes exactly `(n-1) × BATCH` RNG
    /// draws per batch (full batch, like every other source), via the same Lemire multiply-high
    /// bounded draw `fill_uniform_int` uses.
    Permutation {
        dst: ArrReg,
        /// Per-program cell-stream ordinal (see `rng::CellStream`).
        stream: u32,
        n: u32,
    },
    /// Per-lane Haar rotation: fill array register `dst` (element count `d²`, row-major
    /// `k = row·d + col`) with an independent random `d`×`d` orthonormal matrix per lane — `d²`
    /// iid `N(0,1)` draws via the same Box–Muller fill every `Normal` source uses, then modified
    /// Gram–Schmidt over the rows in place. A SOURCE: consumes exactly `2·⌈d²/2⌉ × BATCH` RNG
    /// draws per batch (Box–Muller consumes uniforms in pairs — a fixed count even when `d²` is
    /// odd; full batch, like every other source).
    Rotation {
        dst: ArrReg,
        /// Per-program cell-stream ordinal (see `rng::CellStream`).
        stream: u32,
        d: u32,
    },
    /// Per-lane read `dst = arr[round(clamp(index))]` of an array register — `Inst::Gather`'s
    /// exact index semantics (ties-away round; NaN → NaN; clamp into `0..n`), but the table is a
    /// per-lane *random* array instead of a list of element registers.
    ArrIndex {
        dst: Reg,
        arr: ArrReg,
        index: Reg,
    },
}

pub struct Program {
    pub insts: Vec<Inst>,
    pub n_regs: usize,
    pub root: Reg,
    /// Element-register tables for `Inst::Gather`, indexed by its `table` field.
    pub gathers: Vec<Box<[Reg]>>,
    /// Element count of each **array register** (`Inst::Permutation`/`Inst::ArrIndex`), indexed by
    /// [`ArrReg`]. A runner allocates `arrays[a] × BATCH` f32s per register, **lane-major**
    /// (`buf[k*n + j]` is lane `k`'s element `j`): the Fisher–Yates fill writes a whole lane's
    /// array at a time (contiguous swaps stay in one cache line for realistic `n`), where an
    /// element-major layout would stride every swap `BATCH × 8` bytes apart. The ArrIndex read of
    /// one element per lane strides either way, so the writer's layout wins.
    pub arrays: Vec<u32>,
}

/// Lower the transitive cone of `root` to flat bytecode.
///
/// Post-order DFS with a `HashMap<RvId, Reg>` memo: a shared `RvId` compiles to ONE register
/// and ONE instruction (CSE). Lowering allocates one register per distinct node; [`reuse_registers`]
/// then coalesces dead columns (PLAN-DROP-JIT D3b), so `n_regs` is the live-set peak, not the node
/// count.
pub fn compile(graph: &RvGraph, root: RvId) -> Program {
    let mut memo: HashMap<RvId, Reg> = HashMap::new();
    let mut arr_memo: HashMap<RvId, ArrReg> = HashMap::new();
    let mut insts: Vec<Inst> = Vec::new();
    let mut gathers: Vec<Box<[Reg]>> = Vec::new();
    let mut arrays: Vec<u32> = Vec::new();
    let ords = crate::kernel::source_ordinals(graph);
    let stream_ords = crate::kernel::cell_stream_ordinals(graph);
    let root_reg = lower(
        graph,
        root,
        &mut memo,
        &mut arr_memo,
        &mut insts,
        &mut gathers,
        &mut arrays,
        &stream_ords,
        &ords,
    );
    // Reuse dead columns (PLAN-DROP-JIT D3b): shrink `n_regs` from one-per-node to the live-set peak.
    let (n_regs, remap) = reuse_registers(&mut insts, &mut gathers, &[root_reg]);
    Program {
        n_regs,
        insts,
        root: remap[root_reg as usize],
        gathers,
        arrays,
    }
}

/// Lower several roots into ONE shared instruction stream (a single `lower` memo), then return the
/// program plus the register holding each root, in input order. The shared memo is the whole point:
/// any source feeding more than one root compiles to a *single* instruction, so every root reads the
/// **same** per-lane draw of it — i.e. the roots are sampled *jointly*. This is what makes a paired
/// statistic (covariance, correlation, a scatter point) correct: two separately-compiled roots would
/// place their shared sources at different stream positions and so would not pair lane-for-lane (the
/// same joint-sampling requirement as conditioning). `Program::root` is set to the first root (a
/// don't-care for multi-root reads, which index `regs` directly). Like [`compile`], this lowers the
/// raw graph (no simplify pass) so cross-root source sharing is preserved verbatim.
pub fn compile_roots(graph: &RvGraph, roots: &[RvId]) -> (Program, Vec<Reg>) {
    let mut memo: HashMap<RvId, Reg> = HashMap::new();
    let mut arr_memo: HashMap<RvId, ArrReg> = HashMap::new();
    let mut insts: Vec<Inst> = Vec::new();
    let mut gathers: Vec<Box<[Reg]>> = Vec::new();
    let mut arrays: Vec<u32> = Vec::new();
    // One ordinal map for the whole joint program, so a source shared by two roots draws ONE stream
    // — the property the joint drivers (`corr`, `scatter`) exist for.
    let ords = crate::kernel::source_ordinals(graph);
    let stream_ords = crate::kernel::cell_stream_ordinals(graph);
    let regs: Vec<Reg> = roots
        .iter()
        .map(|&r| {
            lower(
                graph,
                r,
                &mut memo,
                &mut arr_memo,
                &mut insts,
                &mut gathers,
                &mut arrays,
                &stream_ords,
                &ords,
            )
        })
        .collect();
    // Reuse dead columns (PLAN-DROP-JIT D3b), keeping EVERY root's column live to the reducer.
    let (n_regs, remap) = reuse_registers(&mut insts, &mut gathers, &regs);
    let regs: Vec<Reg> = regs.iter().map(|&r| remap[r as usize]).collect();
    let root = regs.first().copied().unwrap_or(0);
    (
        Program {
            n_regs,
            insts,
            root,
            gathers,
            arrays,
        },
        regs,
    )
}

/// Reuse a scalar column once its value is dead — a linear-scan register allocation over the finished
/// instruction stream (PLAN-DROP-JIT D3b).
///
/// First-cut lowering gives one column per graph node — hundreds on a wide plot/signal cone, most
/// dead long before the root. Here a column is freed after the **last** instruction that reads it and
/// handed to a later instruction's `dst`, so `n_regs` drops from the node count to the live-set peak
/// (tens). The interpreter's working set shrinks with it — a value written by one instruction stays in
/// cache for the next reader instead of being one of hundreds of columns streamed per batch.
///
/// **Values are unchanged.** The draw stream is keyed on the graph, not the register
/// ([`crate::kernel::source_ordinals`]); every elementwise op finishes reading its operands before `dst` is
/// written (it computes into a spare column that is then swapped in, or a scratch column for
/// gather), so a `dst` that reuses a just-freed operand's column is still correct. The bit-exact conformance suite (interp vs wasm) pins it.
///
/// Returns `(new_n_regs, remap)` with `remap[old] == new`; the caller remaps its root(s). Columns that
/// are never read (a shaped source's phantom scalar slot) are simply never allocated.
fn reuse_registers(
    insts: &mut [Inst],
    gathers: &mut [Box<[Reg]>],
    roots: &[Reg],
) -> (usize, Vec<Reg>) {
    let n = insts.len();
    // last_use[r] = last instruction that reads column r; a root is never freed (it must survive to
    // the reducer). Default `r` (defined at inst r, dead there if never read).
    let mut last_use: Vec<usize> = (0..n).collect();
    let mut ops: Vec<Reg> = Vec::new();
    for (j, inst) in insts.iter().enumerate() {
        ops.clear();
        scalar_operands(inst, gathers, &mut ops);
        for &r in &ops {
            last_use[r as usize] = j; // r < j: operands are lowered before their parent
        }
    }
    for &root in roots {
        last_use[root as usize] = usize::MAX;
    }

    // Linear scan: free an instruction's dead operands BEFORE allocating its `dst`, so `dst` can reuse
    // one in place. Builds `remap` without touching the instructions.
    let mut remap: Vec<Reg> = vec![Reg::MAX; n];
    let mut free: Vec<Reg> = Vec::new();
    let mut next: Reg = 0;
    let mut freed: Vec<Reg> = Vec::new();
    for i in 0..n {
        ops.clear();
        scalar_operands(&insts[i], gathers, &mut ops);
        freed.clear();
        for &r in &ops {
            // last-use here, and not already freed this instruction (an op read twice, e.g. `X*X`).
            if last_use[r as usize] == i && !freed.contains(&r) {
                freed.push(r);
                free.push(remap[r as usize]);
            }
        }
        if produces_scalar(&insts[i]) {
            remap[i] = free.pop().unwrap_or_else(|| {
                let p = next;
                next += 1;
                p
            });
        }
    }

    // Apply the remap: every instruction's dst + scalar operands, and every gather table's elements.
    for inst in insts.iter_mut() {
        apply_remap(inst, &remap);
    }
    for tbl in gathers.iter_mut() {
        for e in tbl.iter_mut() {
            *e = remap[*e as usize];
        }
    }
    (next as usize, remap)
}

/// Whether `inst` writes a **scalar** column (all but the array-valued sources, whose `dst` is an
/// [`ArrReg`]). A shaped source occupies an instruction slot but leaves its scalar column unwritten,
/// so it gets no physical column.
fn produces_scalar(inst: &Inst) -> bool {
    !matches!(inst, Inst::Permutation { .. } | Inst::Rotation { .. })
}

/// Push the **scalar** columns `inst` reads as operands (for a gather, the index plus every element
/// column of its table). Sources, constants, and the array-valued sources read none.
fn scalar_operands(inst: &Inst, gathers: &[Box<[Reg]>], out: &mut Vec<Reg>) {
    match inst {
        Inst::Un { a, .. } => out.push(*a),
        Inst::Bin { a, b, .. } => {
            out.push(*a);
            out.push(*b);
        }
        Inst::Select { cond, a, b, .. } => {
            out.push(*cond);
            out.push(*a);
            out.push(*b);
        }
        Inst::Gather { table, index, .. } => {
            out.push(*index);
            out.extend_from_slice(&gathers[*table as usize]);
        }
        Inst::ArrIndex { index, .. } => out.push(*index),
        _ => {}
    }
}

/// Rewrite `inst`'s scalar register fields (dst + operands) through `remap`. A gather's table elements
/// live in `gathers`, remapped separately; a shaped source's [`ArrReg`] `dst` and an `ArrIndex`'s
/// `arr` are a different namespace and untouched.
fn apply_remap(inst: &mut Inst, remap: &[Reg]) {
    let m = |r: &mut Reg| *r = remap[*r as usize];
    match inst {
        Inst::Uniform { dst, .. }
        | Inst::UniformInt { dst, .. }
        | Inst::Normal { dst, .. }
        | Inst::Exp { dst, .. }
        | Inst::Poisson { dst, .. }
        | Inst::Geometric { dst, .. }
        | Inst::ConstNum { dst, .. }
        | Inst::ConstBool { dst, .. }
        | Inst::Input { dst, .. } => m(dst),
        Inst::Un { dst, a, .. } => {
            m(a);
            m(dst);
        }
        Inst::Bin { dst, a, b, .. } => {
            m(a);
            m(b);
            m(dst);
        }
        Inst::Select { dst, cond, a, b } => {
            m(cond);
            m(a);
            m(b);
            m(dst);
        }
        Inst::Gather { dst, index, .. } => {
            m(index);
            m(dst);
        }
        Inst::ArrIndex { dst, index, .. } => {
            m(index);
            m(dst);
        }
        Inst::Permutation { .. } | Inst::Rotation { .. } => {}
    }
}

/// A worklist item for the iterative post-order lowering (below).
enum Task {
    /// First visit: schedule this node's emission after its children.
    Visit(RvId),
    /// Second visit: all children are lowered (in `memo`); emit this node's instruction.
    Emit(RvId),
}

/// Lower `id`'s cone into `insts`, memoizing each `RvId` → `Reg` (CSE).
///
/// **Iterative** post-order DFS with an explicit `Task` worklist, *not* recursion: a graph can be
/// hundreds of thousands of nodes deep (`cumsum(~[200000] noise_white(1))` builds a 200k-deep `Add`
/// chain), which would overflow a recursive lowerer's call stack and abort (finding A4). The
/// worklist models the same post-order — children emit before their parent, left operand before
/// right — so register numbering and instruction order are identical to the old recursive lowerer.
#[allow(clippy::too_many_arguments)] // the lowerer's full output state; a struct would just rename it
fn lower(
    graph: &RvGraph,
    id: RvId,
    memo: &mut HashMap<RvId, Reg>,
    arr_memo: &mut HashMap<RvId, ArrReg>,
    insts: &mut Vec<Inst>,
    gathers: &mut Vec<Box<[Reg]>>,
    arrays: &mut Vec<u32>,
    stream_ords: &[u32],
    ords: &[u32],
) -> Reg {
    if let Some(&reg) = memo.get(&id) {
        return reg;
    }
    let mut stack = vec![Task::Visit(id)];
    while let Some(task) = stack.pop() {
        match task {
            Task::Visit(id) => {
                if memo.contains_key(&id) {
                    continue;
                }
                // Emit `id` only after its children; push children in reverse so they pop (and so
                // emit) in operand order — matching the recursive lowerer's register assignment.
                stack.push(Task::Emit(id));
                let push_child = |stack: &mut Vec<Task>, c: RvId| {
                    if !memo.contains_key(&c) {
                        stack.push(Task::Visit(c));
                    }
                };
                match graph.node(id) {
                    RvNode::Src(_)
                    | RvNode::ConstNum(_)
                    | RvNode::ConstBool(_)
                    | RvNode::Input { .. }
                    | RvNode::Permutation { .. }
                    | RvNode::Rotation { .. }
                    // A shaped draw emits NOTHING (see the Emit arm): it owns a block of source
                    // ordinals, and its readers lower to ordinary scalar fills against that block.
                    // So it is a leaf — and `ArrElem` is one too, taking its recipe and ordinal
                    // straight from the graph rather than from an emitted parent.
                    | RvNode::ArrDraw { .. }
                    | RvNode::ArrElem { .. } => {}
                    RvNode::Unary(_, a) => push_child(&mut stack, *a),
                    RvNode::Binary(_, a, b) => {
                        push_child(&mut stack, *b);
                        push_child(&mut stack, *a);
                    }
                    RvNode::Select { cond, a, b } => {
                        push_child(&mut stack, *b);
                        push_child(&mut stack, *a);
                        push_child(&mut stack, *cond);
                    }
                    RvNode::Gather { elems, index } => {
                        push_child(&mut stack, *index);
                        for &e in elems.iter().rev() {
                            push_child(&mut stack, e);
                        }
                    }
                    RvNode::ArrIndex { arr, index } => {
                        push_child(&mut stack, *index);
                        push_child(&mut stack, *arr);
                    }
                    // G4c: `unroll_scans` expands every Scan into flat nodes before the interpreter
                    // lowers, so the interpreter never sees one — bit-for-bit today's DAG.
                    RvNode::Scan { .. } | RvNode::ScanOut { .. } | RvNode::Placeholder { .. } => {
                        unreachable!("Scan is unrolled before bytecode lowering (unroll_scans)")
                    }
                }
            }
            Task::Emit(id) => {
                if memo.contains_key(&id) {
                    continue; // reached via another path already
                }
                // Checked cast (finding B7): a truncating `as Reg` past 2³² instructions would alias
                // an unrelated register. Compile-time path (not per-lane), so `try_from` is free.
                let dst = Reg::try_from(insts.len()).expect("bytecode exceeded 2^32 instructions");
                match graph.node(id).clone() {
                    RvNode::Src(Source::Uniform(u)) => {
                        insts.push(Inst::Uniform {
                            dst,
                            src: ords[id.0 as usize],
                            lo: u.lo,
                            hi: u.hi,
                        });
                    }
                    RvNode::Src(Source::UniformInt { lo, hi }) => {
                        insts.push(Inst::UniformInt {
                            dst,
                            src: ords[id.0 as usize],
                            lo,
                            hi,
                        });
                    }
                    RvNode::Src(Source::Normal { mu, sigma }) => {
                        insts.push(Inst::Normal {
                            dst,
                            src: ords[id.0 as usize],
                            mu,
                            sigma,
                        });
                    }
                    RvNode::Src(Source::Exp { rate }) => insts.push(Inst::Exp {
                        dst,
                        src: ords[id.0 as usize],
                        rate,
                    }),
                    RvNode::Src(Source::Poisson { lambda }) => {
                        let stream = stream_ords[id.0 as usize];
                        insts.push(Inst::Poisson {
                            dst,
                            src: ords[id.0 as usize],
                            stream,
                            lambda,
                        });
                    }
                    RvNode::Src(Source::Geometric { p }) => insts.push(Inst::Geometric {
                        dst,
                        src: ords[id.0 as usize],
                        p,
                    }),
                    // The shaped-draw pair (PLAN-WEBGPU G-half). `ArrDraw` lowers to NOTHING: it is
                    // a pure ordinal-block owner, so it never occupies an instruction slot and
                    // never enters `memo` (nothing reads it — `ArrElem` gets its recipe and its
                    // ordinal straight from the graph). `ArrElem` lowers to exactly the fill its
                    // recipe's scalar `Src` lowers to, at ordinal `base + k` — so the interpreter's
                    // hot loop is bit-for-bit what it was before this node existed, and `~[n] d` is
                    // indistinguishable from n separate `~ d` draws.
                    //
                    // `continue` (not a pushed no-op): the `dst == insts.len()` register numbering
                    // invariant only requires that every pushed inst take the next slot, so a node
                    // that pushes nothing simply doesn't participate.
                    RvNode::ArrDraw { .. } => continue,
                    RvNode::ArrElem { arr, k } => {
                        let src = crate::kernel::elem_ordinal(ords, arr, k);
                        match crate::kernel::elem_source(graph, arr) {
                            Source::Uniform(u) => insts.push(Inst::Uniform {
                                dst,
                                src,
                                lo: u.lo,
                                hi: u.hi,
                            }),
                            Source::UniformInt { lo, hi } => {
                                insts.push(Inst::UniformInt { dst, src, lo, hi })
                            }
                            Source::Normal { mu, sigma } => insts.push(Inst::Normal {
                                dst,
                                src,
                                mu,
                                sigma,
                            }),
                            Source::Exp { rate } => insts.push(Inst::Exp { dst, src, rate }),
                            Source::Geometric { p } => insts.push(Inst::Geometric { dst, src, p }),
                            Source::Poisson { lambda } => {
                                let stream = crate::kernel::elem_stream(stream_ords, arr, k);
                                insts.push(Inst::Poisson {
                                    dst,
                                    src,
                                    stream,
                                    lambda,
                                });
                            }
                        }
                    }
                    RvNode::ConstNum(v) => insts.push(Inst::ConstNum { dst, val: v }),
                    RvNode::Input { idx } => insts.push(Inst::Input { dst, idx }),
                    RvNode::ConstBool(b) => insts.push(Inst::ConstBool {
                        dst,
                        val: if b { 1.0 } else { 0.0 },
                    }),
                    RvNode::Unary(op, a) => {
                        let ra = memo[&a];
                        insts.push(Inst::Un { dst, op, a: ra });
                    }
                    RvNode::Binary(op, a, b) => {
                        let (ra, rb) = (memo[&a], memo[&b]);
                        insts.push(Inst::Bin {
                            dst,
                            op,
                            a: ra,
                            b: rb,
                        });
                    }
                    RvNode::Select { cond, a, b } => {
                        let (rc, ra, rb) = (memo[&cond], memo[&a], memo[&b]);
                        insts.push(Inst::Select {
                            dst,
                            cond: rc,
                            a: ra,
                            b: rb,
                        });
                    }
                    RvNode::Gather { elems, index } => {
                        let table: Vec<Reg> = elems.iter().map(|e| memo[e]).collect();
                        let ri = memo[&index];
                        // Checked cast (finding B7): the gather-table index must not truncate.
                        let tbl = u32::try_from(gathers.len())
                            .expect("bytecode exceeded 2^32 gather tables");
                        gathers.push(table.into_boxed_slice());
                        insts.push(Inst::Gather {
                            dst,
                            table: tbl,
                            index: ri,
                        });
                    }
                    RvNode::Permutation { n } => {
                        // An array-valued source: its result lives in an ARRAY register, but it
                        // still occupies one instruction slot, so the `dst == inst index` numbering
                        // that lowering relies on holds — the scalar column at `dst` is simply never
                        // written (and `reuse_registers` then gives it no physical column at all).
                        // `arr_memo` maps the node to its array register for the ArrIndex readers.
                        let a = ArrReg::try_from(arrays.len())
                            .expect("bytecode exceeded 2^32 array registers");
                        arrays.push(n);
                        arr_memo.insert(id, a);
                        let stream = stream_ords[id.0 as usize];
                        insts.push(Inst::Permutation { dst: a, stream, n });
                    }
                    RvNode::Rotation { d } => {
                        // Same array-valued-source shape as Permutation: one instruction slot (the
                        // scalar column at `dst` stays unwritten, so `reuse_registers` gives it no
                        // physical column), result in a fresh `d²`-element array register.
                        let a = ArrReg::try_from(arrays.len())
                            .expect("bytecode exceeded 2^32 array registers");
                        arrays.push(d * d);
                        arr_memo.insert(id, a);
                        let stream = stream_ords[id.0 as usize];
                        insts.push(Inst::Rotation { dst: a, stream, d });
                    }
                    RvNode::ArrIndex { arr, index } => {
                        let (a, ri) = (arr_memo[&arr], memo[&index]);
                        insts.push(Inst::ArrIndex {
                            dst,
                            arr: a,
                            index: ri,
                        });
                    }
                    // G4c: the interpreter unrolls a Scan into the flat instruction stream (below).
                    // These arms don't fit the one-inst-per-Emit shape, so they're handled specially
                    // and never reach here — see the note. (Wired in the next step.)
                    RvNode::Scan { .. } | RvNode::ScanOut { .. } | RvNode::Placeholder { .. } => {
                        unreachable!("G4c Scan lowering not yet wired")
                    }
                }
                memo.insert(id, dst);
            }
        }
    }
    memo[&id]
}

thread_local! {
    /// The elementwise instructions' output column, parked here between batches so a batch costs
    /// no allocation. Any `BATCH`-long column will do — its contents are fully overwritten before
    /// they are read — and it changes identity on every swap with a register.
    static SPARE_COLUMN: std::cell::Cell<Option<Box<[f32]>>> = const { std::cell::Cell::new(None) };
}

/// The spare column as the fixed-size array the column kernels write.
#[inline(always)]
fn spare_column(spare: &mut Box<[f32]>) -> &mut [f32; BATCH] {
    (&mut spare[..])
        .try_into()
        .expect("register columns are BATCH lanes long")
}

/// Run one batch: fill every register column for `BATCH` lanes by walking the instructions.
///
/// Because first-cut allocation is one-register-per-node, `dst` is always distinct from
/// `a`/`b`. We borrow per-iteration scalars (not slices) so the borrow checker is satisfied
/// without splitting the register vector.
///
/// `arrs` is the **array register file** (one `arrays[a] × BATCH` buffer per [`ArrReg`], sized by
/// `Program::arrays`) — a separate parameter, not part of `regs`, so the scalar file stays
/// uniform-width and programs without array nodes pass `&mut []` for free.
pub fn run_batch(
    program: &Program,
    regs: &mut [Box<[f32]>],
    arrs: &mut [Box<[f32]>],
    key: crate::rng::Key,
    lane0: u32,
    inputs: &[f64],
) {
    use crate::rng;
    // One spare column per thread, parked between batches (see the elementwise arms below).
    let mut spare = SPARE_COLUMN
        .take()
        .unwrap_or_else(|| vec![0.0f32; BATCH].into_boxed_slice());
    for inst in &program.insts {
        match *inst {
            Inst::Uniform { dst, src, lo, hi } => {
                rng::fill_uniform(key, src, lane0, lo, hi, &mut regs[dst as usize]);
            }
            Inst::UniformInt { dst, src, lo, hi } => {
                rng::fill_uniform_int(key, src, lane0, lo, hi, &mut regs[dst as usize]);
            }
            Inst::Normal {
                dst,
                src,
                mu,
                sigma,
            } => {
                rng::fill_normal(key, src, lane0, mu, sigma, &mut regs[dst as usize]);
            }
            Inst::Exp { dst, src, rate } => {
                rng::fill_exp(key, src, lane0, rate, &mut regs[dst as usize]);
            }
            Inst::Poisson {
                dst,
                src,
                stream,
                lambda,
            } => {
                rng::fill_poisson(key, src, stream, lane0, lambda, &mut regs[dst as usize]);
            }
            Inst::Geometric { dst, src, p } => {
                rng::fill_geometric(key, src, lane0, p, &mut regs[dst as usize]);
            }
            // The graph's constants are f64 (deterministic values stay f64); a lane holds
            // `val as f32` — the same rounding both emitters bake into their f32 constants.
            // A magnitude past f32's range becomes ±inf here: a documented Track B boundary.
            Inst::ConstNum { dst, val } => {
                for x in regs[dst as usize].iter_mut() {
                    *x = val as f32;
                }
            }
            Inst::ConstBool { dst, val } => {
                for x in regs[dst as usize].iter_mut() {
                    *x = val as f32;
                }
            }
            // A host input uniform: fill the column with the current value of slot `idx`, read from
            // the runner's `input_values` slice (PLAN-UNIFORM-INPUTS). The value is `input::real`'s
            // resolved f64 rounded to f32 — the SAME `val as f32` the old baked `ConstNum` lane held,
            // so results are bit-identical to the baked-const behavior. An out-of-range idx (a stale
            // program run against a shorter values slice) degrades to 0.0 rather than panicking.
            Inst::Input { dst, idx } => {
                // `val as f32` — the SAME narrowing `Inst::ConstNum` applies to a baked constant, so
                // the lane is bit-identical to the old baked-const behavior (PLAN-UNIFORM-INPUTS).
                let v = inputs.get(idx as usize).copied().unwrap_or(0.0) as f32;
                for x in regs[dst as usize].iter_mut() {
                    *x = v;
                }
            }
            // The three elementwise arms compute into the spare column and then SWAP it with
            // `dst` — a pointer swap, since registers are boxed columns (see `un_column`).
            // Register reuse means `dst` may BE an operand; the spare is what lets the kernels
            // read plain shared slices that cannot alias their output — the precondition for the
            // per-op loops to vectorize. `dst`'s old column becomes the next spare.
            Inst::Un { dst, op, a } => {
                un_column(op, &regs[a as usize], spare_column(&mut spare));
                std::mem::swap(&mut regs[dst as usize], &mut spare);
            }
            Inst::Bin { dst, op, a, b } => {
                bin_column(
                    op,
                    &regs[a as usize],
                    &regs[b as usize],
                    spare_column(&mut spare),
                );
                std::mem::swap(&mut regs[dst as usize], &mut spare);
            }
            Inst::Select { dst, cond, a, b } => {
                select_column(
                    &regs[cond as usize],
                    &regs[a as usize],
                    &regs[b as usize],
                    spare_column(&mut spare),
                );
                std::mem::swap(&mut regs[dst as usize], &mut spare);
            }
            Inst::Gather { dst, table, index } => {
                // Per lane: round the index, clamp into `0..len`, copy that element's lane value.
                // Gather to a scratch column first so the immutable element reads don't alias the
                // mutable `dst` write (one-register-per-node guarantees they're distinct anyway).
                //
                // NaN index → NaN result (finding B5). A NaN index selects no element, so the honest
                // answer is NaN — propagating it the way every other IEEE op here does. This is a
                // SEMANTIC CHOICE: the previous code let `NaN as usize == 0` silently read element 0,
                // fabricating a real value from an undefined index. (±inf still clamp to the ends:
                // `-inf` below `0`, `+inf` at/above `last`, which is the sensible saturating read.)
                let tbl = &program.gathers[table as usize];
                let last = tbl.len() - 1; // `gathers` never holds an empty table (eval rejects it)
                let index = index as usize;
                let mut scratch = [0.0f32; BATCH];
                for k in 0..BATCH {
                    let raw = regs[index][k].round();
                    if raw.is_nan() {
                        scratch[k] = f32::NAN;
                        continue;
                    }
                    let i = if raw <= 0.0 {
                        0
                    } else if raw as usize >= last {
                        last
                    } else {
                        raw as usize
                    };
                    scratch[k] = regs[tbl[i] as usize][k];
                }
                regs[dst as usize].copy_from_slice(&scratch);
            }
            Inst::Permutation { dst, stream, n } => {
                // Per lane: identity, then Fisher–Yates high-to-low with the same Lemire
                // multiply-high bounded draw `fill_uniform_int` uses (48 consumed bits, bias ≤
                // count/2⁴⁸), drawing from the lane's `CellStream` chain. Lane-major
                // (`buf[k*n + j]`, see `Program::arrays`): the shuffle's swaps stay within lane
                // `k`'s contiguous n-element run. Per-cell keying makes consumption a pure
                // function of `(lane, src)` — partial batches can't change the stream.
                let n = n as usize;
                let buf = &mut arrs[dst as usize];
                for k in 0..BATCH {
                    let mut draws = rng::CellStream::new(key, stream, lane0.wrapping_add(k as u32));
                    let lane = &mut buf[k * n..(k + 1) * n];
                    for (j, x) in lane.iter_mut().enumerate() {
                        *x = j as f32;
                    }
                    for j in (1..n).rev() {
                        let i = draws.next_bounded(j as u64 + 1) as usize;
                        lane.swap(i, j);
                    }
                }
            }
            Inst::Rotation { dst, stream, d } => {
                // Per lane: fill the lane's contiguous `d²` run (row-major, `m[r*d + c]`) with iid
                // standard normals from the lane's `CellStream` chain, then modified Gram–Schmidt the
                // rows in place — subtract each earlier (already unit) row's projection, then
                // normalize. Per-cell keying makes consumption a pure function of `(lane, src)`, so a
                // partial batch can't change the stream. A zero-norm row (probability 0 for Gaussians)
                // yields inf/NaN, the same IEEE answer the graph-level `normalize` produced.
                //
                // **All f32 (PLAN-WEBGPU G4b).** This mirrors the WGSL rotation kernel — the same
                // 24-bit uniforms, the same Box–Muller pairing (two u48 draws feed both branches,
                // cos → even entry, sin → odd), the same MGS loop order — so the two backends draw
                // the same rotation to within f32 rounding: transcendental ULPs, FMA, and (since
                // the orthonormalization went algebraic, see `gram_schmidt_rows`) the summation
                // order of its dot products. The Gaussian SEED draws in the fills' arithmetic
                // (`rng::FillArith`: lenient natively, the strict reference on wasm32). The
                // interpreter used to run this in f64 scratch (orthonormality ~1e-7 vs f32's ~2e-5),
                // but the lane type is f32 everywhere else and the extra precision changed no result:
                // turboquant's b=1 distortion is 0.347221 either way. Keeping it f32 makes rotation
                // consistent with the rest of the engine and lets the GPU take turboquant without a
                // precision fork (the f64 reference lives in git history if it is ever wanted back).
                // The whole per-batch fill lives in `fill_rotation`, out of line like the other
                // column kernels.
                fill_rotation(key, stream, d as usize, lane0, &mut arrs[dst as usize]);
            }
            Inst::ArrIndex { dst, arr, index } => {
                // Per lane: `Inst::Gather`'s exact index semantics (ties-away `round`; NaN index →
                // NaN, never element 0; `raw <= 0` → 0; `>= last` → last), reading lane `k`'s own
                // array (`buf[k*n + i]`) instead of an element register's lane. Scratch first so
                // the `regs[index]` read can't alias the `regs[dst]` write.
                let buf = &arrs[arr as usize];
                let n = buf.len() / BATCH; // never 0: eval builds no zero-length array node
                let last = n - 1;
                let index = index as usize;
                let mut scratch = [0.0f32; BATCH];
                for k in 0..BATCH {
                    let raw = regs[index][k].round();
                    if raw.is_nan() {
                        scratch[k] = f32::NAN;
                        continue;
                    }
                    let i = if raw <= 0.0 {
                        0
                    } else if raw as usize >= last {
                        last
                    } else {
                        raw as usize
                    };
                    scratch[k] = buf[k * n + i];
                }
                regs[dst as usize].copy_from_slice(&scratch);
            }
        }
    }
    SPARE_COLUMN.set(Some(spare));
}

/// One column through a unary op: `out[k] = apply_un(op, a[k])`.
///
/// The `match` on `op` is **outside** the lane loop — one arm per variant, each a monomorphic
/// loop over two plain slices — so every op the target has a vector instruction for (`neg`,
/// `sqrt`, `floor`, the comparisons…) compiles to SIMD, and the libm-backed ones (`atan`, `exp`)
/// at least lose the per-lane dispatch. The arms all call the one shared scalar kernel
/// ([`apply_un`]) with a constant `op`, so there is still exactly one definition of each op and
/// the results are bit-identical to the per-lane form by construction.
///
/// This used to be `for k in 0..BATCH { regs[dst][k] = apply_un(op, regs[a][k]) }` inline in
/// [`run_batch`]. Written like that the compiler could prove nothing: `regs[dst]` might alias
/// `regs[a]` (and, as far as LLVM can tell, the `Box` pointers themselves), so it reloaded both
/// column pointers, re-checked both bounds and re-dispatched on `op` through a jump table **for
/// every lane** — scalar code, ~0.7 ns per lane per instruction. (IEEE semantics were never what
/// blocked this loop, which is why Rust's algebraic float ops would not have helped it: an
/// elementwise op has no order to relax.)
#[inline(never)]
fn un_column(op: UnOp, a: &[f32], out: &mut [f32; BATCH]) {
    use crate::approx::{cos_library_f32, cos_poly_f32, sin_library_f32, sin_poly_f32};
    macro_rules! arms {
        ($($v:ident),*) => {
            match op {
                // The two polynomial ufuncs get the two-pass form (see `trig_column`); the pair
                // `(poly, library)` is exactly what `apply_un` → `approx::{sin,cos}_f32` selects
                // between per lane.
                UnOp::Sin => trig_column(a, out, sin_poly_f32, sin_library_f32),
                UnOp::Cos => trig_column(a, out, cos_poly_f32, cos_library_f32),
                $(UnOp::$v => map1(a, out, |x| apply_un(UnOp::$v, x)),)*
            }
        };
    }
    arms!(Neg, Not, Atan, Sign, Round, Floor, Ceil, Exp, Ln, Sqrt)
}

/// A `sin`/`cos` column in two passes, bit-identical to `approx::{sin,cos}_f32` per lane:
///
/// 1. the range-reduced polynomial on **every** lane — straight-line arithmetic, so it vectorizes —
///    while OR-ing together "is any lane outside the polynomial's domain";
/// 2. only if one was: overwrite exactly those lanes with the f64 library fallback.
///
/// The one-pass form (`if |x| >= TRIG_MAX { library(x) } else { poly(x) }` per lane) cannot
/// vectorize around the call, and letting the compiler if-convert it is worse: it speculates the
/// library call onto every lane (see [`crate::approx::cos_library_f32`]). Out-of-range arguments
/// are the rare case (`sin(1e12·X)`), so pass 2 almost never runs.
#[inline(always)]
fn trig_column(
    a: &[f32],
    out: &mut [f32; BATCH],
    poly: impl Fn(f32) -> f32,
    library: impl Fn(f32) -> f32,
) {
    let out_of_range = |x: f32| x.abs() >= crate::approx::TRIG_MAX_F32;
    let mut any_out = false;
    for (o, &x) in out.iter_mut().zip(a) {
        *o = poly(x);
        any_out |= out_of_range(x);
    }
    if any_out {
        for (o, &x) in out.iter_mut().zip(a) {
            if out_of_range(x) {
                *o = library(x);
            }
        }
    }
}

/// One column through a binary op: `out[k] = apply_bin(op, a[k], b[k])` — [`un_column`]'s shape,
/// dispatching once per column on `op` (exhaustive: a new `BinOp` fails to compile here until it
/// is listed).
#[inline(never)]
fn bin_column(op: BinOp, a: &[f32], b: &[f32], out: &mut [f32; BATCH]) {
    macro_rules! arms {
        ($($v:ident),*) => {
            match op {
                $(BinOp::$v => map2(a, b, out, |x, y| apply_bin(BinOp::$v, x, y)),)*
            }
        };
    }
    arms!(Add, Sub, Mul, Div, Mod, Pow, Eq, Ne, Lt, Gt, Le, Ge, And, Or)
}

/// One column through a per-lane select: `out[k] = if cond[k] != 0 { a[k] } else { b[k] }`.
#[inline(never)]
fn select_column(cond: &[f32], a: &[f32], b: &[f32], out: &mut [f32; BATCH]) {
    for (((o, &c), &x), &y) in out.iter_mut().zip(cond).zip(a).zip(b) {
        *o = if c != 0.0f32 { x } else { y };
    }
}

#[inline(always)]
fn map1(a: &[f32], out: &mut [f32; BATCH], f: impl Fn(f32) -> f32) {
    for (o, &x) in out.iter_mut().zip(a) {
        *o = f(x);
    }
}

#[inline(always)]
fn map2(a: &[f32], b: &[f32], out: &mut [f32; BATCH], f: impl Fn(f32, f32) -> f32) {
    for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
        *o = f(x, y);
    }
}

/// [`Inst::Rotation`] for one batch: per lane, fill a `d×d` scratch matrix with iid standard
/// normals from the lane's [`crate::rng::CellStream`] chain (Box–Muller in f32, strict ops —
/// matching `wgsl_emit`'s rotation fill: `u1` from the top 24 bits of the first u48, `+0.5` keeping
/// it off zero so `ln` is safe, `u2` from the second; theta ∈ [0, 2π) stays inside
/// `approx::TRIG_MAX_F32`), orthonormalize its rows ([`gram_schmidt_rows`]), and copy it into the
/// lane's contiguous `d²` run of `buf` (lane-major, row-major within a lane).
#[inline(never)]
fn fill_rotation(key: crate::rng::Key, stream: u32, d: usize, lane0: u32, buf: &mut [f32]) {
    type A = crate::rng::FillArith;
    use crate::approx::Arith;
    const SCALE24: f32 = 1.0 / (1u32 << 24) as f32;
    let dd = d * d;
    let mut m = vec![0.0f32; dd];
    for k in 0..BATCH {
        let mut draws = crate::rng::CellStream::new(key, stream, lane0.wrapping_add(k as u32));
        let mut e = 0;
        while e < dd {
            let hi0 = (draws.next_u48() >> 24) as u32;
            let hi1 = (draws.next_u48() >> 24) as u32;
            let u1 = (hi0 as f32 + 0.5) * SCALE24;
            let r = A::mul(-2.0, crate::approx::ln_normal_in::<A>(u1)).sqrt();
            let theta = std::f32::consts::TAU * (hi1 as f32 * SCALE24);
            let (sin, cos) = crate::approx::sin_cos_in::<A>(theta);
            m[e] = A::mul(r, cos);
            if e + 1 < dd {
                m[e + 1] = A::mul(r, sin);
            }
            e += 2;
        }
        gram_schmidt_rows(&mut m, d);
        buf[k * dd..(k + 1) * dd].copy_from_slice(&m);
    }
}

/// Modified Gram–Schmidt over the rows of a row-major `d×d` matrix, in place: subtract each
/// earlier (already unit) row's projection from row `r`, then normalize it. This is
/// [`Inst::Rotation`]'s per-lane orthonormalization — `O(d³)` multiply-adds, the hot loop of
/// `rand::rotation`.
///
/// The float ops are **algebraic** (`algebraic_*`, stable since Rust 1.98). A dot product written
/// with strict IEEE ops is one serial chain of `d` dependent adds — the compiler may not reorder
/// it, so it can neither vectorize it nor fuse the multiply into the add. Algebraic ops grant
/// both: on aarch64 the dot becomes NEON `fmla` over four f32 lanes. Rows are borrowed as slices
/// (`split_at_mut` + `chunks_exact`) rather than indexed as `m[r*d + c]`, which hands LLVM the
/// two facts it needs to use that licence — the rows don't alias, and no index is out of bounds.
/// Each half alone is worth little (measured on an M4 Pro at `d = 20`: algebraic ops on the
/// indexed loops 1.4×, slices with strict ops 1.1×); together 1.85×, growing with `d` (3.7× at
/// `d = 64`), because the win is per dot product and those lengthen with `d`.
///
/// Why this is the right place for lenient arithmetic: the result is *defined* only up to f32
/// rounding already (a random orthonormal basis; the GPU kernel computes the same thing with its
/// own FMA choices, and the conformance tolerance covers both), no other backend lowers it on the
/// CPU (`kernel::supported` keeps `Rotation` interpreter-only, in the browser too), and the
/// orthonormality error is unchanged (max `|QQᵀ − I|` ≈ 5e-7 at `d = 20` either way).
///
/// `#[inline(never)]`: one machine-code copy, so a lane's rotation is the same bits whichever
/// batch position or thread computes it (the std docs allow algebraic results to differ between
/// inlined copies of the same source).
#[inline(never)]
fn gram_schmidt_rows(m: &mut [f32], d: usize) {
    debug_assert_eq!(m.len(), d * d);
    for r in 0..d {
        // Rows `0..r` are finished (read-only); row `r` is the one being orthonormalized.
        let (done, rest) = m.split_at_mut(r * d);
        let row = &mut rest[..d];
        for prev in done.chunks_exact(d) {
            let mut dot = 0.0f32;
            for (a, b) in row.iter().zip(prev) {
                dot = dot.algebraic_add(a.algebraic_mul(*b));
            }
            for (a, b) in row.iter_mut().zip(prev) {
                *a = a.algebraic_sub(dot.algebraic_mul(*b));
            }
        }
        let mut normsq = 0.0f32;
        for a in row.iter() {
            normsq = normsq.algebraic_add(a.algebraic_mul(*a));
        }
        // A zero-norm row (probability 0 for Gaussians) still yields inf/NaN: algebraic division
        // may become a reciprocal multiply, but it does not assume a finite, non-zero divisor.
        let inv = 1.0f32.algebraic_div(normsq.sqrt());
        for a in row.iter_mut() {
            *a = a.algebraic_mul(inv);
        }
    }
}

/// Scalar unary op over a **lane value** (f32 — PLAN-PREGPU Track B). `Not` is logical not over a
/// 0/1 bool column.
///
/// The ops with no pinnable f32 form — `atan`, `round`, `exp` — compute in f64 and round back
/// (never `f32::atan`, i.e. `atanf`). That is the cross-backend contract: the interpreter promotes,
/// calls and demotes, and the wasm module imports the f64 `Math.*` around an
/// `f64.promote`/`f32.demote` pair, so all backends agree bit-for-bit. `sin`/`cos`/`ln` are the
/// shared `approx` f32 polynomials both emitters inline; `sqrt`/`floor`/`ceil` are native f32
/// instructions (correctly rounded, hence identical everywhere).
#[inline]
fn apply_un(op: UnOp, x: f32) -> f32 {
    match op {
        UnOp::Neg => -x,
        UnOp::Not => {
            if x == 0.0 {
                1.0
            } else {
                0.0
            }
        }
        UnOp::Sin => crate::approx::sin_f32(x),
        UnOp::Cos => crate::approx::cos_f32(x),
        UnOp::Atan => (x as f64).atan() as f32,
        // sign: -1 / 0 / +1 (0 at exactly zero, unlike signum which is ±1 at ±0.0).
        UnOp::Sign => (x > 0.0) as i32 as f32 - (x < 0.0) as i32 as f32,
        UnOp::Round => (x as f64).round() as f32,
        UnOp::Floor => x.floor(),
        UnOp::Ceil => x.ceil(),
        UnOp::Exp => (x as f64).exp() as f32,
        UnOp::Ln => crate::approx::ln_guarded_f32(x),
        // IEEE sqrt (correctly rounded, so the native sqrt instructions in both code generators
        // are bit-identical to this): sqrt(-0.0) = -0.0, sqrt(x<0) = NaN (incl. -inf).
        UnOp::Sqrt => x.sqrt(),
    }
}

/// Scalar binary op over lane values (f32). Comparisons produce 0.0/1.0 columns (the bool
/// convention from PLAN.md, pre-wiring Phase 3's `P()`).
#[inline]
fn apply_bin(op: BinOp, a: f32, b: f32) -> f32 {
    // The single shared lane kernel (finding F4) — the same `num::` definition both emitters
    // transcribe, so the VM can never drift from them.
    crate::num::fold_binop_f32(op, a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dist::{RvGraph, RvId, RvKind, RvNode, Source, Uniform};

    /// The column kernels (`un_column` / `bin_column` / `select_column`) are a *reshaping* of the
    /// per-lane scalar kernels — dispatch hoisted out of the lane loop so it can vectorize — and
    /// must agree with them **bit for bit** on every op, including the values a vectorized or
    /// two-pass loop could plausibly get wrong: NaN, ±inf, ±0, subnormals, arguments on both
    /// sides of the trig range guard, and negative `ln`/`sqrt` inputs.
    #[test]
    fn column_kernels_match_the_scalar_kernels_bit_for_bit() {
        let edge = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -2.5,
            3.0,
            1e-40, // subnormal
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1023.9,  // just inside the trig polynomial's range
            1024.0,  // exactly at the guard → library fallback
            -1024.5, // past it
            1e12,
            std::f32::consts::PI,
        ];
        // Two columns cycling through the edge values at coprime strides (so every pair meets),
        // mixed with ordinary pseudo-random draws.
        let mut z = 0x9E37_79B9u64;
        let mut rnd = move || {
            z = z
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((z >> 40) as f32) * (1.0 / (1u32 << 24) as f32) * 40.0 - 20.0
        };
        let (mut a, mut b, mut c) = ([0.0f32; BATCH], [0.0f32; BATCH], [0.0f32; BATCH]);
        for k in 0..BATCH {
            a[k] = if k % 3 == 0 {
                rnd()
            } else {
                edge[k % edge.len()]
            };
            b[k] = if k % 5 == 0 {
                rnd()
            } else {
                edge[(k / edge.len() + k) % edge.len()]
            };
            c[k] = edge[(k * 7) % edge.len()]; // select condition: zeros, non-zeros and NaN
        }

        for op in [
            UnOp::Neg,
            UnOp::Not,
            UnOp::Sin,
            UnOp::Cos,
            UnOp::Atan,
            UnOp::Sign,
            UnOp::Round,
            UnOp::Floor,
            UnOp::Ceil,
            UnOp::Exp,
            UnOp::Ln,
            UnOp::Sqrt,
        ] {
            let mut out = [0.0f32; BATCH];
            un_column(op, &a, &mut out);
            for k in 0..BATCH {
                assert_eq!(
                    out[k].to_bits(),
                    apply_un(op, a[k]).to_bits(),
                    "{op:?}({}) at lane {k}",
                    a[k]
                );
            }
        }
        for op in [
            BinOp::Add,
            BinOp::Sub,
            BinOp::Mul,
            BinOp::Div,
            BinOp::Mod,
            BinOp::Pow,
            BinOp::Eq,
            BinOp::Ne,
            BinOp::Lt,
            BinOp::Gt,
            BinOp::Le,
            BinOp::Ge,
            BinOp::And,
            BinOp::Or,
        ] {
            let mut out = [0.0f32; BATCH];
            bin_column(op, &a, &b, &mut out);
            for k in 0..BATCH {
                assert_eq!(
                    out[k].to_bits(),
                    apply_bin(op, a[k], b[k]).to_bits(),
                    "{} {op:?} {} at lane {k}",
                    a[k],
                    b[k]
                );
            }
        }
        let mut out = [0.0f32; BATCH];
        select_column(&c, &a, &b, &mut out);
        for k in 0..BATCH {
            let want = if c[k] != 0.0 { a[k] } else { b[k] };
            assert_eq!(out[k].to_bits(), want.to_bits(), "select at lane {k}");
        }
    }

    /// `dst` may be one of an instruction's own operands (register reuse): the compute-into-spare-
    /// then-swap in `run_batch` must give the same column as reading the operands first.
    #[test]
    fn elementwise_instructions_are_correct_when_dst_aliases_an_operand() {
        let program = Program {
            insts: vec![
                Inst::Bin {
                    dst: 0,
                    op: BinOp::Sub,
                    a: 1,
                    b: 0,
                },
                Inst::Un {
                    dst: 1,
                    op: UnOp::Neg,
                    a: 1,
                },
                Inst::Select {
                    dst: 2,
                    cond: 2,
                    a: 0,
                    b: 1,
                },
            ],
            n_regs: 3,
            root: 0,
            gathers: Vec::new(),
            arrays: Vec::new(),
        };
        let col = |f: fn(usize) -> f32| -> Box<[f32]> { (0..BATCH).map(f).collect() };
        let mut regs = vec![
            col(|k| k as f32),
            col(|k| 2.0 * k as f32 + 1.0),
            col(|k| (k % 2) as f32),
        ];
        run_batch(
            &program,
            &mut regs,
            &mut [],
            crate::rng::Key::from_seed(0),
            0,
            &[],
        );
        for k in 0..BATCH {
            let (r0, r1) = (k as f32, 2.0 * k as f32 + 1.0);
            assert_eq!(regs[0][k], r1 - r0, "r0 = r1 - r0 at lane {k}");
            assert_eq!(regs[1][k], -r1, "r1 = -r1 at lane {k}");
            let want = if k % 2 != 0 { r1 - r0 } else { -r1 };
            assert_eq!(regs[2][k], want, "r2 = select(r2, r0, r1) at lane {k}");
        }
    }

    #[test]
    fn cse_shares_a_repeated_subexpression() {
        // X + X: the shared `X` must compile to ONE draw (CSE), not two.
        let mut g = RvGraph::default();
        let x = g.push(
            RvNode::Src(Source::Uniform(Uniform { lo: 0.0, hi: 1.0 })),
            RvKind::Num,
        );
        let sum = g.push(RvNode::Binary(BinOp::Add, x, x), RvKind::Num);
        let prog = compile(&g, sum);
        let draws = prog
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::Uniform { .. }))
            .count();
        assert_eq!(draws, 1, "X must be shared (CSE): one draw, not two");
        // Register liveness reuse (D3b) then collapses the whole `X + X` to a single in-place column:
        // X is dead after the Add reads it, so the Add reuses X's column (`regs[0] = regs[0]+regs[0]`).
        assert_eq!(prog.n_regs, 1, "the Add reuses X's dead column in place");
    }

    #[test]
    fn comparison_and_logical_kernels_yield_0_or_1() {
        assert_eq!(apply_bin(BinOp::Lt, 1.0, 2.0), 1.0);
        assert_eq!(apply_bin(BinOp::Lt, 2.0, 1.0), 0.0);
        assert_eq!(apply_bin(BinOp::Eq, 3.0, 3.0), 1.0);
        assert_eq!(apply_bin(BinOp::Ne, 3.0, 3.0), 0.0);
        assert_eq!(apply_bin(BinOp::And, 1.0, 0.0), 0.0);
        assert_eq!(apply_bin(BinOp::And, 1.0, 1.0), 1.0);
        assert_eq!(apply_bin(BinOp::Or, 0.0, 0.0), 0.0);
        assert_eq!(apply_bin(BinOp::Or, 1.0, 0.0), 1.0);
    }

    #[test]
    fn arithmetic_kernels_match_ieee() {
        assert_eq!(apply_bin(BinOp::Add, 2.0, 3.0), 5.0);
        assert_eq!(apply_bin(BinOp::Pow, 2.0, 10.0), 1024.0);
        assert_eq!(apply_un(UnOp::Neg, 4.0), -4.0);
        // Not is logical over a 0/1 column.
        assert_eq!(apply_un(UnOp::Not, 0.0), 1.0);
        assert_eq!(apply_un(UnOp::Not, 1.0), 0.0);
    }

    #[test]
    fn gather_with_a_nan_index_yields_nan() {
        // Finding B5 (SEMANTIC CHOICE): a NaN per-lane index propagates NaN, rather than silently
        // reading element 0 (`NaN as usize == 0`). A finite index still selects; ±inf saturates.
        let mut g = RvGraph::default();
        let elems: Vec<RvId> = [10.0, 20.0, 30.0]
            .iter()
            .map(|&v| g.push(RvNode::ConstNum(v), RvKind::Num))
            .collect();
        // A per-lane NaN index: ln(-1) = NaN (kept as a node — compile lowers the raw graph).
        let neg = g.push(RvNode::ConstNum(-1.0), RvKind::Num);
        let nan_idx = g.push(RvNode::Unary(UnOp::Ln, neg), RvKind::Num);
        let gather = g.push(
            RvNode::Gather {
                elems: elems.into_boxed_slice(),
                index: nan_idx,
            },
            RvKind::Num,
        );
        let prog = compile(&g, gather);
        let mut buf: Vec<Box<[f32]>> = (0..prog.n_regs)
            .map(|_| vec![0.0f32; BATCH].into_boxed_slice())
            .collect();
        run_batch(
            &prog,
            &mut buf,
            &mut [],
            crate::rng::Key::from_seed(0),
            0,
            &[],
        );
        let out = &buf[prog.root as usize];
        assert!(
            out.iter().all(|x| x.is_nan()),
            "NaN index must gather NaN, not element 0; got {:?}",
            &out[..4]
        );
    }

    #[test]
    fn gather_with_a_finite_index_selects_that_element() {
        // Companion to the NaN case: an ordinary integer index still reads its element.
        let mut g = RvGraph::default();
        let elems: Vec<RvId> = [10.0, 20.0, 30.0]
            .iter()
            .map(|&v| g.push(RvNode::ConstNum(v), RvKind::Num))
            .collect();
        let idx = g.push(RvNode::ConstNum(1.0), RvKind::Num);
        let gather = g.push(
            RvNode::Gather {
                elems: elems.into_boxed_slice(),
                index: idx,
            },
            RvKind::Num,
        );
        let prog = compile(&g, gather);
        let mut buf: Vec<Box<[f32]>> = (0..prog.n_regs)
            .map(|_| vec![0.0f32; BATCH].into_boxed_slice())
            .collect();
        run_batch(
            &prog,
            &mut buf,
            &mut [],
            crate::rng::Key::from_seed(0),
            0,
            &[],
        );
        assert!(buf[prog.root as usize].iter().all(|&x| x == 20.0));
    }

    /// Build `Permutation(n)` plus its `n` constant-index `ArrIndex` element reads (the shape
    /// `draw_permutation` emits) and return `(graph, arr, element_roots)`.
    fn perm_with_elems(n: usize) -> (RvGraph, RvId, Vec<RvId>) {
        let mut g = RvGraph::default();
        let arr = g.push(RvNode::Permutation { n: n as u32 }, RvKind::Arr(n as u32));
        let roots = (0..n)
            .map(|i| {
                let index = g.push(RvNode::ConstNum(i as f64), RvKind::Num);
                g.push(RvNode::ArrIndex { arr, index }, RvKind::Num)
            })
            .collect();
        (g, arr, roots)
    }

    /// One worker's column file (scalar or array registers alike).
    type RegFile = Vec<Box<[f32]>>;

    /// Allocate the scalar + array register files a program needs (the runner's job in backend.rs).
    fn reg_files(prog: &Program) -> (RegFile, RegFile) {
        let regs = (0..prog.n_regs)
            .map(|_| vec![0.0f32; BATCH].into_boxed_slice())
            .collect();
        let arrs = prog
            .arrays
            .iter()
            .map(|&n| vec![0.0f32; n as usize * BATCH].into_boxed_slice())
            .collect();
        (regs, arrs)
    }

    #[test]
    fn permutation_lanes_are_valid_and_uniform() {
        // Every lane must hold a true permutation of 0..n (all distinct, sum = n(n-1)/2), and the
        // Fisher–Yates must be uniform: over many lanes each value lands at each position with
        // frequency ≈ 1/n (the χ²-style bound below is ~7σ at this sample size, like the
        // `fill_uniform_int_is_uniform_over_range` test).
        const N: usize = 6;
        let (g, _, roots) = perm_with_elems(N);
        let (prog, regs) = compile_roots(&g, &roots);
        let (mut buf, mut arrs) = reg_files(&prog);
        let key = crate::rng::Key::from_seed(7);
        let batches = 100;
        let mut counts = [[0u64; N]; N]; // counts[position][value]
        for b in 0..batches {
            run_batch(&prog, &mut buf, &mut arrs, key, (b * BATCH) as u32, &[]);
            for k in 0..BATCH {
                let mut seen = [false; N];
                let mut sum = 0.0f32;
                for (pos, &r) in regs.iter().enumerate() {
                    let v = buf[r as usize][k];
                    assert!(
                        v.fract() == 0.0 && (0.0..N as f32).contains(&v),
                        "non-permutation value {v}"
                    );
                    let vi = v as usize;
                    assert!(!seen[vi], "duplicate value {vi} in one lane");
                    seen[vi] = true;
                    sum += v;
                    counts[pos][vi] += 1;
                }
                assert_eq!(sum, (N * (N - 1) / 2) as f32, "lane is not a permutation");
            }
        }
        let expected = (batches * BATCH) as f64 / N as f64;
        for (pos, row) in counts.iter().enumerate() {
            for (val, &c) in row.iter().enumerate() {
                let dev = (c as f64 - expected).abs() / expected;
                assert!(dev < 0.05, "position {pos} value {val}: deviation {dev:.4}");
            }
        }
    }

    #[test]
    fn arr_index_edge_semantics_match_gather() {
        // ArrIndex must copy Inst::Gather's index semantics exactly: ties-away round (2.5 → 3),
        // raw <= 0 → element 0, past-the-end/+inf → last, NaN → NaN (never element 0). Checked
        // lane-for-lane against the reference constant indices over the SAME permutation draw.
        const N: usize = 4;
        let mut g = RvGraph::default();
        let arr = g.push(RvNode::Permutation { n: N as u32 }, RvKind::Arr(N as u32));
        let read = |g: &mut RvGraph, v: f64| {
            let index = g.push(RvNode::ConstNum(v), RvKind::Num);
            g.push(RvNode::ArrIndex { arr, index }, RvKind::Num)
        };
        let first = read(&mut g, 0.0);
        let last = read(&mut g, 3.0);
        let neg = read(&mut g, -7.3); // <= 0 clamps to 0
        let tie = read(&mut g, 2.5); // ties away → 3
        let huge = read(&mut g, f64::INFINITY); // clamps to last
        let nan = read(&mut g, f64::NAN); // NaN propagates
        let roots = [first, last, neg, tie, huge, nan];
        let (prog, regs) = compile_roots(&g, &roots);
        let (mut buf, mut arrs) = reg_files(&prog);
        run_batch(
            &prog,
            &mut buf,
            &mut arrs,
            crate::rng::Key::from_seed(11),
            0,
            &[],
        );
        let col = |r: Reg| &buf[r as usize];
        for k in 0..BATCH {
            assert_eq!(
                col(regs[2])[k],
                col(regs[0])[k],
                "negative index → element 0"
            );
            assert_eq!(col(regs[3])[k], col(regs[1])[k], "2.5 rounds away to 3");
            assert_eq!(col(regs[4])[k], col(regs[1])[k], "+inf clamps to last");
            assert!(col(regs[5])[k].is_nan(), "NaN index must yield NaN");
        }
    }

    /// Build `Rotation(d)` plus its `d²` constant-index `ArrIndex` element reads (the shape
    /// `draw_rotation` emits, row-major `k = row·d + col`) and return `(graph, element_roots)`.
    fn rot_with_elems(d: usize) -> (RvGraph, Vec<RvId>) {
        let mut g = RvGraph::default();
        let arr = g.push(
            RvNode::Rotation { d: d as u32 },
            RvKind::Arr((d * d) as u32),
        );
        let roots = (0..d * d)
            .map(|i| {
                let index = g.push(RvNode::ConstNum(i as f64), RvKind::Num);
                g.push(RvNode::ArrIndex { arr, index }, RvKind::Num)
            })
            .collect();
        (g, roots)
    }

    #[test]
    fn rotation_lanes_are_orthonormal() {
        // Every lane's d² element reads must form an orthonormal matrix: each row unit-norm and each
        // row pair orthogonal. The MGS now runs in **f32** (G4b — matching the GPU rather than the
        // old f64 scratch), so orthonormality is limited by f32 *arithmetic* accumulating through an
        // O(d³) elimination — ~2e-5 at d = 5, a hundred-fold looser than the old f64's ~1e-7, and the
        // deliberate cost of keeping the lane type f32 everywhere. The determinant's sign is
        // irrelevant — the draw is Haar over O(d).
        // f32 MGS gives a *typical* residual ~2e-5, but the tail is heavy: a near-singular Gaussian
        // matrix (which occurs at rate ~1/1000s at d=5) is ill-conditioned, and there f32 loses
        // enough that a lane's residual reaches ~1e-3 — f64 absorbed these with its 29 extra bits, f32
        // doesn't. So a hard per-lane max is the wrong assertion; check the RMS residual (robust, and
        // the quantity that governs a Monte Carlo expectation) is tight, plus a generous per-lane cap
        // that still catches a matrix that isn't a rotation at all (residual O(0.1)).
        const D: usize = 5;
        let (g, roots) = rot_with_elems(D);
        let (prog, regs) = compile_roots(&g, &roots);
        let (mut buf, mut arrs) = reg_files(&prog);
        let key = crate::rng::Key::from_seed(13);
        let (mut sumsq, mut count, mut worst) = (0.0f64, 0u64, 0.0f64);
        for b in 0..20u32 {
            run_batch(&prog, &mut buf, &mut arrs, key, b * BATCH as u32, &[]);
            for k in 0..BATCH {
                let q = |r: usize, c: usize| buf[regs[r * D + c] as usize][k];
                for r1 in 0..D {
                    for r2 in r1..D {
                        let dot: f64 = (0..D).map(|c| q(r1, c) as f64 * q(r2, c) as f64).sum();
                        let want = if r1 == r2 { 1.0 } else { 0.0 };
                        let err = (dot - want).abs();
                        sumsq += err * err;
                        count += 1;
                        worst = worst.max(err);
                        assert!(
                            err < 1e-2,
                            "lane {k}: rows {r1}·{r2} = {dot}, want {want} — not a rotation"
                        );
                    }
                }
            }
        }
        let rms = (sumsq / count as f64).sqrt();
        assert!(
            rms < 1e-4,
            "RMS orthonormality residual {rms:e} — f32 MGS should hold ~2e-5 typical"
        );
        assert!(worst < 1e-2, "worst orthonormality residual {worst:e}");
    }

    #[test]
    fn rotation_entries_match_haar_moments() {
        // Haar sanity across lanes: each entry is symmetric about 0 (`E[q00] = 0`) and, the rows
        // being unit with `d` exchangeable columns, `E[q00²] = 1/d` exactly. Bounds are ~5σ for
        // this sample size (q00 ≈ N(0, 1/d) for the mean; Var(q00²) ≲ E[q00⁴] ≈ 3/d² for the
        // second moment), seeded and deterministic like the permutation uniformity test.
        const D: usize = 5;
        let (g, roots) = rot_with_elems(D);
        let (prog, regs) = compile_roots(&g, &roots);
        let (mut buf, mut arrs) = reg_files(&prog);
        let key = crate::rng::Key::from_seed(17);
        let batches = 20;
        let (mut sum, mut sum_sq) = (0.0f64, 0.0f64);
        for b in 0..batches {
            run_batch(&prog, &mut buf, &mut arrs, key, (b * BATCH) as u32, &[]);
            for k in 0..BATCH {
                let q00 = buf[regs[0] as usize][k] as f64;
                sum += q00;
                sum_sq += q00 * q00;
            }
        }
        let n = (batches * BATCH) as f64;
        let (mean, mean_sq) = (sum / n, sum_sq / n);
        let sd_mean = (1.0 / D as f64).sqrt() / n.sqrt();
        assert!(mean.abs() < 5.0 * sd_mean, "E[q00] = {mean}");
        let sd_mean_sq = (3.0f64).sqrt() / D as f64 / n.sqrt();
        assert!(
            (mean_sq - 1.0 / D as f64).abs() < 5.0 * sd_mean_sq,
            "E[q00²] = {mean_sq}, want {}",
            1.0 / D as f64
        );
    }

    #[test]
    fn mod_floor_ceil_kernels() {
        // Floored modulo: result takes the sign of the divisor.
        assert_eq!(apply_bin(BinOp::Mod, 7.0, 3.0), 1.0);
        assert_eq!(apply_bin(BinOp::Mod, -1.0, 3.0), 2.0);
        assert_eq!(apply_bin(BinOp::Mod, 7.0, -3.0), -2.0);
        assert_eq!(apply_bin(BinOp::Mod, 5.5, 2.0), 1.5);
        assert!(apply_bin(BinOp::Mod, 1.0, 0.0).is_nan());
        assert_eq!(apply_un(UnOp::Floor, 2.7), 2.0);
        assert_eq!(apply_un(UnOp::Floor, -2.1), -3.0);
        assert_eq!(apply_un(UnOp::Ceil, 2.1), 3.0);
        assert_eq!(apply_un(UnOp::Ceil, -2.9), -2.0);
    }
}
