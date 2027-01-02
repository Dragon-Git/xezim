//! Compile-time topological layering of comb blocks for a one-pass settle.
//!
//! The settle loop historically runs every comb block, in block order,
//! repeatedly until the signal plane stops changing (`R` passes per cycle).
//! For an acyclic comb network the block order carries no dependency
//! information, so each pass repeats work whose inputs already settled: with
//! a topological execution order every block can run exactly once per cycle.
//!
//! This module extracts each comb block's signal-plane read/write sets from
//! the lowered two-state op stream, builds the writer→reader dependency
//! graph, and emits `settle_order` — comb block ids sorted by (topological
//! layer, block id). Executing in that order converges in one pass; the
//! snapshot-compare fallback passes stay in place and simply never fire.
//!
//! # Semantic contract
//!
//! * **Writer alignment.** The legacy semantics of two comb blocks writing
//!   one signal is last-writer-wins by block id (each settle pass runs in
//!   block order). Layering would otherwise reorder independent writers, so
//!   all writers of one signal are pulled up to the deepest writer's layer,
//!   keeping the in-layer block-id order identical to the legacy order.
//! * **NBA writes are not plane writes.** Non-blocking stores only queue;
//!   `commit_nba` lands after the settle loop, so they create no comb-to-comb
//!   dependency and are excluded from the write sets.
//! * **Cycle fallback.** A read-write self-loop or a signal-level
//!   pseudo-cycle (two blocks whose disjoint bit ranges alias one signal)
//!   makes one-pass convergence impossible. The whole design then falls back
//!   to the legacy block-id order (`settle_order` stays block-sorted) and
//!   [`Layering::has_cycle`] reports the condition; the iterative settle is
//!   bit-identical to the pre-layering behavior.
//! * **Packed RAM.** Comb blocks never write packed RAM (admission refuses),
//!   so mem-plane reads are settle-constant and element descriptors tagged
//!   `ELEM_PACKED_FLAG` are ignored.
//!
//! The op match below is exhaustive on purpose: a new opcode that touches
//! the signal plane must be classified here or layering panics at build time
//! instead of silently mis-ordering blocks. A *missed* classification can
//! only cost performance (the snapshot fallback repairs the plane), never
//! correctness — the panic exists to keep that safety net unused.

use std::collections::{BTreeMap, BTreeSet};

use super::ir::{BlockKind, ELEM_PACKED_FLAG, Op, Program};

/// Layering result for one program.
pub struct Layering {
    /// Comb block ids in (topological layer, block id) order. Block-id sorted
    /// (i.e. the legacy order) when a cycle was detected.
    pub order: Vec<u32>,
    /// A comb read-write self-loop or signal-level pseudo-cycle exists: the
    /// settle loop must keep its iterative fallback passes.
    pub has_cycle: bool,
    /// Comb blocks taking part in the cycle: read-write self-loops plus the
    /// strongly-connected members left after Kahn. Empty when acyclic.
    pub cycle_blocks: Vec<u32>,
    /// Comb blocks that read and write the same signal (subset of
    /// `cycle_blocks` when has_cycle, else still reported for diagnostics).
    pub self_loop_blocks: Vec<u32>,
    /// Per-block bitmap: blocks containing a runtime-index read op. Such a
    /// block always executes in its layer (its dynamic target plane value is
    /// fixed before settle) and its static read set excludes the dynamic op.
    pub dynamic_read_bits: Vec<u32>,
    /// Per-block bitmap of wavefront cycle members: they always execute in
    /// their layer and re-run every wavefront round until the values stop
    /// changing (the event scheduler's delta-cycle semantics).
    pub cycle_member_bits: Vec<u32>,
    /// Per-block topological layer (0 for clocked blocks; all zeros on cycle
    /// fallback, where the wavefront tables stay empty and pruning is off).
    pub block_layer: Vec<u32>,
    /// Number of comb layers (wavefront pass count); 0 on cycle fallback.
    pub max_comb_layer: u32,
    /// CSR: comb blocks grouped by layer. Layer L's comb block ids (in
    /// block-id order) are `layer_blocks[offs[L]..offs[L+1]]`. Empty on
    /// cycle fallback.
    pub layer_block_offs: Vec<u32>,
    pub layer_blocks: Vec<u32>,
    /// CSR: per-block signal-plane read set; clocked blocks hold empty
    /// ranges. Empty on cycle fallback.
    pub block_reads_offs: Vec<u32>,
    pub block_reads: Vec<u32>,
    /// Reverse of `block_reads`: CSR from a plane word index to the comb
    /// blocks that read it, in `(layer, block)` order. Used by the sparse
    /// dirty-word / active-block-list wavefront scheduler.
    pub word_readers_offs: Vec<u32>,
    pub word_readers: Vec<u32>,
}

/// Signal-id range an element descriptor addresses, or `None` for packed RAM
/// (settle-constant on the comb path: admission refuses comb RAM writes).
fn elem_signal_range(program: &Program, off: u32) -> Option<(u32, u32)> {
    let w = &program.elem_words;
    let first = *w.get(off as usize)?;
    if first & ELEM_PACKED_FLAG != 0 {
        return None;
    }
    let lo = *w.get(off as usize + 1)? as i64;
    let hi = *w.get(off as usize + 2)? as i64;
    if hi < lo {
        return None;
    }
    Some((first, first.saturating_add((hi - lo) as u32)))
}

/// Bit ranges on one signal: sorted, disjoint, inclusive `(lo, hi)` pairs.
pub type RangeSet = BTreeMap<u32, Vec<(u32, u32)>>;

/// Insert `[lo, hi]` into `ranges`, merging with touching or overlapping
/// neighbors so every signal keeps a canonical disjoint interval list.
fn push_range(ranges: &mut RangeSet, sig: u32, lo: u32, hi: u32) {
    if lo > hi {
        return;
    }
    let v = ranges.entry(sig).or_default();
    v.push((lo, hi));
    v.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(v.len());
    for &(lo, hi) in v.iter() {
        match merged.last_mut() {
            Some(last) if lo <= last.1.saturating_add(1) => {
                last.1 = last.1.max(hi);
            }
            _ => merged.push((lo, hi)),
        }
    }
    *v = merged;
}

/// Sorted-disjoint interval overlap test (two-pointer).
fn ranges_overlap(a: &[(u32, u32)], b: &[(u32, u32)]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (alo, ahi) = a[i];
        let (blo, bhi) = b[j];
        if alo <= bhi && blo <= ahi {
            return true;
        }
        if ahi < bhi {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

/// Extract one block's signal-plane read/write **bit ranges** from its op
/// stream. Returns `(reads, writes, dynamic_read)`: ops with a runtime index
/// (`SigRangeDyn`, `ElemLoad`, …) contribute no static read ranges — their
/// dynamic target is a clocked-written array whose plane value cannot change
/// during settle, so the block is instead flagged to run unconditionally in
/// its topological layer.
pub(crate) fn block_reads_writes(
    program: &Program,
    bi: usize,
    reads: &mut RangeSet,
    writes: &mut RangeSet,
) -> bool {
    let b = &program.blocks[bi];
    let body = &program.insns[b.start as usize..(b.start + b.len) as usize];
    let width = |sig: u32| program.signals[sig as usize].width;
    let mut dynamic_read = false;
    for insn in body {
        let f = insn.f;
        match Op::from_code(insn.op) {
            // ---- signal-plane reads ------------------------------------
            Some(Op::LoadSig)
            | Some(Op::WLoadSig)
            | Some(Op::LoadSigBrNz) => {
                let sw = width(f[1]);
                push_range(reads, f[1], 0, sw.saturating_sub(1));
            }
            Some(Op::LoadSig2) => {
                let sw1 = width(f[1]);
                push_range(reads, f[1], 0, sw1.saturating_sub(1));
                let sw2 = width(f[3]);
                push_range(reads, f[3], 0, sw2.saturating_sub(1));
            }
            Some(Op::ConstLoadSig) => {
                let sw = width(f[3]);
                push_range(reads, f[3], 0, sw.saturating_sub(1));
            }
            Some(Op::SigStore) => {
                let sw = width(f[1]);
                push_range(reads, f[1], 0, sw.saturating_sub(1));
                push_range(writes, f[2], 0, f[3].count_ones().saturating_sub(1));
            }
            Some(Op::SigBit) | Some(Op::SigBitWide) => {
                push_range(reads, f[1], f[2], f[2]);
            }
            Some(Op::SigRange) | Some(Op::SigRangeWide) => {
                let bits = f[3].count_ones();
                push_range(reads, f[1], f[2], f[2].saturating_add(bits.saturating_sub(1)));
            }
            Some(Op::WSigRange) => {
                push_range(reads, f[1], f[2], f[2].saturating_add(f[3].saturating_sub(1)));
            }
            Some(Op::BrSigFalse) => {
                if f[1] == u32::MAX {
                    let sw = width(f[0]);
                    push_range(reads, f[0], 0, sw.saturating_sub(1));
                } else {
                    push_range(reads, f[0], f[1], f[1]);
                }
            }
            // Dynamic-index reads: signal-backed element arrays cover the
            // descriptor's whole signal range statically so the block wakes on
            // any element write instead of running unconditionally. Packed-RAM
            // targets have no plane words to watch and stay always-active.
            Some(Op::SigRangeDyn) => {
                let sw = width(f[1]);
                push_range(reads, f[1], 0, sw.saturating_sub(1));
            }
            Some(Op::ElemLoad) | Some(Op::WElemLoad) => {
                match elem_signal_range(program, f[0]) {
                    Some((first, last)) => {
                        for s in first..=last {
                            let sw = width(s);
                            push_range(reads, s, 0, sw.saturating_sub(1));
                        }
                    }
                    None => dynamic_read = true,
                }
            }
            Some(Op::NbaFromElem) | Some(Op::WNbaFromElem) => {
                let swi = width(f[2]);
                push_range(reads, f[2], 0, swi.saturating_sub(1));
                match elem_signal_range(program, f[0]) {
                    Some((first, last)) => {
                        for s in first..=last {
                            let sw = width(s);
                            push_range(reads, s, 0, sw.saturating_sub(1));
                        }
                    }
                    None => dynamic_read = true,
                }
            }
            Some(Op::ElemStoreNbaFromSig) => {
                let sw = width(f[2]);
                push_range(reads, f[2], 0, sw.saturating_sub(1));
            }
            // ---- blocking (plane) writes --------------------------------
            Some(Op::Store) => {
                push_range(writes, f[0], 0, f[2].count_ones().saturating_sub(1));
            }
            Some(Op::ConstStore) => {
                push_range(writes, f[2], 0, f[3].count_ones().saturating_sub(1));
            }
            Some(Op::RangeStore) => {
                push_range(writes, f[0], f[2], f[1]);
            }
            Some(Op::WStore) => {
                let sw = width(f[0]);
                push_range(writes, f[0], 0, sw.saturating_sub(1));
            }
            Some(Op::WRangeStore) => {
                push_range(writes, f[0], f[1], f[1].saturating_add(f[3].saturating_sub(1)));
            }
            Some(Op::RangeFillW) => {
                push_range(writes, f[0], f[2], f[1]);
            }
            Some(Op::RangeStoreW) => {
                push_range(writes, f[0], f[2], f[1]);
            }
            Some(Op::BitStoreDyn) | Some(Op::RangeStoreDyn) => {
                let sw = width(f[0]);
                push_range(writes, f[0], 0, sw.saturating_sub(1));
            }
            Some(Op::ElemStore) | Some(Op::WElemStore) => {
                if let Some((first, last)) = elem_signal_range(program, f[0]) {
                    for s in first..=last {
                        let sw = width(s);
                        push_range(writes, s, 0, sw.saturating_sub(1));
                    }
                }
            }
            // NBA-only stores, register arithmetic, control flow, constants:
            // no signal-plane access. Listed explicitly so a future opcode
            // touching the plane cannot slip through unclassified.
            Some(Op::Halt)
            | Some(Op::Const)
            | Some(Op::Bit)
            | Some(Op::Range)
            | Some(Op::Xor)
            | Some(Op::And)
            | Some(Op::Or)
            | Some(Op::Not)
            | Some(Op::XorC)
            | Some(Op::EqC)
            | Some(Op::Add)
            | Some(Op::Sub)
            | Some(Op::Mul)
            | Some(Op::Mod)
            | Some(Op::Div)
            | Some(Op::Negate)
            | Some(Op::Mask)
            | Some(Op::Shl)
            | Some(Op::Shr)
            | Some(Op::AShr)
            | Some(Op::Eq)
            | Some(Op::Neq)
            | Some(Op::Lt)
            | Some(Op::Leq)
            | Some(Op::Gt)
            | Some(Op::Geq)
            | Some(Op::CmpS)
            | Some(Op::Sel)
            | Some(Op::LogNot)
            | Some(Op::LogAnd)
            | Some(Op::LogOr)
            | Some(Op::RedOr)
            | Some(Op::RedAnd)
            | Some(Op::RedXor)
            | Some(Op::Concat2)
            | Some(Op::StoreNba)
            | Some(Op::ConstStoreNba)
            | Some(Op::RangeStoreNba)
            | Some(Op::BrFalse)
            | Some(Op::BrNz)
            | Some(Op::Jmp)
            | Some(Op::Nop)
            | Some(Op::WConst)
            | Some(Op::WXor)
            | Some(Op::WAnd)
            | Some(Op::WOr)
            | Some(Op::WNot)
            | Some(Op::WSel)
            | Some(Op::WConcatPart)
            | Some(Op::WMask)
            | Some(Op::WRepl)
            | Some(Op::WStoreNba)
            | Some(Op::WRangeStoreNba)
            | Some(Op::WRedOr)
            | Some(Op::WRedAnd)
            | Some(Op::WRangeFromW)
            | Some(Op::WBitFromW)
            | Some(Op::WFromN)
            | Some(Op::NFromW)
            | Some(Op::WCopy)
            | Some(Op::CaseJmp)
            | Some(Op::CaseMaskJmp)
            | Some(Op::BitDyn)
            | Some(Op::RangeSelW)
            | Some(Op::RangeStoreNbaDyn)
            | Some(Op::ElemStoreNba)
            | Some(Op::WRange)
            | Some(Op::WAShr)
            | Some(Op::RangeFillNbaW)
            | Some(Op::RangeStoreNbaW)
            | Some(Op::DivS)
            | Some(Op::WElemStoreNba)
            | Some(Op::WAdd64)
            | Some(Op::WSub64)
            | Some(Op::WCmp64)
            | Some(Op::WNeg64)
            | Some(Op::WRedXor)
            | Some(Op::SExt)
            | Some(Op::WMul64)
            | Some(Op::Finish)
            | Some(Op::WShl)
            | Some(Op::WShr)
            | Some(Op::Concat3)
            | Some(Op::Const2) => {}
            // Unknown opcode or a future plane-touching op: fail loudly here
            // instead of silently mis-ordering settle blocks.
            other => panic!(
                "settle layering: opcode {other:?} (f={f:?}) is not classified \
                 in the signal-plane read/write table (block {bi})"
            ),
        }
    }
    dynamic_read
}

/// Iterative Tarjan over `succ`: returns a per-node "is in a cycle" flag —
/// members of strongly-connected components of size > 1 plus the explicit
/// `self_loops` (read-write self-edges carry no graph edge, so they are
/// marked directly).
fn tarjan_cycle_members(succ: &[Vec<usize>], self_loops: &[usize]) -> Vec<bool> {
    let n = succ.len();
    let mut index = vec![u32::MAX; n];
    let mut low = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut counter = 0u32;
    let mut is_cycle = vec![false; n];
    for &s in self_loops {
        is_cycle[s] = true;
    }
    for root in 0..n {
        if index[root] != u32::MAX {
            continue;
        }
        index[root] = counter;
        low[root] = counter;
        counter += 1;
        stack.push(root);
        on_stack[root] = true;
        let mut call: Vec<(usize, usize)> = vec![(root, 0)];
        while let Some(top) = call.last_mut() {
            let node = top.0;
            let ei = top.1;
            if ei < succ[node].len() {
                call.last_mut().unwrap().1 += 1;
                let nxt = succ[node][ei];
                if index[nxt] == u32::MAX {
                    index[nxt] = counter;
                    low[nxt] = counter;
                    counter += 1;
                    stack.push(nxt);
                    on_stack[nxt] = true;
                    call.push((nxt, 0));
                } else if on_stack[nxt] {
                    low[node] = low[node].min(index[nxt]);
                }
            } else {
                call.pop();
                if let Some(&(parent, _)) = call.last() {
                    low[parent] = low[parent].min(low[node]);
                }
                if low[node] == index[node] {
                    let mut popped = Vec::new();
                    while let Some(m) = stack.pop() {
                        on_stack[m] = false;
                        popped.push(m);
                        if m == node {
                            break;
                        }
                    }
                    if popped.len() > 1 {
                        for m in popped {
                            is_cycle[m] = true;
                        }
                    }
                }
            }
        }
    }
    is_cycle
}

/// Build the settle execution order for `program`.
pub fn build(program: &Program) -> Layering {
    let comb: Vec<usize> = program
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| b.kind == BlockKind::Comb)
        .map(|(i, _)| i)
        .collect();
    let n_comb = comb.len();
    if n_comb == 0 {
        return Layering {
            order: Vec::new(),
            has_cycle: false,
            cycle_blocks: Vec::new(),
            self_loop_blocks: Vec::new(),
            dynamic_read_bits: Vec::new(),
            cycle_member_bits: Vec::new(),
            block_layer: vec![0; program.blocks.len()],
            max_comb_layer: 0,
            layer_block_offs: vec![0],
            layer_blocks: Vec::new(),
            block_reads_offs: vec![0; program.blocks.len() + 1],
            block_reads: Vec::new(),
            word_readers_offs: Vec::new(),
            word_readers: Vec::new(),
        };
    }

    let mut comb_reads: Vec<RangeSet> = Vec::with_capacity(n_comb);
    let mut comb_writes: Vec<RangeSet> = Vec::with_capacity(n_comb);
    let mut dynamic_read_bits = vec![0u32; program.blocks.len().div_ceil(32)];
    for &bi in &comb {
        let mut reads = RangeSet::new();
        let mut writes = RangeSet::new();
        if block_reads_writes(program, bi, &mut reads, &mut writes) {
            dynamic_read_bits[bi / 32] |= 1u32 << (bi % 32);
        }
        comb_reads.push(reads);
        comb_writes.push(writes);
    }

    // Per-signal comb writer range lists (block position + bit range).
    let mut writer_ranges: BTreeMap<u32, Vec<(usize, u32, u32)>> = BTreeMap::new();
    for (pos, writes) in comb_writes.iter().enumerate() {
        for (&s, ranges) in writes.iter() {
            for &(lo, hi) in ranges {
                writer_ranges.entry(s).or_default().push((pos, lo, hi));
            }
        }
    }

    // Dependency edges: A -> B when comb A writes bits that comb B reads on
    // the same signal (bit-granular, so disjoint bit ranges of one shared
    // signal never alias into a false cycle).
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n_comb];
    let mut indeg = vec![0u32; n_comb];
    let self_loop_blocks: Vec<u32> = comb_writes
        .iter()
        .zip(&comb_reads)
        .enumerate()
        .filter(|(_, (w, r))| {
            w.iter()
                .any(|(s, wr)| r.get(s).is_some_and(|rr| ranges_overlap(wr, rr)))
        })
        .map(|(i, _)| comb[i] as u32)
        .collect();
    // Writer pairs whose write ranges overlap: last-writer-wins order must
    // be preserved, so they are aligned onto one layer (fixed point below).
    let mut align_pairs: Vec<(usize, usize)> = Vec::new();
    for (bpos, reads) in comb_reads.iter().enumerate() {
        for (s, rr) in reads.iter() {
            if let Some(ws) = writer_ranges.get(s) {
                for &(apos, wlo, whi) in ws {
                    if apos == bpos {
                        continue;
                    }
                    for &(rlo, rhi) in rr.iter() {
                        if wlo <= rhi && rlo <= whi {
                            succ[apos].push(bpos);
                            indeg[bpos] += 1;
                            break;
                        }
                    }
                }
            }
        }
    }
    for ws in writer_ranges.values() {
        for i in 0..ws.len() {
            for j in (i + 1)..ws.len() {
                let (a, alo, ahi) = ws[i];
                let (b, blo, bhi) = ws[j];
                if alo <= bhi && blo <= ahi {
                    align_pairs.push((a, b));
                }
            }
        }
    }

    // Tarjan SCC (iterative): cycle members = SCCs of size > 1 plus
    // read-write self-loops. Real RTL comb loops (decoder interlocks,
    // priority-arbitration chains) converge by iterative re-execution at
    // runtime — the same delta-cycle semantics the event-driven scheduler
    // uses — so cycle members keep a layer position but always execute and
    // may run many times per settle.
    let self_loop_positions: Vec<usize> = self_loop_blocks
        .iter()
        .filter_map(|b| comb.iter().position(|&c| c == *b as usize))
        .collect();
    let cycle_member = tarjan_cycle_members(&succ, &self_loop_positions);
    let has_cycle = cycle_member.iter().any(|&m| m);

    // Sub-graph Kahn over the acyclic remainder: cycle members sit at their
    // own layer and re-run every round, so edges leaving them are runtime
    // propagation, not static order constraints.
    let mut layer = vec![0u32; n_comb];
    let mut indeg_sub = vec![0u32; n_comb];
    for a in 0..n_comb {
        if cycle_member[a] {
            continue;
        }
        for &b in &succ[a] {
            if !cycle_member[b] {
                indeg_sub[b] += 1;
            }
        }
    }
    let mut frontier: Vec<usize> = (0..n_comb)
        .filter(|&i| !cycle_member[i] && indeg_sub[i] == 0)
        .collect();
    let mut cur_layer = 0u32;
    let mut processed = 0usize;
    while !frontier.is_empty() {
        let mut next = Vec::new();
        for &a in &frontier {
            layer[a] = cur_layer;
        }
        for &a in &frontier {
            for &b in &succ[a] {
                if !cycle_member[b] {
                    indeg_sub[b] -= 1;
                    if indeg_sub[b] == 0 {
                        next.push(b);
                    }
                }
            }
        }
        processed += frontier.len();
        cur_layer += 1;
        frontier = next;
    }
    debug_assert_eq!(processed, n_comb - cycle_member.iter().filter(|&&m| m).count());

    // Joint fixed point over the acyclic blocks: dependency constraints
    // (reader strictly above its deepest writer) plus writer alignment
    // (writers whose ranges overlap share one layer, preserving
    // last-writer-wins by block id). Cycle members do not participate —
    // they all sit in one dedicated top layer and iterate in place.
    let align_pairs: Vec<(usize, usize)> = align_pairs
        .into_iter()
        .filter(|&(a, b)| !cycle_member[a] && !cycle_member[b])
        .collect();
    let mut guard = 0usize;
    loop {
        guard += 1;
        assert!(
            guard <= n_comb + 8,
            "settle layering: alignment fixed point did not converge"
        );
        let mut changed = false;
        for a in 0..n_comb {
            if cycle_member[a] {
                continue;
            }
            for &b in &succ[a] {
                if !cycle_member[b] && layer[b] <= layer[a] {
                    layer[b] = layer[a] + 1;
                    changed = true;
                }
            }
        }
        for &(a, b) in &align_pairs {
            let m = layer[a].max(layer[b]);
            if layer[a] != m || layer[b] != m {
                layer[a] = m;
                layer[b] = m;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Cycle members: one dedicated top layer above every acyclic block. The
    // executors iterate this last layer to a fixed point in place (each
    // inner pass re-runs all cycle members and merges their stores before
    // the next pass), which matches the delta-cycle settling of the
    // event-driven scheduler; the outer wavefront rounds only shuttle values
    // between the cycle core and the acyclic blocks around it.
    let acyclic_layers = layer
        .iter()
        .enumerate()
        .filter(|(p, _)| !cycle_member[*p])
        .map(|(_, &l)| l)
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    if has_cycle {
        for (pos, l) in layer.iter_mut().enumerate() {
            if cycle_member[pos] {
                *l = acyclic_layers;
            }
        }
    }

    let mut order: Vec<(u32, u32)> = comb
        .iter()
        .zip(&layer)
        .map(|(&b, &l)| (l, b as u32))
        .collect();
    order.sort_unstable();

    // Wavefront pruning tables (valid only because the network is acyclic):
    // comb blocks grouped by final layer, plus each comb block's read set as
    // a flat CSR. `block_layer` indexes blocks directly (clocked = 0).
    let max_comb_layer = *layer.iter().max().unwrap_or(&0) + 1;
    let mut layer_block_offs = vec![0u32; max_comb_layer as usize + 1];
    for &l in &layer {
        layer_block_offs[l as usize + 1] += 1;
    }
    for w in 1..layer_block_offs.len() {
        layer_block_offs[w] += layer_block_offs[w - 1];
    }
    let mut layer_blocks = vec![0u32; n_comb];
    {
        let mut cursor = layer_block_offs.clone();
        for (pos, &b) in comb.iter().enumerate() {
            let l = layer[pos] as usize;
            layer_blocks[cursor[l] as usize] = b as u32;
            cursor[l] += 1;
        }
    }
    let mut block_reads = Vec::new();
    let mut block_reads_offs = Vec::with_capacity(program.blocks.len() + 1);
    block_reads_offs.push(0u32);
    let mut ci = 0usize;
    for bi in 0..program.blocks.len() {
        if ci < comb.len() && comb[ci] == bi {
            // Expand the block's read ranges into the set of plane words it
            // touches. The runtime dirty bitmap carries one bit per plane
            // word (word granularity: any bit change in the word wakes the
            // block), so the check is a single bit test per entry.
            let mut words: BTreeSet<u32> = BTreeSet::new();
            for (s, ranges) in comb_reads[ci].iter() {
                let off = program.signals[*s as usize].offset;
                for &(lo, hi) in ranges {
                    let mut w = lo / 32;
                    while w <= hi / 32 {
                        words.insert(off + w);
                        w += 1;
                    }
                }
            }
            block_reads.extend(words.iter().copied());
            ci += 1;
        }
        block_reads_offs.push(block_reads.len() as u32);
    }
    let mut block_layer = vec![0u32; program.blocks.len()];
    for (&b, &l) in comb.iter().zip(&layer) {
        block_layer[b] = l;
    }

    // Reverse index: plane word -> reader blocks in (layer, block) order.
    // `order` is sorted by (layer, block), so walking it yields each word's
    // readers already in execution order, with no duplicates (block_reads
    // deduplicates each block's words).
    // `block_reads` holds plane-word indices in 0..sig_stride (one bit per
    // plane word in the runtime dirty bitmap), not bitmap u32-word indices.
    let plane_words = program.sig_stride as usize;
    let mut by_word: Vec<Vec<u32>> = vec![Vec::new(); plane_words];
    for &(_l, bi) in &order {
        let s = block_reads_offs[bi as usize] as usize;
        let e = block_reads_offs[bi as usize + 1] as usize;
        for &pw in &block_reads[s..e] {
            by_word[pw as usize].push(bi);
        }
    }
    let mut word_readers_offs = Vec::with_capacity(plane_words + 1);
    let mut word_readers = Vec::new();
    for readers in &by_word {
        word_readers_offs.push(word_readers.len() as u32);
        word_readers.extend_from_slice(readers);
    }
    word_readers_offs.push(word_readers.len() as u32);

    Layering {
        order: order.into_iter().map(|(_, b)| b).collect(),
        has_cycle,
        cycle_blocks: cycle_member
            .iter()
            .zip(comb.iter())
            .filter(|(m, _)| **m)
            .map(|(_, &b)| b as u32)
            .collect(),
        self_loop_blocks,
        dynamic_read_bits,
        cycle_member_bits: {
            let mut bits = vec![0u32; program.blocks.len().div_ceil(32)];
            for (&b, &m) in comb.iter().zip(&cycle_member) {
                if m {
                    bits[b / 32] |= 1u32 << (b % 32);
                }
            }
            bits
        },
        block_layer,
        max_comb_layer,
        layer_block_offs,
        layer_blocks,
        block_reads_offs,
        block_reads,
        word_readers_offs,
        word_readers,
    }
}

#[cfg(test)]
mod tests {
    use super::super::ir::{Block, BlockKind, Insn, MAX_SETTLE, NBA_CAP, Program, Signal};
    use super::*;

    /// `blocks`: (kind, insns) pairs in block order; `widths`: signal widths.
    fn prog(blocks: Vec<(BlockKind, Vec<Insn>)>, widths: &[u32]) -> Program {
        let mut insns = Vec::new();
        let mut desc = Vec::new();
        for (kind, body) in blocks {
            let start = insns.len() as u32;
            insns.extend(body);
            insns.push(Insn::new(Op::Halt, [0; 7]));
            desc.push(Block {
                start,
                len: (insns.len() as u32) - start,
                kind,
                clock_sig: u32::MAX,
                edge: 0,
                event: 0,
            });
        }
        let mut p = Program {
            insns,
            blocks: desc,
            num_regs: 4,
            signals: widths.iter().map(|&w| Signal::new(w, false)).collect(),
            nba_cap: NBA_CAP,
            max_settle: MAX_SETTLE,
            reg_words: 0,
            sig_stride: 0,
            const_words: Vec::new(),
            jump_words: Vec::new(),
            elem_words: Vec::new(),
            mem_segs: Vec::new(),
            mem_init: Vec::new(),
            mem_stride: 0,
            sig_xz_init: Vec::new(),
            mem_xz_init: Vec::new(),
            four_state: false,
            settle_order: Vec::new(),
            has_comb_cycle: false,
            layer_block_offs: Vec::new(),
            layer_blocks: Vec::new(),
            block_reads_offs: Vec::new(),
            block_reads: Vec::new(),
            max_comb_layer: 0,
        dynamic_read_bits: Vec::new(),
        cycle_member_bits: Vec::new(),
        block_layer: Vec::new(),
        word_readers_offs: Vec::new(),
        word_readers: Vec::new(),
        };
        p.finalize();
        p
    }

    fn load(dst: u32, sig: u32) -> Insn {
        Insn::new(Op::LoadSig, [dst, sig, 0, 0, 0, 0, 0])
    }
    fn store(sig: u32, src: u32) -> Insn {
        Insn::new(Op::Store, [sig, src, u32::MAX, 0, 0, 0, 0])
    }

    #[test]
    fn layers_a_chain_in_dependency_order() {
        let p = prog(
            vec![
                (BlockKind::Clocked, vec![]),
                (BlockKind::Comb, vec![load(0, 2), store(0, 0)]), // b1: s0 = s2
                (BlockKind::Comb, vec![load(0, 0), store(1, 0)]), // b2: s1 = s0
                (BlockKind::Comb, vec![load(0, 1), store(3, 0)]), // b3: s3 = s1
            ],
            &[8, 8, 8, 8],
        );
        let l = build(&p);
        assert!(!l.has_cycle);
        assert_eq!(l.order, vec![1, 2, 3]);
    }

    #[test]
    fn layers_a_diamond() {
        let p = prog(
            vec![
                (BlockKind::Clocked, vec![]),
                (BlockKind::Comb, vec![load(0, 4), store(0, 0)]), // b1: s0 = s4
                (BlockKind::Comb, vec![load(0, 0), store(1, 0)]), // b2: s1 = s0
                (BlockKind::Comb, vec![load(0, 0), store(2, 0)]), // b3: s2 = s0
                (BlockKind::Comb, vec![load(0, 1), store(3, 0)]), // b4: s3 = s1|s2
            ],
            &[8, 8, 8, 8, 8],
        );
        let l = build(&p);
        assert!(!l.has_cycle);
        assert_eq!(l.order.first(), Some(&1));
        assert_eq!(l.order.last(), Some(&4));
        let pos = |b| l.order.iter().position(|&x| x == b).unwrap();
        assert!(pos(2) < pos(4) && pos(3) < pos(4));
    }

    #[test]
    fn aligns_multi_writers_preserving_last_writer_wins() {
        // b1 writes s0 after a dependency hop (layer 1); b3 writes s0 with no
        // dependencies (layer 0). Alignment must pull b3 to b1's layer, and
        // the in-layer block-id order must keep b3 (higher id) last — the
        // legacy last-writer-wins winner.
        let p = prog(
            vec![
                (BlockKind::Clocked, vec![]),
                (BlockKind::Comb, vec![load(0, 2), store(0, 0)]), // b1: s0 = s2
                (BlockKind::Comb, vec![load(0, 3), store(2, 0)]), // b2: s2 = s3
                (BlockKind::Comb, vec![store(0, 1)]),             // b3: s0 = r1
            ],
            &[8, 8, 8, 8],
        );
        let l = build(&p);
        assert!(!l.has_cycle);
        let pos = |b| l.order.iter().position(|&x| x == b).unwrap();
        assert!(pos(2) < pos(1), "b2 feeds b1");
        assert!(
            pos(1) < pos(3),
            "b3 aligned into b1's layer and stays the last writer"
        );
    }

    #[test]
    fn self_loop_lands_in_the_top_cycle_layer() {
        let p = prog(
            vec![
                (BlockKind::Clocked, vec![]),
                (BlockKind::Comb, vec![load(0, 1), store(1, 0)]), // b1: s1 = s1 comb latch
                (BlockKind::Comb, vec![store(2, 1)]),             // b2
            ],
            &[8, 8, 8],
        );
        let l = build(&p);
        assert!(l.has_cycle);
        assert_eq!(l.cycle_blocks, vec![1], "the latch is the cycle member");
        // The acyclic block keeps layer 0; the cycle member is pushed to the
        // dedicated top layer, where the executors iterate it in place.
        assert_eq!(l.order, vec![2, 1]);
        assert_eq!(l.max_comb_layer, 2);
    }

    #[test]
    fn signal_level_pseudo_cycle_falls_back() {
        // b1: s2 = s3 ; b2: s3 = s2 — a signal-level cycle the bit-level
        // analysis could see through but we do not attempt: fall back.
        let p = prog(
            vec![
                (BlockKind::Clocked, vec![]),
                (BlockKind::Comb, vec![load(0, 3), store(2, 0)]),
                (BlockKind::Comb, vec![load(0, 2), store(3, 0)]),
            ],
            &[8, 8, 8, 8],
        );
        let l = build(&p);
        assert!(l.has_cycle);
        assert_eq!(l.order, vec![1, 2]);
    }

    #[test]
    fn empty_order_for_all_clocked() {
        let p = prog(vec![(BlockKind::Clocked, vec![])], &[8]);
        let l = build(&p);
        assert!(l.order.is_empty());
        assert!(!l.has_cycle);
    }
}
