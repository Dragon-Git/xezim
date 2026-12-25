//! `Simulator` → device program extraction.
//!
//! Runs after elaboration, on the structures the CPU simulator already built:
//! the compiled edge blocks, the combinational entry list and the signal
//! width table. Nothing is re-parsed and no second front end exists; the GPU
//! program is a re-encoding of what the interpreter would execute.
//!
//! Admission is per block and all-or-nothing. A rejected block is reported by
//! name and reason, and the batch as a whole is refused rather than run with a
//! silently missing always block.

use std::collections::BTreeMap;

use crate::ast::decl::AlwaysKind;
use crate::compiler::bytecode::lower_two_state_unfused;

use super::Simulator;
use super::comb_network::CombItem;
use super::scheduler_state::EdgeKind;
use crate::compiler::gpu::Design;
use crate::compiler::gpu::ir::{
    Block, BlockKind, Insn, MAX_SETTLE, MAX_WIDTH, Op, Program, Signal, words_for,
};
use crate::compiler::gpu::lower::lower_block;

/// Decode an element descriptor record at pool slot `off`; returns the first
/// element id and the inclusive cell count of the array span.
fn elem_span(elem_words: &[u32], off: u32) -> Option<(u32, u32)> {
    let off = off as usize;
    let first = *elem_words.get(off)?;
    let lo = *elem_words.get(off + 1)?;
    let hi = *elem_words.get(off + 2)?;
    if hi < lo {
        return None;
    }
    Some((first, hi - lo + 1))
}

/// One block queued for assembly, in schedule order.
struct Pending {
    label: String,
    kind: BlockKind,
    clock_sig: u32,
    edge: u32,
    insns: Vec<Insn>,
    num_regs: u32,
    nba_writes: u32,
    /// Wide-bank words per wide register this block needs (0: narrow).
    reg_words: u32,
    /// Constant pool words contributed by this block.
    const_words: Vec<u32>,
    /// Case-jump table pool words contributed by this block.
    jump_words: Vec<u32>,
    /// Element descriptor pool words contributed by this block.
    elem_words: Vec<u32>,
    /// Signals this block reads; all of them must be X-free on the device.
    reads: Vec<u32>,
}

impl Simulator {
    /// Build a device program for the current elaborated design.
    ///
    /// The schedule the device uses is fixed by the synthesizable subset:
    /// every clocked block fires once per cycle in one clock domain, then the
    /// NBA region commits, then the combinational blocks settle. Anything
    /// outside that contract is either rejected per block or reported as a
    /// note that limits what a matching result means.
    pub fn gpu_design(&self) -> Design {
        let mut pending: Vec<Pending> = Vec::new();
        let mut rejected: Vec<(String, String)> = Vec::new();
        let mut notes: Vec<String> = Vec::new();

        let widths: Vec<u32> = self.signal_widths.clone();
        for (sig, w) in widths.iter().enumerate() {
            if *w > MAX_WIDTH {
                // A signal wider than the backend's limit poisons its block.
                let name = self.name_for_id(sig);
                rejected.push((
                    format!("signal {name}"),
                    format!("width {w} exceeds the {MAX_WIDTH}-bit device domain"),
                ));
            }
        }

        // ---- clocked blocks ------------------------------------------------
        let mut clock_domain: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for (i, slot) in self.compiled_edge_blocks.iter().enumerate() {
            let Some(eb) = self.edge_blocks.get(i) else {
                continue;
            };
            if self.edge_block_retired.get(i).copied().unwrap_or(false) {
                continue;
            }
            let Some(cb) = slot else {
                rejected.push((
                    format!("edge block #{i}"),
                    "GPU backend requires a compiled two-state edge block; AST fallback is unsupported".into(),
                ));
                continue;
            };
            let is_ff = matches!(eb.kind, AlwaysKind::AlwaysFf);
            if eb.resolved_sensitivities.iter().any(|s| s.iff.is_some()) {
                rejected.push((
                    format!("{:?} block #{i}", eb.kind),
                    "`iff` guard in the sensitivity list is not supported".into(),
                ));
                continue;
            }
            let edge_terms: Vec<_> = eb
                .resolved_sensitivities
                .iter()
                .filter(|s| matches!(s.edge, EdgeKind::Posedge | EdgeKind::Negedge))
                .collect();
            if edge_terms.len() != 1
                || eb.resolved_sensitivities.iter().any(|s| {
                    !matches!(s.edge, EdgeKind::Posedge | EdgeKind::Negedge)
                })
            {
                rejected.push((
                    format!("{:?} block #{i}", eb.kind),
                    "only one plain posedge/negedge clock term is supported; async reset, level, anyedge and multi-term sensitivity are unsupported".into(),
                ));
                continue;
            }
            let clock_sig = edge_terms[0].signal_id as u32;
            let edge = match edge_terms[0].edge {
                EdgeKind::Posedge => 1u32,
                EdgeKind::Negedge => 2u32,
                _ => unreachable!(),
            };
            if !is_ff && !matches!(eb.kind, AlwaysKind::Always) {
                // `always_comb`/`always_latch` with an edge term is not a shape
                // the cycle schedule can honour.
                rejected.push((
                    format!("{:?} block #{i}", eb.kind),
                    "edge-sensitive `always_comb`/`always_latch` is not schedulable".into(),
                ));
                continue;
            }
            *clock_domain.entry((clock_sig, edge)).or_insert(0) += 1;
            match self.lower_one(
                cb,
                &widths,
                &format!("always_ff #{i}"),
                BlockKind::Clocked,
                clock_sig,
                edge,
                &mut rejected,
            ) {
                Some(p) => pending.push(p),
                None => {}
            }
        }
        match clock_domain.len() {
            0 => {
                if !pending.is_empty() {
                    notes.push("no clocked block found; only combinational settle runs".into());
                }
            }
            1 => {
                for ((sig, edge), _) in &clock_domain {
                    notes.push(format!(
                        "single clock domain: {} {} drives every clocked block; the kernel \
                         advances one edge per simulated cycle",
                        self.name_for_id(*sig as usize),
                        if *edge == 1 { "posedge" } else { "negedge" }
                    ));
                }
            }
            n => {
                notes.push(format!(
                    "{n} clock domains detected — the cycle schedule supports ONE; the batch is \
                     not runnable as-is"
                ));
                rejected.push((
                    "clock domains".into(),
                    format!("{n} distinct clock/edge pairs"),
                ));
            }
        }

        // ---- combinational blocks -----------------------------------------
        for (i, entry) in self.comb_entries.iter().enumerate() {
            match &entry.item {
                CombItem::CompiledContAssign { compiled } => {
                    if let Some(p) = self.lower_one(
                        compiled,
                        &widths,
                        &format!("assign #{i}"),
                        BlockKind::Comb,
                        u32::MAX,
                        0,
                        &mut rejected,
                    ) {
                        pending.push(p);
                    }
                }
                CombItem::CompiledAlwaysBlock { compiled, .. } => {
                    if let Some(p) = self.lower_one(
                        compiled,
                        &widths,
                        &format!("always #{i}"),
                        BlockKind::Comb,
                        u32::MAX,
                        0,
                        &mut rejected,
                    ) {
                        pending.push(p);
                    }
                }
                // Pre-resolved signal-to-signal copies need no bytecode: emit
                // the two instructions they stand for so port wiring stays
                // visible to the settle loop.
                CombItem::DirectCopy {
                    dst_id,
                    src_id,
                    width,
                } => {
                    let wide = *width > 32;
                    let mask = if *width >= 32 {
                        u32::MAX
                    } else {
                        (1u32 << *width) - 1
                    };
                    let (insns, reg_words) = if wide {
                        (
                            vec![
                                Insn::new(Op::WLoadSig, [0, *src_id as u32, 0, 0, 0]),
                                Insn::new(Op::WStore, [*dst_id as u32, 0, 0, 0, 0]),
                            ],
                            words_for(*width),
                        )
                    } else {
                        (
                            vec![
                                Insn::new(Op::LoadSig, [0, *src_id as u32, 0, 0, 0]),
                                Insn::new(Op::Store, [*dst_id as u32, 0, mask, 0, 0]),
                            ],
                            0,
                        )
                    };
                    pending.push(Pending {
                        label: format!("assign #{i}"),
                        kind: BlockKind::Comb,
                        clock_sig: u32::MAX,
                        edge: 0,
                        insns,
                        num_regs: 1,
                        nba_writes: 0,
                        reg_words,
                        const_words: Vec::new(),
                        jump_words: Vec::new(),
                        elem_words: Vec::new(),
                        reads: vec![*src_id as u32],
                    });
                }
                CombItem::FastDirectCopy { dst_id, src_id } => {
                    pending.push(Pending {
                        label: format!("assign #{i}"),
                        kind: BlockKind::Comb,
                        clock_sig: u32::MAX,
                        edge: 0,
                        insns: vec![
                            Insn::new(Op::LoadSig, [0, *src_id as u32, 0, 0, 0]),
                            Insn::new(Op::Store, [*dst_id as u32, 0, u32::MAX, 0, 0]),
                            Insn::new(Op::Halt, [0; 5]),
                        ],
                        num_regs: 1,
                        nba_writes: 0,
                        reg_words: 0,
                        const_words: Vec::new(),
                        jump_words: Vec::new(),
                        elem_words: Vec::new(),
                        reads: vec![*src_id as u32],
                    });
                }
                CombItem::Noop => {}
                other => {
                    // Fused gate/vector forms are CPU-only fast paths. Their
                    // AST/bit-level originals are gone, so the block (and
                    // therefore the batch) cannot be re-encoded here.
                    let tag = match other {
                        CombItem::ContAssign { .. } => "interpreted continuous assign",
                        CombItem::FastDirectFanout { .. } => "fanout copy",
                        CombItem::FusedBufFanout { .. } => "fused buffer fanout",
                        CombItem::FusedAndFanout { .. } => "fused AND fanout",
                        CombItem::FusedGate { .. } => "fused gate",
                        CombItem::VectorGate { .. } => "vector gate",
                        CombItem::ScatterGate { .. } => "scatter gate",
                        CombItem::NetDelay { .. } => "net delay",
                        CombItem::AlwaysBlock { .. } => "interpreted always block",
                        _ => "unsupported comb entry",
                    };
                    rejected.push((format!("comb #{i}"), format!("{tag} is CPU-only")));
                }
            }
        }

        notes.push(
            "cycle-level semantics: values are observed at cycle boundaries; combinational \
             intermediates are not compared"
                .into(),
        );
        notes.push(
            "two-state only: a lane whose inputs carry X/Z is outside this backend's contract"
                .into(),
        );

        // ---- X-freeness admission -------------------------------------------
        // The device has no X. A signal is safely readable only if it is known
        // at time zero or written by a block that survives this check; anything
        // else (an undriven net, or a net driven only by a rejected block) would
        // silently read as zero and diverge from the interpreter. Iterate to a
        // fixpoint because dropping a block can un-drive its destinations.
        loop {
            let mut written: std::collections::HashSet<u32> = std::collections::HashSet::new();
            for p in &pending {
                for insn in &p.insns {
                    let dst = match Op::from_code(insn.op) {
                        Some(Op::Store)
                        | Some(Op::RangeStore)
                        | Some(Op::WStore)
                        | Some(Op::WRangeStore)
                        | Some(Op::RangeFillW)
                        | Some(Op::RangeStoreW)
                        | Some(Op::BitStoreDyn)
                        | Some(Op::RangeStoreDyn) => Some(insn.f[0]),
                        Some(Op::ElemStore) => {
                            if let Some((first, count)) = elem_span(&p.elem_words, insn.f[0]) {
                                for k in 0..count {
                                    written.insert(first + k);
                                }
                            }
                            None
                        }
                        // NBA destinations are not active writes at time zero: a
                        // flop still holds X before its first clock edge and must
                        // not be treated as X-free merely because it has an NBA
                        // assignment.
                        Some(Op::StoreNba)
                        | Some(Op::ConstStoreNba)
                        | Some(Op::RangeStoreNba)
                        | Some(Op::WStoreNba)
                        | Some(Op::WRangeStoreNba)
                        | Some(Op::RangeFillNbaW)
                        | Some(Op::RangeStoreNbaW)
                        | Some(Op::RangeStoreNbaDyn)
                        | Some(Op::ElemStoreNba)
                        | Some(Op::ElemStoreNbaFromSig)
                        | Some(Op::NbaFromElem) => None,
                        _ => None,
                    };
                    if let Some(sig) = dst {
                        written.insert(sig);
                    }
                }
            }
            let mut dropped = false;
            let mut keep = Vec::with_capacity(pending.len());
            for p in pending {
                let unknown: Vec<u32> = p
                    .reads
                    .iter()
                    .copied()
                    .filter(|sig| {
                        !written.contains(sig)
                            && self
                                .signal_table
                                .get(*sig as usize)
                                .is_none_or(|v| v.has_xz())
                    })
                    .collect();
                if unknown.is_empty() {
                    keep.push(p);
                } else {
                    let name = self.name_for_id(unknown[0] as usize);
                    rejected.push((
                        p.label.clone(),
                        format!(
                            "reads signal {name} which is not X-free (undriven or four-state) at \
                             time zero and is not written by an admitted block"
                        ),
                    ));
                    dropped = true;
                }
            }
            pending = keep;
            if !dropped {
                break;
            }
        }

        // ---- assemble ------------------------------------------------------
        // Clocked blocks first: the shader's clocked range is a prefix.
        pending.sort_by_key(|p| match p.kind {
            BlockKind::Clocked => 0u8,
            BlockKind::Comb => 1,
        });
        let mut insns: Vec<Insn> = Vec::new();
        let mut blocks: Vec<Block> = Vec::new();
        let mut num_regs = 0u32;
        let mut nba_cap = 0u32;
        let mut reg_words = 0u32;
        let mut const_words: Vec<u32> = Vec::new();
        let mut jump_words: Vec<u32> = Vec::new();
        let mut elem_words: Vec<u32> = Vec::new();
        // Pool base offsets accumulated across blocks. A block's lowerer writes
        // pool slots relative to its own local pool; when pools are concatenated
        // into one global image, the referenced base slot on every pool-bearing
        // instruction must be shifted by the words already contributed by
        // earlier blocks.
        let mut const_off = 0u32;
        let mut jump_off = 0u32;
        let mut elem_off = 0u32;
        for p in &pending {
            let start = insns.len() as u32;
            let mut body = p.insns.clone();
            for i in &mut body {
                match Op::from_code(i.op) {
                    Some(Op::WConst) => i.f[1] = i.f[1].wrapping_add(const_off),
                    Some(Op::CaseJmp) => i.f[1] = i.f[1].wrapping_add(jump_off),
                    Some(Op::CaseMaskJmp) => i.f[4] = i.f[4].wrapping_add(jump_off),
                    Some(Op::ElemLoad)
                    | Some(Op::ElemStore)
                    | Some(Op::ElemStoreNba)
                    | Some(Op::ElemStoreNbaFromSig)
                    | Some(Op::NbaFromElem) => {
                        i.f[0] = i.f[0].wrapping_add(elem_off);
                    }
                    _ => {}
                }
            }
            if !matches!(body.last(), Some(i) if i.op == Op::Halt.code()) {
                body.push(Insn::new(Op::Halt, [0; 5]));
            }
            let len = body.len() as u32;
            insns.extend(body);
            blocks.push(Block {
                start,
                len,
                kind: p.kind,
                clock_sig: p.clock_sig,
                edge: p.edge,
            });
            num_regs = num_regs.max(p.num_regs);
            nba_cap = nba_cap.saturating_add(p.nba_writes);
            reg_words = reg_words.max(p.reg_words);
            const_words.extend_from_slice(&p.const_words);
            jump_words.extend_from_slice(&p.jump_words);
            elem_words.extend_from_slice(&p.elem_words);
            const_off = const_off.wrapping_add(p.const_words.len() as u32);
            jump_off = jump_off.wrapping_add(p.jump_words.len() as u32);
            elem_off = elem_off.wrapping_add(p.elem_words.len() as u32);
        }

        let signals: Vec<Signal> = widths
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let signed = self.signal_signed.get(i).copied().unwrap_or(false);
                Signal::new(*w, signed)
            })
            .collect();
        let names: Vec<String> = (0..widths.len())
            .map(|i| self.name_for_id(i).to_string())
            .collect();

        let mut program = Program {
            insns,
            blocks,
            num_regs: num_regs.max(1),
            signals,
            nba_cap: nba_cap.max(1),
            max_settle: MAX_SETTLE,
            reg_words,
            sig_stride: 0,
            const_words,
            jump_words,
            elem_words,
        };
        // A wide-signal NBA-only block has no wide register op, so the lowerer
        // leaves `reg_words` at 0; its NBA snapshot still needs one slot per
        // signal word, and the wide entry format is selected from `reg_words > 0`.
        let has_wide_nba = program.insns.iter().any(|i| {
            matches!(
                Op::from_code(i.op),
                Some(Op::RangeFillNbaW) | Some(Op::RangeStoreNbaW)
            )
        });
        if has_wide_nba {
            let max_sig_words = program
                .signals
                .iter()
                .map(|s| s.words)
                .max()
                .unwrap_or(0);
            program.reg_words = program.reg_words.max(max_sig_words);
        }

        program.finalize();

        Design {
            program,
            names,
            rejected,
            notes,
        }
    }

    /// Lower one compiled block, or record why it was refused.
    #[allow(clippy::too_many_arguments)]
    fn lower_one(
        &self,
        cb: &crate::compiler::bytecode::CompiledBlock,
        widths: &[u32],
        label: &str,
        kind: BlockKind,
        clock_sig: u32,
        edge: u32,
        rejected: &mut Vec<(String, String)>,
    ) -> Option<Pending> {
        if cb.has_fallback {
            rejected.push((
                label.to_string(),
                "contains an AST fallback statement".into(),
            ));
            return None;
        }
        let Some(ts) = lower_two_state_unfused(
            cb,
            widths,
            &self.signal_signed,
            &self.signal_real,
            &self.array_first_id,
        ) else {
            rejected.push((
                label.to_string(),
                "not two-state lowerable (X/Z or unsupported shape)".into(),
            ));
            return None;
        };
        let mut reads: Vec<u32> = ts.reads_whole.to_vec();
        reads.extend(ts.reads_slice.iter().map(|(sig, _, _)| *sig));
        reads.sort_unstable();
        reads.dedup();
        match lower_block(&ts) {
            Ok(adm) => {
                // Bounds guard: every cell in a descriptor span must address a
                // real signal-table entry. A span past the mirrored signal image
                // would let the device read or write out-of-bounds storage;
                // refuse the block instead of letting that through.
                let mut span_ok = true;
                for j in (0..adm.elem_words.len()).step_by(4) {
                    let first = adm.elem_words[j];
                    let lo = adm.elem_words[j + 1];
                    let hi = adm.elem_words[j + 2];
                    let count = hi.wrapping_sub(lo).wrapping_add(1);
                    let Some(last) = first.checked_add(count.wrapping_sub(1)) else {
                        span_ok = false;
                        break;
                    };
                    if (first as usize) >= widths.len() || (last as usize) >= widths.len() {
                        span_ok = false;
                        break;
                    }
                }
                if !span_ok {
                    rejected.push((
                        label.to_string(),
                        "element array span addresses a signal outside the mirrored signal table"
                            .into(),
                    ));
                    return None;
                }
                // Runtime-indexed element reads do not appear in `reads_whole`;
                // add every cell in the array span so the X-free fixpoint knows
                // the block may read any of them. The signal-sourced NBA ops
                // also read their source/index signal in f2, which `reads_whole`
                // likewise omits.
                let mut reads = reads;
                for insn in &adm.insns {
                    match Op::from_code(insn.op) {
                        Some(Op::ElemLoad) => {
                            if let Some((first, count)) =
                                elem_span(&adm.elem_words, insn.f[0])
                            {
                                for k in 0..count {
                                    reads.push(first + k);
                                }
                            }
                        }
                        Some(Op::NbaFromElem) => {
                            reads.push(insn.f[2]);
                            if let Some((first, count)) =
                                elem_span(&adm.elem_words, insn.f[0])
                            {
                                for k in 0..count {
                                    reads.push(first + k);
                                }
                            }
                        }
                        Some(Op::ElemStoreNbaFromSig) => {
                            reads.push(insn.f[2]);
                        }
                        _ => {}
                    }
                }
                reads.sort_unstable();
                reads.dedup();
                Some(Pending {
                    label: label.to_string(),
                    kind,
                    clock_sig,
                    edge,
                    insns: adm.insns,
                    num_regs: adm.num_regs,
                    nba_writes: adm.nba_writes,
                    reg_words: adm.reg_words,
                    const_words: adm.const_words,
                    jump_words: adm.jump_words,
                    elem_words: adm.elem_words,
                    reads,
                })
            }
            Err(why) => {
                rejected.push((label.to_string(), why.describe()));
                None
            }
        }
    }
}
