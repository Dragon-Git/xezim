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
use crate::compiler::gpu::ir::{Block, BlockKind, Insn, MAX_SETTLE, NBA_CAP, Op, Program, Signal};
use crate::compiler::gpu::lower::lower_block;

/// One block queued for assembly, in schedule order.
struct Pending {
    label: String,
    kind: BlockKind,
    clock_sig: u32,
    edge: u32,
    insns: Vec<Insn>,
    num_regs: u32,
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
            if *w > 32 {
                // A single wide signal poisons its whole block; record it once
                // so the capability report explains the exclusion.
                let name = self.name_for_id(sig);
                rejected.push((
                    format!("signal {name}"),
                    format!("width {w} exceeds the 32-bit device domain"),
                ));
            }
        }

        // ---- clocked blocks ------------------------------------------------
        let mut clock_domain: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for (i, slot) in self.compiled_edge_blocks.iter().enumerate() {
            let Some(cb) = slot else { continue };
            let Some(eb) = self.edge_blocks.get(i) else {
                continue;
            };
            let edge_term = eb.resolved_sensitivities.iter().find_map(|s| match s.edge {
                EdgeKind::Posedge => Some((s.signal_id as u32, 1u32)),
                EdgeKind::Negedge => Some((s.signal_id as u32, 2u32)),
                _ => None,
            });
            let is_ff = matches!(eb.kind, AlwaysKind::AlwaysFf);
            let Some((clock_sig, edge)) = edge_term else {
                // No edge term: this is a level/comb-shaped block. It is
                // collected from `comb_entries` below, where the interpret's
                // own settle wiring lives.
                if is_ff {
                    rejected.push((
                        format!("always_ff block #{i}"),
                        "no posedge/negedge term in its sensitivity list".into(),
                    ));
                }
                continue;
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
                    if *width > 32 {
                        rejected.push((
                            format!("assign #{i}"),
                            format!("direct copy width {width} exceeds the domain"),
                        ));
                        continue;
                    }
                    let mask = if *width >= 32 {
                        u32::MAX
                    } else {
                        (1u32 << *width) - 1
                    };
                    pending.push(Pending {
                        label: format!("assign #{i}"),
                        kind: BlockKind::Comb,
                        clock_sig: u32::MAX,
                        edge: 0,
                        insns: vec![
                            Insn::new(Op::LoadSig, [0, *src_id as u32, 0, 0, 0]),
                            Insn::new(Op::Store, [*dst_id as u32, 0, mask, 0, 0]),
                        ],
                        num_regs: 1,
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
                        | Some(Op::StoreNba)
                        | Some(Op::ConstStoreNba)
                        | Some(Op::RangeStore)
                        | Some(Op::RangeStoreNba) => Some(insn.f[0]),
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
        for p in &pending {
            let start = insns.len() as u32;
            let mut body = p.insns.clone();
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
        }

        let signals = widths
            .iter()
            .map(|w| Signal {
                width: *w,
                signed: false,
            })
            .collect();
        let names: Vec<String> = (0..widths.len())
            .map(|i| self.name_for_id(i).to_string())
            .collect();

        Design {
            program: Program {
                insns,
                blocks,
                num_regs: num_regs.max(1),
                signals,
                nba_cap: NBA_CAP,
                max_settle: MAX_SETTLE,
            },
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
            Ok(adm) => Some(Pending {
                label: label.to_string(),
                kind,
                clock_sig,
                edge,
                insns: adm.insns,
                num_regs: adm.num_regs,
                reads,
            }),
            Err(why) => {
                rejected.push((label.to_string(), why.describe()));
                None
            }
        }
    }
}
