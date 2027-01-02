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
use crate::ast::expr::{ExprKind, Expression, NumberLiteral};
use crate::compiler::bytecode::lower_two_state_unfused_allow_empty;

use super::Simulator;
use super::comb_network::{BitRef, CombItem, FusedGate, GateBin};
use super::scheduler_state::EdgeKind;
use super::value::Value;
use crate::compiler::gpu::Design;
use crate::compiler::gpu::ir::{
    Block, BlockKind, ELEM_PACKED_FLAG, EVENT_RESET_EDGE_SHIFT, EVENT_RESET_SIG_MASK, Insn,
    MEM_MAX_COUNT, MAX_SETTLE, MAX_WIDTH, MAX_WORDS, MemSeg, Op, Program, RESET_EDGE_ANY,
    RESET_EDGE_NEGEDGE, RESET_EDGE_POSEDGE, Signal, words_for,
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

/// Value words per NBA entry plane: the maximum word count of any signal an
/// NBA operation can target (including element-backed signals and packed-RAM
/// cells), so entry slots stay compact when the program's `reg_words` is large
/// only because of unrelated wide datapath signals.
fn nba_plane_words(program: &Program) -> u32 {
    let words = |sig: u32| program.signals.get(sig as usize).map(|m| m.words).unwrap_or(1);
    let mut elem_max = 1u32;
    for rec in program.elem_words.chunks_exact(4) {
        let first = rec[0];
        let span = rec[2].saturating_sub(rec[1]);
        for s in first..=first.saturating_add(span) {
            elem_max = elem_max.max(words(s));
        }
    }
    let mem_max = program
        .mem_segs
        .iter()
        .map(|m| (m.width + 31) / 32)
        .max()
        .unwrap_or(1);
    let mut w = 1u32;
    for insn in &program.insns {
        let f = insn.f;
        match Op::from_code(insn.op) {
            Some(Op::StoreNba)
            | Some(Op::ConstStoreNba)
            | Some(Op::RangeStoreNba)
            | Some(Op::RangeStoreNbaDyn)
            | Some(Op::RangeFillNbaW)
            | Some(Op::RangeStoreNbaW)
            | Some(Op::WStoreNba)
            | Some(Op::WRangeStoreNba)
            | Some(Op::RangeStoreW) => {
                w = w.max(words(f[0]));
            }
            Some(Op::NbaFromElem) | Some(Op::WNbaFromElem) => {
                w = w.max(words(f[1])).max(elem_max);
            }
            Some(Op::ElemStoreNba) | Some(Op::ElemStoreNbaFromSig) => {
                w = w.max(elem_max);
            }
            Some(Op::WElemStoreNba) => {
                w = w.max(elem_max).max(mem_max);
            }
            _ => {}
        }
    }
    w
}

/// Split a simulator `Value` into its per-`u32`-word X/Z mask seed. The mask
/// plane mirrors the value plane word-for-word; inline values take the low
/// half of each 64-bit mask word, wide values split across the two halves.
fn signal_xz_seed(value: &Value, words: u32) -> Vec<u32> {
    let n = words as usize;
    let mut v64 = vec![0u64; n.max(1)];
    let mut x64 = vec![0u64; n.max(1)];
    value.write_val_xz_words(&mut v64, &mut x64);
    (0..n)
        .map(|w| {
            let x = x64[w / 2];
            if w % 2 == 0 {
                x as u32
            } else {
                (x >> 32) as u32
            }
        })
        .collect()
}

/// Decode the CPU packed-arena segment index from a RAM descriptor.
fn packed_segment(first: u32) -> Option<usize> {
    if first & ELEM_PACKED_FLAG == 0 {
        None
    } else {
        Some((first & !ELEM_PACKED_FLAG) as usize)
    }
}

/// Whether a lowered block writes a packed-RAM cell (element descriptor with
/// the packed flag). Read-only combinational packed access is allowed: clocked
/// blocks commit their NBAs before the combinational settle phase, so the
/// comb pass observes the same post-edge memory image the CPU does.
fn insns_write_packed(insns: &[Insn]) -> bool {
    insns.iter().any(|i| {
        matches!(
            Op::from_code(i.op),
            Some(Op::ElemStore)
                | Some(Op::ElemStoreNba)
                | Some(Op::ElemStoreNbaFromSig)
                | Some(Op::WElemStore)
                | Some(Op::WElemStoreNba)
        )
    })
}

impl Simulator {
    /// Append the originating instance and RTL location to an admission label.
    /// Block indices are stable internally but are not enough to diagnose a
    /// real design; the cold entry metadata already carries the scope/span.
    fn gpu_block_label(
        &self,
        base: &str,
        scope: Option<&str>,
        span: crate::ast::Span,
    ) -> String {
        let scope = scope.map(str::trim).filter(|s| !s.is_empty());
        let src_file = scope.and_then(|scope| self.scope_src_file(Some(scope)));
        let location = self.span_file_line_in(span, src_file);
        match (location, scope) {
            (Some(location), Some(scope)) => format!("{base} [{scope} {location}]"),
            (Some(location), None) => format!("{base} [{location}]"),
            (None, Some(scope)) => format!("{base} [{scope}]"),
            (None, None) => base.to_string(),
        }
    }
}

fn check_bit_ref(widths: &[u32], bit: &BitRef, role: &str) -> Result<(), String> {
    let width = widths
        .get(bit.sig_id as usize)
        .copied()
        .ok_or_else(|| format!("{role} references unknown signal {}", bit.sig_id))?;
    if bit.bit >= width {
        return Err(format!(
            "{role} bit {} is outside signal width {width}",
            bit.bit
        ));
    }
    Ok(())
}

/// A block whose only non-diagnostic footprint is a file/host-output task:
/// its fallback statements open/write trace files and every RTL signal it
/// writes is an internal hierarchy signal (not a top-level port) used only by
/// this same diagnostic block. The GPU batch path has no host file output, so
/// omitting the block is equivalent to dropping the `$fwrite` diagnostic
/// statements of a display-only block; the CPU simulator still runs it.
fn insn_reads_signal_set(insn: &crate::compiler::bytecode::Insn, writes: &[u32]) -> bool {
    use crate::compiler::bytecode::Insn;
    let hit = |s: u32| writes.binary_search(&s).is_ok();
    match insn {
        Insn::LoadSignal(_, s) | Insn::LoadSignalSigned(_, s) | Insn::LoadSignalBit(_, s, _) => hit(*s),
        Insn::LoadSignalRange(d) => hit(d.signal_id),
        Insn::LoadSignalRangeDyn(d) => hit(d.signal_id),
        Insn::BranchIfSignalFalse(s, _, _) => hit(*s),
        Insn::LoadArrayElem(d) => {
            if let crate::compiler::bytecode::ArrayOperand::Dense { first_id, hi, .. } = d.array.as_ref() {
                let cnt = (*hi).max(0) as usize;
                writes.iter().any(|&w| (w as usize) >= *first_id && (w as usize) < first_id.saturating_add(cnt + 1))
            } else { false }
        }
        _ => false,
    }
}

fn block_is_host_file_diagnostic(
    sim: &Simulator,
    cb: &crate::compiler::bytecode::CompiledBlock,
) -> bool {
    use crate::compiler::bytecode::Insn;
    let mut has_host_file_task = false;
    let mut writes: Vec<u32> = Vec::new();
    for insn in &cb.instructions {
        match insn {
            Insn::StmtFallback(p) => {
                let text = format!("{:?}", p.0);
                if text.contains("$fopen")
                    || text.contains("$fwrite")
                    || text.contains("$fclose")
                    || text.contains("$fflush")
                {
                    has_host_file_task = true;
                }
            }
            Insn::EvalExprFallback(p) => {
                let text = format!("{:?}", p.fallback.0);
                if text.contains("$fopen")
                    || text.contains("$fwrite")
                    || text.contains("$fclose")
                    || text.contains("$fflush")
                {
                    has_host_file_task = true;
                }
            }
            Insn::NbaAssign(sig, ..) | Insn::BlockingAssign(sig, ..) => {
                writes.push(*sig);
            }
            Insn::NbaAssignRange(d) => writes.push(d.signal_id),
            Insn::BlockingAssignRange(d) => writes.push(d.signal_id),
            Insn::StoreDynElem(..) => return false,
            _ => {}
        }
    }
    if !has_host_file_task || writes.is_empty() {
        return false;
    }
    writes.sort_unstable();
    writes.dedup();
    // If any other block reads a signal this block writes, the block is not a
    // pure diagnostic sink (e.g. simulator_ctrl's rvalid_o feeds the bus);
    // its RTL updates must be lowered instead of omitting the block.
    let me = cb as *const _ as *const ();
    for slot in sim.compiled_edge_blocks.iter().flatten() {
        if slot as *const _ as *const () != me
            && slot
                .instructions
                .iter()
                .any(|i| insn_reads_signal_set(i, &writes))
        {
            return false;
        }
    }
    for entry in &sim.comb_entries {
        let other = match &entry.item {
            CombItem::CompiledContAssign { compiled } => Some(compiled),
            CombItem::CompiledAlwaysBlock { compiled, .. } => Some(compiled),
            _ => None,
        };
        if let Some(other) = other
            && other as *const _ as *const () != me
            && other
                .instructions
                .iter()
                .any(|i| insn_reads_signal_set(i, &writes))
        {
            return false;
        }
    }
    // Internal hierarchy names are `top.instance...signal` (>=2 dots); a
    // top-level port would be `top.port` and must never be silently dropped.
    writes.iter().all(|&w| {
        let nm = sim.name_for_id(w as usize);
        nm.matches('.').count() >= 2
    })
}

fn bit_extract_insn(bit: &BitRef, dst_reg: u32) -> Insn {
    if bit.bit < 32 {
        Insn::new(Op::SigBit, [dst_reg, bit.sig_id, bit.bit, 0, 0, 0, 0])
    } else {
        Insn::new(Op::SigBitWide, [dst_reg, bit.sig_id, bit.bit, 0, 0, 0, 0])
    }
}

fn bit_store_insn(dst: &BitRef, src_reg: u32) -> Insn {
    if dst.bit < 32 {
        // RangeStore merges only the requested [hi, lo] field into the current
        // word; a whole-word Store would clear neighboring bits.
        Insn::new(
            Op::RangeStore,
            [dst.sig_id, dst.bit, dst.bit, src_reg, 1, 0, 0],
        )
    } else {
        // RangeStoreW takes the inclusive [hi, lo] window and a one-bit mask;
        // the narrow source register is spliced without touching other words.
        Insn::new(
            Op::RangeStoreW,
            [dst.sig_id, dst.bit, dst.bit, src_reg, 1, 0, 0],
        )
    }
}

/// Re-encode one scalar fused gate. The CPU comb network has already reduced
/// these forms to bit references; only the two-state scalar subset is admitted.
fn fused_gate_pending(
    op: &FusedGate,
    label: &str,
    widths: &[u32],
) -> Result<Pending, String> {
    let mut insns = Vec::with_capacity(5);
    let mut reads = Vec::new();
    let mut add_read = |bit: &BitRef| {
        reads.push(bit.sig_id);
        check_bit_ref(widths, bit, "gate input")
    };

    let num_regs = match op {
        FusedGate::Buf1 { dst, src, invert } => {
            check_bit_ref(widths, dst, "gate output")?;
            add_read(src)?;
            insns.push(bit_extract_insn(src, 0));
            if *invert {
                insns.push(Insn::new(Op::Not, [0, 0, 1, 0, 0, 0, 0]));
            }
            insns.push(bit_store_insn(dst, 0));
            1
        }
        FusedGate::Bin2 {
            dst,
            a,
            b,
            op: gate,
            invert,
        } => {
            check_bit_ref(widths, dst, "gate output")?;
            add_read(a)?;
            add_read(b)?;
            insns.push(bit_extract_insn(a, 0));
            insns.push(bit_extract_insn(b, 1));
            let opcode = match gate {
                GateBin::And => Op::And,
                GateBin::Or => Op::Or,
                GateBin::Xor => Op::Xor,
            };
            insns.push(Insn::new(opcode, [0, 0, 1, 0, 0, 0, 0]));
            if *invert {
                insns.push(Insn::new(Op::Not, [0, 0, 1, 0, 0, 0, 0]));
            }
            insns.push(bit_store_insn(dst, 0));
            2
        }
        FusedGate::Mux2 { dst, s, t, e } => {
            check_bit_ref(widths, dst, "gate output")?;
            add_read(s)?;
            add_read(t)?;
            add_read(e)?;
            insns.push(bit_extract_insn(s, 0));
            insns.push(bit_extract_insn(t, 1));
            insns.push(bit_extract_insn(e, 2));
            // Sel fields are [d, selector, true, false, mask].
            insns.push(Insn::new(Op::Sel, [3, 0, 1, 2, 1, 0, 0]));
            insns.push(bit_store_insn(dst, 3));
            4
        }
        FusedGate::UdpLut3 { .. } | FusedGate::UdpCombLut { .. } => {
            return Err("UDP lookup table is CPU-only".to_string());
        }
    };

    reads.sort_unstable();
    reads.dedup();

    Ok(Pending {
        label: label.to_string(),
        kind: BlockKind::Comb,
        clock_sig: u32::MAX,
        edge: 0,
        event: 0,
        insns,
        num_regs,
        nba_writes: 0,
        reg_words: 0,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        elem_words: Vec::new(),
        reads,
        writes: Vec::new(),
        tsx: false,
        four_state: false,
    })
}

/// Lower `assign dst = src` fanout: one source copied to several exact-width
/// destinations (port wiring, clock enables). One load feeds every store.
fn fanout_pending(
    src_id: u32,
    dst_ids: &[usize],
    widths: &[u32],
    label: String,
) -> Result<Pending, String> {
    let width = *widths
        .get(src_id as usize)
        .ok_or_else(|| format!("fanout source {src_id} is outside the signal table"))?;
    if width == 0 || width > crate::compiler::gpu::ir::MAX_WIDTH {
        return Err(format!("fanout width {width} is outside the device domain"));
    }
    let mut insns = Vec::with_capacity(1 + dst_ids.len());
    let reg_words;
    if width <= 32 {
        let mask = if width == 32 { u32::MAX } else { (1u32 << width) - 1 };
        insns.push(Insn::new(Op::LoadSig, [0, src_id, 0, 0, 0, 0, 0]));
        for &dst in dst_ids {
            if widths.get(dst).copied() != Some(width) {
                return Err(format!("fanout destination {dst} width differs from source"));
            }
            insns.push(Insn::new(Op::Store, [dst as u32, 0, mask, 0, 0, 0, 0]));
        }
        reg_words = 0;
    } else {
        insns.push(Insn::new(Op::WLoadSig, [0, src_id, 0, 0, 0, 0, 0]));
        for &dst in dst_ids {
            if widths.get(dst).copied() != Some(width) {
                return Err(format!("fanout destination {dst} width differs from source"));
            }
            insns.push(Insn::new(Op::WStore, [dst as u32, 0, 0, 0, 0, 0, 0]));
        }
        reg_words = words_for(width);
    }
    let reads = vec![src_id];
    Ok(Pending {
        label,
        kind: BlockKind::Comb,
        clock_sig: u32::MAX,
        edge: 0,
        event: 0,
        insns,
        num_regs: 1,
        nba_writes: 0,
        reg_words,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        elem_words: Vec::new(),
        reads,
        writes: Vec::new(),
        tsx: false,
        four_state: false,
    })
}

/// Lower the batched one-bit AND/NAND fanout (`dst = common & other`, optional
/// inversion) as one gate per branch, sharing the common operand's bit load.
fn fused_and_fanout_pending(
    common: &BitRef,
    branches: &[crate::compiler::simulator::comb_network::FusedAndBranch],
    invert: bool,
    widths: &[u32],
    label: String,
) -> Result<Pending, String> {
    check_bit_ref(widths, common, "fanout gate common input")?;
    let mut insns = Vec::with_capacity(2 + branches.len() * 4);
    let mut reads = vec![common.sig_id];
    insns.push(bit_extract_insn(common, 0));
    for br in branches {
        check_bit_ref(widths, &br.dst, "fanout gate output")?;
        check_bit_ref(widths, &br.other, "fanout gate input")?;
        reads.push(br.other.sig_id);
        insns.push(bit_extract_insn(&br.other, 1));
        insns.push(Insn::new(Op::And, [2, 0, 1, 0, 0, 0, 0]));
        if invert {
            insns.push(Insn::new(Op::Not, [2, 2, 1, 0, 0, 0, 0]));
        }
        insns.push(bit_store_insn(&br.dst, 2));
    }
    reads.sort_unstable();
    reads.dedup();
    Ok(Pending {
        label,
        kind: BlockKind::Comb,
        clock_sig: u32::MAX,
        edge: 0,
        event: 0,
        insns,
        num_regs: 3,
        nba_writes: 0,
        reg_words: 0,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        elem_words: Vec::new(),
        reads,
        writes: Vec::new(),
        tsx: false,
        four_state: false,
    })
}

/// Lower whole-array/row `BulkArrayCopy` runs into per-element signal copies.
fn bulk_array_copy_pending(
    runs: &[crate::compiler::simulator::comb_network::BulkCopyRun],
    widths: &[u32],
    label: String,
) -> Result<Option<Pending>, String> {
    let mut pairs: Vec<(u32, u32, u32)> = Vec::new();
    for run in runs {
        for k in 0..run.len {
            let src = run.src_first as isize + k as isize * run.src_step;
            let dst = run.dst_first as isize + k as isize * run.dst_step;
            if src < 0 || dst < 0 {
                return Err("bulk array copy run addresses a negative element".into());
            }
            let (src, dst) = (src as usize, dst as usize);
            let sw = *widths
                .get(src)
                .ok_or_else(|| format!("bulk copy source {src} is outside the signal table"))?;
            let dw = *widths
                .get(dst)
                .ok_or_else(|| format!("bulk copy destination {dst} is outside the signal table"))?;
            if sw != dw || sw == 0 || sw > crate::compiler::gpu::ir::MAX_WIDTH {
                return Err(format!(
                    "bulk copy element widths do not match or leave the device domain ({sw} -> {dw})"
                ));
            }
            pairs.push((dst as u32, src as u32, sw));
        }
    }
    if pairs.is_empty() {
        return Ok(None);
    }
    let width = pairs[0].2;
    if pairs.iter().any(|p| p.2 != width) {
        return Err("bulk array copy run mixes element widths".into());
    }
    let mut insns = Vec::new();
    let mut reads = Vec::new();
    let reg_words;
    if width <= 32 {
        let mask = if width == 32 { u32::MAX } else { (1u32 << width) - 1 };
        for &(dst, src, _) in &pairs {
            reads.push(src);
            insns.push(Insn::new(Op::LoadSig, [0, src, 0, 0, 0, 0, 0]));
            insns.push(Insn::new(Op::Store, [dst, 0, mask, 0, 0, 0, 0]));
        }
        reg_words = 0;
    } else {
        for &(dst, src, _) in &pairs {
            reads.push(src);
            insns.push(Insn::new(Op::WLoadSig, [0, src, 0, 0, 0, 0, 0]));
            insns.push(Insn::new(Op::WStore, [dst, 0, 0, 0, 0, 0, 0]));
        }
        reg_words = words_for(width);
    }
    reads.sort_unstable();
    reads.dedup();
    Ok(Some(Pending {
        label,
        kind: BlockKind::Comb,
        clock_sig: u32::MAX,
        edge: 0,
        event: 0,
        insns,
        num_regs: 1,
        nba_writes: 0,
        reg_words,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        elem_words: Vec::new(),
        reads,
        writes: Vec::new(),
        tsx: false,
        four_state: false,
    }))
}

/// Whether `e` is an all-zero assignment pattern (a synthesized default for
/// an unconnected port array is lowered to `logic [..] '({default: 0})`).
fn pattern_is_all_zero(e: &Expression) -> bool {
    match &e.kind {
        ExprKind::Number(n) => matches!(
            &**n,
            NumberLiteral::Integer { value, .. }
                if value.trim().parse::<u64>().ok() == Some(0)
                    || value.trim().trim_start_matches(['\'', '0', 'd', 'D', 'b', 'B', 'h', 'H']).trim_matches('_') == "0"
        ),
        ExprKind::Paren(inner) => pattern_is_all_zero(inner),
        ExprKind::AssignmentPattern(items) => {
            !items.is_empty()
                && items.iter().all(|it| match it {
                    crate::ast::expr::AssignmentPatternItem::Ordered(x)
                    | crate::ast::expr::AssignmentPatternItem::Named(_, x)
                    | crate::ast::expr::AssignmentPatternItem::Typed(_, x)
                    | crate::ast::expr::AssignmentPatternItem::Default(x)
                    | crate::ast::expr::AssignmentPatternItem::Keyed(_, x) => {
                        pattern_is_all_zero(x)
                    }
                })
        }
        _ => false,
    }
}

fn is_typed_zero_pattern(e: &Expression) -> bool {
    matches!(&e.kind, ExprKind::TypedPattern { pattern, .. } if pattern_is_all_zero(pattern))
}

/// Lower a constant zero write to one signal (the four synthesized ignored
/// cache-port array defaults in Ibex).
fn const_zero_write_pending(dst: u32, width: u32, label: String) -> Result<Pending, String> {
    if width == 0 || width > crate::compiler::gpu::ir::MAX_WIDTH {
        return Err(format!("constant write width {width} is outside the device domain"));
    }
    let mut insns = Vec::new();
    let mut const_words = Vec::new();
    let reg_words;
    if width <= 32 {
        let mask = if width == 32 { u32::MAX } else { (1u32 << width) - 1 };
        insns.push(Insn::new(Op::Const, [0, 0, 0, 0, 0, 0, 0]));
        insns.push(Insn::new(Op::Store, [dst, 0, mask, 0, 0, 0, 0]));
        reg_words = 0;
    } else {
        let u64_words = width.div_ceil(64);
        for _ in 0..u64_words {
            const_words.push(0u32);
            const_words.push(0u32);
        }
        insns.push(Insn::new(Op::WConst, [0, 0, u64_words * 2, 0, 0, 0, 0]));
        insns.push(Insn::new(Op::WStore, [dst, 0, 0, 0, 0, 0, 0]));
        reg_words = words_for(width);
    }
    Ok(Pending {
        label,
        kind: BlockKind::Comb,
        clock_sig: u32::MAX,
        edge: 0,
        event: 0,
        insns,
        num_regs: 1,
        nba_writes: 0,
        reg_words,
        const_words,
        jump_words: Vec::new(),
        elem_words: Vec::new(),
        reads: Vec::new(),
        writes: Vec::new(),
        tsx: false,
        four_state: false,
    })
}

/// One block queued for assembly, in schedule order.
struct Pending {
    label: String,
    kind: BlockKind,
    clock_sig: u32,
    edge: u32,
    event: u32,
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
    /// Signals this block writes (used to decide whether an oversized signal
    /// participates in the admitted device image).
    writes: Vec<u32>,
    /// The block's TsInsn stream satisfies the narrow X-plane-capable subset
    /// (see `tsx_insn_ok`): a block carrying this flag can be admitted as
    /// four-state when the strict two-state fixpoint would otherwise drop it.
    tsx: bool,
    /// Four-state (X/Z) admission: the unknown-mask plane mirrors this block's
    /// value plane. Settled by the X-free fixpoint; `false` on the two-state path.
    four_state: bool,
}

impl Simulator {
    /// Build a device program for the current elaborated design.
    ///
    /// Time-zero extraction should first call
    /// [`Simulator::prepare_gpu_time_zero`] so immediate `initial`
    /// assignments and delta-cycle settle are reflected in the seed image.
    ///
    /// The schedule the device uses is fixed by the synthesizable subset:
    /// legacy programs evaluate every clocked block once per cycle, while
    /// event-mode programs evaluate only blocks with a clock/reset edge or an
    /// active reset at time zero; the NBA region then commits and combinational
    /// blocks settle. Anything outside that contract is either rejected per
    /// block or reported as a note that limits what a matching result means.
    pub fn gpu_design(&self) -> Design {
        let mut pending: Vec<Pending> = Vec::new();
        let mut rejected: Vec<(String, String)> = Vec::new();
        let mut notes: Vec<String> = Vec::new();

        let mut widths: Vec<u32> = self.signal_widths.clone();
        let mut oversized: Vec<(usize, u32)> = Vec::new();
        for (sig, w) in widths.iter().enumerate() {
            if *w > MAX_WIDTH {
                // Defer: a signal wider than the device domain only blocks the
                // design when an admitted block actually touches it.
                oversized.push((sig, *w));
            }
        }

        // ---- clocked blocks ------------------------------------------------
        let mut clock_domain: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for (i, slot) in self.compiled_edge_blocks.iter().enumerate() {
            if self.edge_block_retired.get(i).copied().unwrap_or(false) {
                continue;
            }
            let Some(eb) = self.edge_blocks.get(i) else {
                rejected.push((
                    format!("edge block #{i}"),
                    "GPU backend has no edge-block metadata for an active block and cannot re-encode it".into(),
                ));
                continue;
            };
            let block_label = self.gpu_block_label(
                &format!("{:?} block #{i}", eb.kind),
                Some(&eb.scope),
                eb.stmt.span,
            );
            let ff_label = self.gpu_block_label(
                &format!("always_ff #{i}"),
                Some(&eb.scope),
                eb.stmt.span,
            );
            let Some(cb) = slot else {
                rejected.push((
                    block_label.clone(),
                    "GPU backend requires a compiled two-state edge block; AST fallback is unsupported".into(),
                ));
                continue;
            };
            if block_is_host_file_diagnostic(self, cb) {
                notes.push(format!(
                    "host file/trace diagnostic block {} omitted from the device program",
                    block_label
                ));
                continue;
            }
            let is_ff = matches!(eb.kind, AlwaysKind::AlwaysFf);
            if eb.resolved_sensitivities.iter().any(|s| s.iff.is_some()) {
                rejected.push((
                    block_label.clone(),
                    "`iff` guard in the sensitivity list is not supported".into(),
                ));
                continue;
            }
            let edge_terms: Vec<_> = eb
                .resolved_sensitivities
                .iter()
                .filter(|s| matches!(s.edge, EdgeKind::Posedge | EdgeKind::Negedge))
                .collect();
            let level_terms: Vec<_> = eb
                .resolved_sensitivities
                .iter()
                .filter(|s| matches!(s.edge, EdgeKind::AnyEdge | EdgeKind::LsbEdge))
                .collect();
            if edge_terms.is_empty()
                || edge_terms.len() > 2
                || level_terms.len() > 1
                || (edge_terms.len() == 2 && !level_terms.is_empty())
            {
                rejected.push((
                    block_label.clone(),
                    "GPU event scheduler supports one clock edge plus at most one scalar \
                     asynchronous reset edge/level term; complex reset expressions, multiple \
                     clock edges and mixed reset networks are not yet admitted"
                        .into(),
                ));
                continue;
            }
            let clock_term = edge_terms[0];
            let clock_sig = clock_term.signal_id as u32;
            let clock_edge = |edge: EdgeKind| match edge {
                EdgeKind::Posedge => 1u32,
                EdgeKind::Negedge => 2u32,
                _ => unreachable!("clock term must be posedge/negedge"),
            };
            let edge = clock_edge(clock_term.edge);
            let encode_reset = |sig: u32, edge: EdgeKind| -> Result<u32, String> {
                if widths.get(sig as usize).copied().unwrap_or(0) != 1 {
                    return Err(
                        "asynchronous reset term must be a scalar signal in the first \
                         event-scheduler slice"
                            .to_string(),
                    );
                }
                let reset_edge = match edge {
                    EdgeKind::Posedge => RESET_EDGE_POSEDGE,
                    EdgeKind::Negedge => RESET_EDGE_NEGEDGE,
                    // `@(rst)` and explicit `edge rst` both trigger on either
                    // scalar transition; the block body decides active level.
                    EdgeKind::AnyEdge | EdgeKind::LsbEdge => RESET_EDGE_ANY,
                };
                Ok((sig & EVENT_RESET_SIG_MASK) | (reset_edge << EVENT_RESET_EDGE_SHIFT))
            };
            let mut reset_candidate: Option<(u32, u32)> = None;
            if let Some(reset) = edge_terms.get(1).copied().or_else(|| level_terms.first().copied())
            {
                let reset_sig = reset.signal_id as u32;
                if reset_sig == clock_sig {
                    rejected.push((
                        block_label.clone(),
                        "clock and asynchronous reset cannot be the same signal".into(),
                    ));
                    continue;
                }
                match encode_reset(reset_sig, reset.edge) {
                    Ok(event) => reset_candidate = Some((reset_sig, event)),
                    Err(why) => {
                        rejected.push((block_label.clone(), why));
                        continue;
                    }
                }
            }
            if !is_ff && !matches!(eb.kind, AlwaysKind::Always) {
                // `always_comb`/`always_latch` with an edge term is not a shape
                // the cycle schedule can honour.
                rejected.push((
                    block_label.clone(),
                    "edge-sensitive `always_comb`/`always_latch` is not schedulable".into(),
                ));
                continue;
            }
            match self.lower_one(
                cb,
                &widths,
                &ff_label,
                BlockKind::Clocked,
                clock_sig,
                edge,
                &mut rejected,
            ) {
                Some(mut p) => {
                    let mut final_clock = (clock_sig, edge);
                    if let Some((_reset_sig, mut reset_event)) = reset_candidate {
                        if edge_terms.len() == 2 {
                            // Verilog permits `@(negedge rst or posedge clk)`.
                            // The reset input is read by the block body while a
                            // synchronous clock is not; use that to disambiguate
                            // the two edge terms instead of trusting list order.
                            let first_sig = edge_terms[0].signal_id as u32;
                            let second_sig = edge_terms[1].signal_id as u32;
                            let first_read = p.reads.binary_search(&first_sig).is_ok();
                            let second_read = p.reads.binary_search(&second_sig).is_ok();
                            let swapped = match (first_read, second_read) {
                                (false, true) => false,
                                (true, false) => true,
                                _ => {
                                    rejected.push((
                                        block_label.clone(),
                                        "could not distinguish clock from asynchronous reset \
                                         because both or neither edge signal is read in the body"
                                            .into(),
                                    ));
                                    continue;
                                }
                            };
                            if swapped {
                                let new_clock_sig = second_sig;
                                let new_clock_edge = clock_edge(edge_terms[1].edge);
                                let new_reset_event =
                                    match encode_reset(first_sig, edge_terms[0].edge) {
                                        Ok(event) => event,
                                        Err(why) => {
                                            rejected.push((block_label.clone(), why));
                                            continue;
                                        }
                                    };
                                final_clock = (new_clock_sig, new_clock_edge);
                                reset_event = new_reset_event;
                            }
                        }
                        p.clock_sig = final_clock.0;
                        p.edge = final_clock.1;
                        p.event = reset_event;
                    }
                    *clock_domain.entry(final_clock).or_insert(0) += 1;
                    pending.push(p);
                }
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
                    "{n} clock domains detected; the GPU event scheduler evaluates each admitted \
                     clocked block only on its own clock/reset event"
                ));
            }
        }

        // ---- combinational blocks -----------------------------------------
        for (i, entry) in self.comb_entries.iter().enumerate() {
            let block_label = |base: &str| {
                self.gpu_block_label(
                    base,
                    entry.cold.scope_hint.as_deref(),
                    entry.cold.span,
                )
            };
            match &entry.item {
                CombItem::CompiledContAssign { compiled } => {
                    let label = block_label(&format!("assign #{i}"));
                    if let Some(p) = self.lower_one(
                        compiled,
                        &widths,
                        &label,
                        BlockKind::Comb,
                        u32::MAX,
                        0,
                        &mut rejected,
                    ) {
                        pending.push(p);
                    }
                }
                CombItem::CompiledAlwaysBlock { compiled, .. } => {
                    let label = block_label(&format!("always #{i}"));
                    if let Some(p) = self.lower_one(
                        compiled,
                        &widths,
                        &label,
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
                                Insn::new(Op::WLoadSig, [0, *src_id as u32, 0, 0, 0, 0, 0]),
                                Insn::new(Op::WStore, [*dst_id as u32, 0, 0, 0, 0, 0, 0]),
                            ],
                            words_for(*width),
                        )
                    } else {
                        (
                            vec![
                                Insn::new(Op::LoadSig, [0, *src_id as u32, 0, 0, 0, 0, 0]),
                                Insn::new(Op::Store, [*dst_id as u32, 0, mask, 0, 0, 0, 0]),
                            ],
                            0,
                        )
                    };
                    pending.push(Pending {
                        label: block_label(&format!("assign #{i}")),
                        kind: BlockKind::Comb,
                        clock_sig: u32::MAX,
                        edge: 0,
                        event: 0,
                        insns,
                        num_regs: 1,
                        nba_writes: 0,
                        reg_words,
                        const_words: Vec::new(),
                        jump_words: Vec::new(),
                        elem_words: Vec::new(),
                        reads: vec![*src_id as u32],
                        writes: vec![*dst_id as u32],
                        tsx: false,
                        four_state: false,
                    });
                }
                CombItem::FastDirectCopy { dst_id, src_id } => {
                    // The destination width decides the plane: a 33..64-bit
                    // copy must use the two-word wide bank, or the upper word
                    // of the destination silently keeps its old value.
                    let width = widths
                        .get(*dst_id as usize)
                        .copied()
                        .or_else(|| widths.get(*src_id as usize).copied())
                        .unwrap_or(32);
                    let wide = width > 32;
                    let mask = if width >= 32 { u32::MAX } else { (1u32 << width) - 1 };
                    let (insns, reg_words) = if wide {
                        (
                            vec![
                                Insn::new(Op::WLoadSig, [0, *src_id as u32, 0, 0, 0, 0, 0]),
                                Insn::new(Op::WStore, [*dst_id as u32, 0, 0, 0, 0, 0, 0]),
                                Insn::new(Op::Halt, [0; 7]),
                            ],
                            words_for(width),
                        )
                    } else {
                        (
                            vec![
                                Insn::new(Op::LoadSig, [0, *src_id as u32, 0, 0, 0, 0, 0]),
                                Insn::new(Op::Store, [*dst_id as u32, 0, mask, 0, 0, 0, 0]),
                                Insn::new(Op::Halt, [0; 7]),
                            ],
                            0,
                        )
                    };
                    pending.push(Pending {
                        label: block_label(&format!("assign #{i}")),
                        kind: BlockKind::Comb,
                        clock_sig: u32::MAX,
                        edge: 0,
                        event: 0,
                        insns,
                        num_regs: 1,
                        nba_writes: 0,
                        reg_words,
                        const_words: Vec::new(),
                        jump_words: Vec::new(),
                        elem_words: Vec::new(),
                        reads: vec![*src_id as u32],
                        writes: vec![*dst_id as u32],
                        tsx: false,
                        four_state: false,
                    });
                }
                CombItem::ContAssign { rhs, delay: 0, .. } if is_typed_zero_pattern(rhs) => {
                    let label = block_label(&format!("comb #{i}"));
                    if let [dst] = entry.cold.write_signal_ids.as_slice() {
                        let width = widths.get(*dst as usize).copied().unwrap_or(0);
                        match const_zero_write_pending(*dst, width, label.clone()) {
                            Ok(p) => pending.push(p),
                            Err(why) => rejected.push((label, why)),
                        }
                    } else {
                        rejected.push((label, "constant assign has no single destination".into()));
                    }
                }
                CombItem::FastDirectFanout { src_id, dst_ids } => {
                    let label = block_label(&format!("comb #{i}"));
                    match fanout_pending(*src_id as u32, dst_ids, &widths, label.clone()) {
                        Ok(p) => pending.push(p),
                        Err(why) => rejected.push((label, why)),
                    }
                }
                CombItem::FusedAndFanout {
                    common,
                    branches,
                    invert,
                } => {
                    let label = block_label(&format!("comb #{i}"));
                    match fused_and_fanout_pending(common, branches, *invert, &widths, label.clone())
                    {
                        Ok(p) => pending.push(p),
                        Err(why) => rejected.push((label, why)),
                    }
                }
                CombItem::BulkArrayCopy { runs } => {
                    let label = block_label(&format!("comb #{i}"));
                    match bulk_array_copy_pending(runs, &widths, label.clone()) {
                        Ok(Some(p)) => pending.push(p),
                        Ok(None) => {}
                        Err(why) => rejected.push((label, why)),
                    }
                }
                CombItem::FusedGate { op } => {
                    let label = block_label(&format!("comb #{i}"));
                    match fused_gate_pending(op, &format!("fused gate #{i}"), &widths) {
                        Ok(p) => pending.push(p),
                        Err(why) => rejected.push((label, why)),
                    }
                }
                CombItem::Noop => {}
                other => {
                    // Vector/scatter forms and interpreted continuous assigns
                    // are still CPU-only fast paths. Scalar fused gates above
                    // retain enough bit-level structure to re-encode directly.
                    let tag = match other {
                        CombItem::ContAssign { .. } => "interpreted continuous assign",
                        CombItem::FastDirectFanout { .. } => "fanout copy",
                        CombItem::FusedBufFanout { .. } => "fused buffer fanout",
                        CombItem::FusedAndFanout { .. } => "fused AND fanout",
                        CombItem::VectorGate { .. } => "vector gate",
                        CombItem::ScatterGate { .. } => "scatter gate",
                        CombItem::NetDelay { .. } => "net delay",
                        CombItem::AlwaysBlock { .. } => "interpreted always block",
                        _ => "unsupported comb entry",
                    };
                    let label = block_label(&format!("comb #{i}"));
                    rejected.push((label, format!("{tag} is CPU-only")));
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
                        Some(Op::ConstStore) | Some(Op::SigStore) => Some(insn.f[2]),
                        Some(Op::Store)
                        | Some(Op::RangeStore)
                        | Some(Op::WStore)
                        | Some(Op::WRangeStore)
                        | Some(Op::RangeFillW)
                        | Some(Op::RangeStoreW)
                        | Some(Op::BitStoreDyn)
                        | Some(Op::RangeStoreDyn) => Some(insn.f[0]),
                        Some(Op::ElemStore) | Some(Op::WElemStore) => {
                            if let Some((first, count)) = elem_span(&p.elem_words, insn.f[0]) {
                                if packed_segment(first).is_none() {
                                    for k in 0..count {
                                        written.insert(first + k);
                                    }
                                }
                            }
                            None
                        }
                        // NBA destinations are storage elements in the two-state
                        // device image: unused array cells and NBA-written scalar
                        // flops start from zero. A signal with no blocking or NBA
                        // driver still remains inadmissible. Packed-arena segments
                        // are recorded separately below.
                        Some(Op::ElemStoreNba)
                        | Some(Op::ElemStoreNbaFromSig)
                        | Some(Op::WElemStoreNba) => {
                            if let Some((first, count)) = elem_span(&p.elem_words, insn.f[0]) {
                                if packed_segment(first).is_none() {
                                    for k in 0..count {
                                        written.insert(first + k);
                                    }
                                }
                            }
                            None
                        }
                        Some(Op::StoreNba)
                        | Some(Op::ConstStoreNba)
                        | Some(Op::RangeStoreNba)
                        | Some(Op::WStoreNba)
                        | Some(Op::WRangeStoreNba)
                        | Some(Op::RangeFillNbaW)
                        | Some(Op::RangeStoreNbaW)
                        | Some(Op::RangeStoreNbaDyn) => Some(insn.f[0]),
                        Some(Op::NbaFromElem) | Some(Op::WNbaFromElem) => Some(insn.f[1]),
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
                    // Strict two-state admission: a clean block that reads only
                    // written or X-free signals stays on the two-state path.
                    keep.push(p);
                } else if p.tsx {
                    // Narrow X-plane-capable subset: admit as four-state. The
                    // unknown reads are mirrored through the mask plane rather
                    // than silently zero-filled; the two-state fixpoint rules
                    // above are not weakened for blocks outside this subset.
                    let mut q = p;
                    q.four_state = true;
                    keep.push(q);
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

        // A package constant array that no admitted block reads or writes
        // (e.g. SHA-2 round constants in an unused vendor package) must not
        // poison the whole design: its width never enters a lane image. Keep
        // it in the name table with a 1-bit placeholder image and record why.
        {
            let mut touched: Vec<u32> = Vec::new();
            for p in &pending {
                touched.extend_from_slice(&p.reads);
                touched.extend_from_slice(&p.writes);
            }
            touched.sort_unstable();
            touched.dedup();
            for (sig, w) in oversized {
                let name = self.name_for_id(sig).to_string();
                if touched.binary_search(&(sig as u32)).is_ok() {
                    rejected.push((
                        format!("signal {name}"),
                        format!("width {w} exceeds the {MAX_WIDTH}-bit device domain"),
                    ));
                } else {
                    widths[sig] = 1;
                    notes.push(format!(
                        "unreferenced over-width signal {name} ({w} bits) is excluded from the device value image"
                    ));
                }
            }
        }

        // ---- packed-arena RAM metadata -------------------------------------
        // Phase 1 mirrors one narrow, clocked RAM segment per descriptor.
        // Combinational reads stay rejected. X/Z cells in the initial arena
        // image are zero-filled like ordinary array cells; runtime four-state
        // writes remain outside the two-state backend.
        let mut seg_map: BTreeMap<usize, u32> = BTreeMap::new();
        let mut mem_segs: Vec<MemSeg> = Vec::new();
        let mut mem_init: Vec<u32> = Vec::new();
        let mut mem_xz_init: Vec<u32> = Vec::new();
        for p in &pending {
            for rec in p.elem_words.chunks_exact(4) {
                let Some(seg) = packed_segment(rec[0]) else {
                    continue;
                };
                let Some((count, width, mask, _xmask)) = self.packed.segment(seg) else {
                    rejected.push((
                        p.label.clone(),
                        format!("packed RAM segment {seg} does not exist"),
                    ));
                    continue;
                };
                let desc_count = rec[2].wrapping_sub(rec[1]).wrapping_add(1);
                if p.kind == BlockKind::Comb && insns_write_packed(&p.insns) {
                    rejected.push((
                        p.label.clone(),
                        "combinational write of packed RAM is not supported".into(),
                    ));
                    continue;
                }
                let cell_words = words_for(width) as usize;
                if count == 0
                    || count > MEM_MAX_COUNT as usize
                    || width == 0
                    || width > MAX_WIDTH
                    || cell_words > MAX_WORDS as usize
                    || (width <= 32 && mask == 0)
                {
                    rejected.push((
                        p.label.clone(),
                        format!("packed RAM segment {seg} has unsupported shape {count}x{width}"),
                    ));
                    continue;
                }
                if desc_count != count as u32 {
                    rejected.push((
                        p.label.clone(),
                        format!(
                            "packed RAM segment {seg} descriptor covers {desc_count} cells, but the \
                             segment has {count}"
                        ),
                    ));
                    continue;
                }
                let _gpu_seg = match seg_map.entry(seg) {
                    std::collections::btree_map::Entry::Occupied(e) => *e.get(),
                    std::collections::btree_map::Entry::Vacant(e) => {
                        let gpu_seg = mem_segs.len() as u32;
                        e.insert(gpu_seg);
                        mem_segs.push(MemSeg {
                            base: mem_init.len() as u32,
                            count: count as u32,
                            width,
                            mask: if width <= 32 { mask } else { 0 },
                        });
                        for off in 0..count {
                            let cell = self
                                .packed
                                .cell_id(seg, off)
                                .expect("segment already validated");
                            let (mut values, xz_words, _) = self.packed.raw_words_xz(cell);
                            let xz = xz_words[..cell_words].iter().any(|&w| w != 0);
                            if xz {
                                values[..cell_words].fill(0);
                            }
                            mem_init.extend_from_slice(&values[..cell_words]);
                            mem_xz_init.extend_from_slice(&xz_words[..cell_words]);
                        }
                        gpu_seg
                    }
                };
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
        // Free-running testbench clock generators: when every clocked block is
        // driven by the same generated clock signal, one device cycle models
        // one clock period (the generator toggles once per period on the CPU
        // side). Clear edge/reset events so the kernel evaluates all clocked
        // blocks every cycle; otherwise an event-mode program waits forever
        // for an edge on a signal the device never toggles.
        let mut auto_clock = false;
        {
            fn block_writes_sig(p: &Pending, sig: u32) -> bool {
                p.insns.iter().any(|i| {
                    let f = i.f;
                    match Op::from_code(i.op) {
                        Some(Op::Store)
                        | Some(Op::RangeStore)
                        | Some(Op::WStore)
                        | Some(Op::WRangeStore)
                        | Some(Op::RangeFillW)
                        | Some(Op::RangeStoreW)
                        | Some(Op::BitStoreDyn)
                        | Some(Op::RangeStoreDyn)
                        | Some(Op::StoreNba)
                        | Some(Op::ConstStoreNba)
                        | Some(Op::RangeStoreNba)
                        | Some(Op::WStoreNba)
                        | Some(Op::WRangeStoreNba)
                        | Some(Op::RangeStoreNbaDyn)
                        | Some(Op::RangeFillNbaW)
                        | Some(Op::RangeStoreNbaW) => f[0] == sig,
                        Some(Op::ConstStore) | Some(Op::SigStore) => f[2] == sig,
                        _ => false,
                    }
                })
            }
            let clocked: Vec<&Pending> = pending
                .iter()
                .filter(|p| p.kind == BlockKind::Clocked)
                .collect();
            if !clocked.is_empty() {
                let mut clock_sigs: Vec<u32> = Vec::new();
                for p in &clocked {
                    if !clock_sigs.contains(&p.clock_sig) {
                        clock_sigs.push(p.clock_sig);
                    }
                }
                let all_valid = clock_sigs.iter().all(|&s| s != u32::MAX);
                // No clock may be produced by a sequential block (a divided
                // clock is a real second domain the device must schedule).
                let no_sequential_clock = all_valid
                    && clock_sigs.iter().all(|&s| {
                        !pending
                            .iter()
                            .any(|p| p.kind == BlockKind::Clocked && block_writes_sig(p, s))
                    });
                // Combinational clock gating/alias network: when a comb block
                // drives a clock signal, the other undriven clock roots are
                // aliases/inputs of that same external clock network.
                let comb_writes_clock = clock_sigs.iter().any(|&s| {
                    pending
                        .iter()
                        .any(|p| p.kind != BlockKind::Clocked && block_writes_sig(p, s))
                });
                let has_external = clock_sigs
                    .iter()
                    .any(|&s| !pending.iter().any(|p| block_writes_sig(p, s)));
                let single_clock = clock_sigs.len() == 1 && has_external;
                if no_sequential_clock && (single_clock || (comb_writes_clock && has_external)) {
                    auto_clock = true;
                    notes.push(
                        "single external clock network: one device cycle per clock period".into(),
                    );
                }
            }
        }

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
                    | Some(Op::WElemLoad)
                    | Some(Op::WElemStore)
                    | Some(Op::WElemStoreNba)
                    | Some(Op::NbaFromElem)
                    | Some(Op::WNbaFromElem) => {
                        i.f[0] = i.f[0].wrapping_add(elem_off);
                    }
                    _ => {}
                }
            }
            if !matches!(body.last(), Some(i) if i.op == Op::Halt.code()) {
                body.push(Insn::new(Op::Halt, [0; 7]));
            }
            let len = body.len() as u32;
            insns.extend(body);
            blocks.push(Block {
                start,
                len,
                kind: p.kind,
                clock_sig: p.clock_sig,
                edge: p.edge,
                event: p.event,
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
        for rec in elem_words.chunks_exact_mut(4) {
            if let Some(cpu_seg) = packed_segment(rec[0]) {
                if let Some(&gpu_seg) = seg_map.get(&cpu_seg) {
                    rec[0] = ELEM_PACKED_FLAG | gpu_seg;
                }
            }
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

        // Four-state admission: any block kept on the X-plane path above. The
        // two-state path leaves both mask planes empty so no unknown buffer is
        // allocated, bound, or read back by the Phase 1 driver.
        let four_state = pending.iter().any(|p| p.four_state);
        if four_state && std::env::var_os("XEZIM_ADMIT_DIAG").is_some() {
            let n4 = pending.iter().filter(|p| p.four_state).count();
            eprintln!("[admit-diag] four_state blocks={n4}");
            for p in pending.iter().filter(|p| p.four_state).take(12) {
                let bad: Vec<String> = {
                    let mut v: Vec<String> = p
                        .reads
                        .iter()
                        .filter(|sig| {
                            self.signal_table
                                .get(**sig as usize)
                                .is_none_or(|x| x.has_xz())
                        })
                        .take(4)
                        .map(|sig| self.name_for_id(*sig as usize).to_string())
                        .collect();
                    v.sort();
                    v.dedup();
                    v
                };
                eprintln!("[admit-diag]   block {} x/sigs={:?}", p.label, bad);
            }
        }
        let mut sig_xz_init: Vec<u32> = Vec::new();
        if four_state {
            for (i, meta) in signals.iter().enumerate() {
                let seed = match self.signal_table.get(i) {
                    Some(v) => signal_xz_seed(v, meta.words),
                    None => vec![0u32; meta.words as usize],
                };
                sig_xz_init.extend(seed);
            }
        } else {
            mem_xz_init.clear();
        }

        let mut program = Program {
            insns,
            blocks,
            num_regs: num_regs.max(1),
            signals,
            nba_cap: nba_cap.max(1),
            nba_words: 0,
            max_settle: MAX_SETTLE,
            reg_words,
            sig_stride: 0,
            const_words,
            jump_words,
            elem_words,
            mem_segs,
            mem_init,
            mem_stride: 0,
            sig_xz_init,
            mem_xz_init,
            four_state,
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
            auto_clock,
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
        program.nba_words = nba_plane_words(&program);
        if std::env::var_os("XEZIM_NBA_DIAG").is_some() {
            eprintln!(
                "[nba-diag] nba_words={} entry_words={} nba_cap={} reg_words={}",
                program.nba_words,
                program.nba_entry_words(),
                program.nba_cap,
                program.reg_words
            );
        }

        // One-pass settle: layer comb blocks by signal-plane dependency. A
        // cycle (self read-write loop or signal-level pseudo-cycle) keeps the
        // legacy block-id order and the iterative settle; the wavefront
        // pruning tables stay empty in that case.
        let layering = crate::compiler::gpu::layer::build(&program);
        program.settle_order = layering.order;
        program.has_comb_cycle = layering.has_cycle;
        program.layer_block_offs = layering.layer_block_offs;
        program.layer_blocks = layering.layer_blocks;
        program.block_reads_offs = layering.block_reads_offs;
        program.block_reads = layering.block_reads;
        program.max_comb_layer = layering.max_comb_layer;
        program.dynamic_read_bits = layering.dynamic_read_bits;
        program.cycle_member_bits = layering.cycle_member_bits;
        program.block_layer = layering.block_layer;
        program.word_readers_offs = layering.word_readers_offs;
        program.word_readers = layering.word_readers;
        if std::env::var_os("XEZIM_LAYER_DIAG").is_some() && layering.has_cycle {
            let labels: Vec<String> = pending.iter().map(|p| p.label.clone()).collect();
            let mut sizes: std::collections::BTreeMap<usize, usize> =
                std::collections::BTreeMap::new();
            for comp in &layering.cycle_sccs {
                *sizes.entry(comp.len()).or_insert(0) += 1;
            }
            eprintln!(
                "[layer-diag] sccs={} sizes={:?}",
                layering.cycle_sccs.len(),
                sizes
            );
            for comp in &layering.cycle_sccs {
                let labels_v: Vec<String> = comp
                    .iter()
                    .map(|b| labels.get(*b as usize).cloned().unwrap_or_default())
                    .collect();
                let mut r = crate::compiler::gpu::layer::RangeSet::new();
                let mut w = crate::compiler::gpu::layer::RangeSet::new();
                for &b in comp {
                    crate::compiler::gpu::layer::block_reads_writes(&program, b as usize, &mut r, &mut w);
                }
                let shared: Vec<String> = w
                    .keys()
                    .filter(|s| r.contains_key(s))
                    .filter_map(|s| names.get(*s as usize).cloned())
                    .collect();
                eprintln!(
                    "[layer-diag] comp n={} blocks={:?} labels={:?} W∩R={:?}",
                    comp.len(),
                    comp,
                    labels_v,
                    shared.iter().take(8).collect::<Vec<_>>()
                );
            }
        }
        if std::env::var_os("XEZIM_SCC_EDGES").is_some() && layering.has_cycle {
            let labels: Vec<String> = pending.iter().map(|p| p.label.clone()).collect();
            for comp in &layering.cycle_sccs {
                if comp.len() < 8 {
                    continue;
                }
                eprintln!("[scc-edges] comp n={} blocks={:?}", comp.len(), comp);
                let mut reads = Vec::new();
                let mut writes = Vec::new();
                for &b in comp {
                    let mut r = crate::compiler::gpu::layer::RangeSet::new();
                    let mut w = crate::compiler::gpu::layer::RangeSet::new();
                    crate::compiler::gpu::layer::block_reads_writes(&program, b as usize, &mut r, &mut w);
                    reads.push(r);
                    writes.push(w);
                }
                let mut shown = 0usize;
                for wa in 0..comp.len() {
                    for rb in 0..comp.len() {
                        if wa == rb { continue; }
                        let mut sigs: Vec<u32> = Vec::new();
                        for (sig, wr) in writes[wa].iter() {
                            if let Some(rr) = reads[rb].get(sig) {
                                let ov = wr.iter().any(|&(alo, ahi)| {
                                    rr.iter().any(|&(blo, bhi)| alo <= bhi && blo <= ahi)
                                });
                                if ov { sigs.push(*sig); }
                            }
                        }
                        if !sigs.is_empty() && shown < 260 {
                            let sn: Vec<String> = sigs
                                .iter()
                                .take(4)
                                .filter_map(|s| names.get(*s as usize).cloned())
                                .collect();
                            eprintln!(
                                "[scc-edge] {} -> {} : {} ({} sigs)",
                                comp[wa], comp[rb],
                                sn.join(", "),
                                sigs.len()
                            );
                            shown += 1;
                        }
                    }
                }
                let _ = &labels;
            }
        }
        if layering.has_cycle && std::env::var_os("XEZIM_LAYER_DIAG").is_some() {
            // Report each cycle block's actual read/write signal names so the
            // cycle can be traced back to RTL.
            fn sig_names(names: &[String], ids: impl Iterator<Item = u32>) -> Vec<String> {
                let mut v: Vec<String> = ids.filter_map(|i| names.get(i as usize).cloned()).collect();
                v.sort();
                v.dedup();
                v.truncate(6);
                v
            }
            for &b in layering.self_loop_blocks.iter().take(16) {
                let mut reads = crate::compiler::gpu::layer::RangeSet::new();
                let mut writes = crate::compiler::gpu::layer::RangeSet::new();
                crate::compiler::gpu::layer::block_reads_writes(&program, b as usize, &mut reads, &mut writes);
                let both: Vec<u32> = writes
                    .keys()
                    .filter(|s| reads.contains_key(s))
                    .copied()
                    .collect();
                eprintln!(
                    "[gpu-admit] self-loop block {b}: W={:?} R∩W={:?}",
                    sig_names(&names, writes.keys().copied()),
                    sig_names(&names, both.iter().copied())
                );
            }
            for &b in layering.cycle_blocks.iter().take(6) {
                let mut reads = crate::compiler::gpu::layer::RangeSet::new();
                let mut writes = crate::compiler::gpu::layer::RangeSet::new();
                crate::compiler::gpu::layer::block_reads_writes(&program, b as usize, &mut reads, &mut writes);
                eprintln!(
                    "[gpu-admit] scc block {b}: W={:?} R={:?}",
                    sig_names(&names, writes.keys().copied()),
                    sig_names(&names, reads.keys().copied())
                );
            }
        }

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
        // `unique`/`unique0`/`priority` checks are simulation diagnostics.
        // Their `QualCheck` stream opcodes do not mutate RTL state; the GPU
        // fast path omits them while retaining the conservative refusal for
        // every executable fallback or runtime qualifier violation.
        let has_device_fallback = cb.instructions.iter().any(|insn| match insn {
            crate::compiler::bytecode::Insn::StmtFallback(p) => !(p.2.is_empty()
                && (crate::compiler::bytecode::BytecodeCompiler::stmt_is_pure_diagnostic(
                    &p.0,
                ) || crate::compiler::bytecode::BytecodeCompiler::stmt_is_host_io_task(
                    &p.0,
                ) || crate::compiler::bytecode::BytecodeCompiler::stmt_is_finish_task(
                    &p.0,
                ))),
            crate::compiler::bytecode::Insn::StoreDynElem(..)
            | crate::compiler::bytecode::Insn::AssertImm(..)
            | crate::compiler::bytecode::Insn::QualViolation(..)
            | crate::compiler::bytecode::Insn::TimeRead(..)
            | crate::compiler::bytecode::Insn::NbaAssignDelayedReg(..) => true,
            _ => false,
        });
        if has_device_fallback {
            rejected.push((
                label.to_string(),
                "contains an AST fallback statement".into(),
            ));
            return None;
        }
        let Some(ts) = lower_two_state_unfused_allow_empty(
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
        if ts.insns.is_empty() {
            // The block had no RTL effect once device-dropped diagnostics were
            // removed (for example a negedge block that only `$display`s).
            return None;
        }
        let mut reads: Vec<u32> = ts.reads_whole.to_vec();
        reads.extend(ts.reads_slice.iter().map(|(sig, _, _)| *sig));
        reads.sort_unstable();
        reads.dedup();
        match lower_block(&ts) {
            Ok(adm) => {
                if kind == BlockKind::Comb
                    && adm
                        .elem_words
                        .chunks_exact(4)
                        .any(|r| packed_segment(r[0]).is_some())
                    && insns_write_packed(&adm.insns)
                {
                    rejected.push((
                        label.to_string(),
                        "combinational write of packed RAM is not supported".into(),
                    ));
                    return None;
                }
                // Bounds guard: every cell in a descriptor span must address a
                // real signal-table entry. A span past the mirrored signal image
                // would let the device read or write out-of-bounds storage;
                // refuse the block instead of letting that through.
                let mut span_ok = true;
                for j in (0..adm.elem_words.len()).step_by(4) {
                    let first = adm.elem_words[j];
                    if packed_segment(first).is_some() {
                        continue;
                    }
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
                                if packed_segment(first).is_none() {
                                    for k in 0..count {
                                        reads.push(first + k);
                                    }
                                }
                            }
                        }
                        Some(Op::WElemLoad) => {
                            if let Some((first, count)) =
                                elem_span(&adm.elem_words, insn.f[0])
                            {
                                if packed_segment(first).is_none() {
                                    for k in 0..count {
                                        reads.push(first + k);
                                    }
                                }
                            }
                        }
                        Some(Op::NbaFromElem) | Some(Op::WNbaFromElem) => {
                            reads.push(insn.f[2]);
                            if let Some((first, count)) =
                                elem_span(&adm.elem_words, insn.f[0])
                            {
                                if packed_segment(first).is_none() {
                                    for k in 0..count {
                                        reads.push(first + k);
                                    }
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
                    event: 0,
                    insns: adm.insns,
                    num_regs: adm.num_regs,
                    nba_writes: adm.nba_writes,
                    reg_words: adm.reg_words,
                    const_words: adm.const_words,
                    jump_words: adm.jump_words,
                    elem_words: adm.elem_words,
                    reads,
                    writes: ts.writes.to_vec(),
                    tsx: ts.tsx,
                    four_state: false,
                })
            }
            Err(why) => {
                rejected.push((label.to_string(), why.describe()));
                None
            }
        }
    }
}
