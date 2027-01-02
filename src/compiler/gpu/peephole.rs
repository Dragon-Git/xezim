//! Compile-time peephole optimization on one block's device instruction stream.
//!
//! Runs immediately after [`super::lower::lower_block`] and before the program
//! is packed into device buffers. Passes (in order, each with its own PC
//! remap):
//!
//! * **Concat chains**: fuse runs of `Concat2` into `Concat3` records, cutting
//!   the fetch and dispatch cost of wide bit concatenation roughly in half.
//! * **Value tracking** (the CPU two-state JIT's `known`-map idea): within a
//!   straight-line region, track which register holds each signal word and
//!   which register holds a range slice of another. Redundant `LoadSig`s
//!   become register renames, register copies, or deletions; a `LoadSig`
//!   feeding exactly one `Range`/`Bit` becomes a direct `SigRange`/`SigBit`
//!   signal read; chained `Range` extractions merge into one.
//! * **Adjacent-pair fusion**: fold the highest-frequency pairs emitted by the
//!   two-state lowerer into single records (`Const2`, `ConstLoadSig`,
//!   `ConstStore`, `SigStore`, `LoadSigBrNz`, `LoadSig2`). Each fusion removes
//!   one instruction fetch, one `switch op` dispatch, and (for store pairs) a
//!   redundant register read.
//! * Fold a constant directly feeding `BrFalse`/`BrNz` into an unconditional
//!   jump or a dead branch, and drop the trailing `Halt` (the fetch loop
//!   returns `ST_OK` at `pc >= len`, so the opcode is redundant).
//!
//! Branch targets (both block-local PC fields and `jump_words` entries) are
//! remapped through a PC map so a jump to a fused or deleted instruction
//! lands at the right survivor, skipping neither side effects nor extra work.
//! No instruction that is a jump target is ever deleted, and value tracking
//! never crosses a jump-target entry, so every rewrite is path-independent.

use std::collections::HashSet;

use super::ir::{Insn, Op};

/// PC field holding a block-local target for each control-flow opcode.
fn pc_field(op: Op) -> Option<usize> {
    match op {
        Op::Jmp => Some(0),
        Op::BrFalse | Op::BrNz => Some(1),
        Op::BrSigFalse | Op::LoadSigBrNz => Some(2),
        Op::CaseJmp => Some(3),
        Op::ConstStoreJmp => Some(4),
        _ => None,
    }
}

/// `None` = no fusion; `Some(Some(insn))` = emit one fused instruction;
/// `Some(None)` = emit nothing (dead constant branch).
type Fusion = Option<Option<Insn>>;

fn fuse_pair(a: Insn, b: Insn) -> Fusion {
    match (Op::from_code(a.op), Op::from_code(b.op)) {
        // Const d1,v1; Const d2,v2 -> Const2
        (Some(Op::Const), Some(Op::Const)) => Some(Some(Insn::new(
            Op::Const2,
            [a.f[0], a.f[1], b.f[0], b.f[1], 0, 0, 0],
        ))),
        // LoadSig d1,s1; LoadSig d2,s2 -> LoadSig2
        (Some(Op::LoadSig), Some(Op::LoadSig)) => Some(Some(Insn::new(
            Op::LoadSig2,
            [a.f[0], a.f[1], b.f[0], b.f[1], 0, 0, 0],
        ))),
        // Const d1,v1; LoadSig d2,sig -> ConstLoadSig
        (Some(Op::Const), Some(Op::LoadSig)) => Some(Some(Insn::new(
            Op::ConstLoadSig,
            [a.f[0], a.f[1], b.f[0], b.f[1], 0, 0, 0],
        ))),
        // Const d,v; Store sig,d,mask -> ConstStore
        (Some(Op::Const), Some(Op::Store)) if a.f[0] == b.f[1] => Some(Some(Insn::new(
            Op::ConstStore,
            [a.f[0], a.f[1], b.f[0], b.f[2], 0, 0, 0],
        ))),
        // LoadSig d,sig; Store sig2,d,mask -> SigStore
        (Some(Op::LoadSig), Some(Op::Store)) if a.f[0] == b.f[1] => Some(Some(Insn::new(
            Op::SigStore,
            [a.f[0], a.f[1], b.f[0], b.f[2], 0, 0, 0],
        ))),
        // LoadSig d,sig; BrNz d,t -> LoadSigBrNz
        (Some(Op::LoadSig), Some(Op::BrNz)) if a.f[0] == b.f[0] => Some(Some(Insn::new(
            Op::LoadSigBrNz,
            [a.f[0], a.f[1], b.f[1], 0, 0, 0, 0],
        ))),
        // LoadSig d,sig; StoreNba dst,d,w,mask -> SigStoreNba
        (Some(Op::LoadSig), Some(Op::StoreNba)) if a.f[0] == b.f[1] => Some(Some(Insn::new(
            Op::SigStoreNba,
            [a.f[0], a.f[1], b.f[0], b.f[3], 0, 0, 0],
        ))),
        // ConstStore d,v,sig,mask; Jmp t -> ConstStoreJmp
        (Some(Op::ConstStore), Some(Op::Jmp)) => Some(Some(Insn::new(
            Op::ConstStoreJmp,
            [a.f[0], a.f[1], a.f[2], a.f[3], b.f[0], 0, 0],
        ))),
        // Const d,v; BrFalse/BrNz d,t -> constant branch fold
        (Some(Op::Const), Some(Op::BrFalse)) if a.f[0] == b.f[0] => {
            if a.f[1] == 0 {
                Some(Some(Insn::new(Op::Jmp, [b.f[1], 0, 0, 0, 0, 0, 0])))
            } else {
                Some(None)
            }
        }
        (Some(Op::Const), Some(Op::BrNz)) if a.f[0] == b.f[0] => {
            if a.f[1] != 0 {
                Some(Some(Insn::new(Op::Jmp, [b.f[1], 0, 0, 0, 0, 0, 0])))
            } else {
                Some(None)
            }
        }
        _ => None,
    }
}

/// One optimization pass: given the current stream and its jump targets,
/// return per-index replacement lists (0..N instructions each).
type Pass = fn(&[Insn], &HashSet<u32>) -> Vec<Vec<Insn>>;

/// Run one pass and remap branch targets / case tables to the new layout.
fn rewrite_pass(insns: &mut Vec<Insn>, jump_words: &mut [u32], pass: Pass) {
    let old_len = insns.len();
    if old_len == 0 {
        return;
    }
    let mut targets: HashSet<u32> = HashSet::new();
    for insn in insns.iter() {
        if let Some(field) = pc_field(Op::from_code(insn.op).unwrap_or(Op::Nop)) {
            targets.insert(insn.f[field]);
        }
    }
    for &t in jump_words.iter() {
        targets.insert(t);
    }
    let replace = pass(insns, &targets);

    let mut out = Vec::with_capacity(old_len);
    let mut remap = vec![0u32; old_len + 1];
    for i in 0..old_len {
        remap[i] = out.len() as u32;
        out.extend_from_slice(&replace[i]);
    }
    remap[old_len] = out.len() as u32;

    // The trailing Halt is redundant: run_block returns ST_OK on pc >= len.
    // Leave `remap[old_len]` pointing at the pre-pop len so any jump to the
    // former Halt (or one-past-the-end) exits the fetch loop directly.
    if out.last().is_some_and(|i| i.op == Op::Halt.code()) {
        out.pop();
    }

    let fallback = out.len() as u32;
    for insn in &mut out {
        if let Some(field) = pc_field(Op::from_code(insn.op).unwrap_or(Op::Nop)) {
            let t = insn.f[field] as usize;
            insn.f[field] = remap.get(t).copied().unwrap_or(fallback);
        }
    }
    for t in jump_words.iter_mut() {
        let idx = *t as usize;
        *t = remap.get(idx).copied().unwrap_or(fallback);
    }
    *insns = out;
}

/// Narrow-bank register access per opcode: `(defs, pure_uses, inplace_uses)`.
/// `defs` are f-fields the op writes with a new narrow value; `pure_uses` are
/// f-fields it only reads (safe to rename to an equivalent register);
/// `inplace_uses` are fields both read and written (never rename through).
/// Field 0 of descriptor ops (`ElemLoad` & co) indexes a pool record, not a
/// register. Wide-bank traffic is invisible here except where it crosses the
/// narrow bank (`WFromN`, `NFromW`, `WAShr`, ...).
fn narrow_access(op: Op) -> (&'static [usize], &'static [usize], &'static [usize]) {
    const N: &[usize] = &[];
    match op {
        Op::Const | Op::LoadSig | Op::SigBit | Op::SigRange | Op::SigBitWide
        | Op::SigRangeWide | Op::WRangeFromW | Op::WBitFromW | Op::NFromW | Op::WCmp64
        | Op::WRedOr | Op::WRedAnd | Op::WRedXor => (&[0], N, N),
        Op::Not | Op::XorC | Op::EqC | Op::Negate | Op::LogNot | Op::RedOr | Op::RedAnd
        | Op::RedXor | Op::Bit | Op::Range => (&[0], &[1], N),
        Op::Xor | Op::And | Op::Or | Op::Add | Op::Sub | Op::Mul | Op::Mod | Op::Div
        | Op::Shl | Op::Shr | Op::AShr | Op::Eq | Op::Neq | Op::Lt | Op::Leq | Op::Gt
        | Op::Geq | Op::CmpS | Op::LogAnd | Op::LogOr | Op::DivS => (&[0], &[1, 2], N),
        // Concat2's operands sit in f1/f3; f2/f4 carry source widths.
        Op::Concat2 => (&[0], &[1, 3], N),
        Op::Concat3 => (&[0], &[1, 3, 5], N),
        Op::Sel => (&[0], &[1, 2, 3], N),
        Op::Mask => (&[0], N, &[0]),
        Op::Store => (N, &[1], N),
        Op::StoreNba => (N, &[1], N),
        Op::RangeStore | Op::RangeStoreNba => (N, &[3], N),
        Op::ConstStoreNba | Op::BrSigFalse | Op::Jmp | Op::Nop | Op::Halt | Op::Finish => {
            (N, N, N)
        }
        Op::BrFalse | Op::BrNz | Op::CaseJmp | Op::CaseMaskJmp => (N, &[0], N),
        Op::WLoadSig | Op::WConst | Op::WXor | Op::WAnd | Op::WOr | Op::WNot | Op::WMask
        | Op::WSigRange | Op::WStore | Op::WStoreNba | Op::WRangeStore
        | Op::WRangeStoreNba | Op::WCopy | Op::WNeg64 | Op::SExt | Op::WMul64
        | Op::WAdd64 | Op::WSub64 | Op::WRange | Op::WConcatPart => (N, N, N),
        Op::WSel => (N, &[1], N),
        Op::WRepl => (N, &[1], N),
        Op::WFromN => (N, &[0], N),
        Op::WElemLoad => (N, &[1], N),
        Op::WAShr | Op::WShl | Op::WShr => (N, &[2], N),
        Op::BitDyn | Op::RangeSelW => (&[0], &[1, 2], N),
        Op::SigRangeDyn => (&[0], &[2], N),
        Op::BitStoreDyn | Op::RangeStoreDyn | Op::RangeStoreNbaDyn => (N, &[1, 2], N),
        Op::ElemLoad => (&[2], &[1], N),
        Op::ElemStore | Op::ElemStoreNba | Op::WElemStore | Op::WElemStoreNba => {
            (N, &[1, 2], N)
        }
        Op::ElemStoreNbaFromSig => (&[3], &[1], N),
        Op::NbaFromElem | Op::WNbaFromElem | Op::RangeFillW | Op::RangeFillNbaW => (N, N, N),
        Op::RangeStoreW | Op::RangeStoreNbaW => (N, &[3], N),
        Op::Const2 => (&[0, 2], N, N),
        Op::ConstLoadSig | Op::LoadSig2 => (&[0, 2], N, N),
        Op::ConstStore | Op::ConstStoreJmp => (&[0], N, N),
        Op::SigStore | Op::SigStoreNba => (&[0], N, N),
        Op::LoadSigBrNz => (&[0], N, &[0]),
    }
}

/// Field holding the target signal id of a *blocking* signal-plane write, if
/// any. NBA stores queue their value and are invisible until commit, so they
/// do not invalidate cached signal values.
fn static_sig_write(op: Op) -> Option<usize> {
    match op {
        Op::Store | Op::RangeStore | Op::RangeStoreW | Op::RangeFillW | Op::WStore
        | Op::WRangeStore => Some(0),
        Op::ConstStore | Op::ConstStoreJmp | Op::SigStore => Some(2),
        _ => None,
    }
}

/// Blocking writes whose target signal word is a runtime value.
fn is_dynamic_sig_write(op: Op) -> bool {
    matches!(op, Op::BitStoreDyn | Op::RangeStoreDyn)
}

/// Opcodes whose register traffic the narrow-access table cannot express
/// (bank choice depends on a runtime-independent per-insn flag). `use` scans
/// treat them as opaque: no deletion or rename may cross them.
fn is_scan_opaque(op: Op) -> bool {
    matches!(op, Op::WConcatPart)
}

/// Result of scanning forward for the uses of one register.
enum UseScan {
    /// No reads before the register is redefined (or the block ends).
    Dead,
    /// Exactly one read, at `(insn, field)`, before any redefinition and with
    /// no jump-target entry in between (so the rename is path-independent).
    Single(usize, usize),
    /// Two or more reads, or a read we cannot rename through.
    Many,
    /// A jump target was reached before the register's fate was settled.
    Unknown,
}

/// Scan `insns[from..]` for reads of `reg`, stopping at the register's next
/// definition, a jump-target entry point, or the end of the block.
fn scan_uses(insns: &[Insn], from: usize, reg: u32, targets: &HashSet<u32>) -> UseScan {
    let mut count = 0usize;
    let mut found: Option<(usize, usize)> = None;
    let mut j = from;
    while j < insns.len() {
        if targets.contains(&(j as u32)) {
            return UseScan::Unknown;
        }
        let insn = &insns[j];
        let op = match Op::from_code(insn.op) {
            Some(o) => o,
            None => return UseScan::Unknown,
        };
        if is_scan_opaque(op) {
            return UseScan::Unknown;
        }
        let (defs, pure, inplace) = narrow_access(op);
        // `defs`/`inplace` hold field indices; the register identity is the
        // value stored in that field.
        if defs.iter().any(|&fld| insn.f[fld] == reg) {
            if inplace.iter().any(|&fld| insn.f[fld] == reg) {
                // An in-place read-modify-write of the register is a real use
                // we cannot rename through.
                return UseScan::Many;
            }
            break;
        }
        for &fld in pure {
            if insn.f[fld] == reg {
                count += 1;
                if count == 1 {
                    found = Some((j, fld));
                } else {
                    return UseScan::Many;
                }
            }
        }
        j += 1;
    }
    match count {
        0 => UseScan::Dead,
        1 => UseScan::Single(found.unwrap().0, found.unwrap().1),
        _ => UseScan::Many,
    }
}

/// Fuse `Concat2` chains into `Concat3` instructions. A chain
/// `t1 = {a, b}; t2 = {t1, c}; ...` combines `L+1` leaves through `L` record
/// fetches; grouped threes cut that to roughly `L/2` while the destination of
/// every group lands on an original chain destination, so no live value moves.
fn concat_pass(insns: &[Insn], targets: &HashSet<u32>) -> Vec<Vec<Insn>> {
    let n = insns.len();
    let mut replace: Vec<Vec<Insn>> = insns.iter().map(|&i| vec![i]).collect();
    let mut i = 0usize;
    while i < n {
        let chain_ok = |start: usize, next: usize| -> bool {
            next < n
                && Op::from_code(insns[next].op) == Some(Op::Concat2)
                && !targets.contains(&(next as u32))
                && insns[next].f[1] == insns[start].f[0]
        };
        if Op::from_code(insns[i].op) != Some(Op::Concat2)
            || targets.contains(&(i as u32))
            || !chain_ok(i, i + 1)
        {
            i += 1;
            continue;
        }
        // Collect the maximal chain [i .. j).
        let mut chain = vec![i];
        let mut j = i + 1;
        while chain_ok(chain[chain.len() - 1], j) {
            chain.push(j);
            j += 1;
        }
        // Leaves: (register, width). `c0` contributes two; each later link
        // contributes the low half in f[3]/f[4].
        let c0 = insns[chain[0]];
        let mut leaves: Vec<(u32, u32)> = vec![(c0.f[1], c0.f[2]), (c0.f[3], c0.f[4])];
        for &ci in &chain[1..] {
            leaves.push((insns[ci].f[3], insns[ci].f[4]));
        }
        let dests: Vec<u32> = chain.iter().map(|&ci| insns[ci].f[0]).collect();
        // Later leaves are read after earlier links have written their
        // destinations; moving those reads to the chain start would observe
        // stale values if a leaf register aliases a chain destination.
        let dest_set: HashSet<u32> = dests.iter().copied().collect();
        if leaves[2..].iter().any(|&(r, _)| dest_set.contains(&r)) {
            i = j;
            continue;
        }
        // Group leaves left-to-right: each `Concat3` consumes the carry plus
        // two fresh leaves, a tail `Concat2` consumes the carry plus one.
        // A group consuming leaves through index `e` replaces chain links
        // `c0..c_{e-1}` and lands on destination `dests[e-1]`.
        let mut groups: Vec<Insn> = Vec::new();
        let (mut acc, mut acc_w) = leaves[0];
        let mut k = 1usize;
        while leaves.len() - k >= 2 {
            let (s1, w1) = leaves[k];
            let (s2, w2) = leaves[k + 1];
            let d = dests[k];
            groups.push(Insn::new(Op::Concat3, [
                d, acc, acc_w, s1, w1, s2, w2,
            ]));
            acc = d;
            acc_w += w1 + w2;
            k += 2;
        }
        if k < leaves.len() {
            let (s1, w1) = leaves[k];
            let d = dests[k - 1];
            groups.push(Insn::new(Op::Concat2, [d, acc, acc_w, s1, w1, 0, 0]));
        }
        replace[i] = groups;
        for &ci in &chain[1..] {
            replace[ci].clear();
        }
        i = j;
    }
    replace
}

/// Value tracking in the spirit of the CPU two-state JIT's `known` map:
/// within a straight-line region (cleared at every jump-target entry), track
/// which register currently holds each signal word, and which register holds
/// a range slice of another. Rewrites, all semantics-preserving on every path:
///
/// * a `LoadSig` of a word already held in a register becomes a register
///   rename (single use), a deletion (dead), or a register copy;
/// * `LoadSig d,s; Range/Bit d2,d,...` with `d` used once becomes
///   `SigRange`/`SigBit` reading the signal directly;
/// * `Range d1,s,lo1,m1; Range d2,d1,lo2,m2` with `d1` used once merges into
///   one `Range` with `lo1+lo2` and mask `(m1>>lo2)&m2`.
fn value_pass(insns: &[Insn], targets: &HashSet<u32>) -> Vec<Vec<Insn>> {
    let n = insns.len();
    let mut replace: Vec<Vec<Insn>> = insns.iter().map(|&i| vec![i]).collect();
    // signal word -> register currently holding it
    let mut sig_hold: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    // register -> (source register, low bit, mask) of the range that defined
    // it, plus the defining instruction index
    let mut reg_range: std::collections::HashMap<u32, (u32, u32, u32, usize)> =
        std::collections::HashMap::new();

    let kill_reg = |reg: u32,
                    sig_hold: &mut std::collections::HashMap<u32, u32>,
                    reg_range: &mut std::collections::HashMap<u32, (u32, u32, u32, usize)>| {
        sig_hold.retain(|_, &mut v| v != reg);
        reg_range.remove(&reg);
    };

    for i in 0..n {
        if targets.contains(&(i as u32)) {
            sig_hold.clear();
            reg_range.clear();
        }
        if replace[i].is_empty() {
            // Consumed by a fusion decided at an earlier instruction; pure
            // Range/Bit links carry no state of their own.
            continue;
        }
        let op = match Op::from_code(replace[i][0].op) {
            Some(o) => o,
            None => {
                sig_hold.clear();
                reg_range.clear();
                continue;
            }
        };

        match op {
            Op::LoadSig => {
                let d = replace[i][0].f[0];
                let s = replace[i][0].f[1];
                if let Some(&t) = sig_hold.get(&s) {
                    match scan_uses(insns, i + 1, d, targets) {
                        UseScan::Dead => {
                            replace[i].clear();
                            kill_reg(d, &mut sig_hold, &mut reg_range);
                            continue;
                        }
                        UseScan::Single(j, fld) => {
                            replace[i].clear();
                            replace[j][0].f[fld] = t;
                            kill_reg(d, &mut sig_hold, &mut reg_range);
                            continue;
                        }
                        _ => {
                            // Keep `d` alive as a register copy of `t`: one
                            // dispatch replacing a signal-plane read.
                            replace[i][0] = Insn::new(Op::Range, [
                                d, t, 0, 0xFFFFFFFF, 0, 0, 0,
                            ]);
                        }
                    }
                } else if i + 1 < n
                    && !targets.contains(&((i + 1) as u32))
                    && !replace[i + 1].is_empty()
                {
                    // Fresh load feeding exactly one adjacent Range/Bit:
                    // read the signal slice directly.
                    let nxt = replace[i + 1][0];
                    if let UseScan::Single(j, 1) = scan_uses(insns, i + 1, d, targets) {
                        if j == i + 1 {
                            match Op::from_code(nxt.op) {
                                Some(Op::Range) => {
                                    replace[i] = vec![Insn::new(Op::SigRange, [
                                        nxt.f[0], s, nxt.f[2], nxt.f[3], 0, 0, 0,
                                    ])];
                                    replace[i + 1].clear();
                                    kill_reg(d, &mut sig_hold, &mut reg_range);
                                    reg_range.insert(nxt.f[0], (u32::MAX, nxt.f[2], nxt.f[3], i));
                                    continue;
                                }
                                Some(Op::Bit) => {
                                    replace[i] = vec![Insn::new(Op::SigBit, [
                                        nxt.f[0], s, nxt.f[2], 0, 0, 0, 0,
                                    ])];
                                    replace[i + 1].clear();
                                    kill_reg(d, &mut sig_hold, &mut reg_range);
                                    continue;
                                }
                                _ => {}
                            }
                        }
                    }
                }
                // Default: the load defines `d` with the word's value. The
                // generic invalidation below must not undo this fresh entry.
                kill_reg(d, &mut sig_hold, &mut reg_range);
                sig_hold.insert(s, d);
                continue;
            }
            Op::Range => {
                let d = replace[i][0].f[0];
                let s = replace[i][0].f[1];
                let lo2 = replace[i][0].f[2];
                let m2 = replace[i][0].f[3];
                // T3: merge into a previous tracked Range whose result feeds
                // exactly this instruction.
                if let Some(&(src, lo1, m1, def_idx)) = reg_range.get(&s) {
                    if src != u32::MAX {
                        if let UseScan::Single(j, 1) = scan_uses(insns, def_idx + 1, s, targets) {
                            if j == i {
                                let nm = (m1 >> lo2) & m2;
                                let nlo = lo1 + lo2;
                                if nm == 0 {
                                    replace[def_idx].clear();
                                    replace[i][0] = Insn::new(Op::Const, [
                                        d, 0, 0, 0, 0, 0, 0,
                                    ]);
                                    kill_reg(s, &mut sig_hold, &mut reg_range);
                                    kill_reg(d, &mut sig_hold, &mut reg_range);
                                    continue;
                                } else if nlo < 32 {
                                    replace[def_idx].clear();
                                    replace[i][0] = Insn::new(Op::Range, [
                                        d, src, nlo, nm, 0, 0, 0,
                                    ]);
                                    kill_reg(s, &mut sig_hold, &mut reg_range);
                                    kill_reg(d, &mut sig_hold, &mut reg_range);
                                    reg_range.insert(d, (src, nlo, nm, i));
                                    continue;
                                }
                            }
                        }
                    }
                }
                kill_reg(d, &mut sig_hold, &mut reg_range);
                reg_range.insert(d, (s, lo2, m2, i));
                continue;
            }
            _ => {}
        }

        // Generic invalidation for whatever this instruction defines or writes.
        let (defs, _, _) = narrow_access(op);
        for &fld in defs {
            kill_reg(replace[i][0].f[fld], &mut sig_hold, &mut reg_range);
        }
        if let Some(fld) = static_sig_write(op) {
            sig_hold.remove(&replace[i][0].f[fld]);
        }
        if is_dynamic_sig_write(op) {
            sig_hold.clear();
        }
    }
    replace
}

/// Adjacent-pair fusion (existing rules plus `LoadSig2`).
fn pair_pass(insns: &[Insn], targets: &HashSet<u32>) -> Vec<Vec<Insn>> {
    let n = insns.len();
    let mut replace: Vec<Vec<Insn>> = insns.iter().map(|&i| vec![i]).collect();
    let mut i = 0usize;
    while i < n {
        let fusion = if i + 1 < n && !targets.contains(&((i + 1) as u32)) {
            fuse_pair(insns[i], insns[i + 1])
        } else {
            None
        };
        match fusion {
            None => i += 1,
            Some(fused) => {
                match fused {
                    Some(insn) => replace[i] = vec![insn],
                    None => replace[i].clear(),
                }
                replace[i + 1].clear();
                i += 2;
            }
        }
    }
    replace
}

/// Optimize one block's instruction stream in place, remapping `jump_words`
/// (the block's slice of the program-wide case-jump pool) to match.
pub(crate) fn optimize(insns: &mut Vec<Insn>, jump_words: &mut [u32]) {
    rewrite_pass(insns, jump_words, concat_pass);
    rewrite_pass(insns, jump_words, value_pass);
    rewrite_pass(insns, jump_words, value_pass);
    rewrite_pass(insns, jump_words, pair_pass);
    // A second pair pass picks up pairs exposed by the first (e.g. a fused
    // ConstStore followed by Jmp -> ConstStoreJmp).
    rewrite_pass(insns, jump_words, pair_pass);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuses_const_pairs_and_remaps_branch_targets() {
        // 0: Const r0,1   -> fused with 1: Const r1,2 into Const2
        // 2: LoadSig r2,s -> fused with 3: Store s2,r2,m into SigStore
        // 4: BrFalse r0, 6 (target 6 = trailing Halt)
        // 5: Halt (removed)
        let mut insns = vec![
            Insn::new(Op::Const, [0, 1, 0, 0, 0, 0, 0]),
            Insn::new(Op::Const, [1, 2, 0, 0, 0, 0, 0]),
            Insn::new(Op::LoadSig, [2, 7, 0, 0, 0, 0, 0]),
            Insn::new(Op::Store, [8, 2, 0xff, 0, 0, 0, 0]),
            Insn::new(Op::BrFalse, [0, 6, 0, 0, 0, 0, 0]),
            Insn::new(Op::Halt, [0; 7]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        assert_eq!(insns.len(), 3);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::Const2));
        assert_eq!(insns[0].f, [0, 1, 1, 2, 0, 0, 0]);
        assert_eq!(Op::from_code(insns[1].op), Some(Op::SigStore));
        assert_eq!(insns[1].f, [2, 7, 8, 0xff, 0, 0, 0]);
        // Target 6 (one past the pre-Halt-drop end) remaps past the new
        // length, so the fetch loop exits immediately, matching the former
        // Halt.
        assert_eq!(Op::from_code(insns[2].op), Some(Op::BrFalse));
        assert_eq!(insns[2].f[1], insns.len() as u32);
    }

    #[test]
    fn never_fuses_a_branch_target_second_instruction() {
        let mut insns = vec![
            Insn::new(Op::Const, [0, 1, 0, 0, 0, 0, 0]),
            Insn::new(Op::Const, [1, 2, 0, 0, 0, 0, 0]),
            Insn::new(Op::Jmp, [1, 0, 0, 0, 0, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        assert_eq!(insns.len(), 3);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::Const));
        assert_eq!(Op::from_code(insns[1].op), Some(Op::Const));
    }

    #[test]
    fn folds_constant_branch() {
        // Const 0; BrFalse is an unconditional jump.
        let mut insns = vec![
            Insn::new(Op::Const, [0, 0, 0, 0, 0, 0, 0]),
            Insn::new(Op::BrFalse, [0, 3, 0, 0, 0, 0, 0]),
            Insn::new(Op::Halt, [0; 7]),
            Insn::new(Op::Const, [1, 9, 0, 0, 0, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        // [Jmp, original Halt, Const]; the jump to old pc=3 is remapped to 2.
        assert_eq!(insns.len(), 3);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::Jmp));
        assert_eq!(insns[0].f[0], 2);
        assert_eq!(Op::from_code(insns[1].op), Some(Op::Halt));
        assert_eq!(Op::from_code(insns[2].op), Some(Op::Const));

        // Const 1; BrFalse is dead code.
        let mut insns = vec![
            Insn::new(Op::Const, [0, 1, 0, 0, 0, 0, 0]),
            Insn::new(Op::BrFalse, [0, 3, 0, 0, 0, 0, 0]),
            Insn::new(Op::Halt, [0; 7]),
            Insn::new(Op::Const, [1, 9, 0, 0, 0, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        // The original Halt at pc=2 remains inline; the dead branch is gone
        // and a jump to pc=3 lands on the Const at remapped pc=2.
        assert_eq!(insns.len(), 2);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::Halt));
        assert_eq!(Op::from_code(insns[1].op), Some(Op::Const));
        assert_eq!(insns[1].f[1], 9);
    }

    #[test]
    fn fuses_concat_chain_into_concat3() {
        let mut insns = vec![
            Insn::new(Op::Concat2, [10, 1, 3, 2, 5, 0, 0]),
            Insn::new(Op::Concat2, [11, 10, 8, 3, 4, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        assert_eq!(insns.len(), 1);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::Concat3));
        assert_eq!(insns[0].f, [11, 1, 3, 2, 5, 3, 4]);

        // A five-leaf chain keeps the tail as a Concat2 carrying the leftover
        // leaf, with the carry width accumulated.
        let mut insns = vec![
            Insn::new(Op::Concat2, [10, 1, 3, 2, 5, 0, 0]),
            Insn::new(Op::Concat2, [11, 10, 8, 3, 4, 0, 0]),
            Insn::new(Op::Concat2, [12, 11, 12, 4, 2, 0, 0]),
            Insn::new(Op::Concat2, [13, 12, 14, 5, 6, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        assert_eq!(insns.len(), 2);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::Concat3));
        assert_eq!(insns[0].f, [11, 1, 3, 2, 5, 3, 4]);
        assert_eq!(Op::from_code(insns[1].op), Some(Op::Concat3));
        assert_eq!(insns[1].f, [13, 11, 12, 4, 2, 5, 6]);
    }

    #[test]
    fn does_not_fuse_concat_chain_with_leaf_aliasing_a_dest() {
        // Leaf 3 of the second link is also a chain destination: moving its
        // read to the chain start would observe a stale value, so the chain
        // must stay untouched.
        let mut insns = vec![
            Insn::new(Op::Concat2, [10, 1, 3, 2, 5, 0, 0]),
            Insn::new(Op::Concat2, [11, 10, 8, 10, 4, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        assert_eq!(insns.len(), 2);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::Concat2));
    }

    #[test]
    fn fuses_adjacent_loads_into_load_sig2() {
        let mut insns = vec![
            Insn::new(Op::LoadSig, [0, 7, 0, 0, 0, 0, 0]),
            Insn::new(Op::LoadSig, [1, 9, 0, 0, 0, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        assert_eq!(insns.len(), 1);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::LoadSig2));
        assert_eq!(insns[0].f, [0, 7, 1, 9, 0, 0, 0]);
    }

    #[test]
    fn reuses_a_held_signal_word_across_uses() {
        // The second LoadSig re-reads a word already held in r0; with two
        // uses it becomes a register copy, and the And reads the copy.
        let mut insns = vec![
            Insn::new(Op::LoadSig, [0, 7, 0, 0, 0, 0, 0]),
            Insn::new(Op::LoadSig, [1, 7, 0, 0, 0, 0, 0]),
            Insn::new(Op::And, [2, 0, 1, 0, 0, 0, 0]),
            Insn::new(Op::Or, [3, 0, 1, 0, 0, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        assert_eq!(insns.len(), 4);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::LoadSig));
        assert_eq!(Op::from_code(insns[1].op), Some(Op::Range));
        assert_eq!(insns[1].f, [1, 0, 0, 0xFFFFFFFF, 0, 0, 0]);
        assert_eq!(Op::from_code(insns[2].op), Some(Op::And));
        assert_eq!(insns[2].f[2], 1);
    }

    #[test]
    fn renames_a_single_use_of_a_held_signal_word() {
        let mut insns = vec![
            Insn::new(Op::LoadSig, [0, 7, 0, 0, 0, 0, 0]),
            Insn::new(Op::LoadSig, [1, 7, 0, 0, 0, 0, 0]),
            Insn::new(Op::EqC, [2, 1, 5, 0, 0, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        assert_eq!(insns.len(), 2);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::LoadSig));
        assert_eq!(Op::from_code(insns[1].op), Some(Op::EqC));
        assert_eq!(insns[1].f[1], 0);
    }

    #[test]
    fn deletes_a_dead_duplicate_load() {
        let mut insns = vec![
            Insn::new(Op::LoadSig, [0, 7, 0, 0, 0, 0, 0]),
            Insn::new(Op::LoadSig, [1, 7, 0, 0, 0, 0, 0]),
            Insn::new(Op::Const, [1, 3, 0, 0, 0, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        assert_eq!(insns.len(), 2);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::LoadSig));
        assert_eq!(Op::from_code(insns[1].op), Some(Op::Const));
    }

    #[test]
    fn fuses_load_sig_with_a_single_range_or_bit_reader() {
        let mut insns = vec![
            Insn::new(Op::LoadSig, [0, 7, 0, 0, 0, 0, 0]),
            Insn::new(Op::Range, [1, 0, 4, 0xFF, 0, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        assert_eq!(insns.len(), 1);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::SigRange));
        assert_eq!(insns[0].f, [1, 7, 4, 0xFF, 0, 0, 0]);

        let mut insns = vec![
            Insn::new(Op::LoadSig, [0, 7, 0, 0, 0, 0, 0]),
            Insn::new(Op::Bit, [1, 0, 9, 0, 0, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        assert_eq!(insns.len(), 1);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::SigBit));
        assert_eq!(insns[0].f, [1, 7, 9, 0, 0, 0, 0]);
    }

    #[test]
    fn merges_chained_range_extractions() {
        let mut insns = vec![
            Insn::new(Op::Range, [0, 5, 2, 0xF0, 0, 0, 0]),
            Insn::new(Op::Range, [1, 0, 4, 0x3, 0, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        assert_eq!(insns.len(), 1);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::Range));
        assert_eq!(insns[0].f, [1, 5, 6, 0x3, 0, 0, 0]);
    }

    #[test]
    fn never_renames_across_a_jump_target() {
        // The branch target at pc=1 re-enters the region after the first
        // load; the second load must stay (and cannot be CSE'd away), since
        // a jump to pc=1 skips the first load.
        let mut insns = vec![
            Insn::new(Op::LoadSig, [0, 7, 0, 0, 0, 0, 0]),
            Insn::new(Op::LoadSig, [1, 7, 0, 0, 0, 0, 0]),
            Insn::new(Op::Jmp, [1, 0, 0, 0, 0, 0, 0]),
            Insn::new(Op::EqC, [2, 1, 5, 0, 0, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        // LoadSig2 fusion still applies to the adjacent pair (pc=1 is a
        // target, so only... it is not: the pair's second insn at pc=1 IS a
        // target, so no fusion happens either).
        assert_eq!(insns.len(), 4);
        assert_eq!(Op::from_code(insns[1].op), Some(Op::LoadSig));
    }
}
