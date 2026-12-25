//! Host-side lowering: two-state primitive stream → device records.
//!
//! Input is [`crate::compiler::bytecode::TwoStateBlock`] produced by
//! `lower_two_state_unfused`, so every block here has already passed the
//! interpreter's own X-free admission pass. This module adds the *device*
//! constraints on top: ≤32-bit values, a closed opcode set, no AST fallback,
//! no element addressing, no timing controls.
//!
//! A block is accepted or rejected as a whole. There is no partial lowering:
//! a device block that ran half its instructions and then needed the host
//! would have to unpick side effects, which the backend deliberately forbids.
//!
//! # Branch targets
//!
//! `TsInsn` branches address *primitive* indices in the block. Several
//! primitives expand into more than one device instruction (concat chains, the
//! fused pairs `lower_two_state` emits for common statement shapes), so targets
//! are recorded as a fixup against a primitive→device index map and patched
//! once the whole body is emitted.

use crate::compiler::bytecode::TsInsn;

use super::ir::{Admission, Insn, MAX_BLOCK_INSNS, MAX_WIDTH, Op, Reject, words_for};

/// Narrow a `u64` operand to the 32-bit device domain.
fn n32(v: u64) -> Result<u32, Reject> {
    if v > u32::MAX as u64 {
        // The mask/value belongs to a signal or register wider than the
        // backend's domain.
        Err(Reject::Wide(64))
    } else {
        Ok(v as u32)
    }
}

/// `(1 << w) - 1`, saturating at the 32-bit domain width.
fn mask_of(w: u32) -> u32 {
    if w >= 32 { u32::MAX } else { (1u32 << w) - 1 }
}

/// Append an element descriptor record `[first, lo, hi, mask]` to the pool.
/// Packed-arena ids (`first ≥ 2^48`) and wide/negative-bounds elements are
/// rejected here; the device only addresses ordinary signal-table cells.
fn elem_desc(
    lw: &mut Lowerer,
    first: usize,
    lo: i64,
    hi: i64,
    mask: u64,
    w: u32,
) -> Result<u32, Reject> {
    if w > 32 {
        return Err(Reject::Wide(w));
    }
    if first > u32::MAX as usize || lo < 0 || hi < lo || hi - lo > u32::MAX as i64 {
        return Err(Reject::Element);
    }
    let off = lw.elem_words.len() as u32;
    lw.elem_words.push(first as u32);
    lw.elem_words.push(lo as u32);
    lw.elem_words.push(hi as u32);
    lw.elem_words.push(n32(mask)?);
    Ok(off)
}

/// Lowerer state for one block.
struct Lowerer {
    out: Vec<Insn>,
    /// Registers the stream already uses; temporaries start above this.
    num_regs: u32,
    nba_writes: u32,
    /// Primitive index → device index.
    map: Vec<u32>,
    /// `(out index, field index, primitive target)` awaiting the final map.
    fixups: Vec<(u32, u8, u32)>,
    /// Widest wide value defined in the block; sizes the wide register bank.
    max_wide_width: u32,
    /// Wide constant pool (little-endian `u32` words) for `WConst`.
    const_words: Vec<u32>,
    /// Case-jump table pool (block-local PCs) for `CaseJmp`/`CaseMaskJmp`.
    jump_words: Vec<u32>,
    /// `(pool slot, primitive target)` awaiting the final primitive→device map.
    table_fixups: Vec<(u32, u32)>,
    /// Element descriptor pool records `[first, lo, hi, mask]`.
    elem_words: Vec<u32>,
}

impl Lowerer {
    fn emit(&mut self, op: Op, f: [u32; 5]) {
        self.out.push(Insn::new(op, f));
    }

    /// Emit a branch whose target is still a primitive index.
    fn branch(&mut self, op: Op, f: [u32; 5], field: u8, target: u32) {
        let idx = self.out.len() as u32;
        self.out.push(Insn::new(op, f));
        self.fixups.push((idx, field, target));
    }

    fn tmp(&mut self) -> u32 {
        let r = self.num_regs;
        self.num_regs += 1;
        r
    }

    /// `dst = imm`, reusing a scratch register.
    fn const_into(&mut self, dst: u32, v: u32) {
        self.emit(Op::Const, [dst, v, 0, 0, 0]);
    }

    /// Record a wide value width; reject anything above the backend limit.
    fn track_wide(&mut self, w: u32) -> Result<(), Reject> {
        if w > MAX_WIDTH {
            return Err(Reject::Wide(w));
        }
        if w > self.max_wide_width {
            self.max_wide_width = w;
        }
        Ok(())
    }
}

/// Lower one two-state block into device instructions.
///
/// `num_regs_in` is the stream's register count; the returned admission may
/// reserve more (concat chains and fused-pair expansion need temporaries).
pub fn lower_block(block: &crate::compiler::bytecode::TwoStateBlock) -> Result<Admission, Reject> {
    if block.has_wait {
        return Err(Reject::Timing);
    }
    let mut lw = Lowerer {
        out: Vec::with_capacity(block.insns.len() + 8),
        num_regs: block.num_regs,
        nba_writes: 0,
        map: vec![0; block.insns.len() + 1],
        fixups: Vec::new(),
        max_wide_width: 0,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        table_fixups: Vec::new(),
        elem_words: Vec::new(),
    };
    for (i, insn) in block.insns.iter().enumerate() {
        lw.map[i] = lw.out.len() as u32;
        lower_insn(&mut lw, insn)?;
        if lw.out.len() > MAX_BLOCK_INSNS {
            return Err(Reject::TooLarge);
        }
    }
    // A trailing Halt keeps the shader's fetch loop able to stop on an
    // explicit opcode instead of relying on a range check alone, and gives
    // "branch past the end" a real instruction to land on.
    lw.map[block.insns.len()] = lw.out.len() as u32;
    if !matches!(lw.out.last(), Some(i) if i.op == Op::Halt.code()) {
        lw.emit(Op::Halt, [0; 5]);
    }
    let fixups = std::mem::take(&mut lw.fixups);
    for (idx, field, target) in fixups {
        let mapped = *lw
            .map
            .get(target as usize)
            .ok_or(Reject::Opcode("branch target outside block"))?;
        lw.out[idx as usize].f[field as usize] = mapped;
    }
    let table_fixups = std::mem::take(&mut lw.table_fixups);
    for (slot, target) in table_fixups {
        let mapped = *lw
            .map
            .get(target as usize)
            .ok_or(Reject::Opcode("case table target outside block"))?;
        lw.jump_words[slot as usize] = mapped;
    }
    let reg_words = if lw.max_wide_width == 0 {
        0
    } else {
        words_for(lw.max_wide_width)
    };
    Ok(Admission {
        insns: lw.out,
        num_regs: lw.num_regs,
        nba_writes: lw.nba_writes,
        reg_words,
        const_words: lw.const_words,
        jump_words: lw.jump_words,
        elem_words: lw.elem_words,
    })
}

fn lower_insn(lw: &mut Lowerer, insn: &TsInsn) -> Result<(), Reject> {
    use TsInsn as T;
    match insn {
        // ---- leaf / arithmetic -------------------------------------------
        T::Const { d, v } => lw.emit(Op::Const, [*d as u32, n32(*v)?, 0, 0, 0]),
        T::AddC { d, s, k, mask } => {
            let t = lw.tmp();
            lw.const_into(t, n32(*k)?);
            lw.emit(Op::Add, [*d as u32, *s as u32, t, n32(*mask)?, 0]);
        }
        T::LoadSig { d, sig } => lw.emit(Op::LoadSig, [*d as u32, *sig, 0, 0, 0]),
        T::SigBit { d, sig, bit } => lw.emit(Op::SigBit, [*d as u32, *sig, *bit as u32, 0, 0]),
        T::SigRange { d, sig, lo, mask } => {
            lw.emit(Op::SigRange, [*d as u32, *sig, *lo as u32, n32(*mask)?, 0])
        }
        T::Bit { d, s, bit } => lw.emit(Op::Bit, [*d as u32, *s as u32, *bit as u32, 0, 0]),
        T::Range { d, s, lo, mask } => lw.emit(
            Op::Range,
            [*d as u32, *s as u32, *lo as u32, n32(*mask)?, 0],
        ),
        T::BitDyn { d, s, i, w } => {
            lw.emit(Op::BitDyn, [*d as u32, *s as u32, *i as u32, *w, 0])
        }
        T::RangeSelW { d, s, i, w, down, .. } => lw.emit(
            Op::RangeSelW,
            [*d as u32, *s as u32, *i as u32, *w, *down as u32],
        ),
        T::Xor { d, a, b } => lw.emit(Op::Xor, [*d as u32, *a as u32, *b as u32, 0, 0]),
        T::And { d, a, b } => lw.emit(Op::And, [*d as u32, *a as u32, *b as u32, 0, 0]),
        T::Or { d, a, b } => lw.emit(Op::Or, [*d as u32, *a as u32, *b as u32, 0, 0]),
        T::Not { d, s, mask } => lw.emit(Op::Not, [*d as u32, *s as u32, n32(*mask)?, 0, 0]),
        T::XorC { d, s, k } => lw.emit(Op::XorC, [*d as u32, *s as u32, n32(*k)?, 0, 0]),
        T::EqC { d, s, k } => lw.emit(Op::EqC, [*d as u32, *s as u32, n32(*k)?, 0, 0]),
        T::MaskEq { d, s, mask, v } => {
            // `casez`/`casex` compare: an X-free selector makes the masked
            // equality exact, which is precisely the admission the two-state
            // lowering already proved.
            lw.emit(Op::Range, [*d as u32, *s as u32, 0, n32(*mask)?, 0]);
            lw.emit(Op::EqC, [*d as u32, *d as u32, n32(*v)?, 0, 0]);
        }
        T::Add { d, a, b, mask } => {
            lw.emit(Op::Add, [*d as u32, *a as u32, *b as u32, n32(*mask)?, 0])
        }
        T::Sub { d, a, b, mask } => {
            lw.emit(Op::Sub, [*d as u32, *a as u32, *b as u32, n32(*mask)?, 0])
        }
        T::Mul { d, a, b, mask } => {
            lw.emit(Op::Mul, [*d as u32, *a as u32, *b as u32, n32(*mask)?, 0])
        }
        T::Mod { d, a, b, mask } => {
            lw.emit(Op::Mod, [*d as u32, *a as u32, *b as u32, n32(*mask)?, 0])
        }
        T::Div { d, a, b, mask } => {
            lw.emit(Op::Div, [*d as u32, *a as u32, *b as u32, n32(*mask)?, 0])
        }
        T::Negate { d, s, mask } => lw.emit(Op::Negate, [*d as u32, *s as u32, n32(*mask)?, 0, 0]),
        T::Mask { d, mask } => lw.emit(Op::Mask, [*d as u32, n32(*mask)?, 0, 0, 0]),
        T::Shl { d, a, b, w, mask } => {
            lw.emit(Op::Shl, [*d as u32, *a as u32, *b as u32, *w, n32(*mask)?])
        }
        T::Shr { d, a, b, w } => lw.emit(Op::Shr, [*d as u32, *a as u32, *b as u32, *w, 0]),
        T::AShr { d, s, amt, w } => lw.emit(Op::AShr, [*d as u32, *s as u32, *amt as u32, *w, 0]),
        T::Eq { d, a, b } => lw.emit(Op::Eq, [*d as u32, *a as u32, *b as u32, 0, 0]),
        T::Neq { d, a, b } => lw.emit(Op::Neq, [*d as u32, *a as u32, *b as u32, 0, 0]),
        T::Lt { d, a, b } => lw.emit(Op::Lt, [*d as u32, *a as u32, *b as u32, 0, 0]),
        T::Leq { d, a, b } => lw.emit(Op::Leq, [*d as u32, *a as u32, *b as u32, 0, 0]),
        T::Gt { d, a, b } => lw.emit(Op::Gt, [*d as u32, *a as u32, *b as u32, 0, 0]),
        T::Geq { d, a, b } => lw.emit(Op::Geq, [*d as u32, *a as u32, *b as u32, 0, 0]),
        T::CmpS {
            d,
            a,
            b,
            kind,
            sa,
            sb,
        } => {
            // `sa`/`sb` are the 64-bit sign-extension counts. A count below 32
            // means the operand is wider than the device domain.
            if (*sa as u32) < 32 || (*sb as u32) < 32 {
                return Err(Reject::Wide(0));
            }
            let sa32 = *sa as u32 - 32;
            let sb32 = *sb as u32 - 32;
            lw.emit(
                Op::CmpS,
                [
                    *d as u32,
                    *a as u32,
                    *b as u32,
                    *kind as u32,
                    sa32 | (sb32 << 8),
                ],
            );
        }
        T::Sel { d, c, a, b, m } => lw.emit(
            Op::Sel,
            [*d as u32, *c as u32, *a as u32, *b as u32, n32(*m)?],
        ),
        T::LogNot { d, s } => lw.emit(Op::LogNot, [*d as u32, *s as u32, 0, 0, 0]),
        T::LogAnd { d, a, b } => lw.emit(Op::LogAnd, [*d as u32, *a as u32, *b as u32, 0, 0]),
        T::LogOr { d, a, b } => lw.emit(Op::LogOr, [*d as u32, *a as u32, *b as u32, 0, 0]),
        T::RedOr { d, s } => lw.emit(Op::RedOr, [*d as u32, *s as u32, 0, 0, 0]),
        T::RedAnd { d, s, mask } => lw.emit(Op::RedAnd, [*d as u32, *s as u32, n32(*mask)?, 0, 0]),
        T::RedXor { d, s } => lw.emit(Op::RedXor, [*d as u32, *s as u32, 0, 0, 0]),

        // ---- concatenation and replication -------------------------------
        T::Concat2 { d, a, wa, b, wb } => {
            if *wa as u32 + *wb as u32 > 32 {
                return Err(Reject::Wide(*wa as u32 + *wb as u32));
            }
            lw.emit(
                Op::Concat2,
                [*d as u32, *a as u32, *wa as u32, *b as u32, *wb as u32],
            );
        }
        T::Concat3 {
            d,
            a,
            wa,
            b,
            wb,
            c,
            wc,
        } => {
            // {a, b, c} = { {a, b}, c } — one temporary holds the high pair.
            if *wa as u32 + *wb as u32 > 32 || *wa as u32 + *wb as u32 + *wc as u32 > 32 {
                return Err(Reject::Wide(0));
            }
            let hi = lw.tmp();
            lw.emit(
                Op::Concat2,
                [hi, *a as u32, *wa as u32, *b as u32, *wb as u32],
            );
            lw.emit(
                Op::Concat2,
                [
                    *d as u32,
                    hi,
                    *wa as u32 + *wb as u32,
                    *c as u32,
                    *wc as u32,
                ],
            );
        }
        T::Concat { d, parts } => {
            let total: u32 = parts.iter().map(|(_, w)| *w as u32).sum();
            if total > 32 {
                return Err(Reject::Wide(total));
            }
            if parts.is_empty() {
                lw.const_into(*d as u32, 0);
                return Ok(());
            }
            // Build from the least-significant part upward.
            let mut acc = lw.tmp();
            let (last, last_w) = parts[parts.len() - 1];
            lw.emit(Op::Range, [acc, last as u32, 0, mask_of(last_w as u32), 0]);
            let mut acc_w = last_w as u32;
            for (reg, w) in parts[..parts.len() - 1].iter().rev() {
                if acc_w + *w as u32 > 32 {
                    return Err(Reject::Wide(acc_w + *w as u32));
                }
                let next = lw.tmp();
                lw.emit(Op::Concat2, [next, *reg as u32, *w as u32, acc, acc_w]);
                acc = next;
                acc_w += *w as u32;
            }
            // The final range truncates to the declared width.
            lw.emit(Op::Range, [*d as u32, acc, 0, mask_of(acc_w), 0]);
        }
        T::Repl { d, s, w, count } => repl_into(lw, *d as u32, *s as u32, *w, *count)?,

        // ---- stores ------------------------------------------------------
        T::Store { sig, s, mask } => lw.emit(Op::Store, [*sig, *s as u32, n32(*mask)?, 0, 0]),
        T::StoreNba { sig, s, w, mask } => {
            lw.nba_writes += 1;
            lw.emit(Op::StoreNba, [*sig, *s as u32, *w, n32(*mask)?, 0]);
        }
        T::ConstStoreNba { sig, v, w } => {
            lw.nba_writes += 1;
            lw.emit(Op::ConstStoreNba, [*sig, n32(*v)?, *w, 0, 0]);
        }
        T::RangeStore {
            sig,
            hi,
            lo,
            s,
            mask,
        } => lw.emit(Op::RangeStore, [*sig, *hi, *lo, *s as u32, n32(*mask)?]),
        T::RangeStoreNba {
            sig,
            hi,
            lo,
            s,
            mask,
        } => {
            lw.nba_writes += 1;
            lw.emit(Op::RangeStoreNba, [*sig, *hi, *lo, *s as u32, n32(*mask)?])
        }
        // Constant fill of a wide signal window: `f3` carries the fill bit.
        T::RangeFillW { sig, hi, lo, bit } => {
            lw.emit(Op::RangeFillW, [*sig, *hi, *lo, *bit as u32, 0])
        }
        T::RangeFillNbaW { sig, hi, lo, bit } => {
            lw.nba_writes += 1;
            lw.emit(Op::RangeFillNbaW, [*sig, *hi, *lo, *bit as u32, 0])
        }
        T::RangeStoreW { sig, hi, lo, s, mask } => {
            lw.emit(Op::RangeStoreW, [*sig, *hi, *lo, *s as u32, n32(*mask)?])
        }
        T::RangeStoreNbaW { sig, hi, lo, s, mask } => {
            lw.nba_writes += 1;
            lw.emit(Op::RangeStoreNbaW, [*sig, *hi, *lo, *s as u32, n32(*mask)?])
        }
        T::SigRangeDyn { d, sig, i, w, sw, .. } => lw.emit(
            Op::SigRangeDyn,
            [*d as u32, *sig, *i as u32, *w as u32, *sw],
        ),
        T::BitStoreDyn { sig, i, s, w } => {
            lw.emit(Op::BitStoreDyn, [*sig, *i as u32, *s as u32, *w, 0])
        }
        T::RangeStoreDyn { sig, i, s, w, sw, .. } => lw.emit(
            Op::RangeStoreDyn,
            [*sig, *i as u32, *s as u32, *w as u32, *sw],
        ),
        T::RangeStoreNbaDyn { sig, i, s, w, sw, .. } => {
            lw.nba_writes += 1;
            lw.emit(
                Op::RangeStoreNbaDyn,
                [*sig, *i as u32, *s as u32, *w as u32, *sw],
            );
        }

        // ---- dynamic array elements (signal-table arrays, ≤32-bit elements) --
        T::ElemLoad(op) => {
            let off = elem_desc(lw, op.first, op.lo, op.hi, op.mask, op.w)?;
            lw.emit(Op::ElemLoad, [off, op.idx as u32, op.s as u32, op.w, 0]);
        }
        T::ElemStore(op) => {
            let off = elem_desc(lw, op.first, op.lo, op.hi, op.mask, op.w)?;
            lw.emit(Op::ElemStore, [off, op.idx as u32, op.s as u32, op.w, 0]);
        }
        T::ElemStoreNba(op) => {
            lw.nba_writes += 1;
            let off = elem_desc(lw, op.first, op.lo, op.hi, op.mask, op.w)?;
            lw.emit(Op::ElemStoreNba, [off, op.idx as u32, op.s as u32, op.w, 0]);
        }
        T::ElemStoreNbaFromSig(f) => {
            lw.nba_writes += 1;
            let op = &f.op;
            let off = elem_desc(lw, op.first, op.lo, op.hi, op.mask, op.w)?;
            lw.emit(
                Op::ElemStoreNbaFromSig,
                [off, op.idx as u32, f.sig, f.dl as u32, op.w],
            );
        }
        T::NbaFromElem(op) => {
            lw.nba_writes += 1;
            let mask = mask_of(op.w) as u64;
            let off = elem_desc(lw, op.first, op.lo, op.hi, mask, op.w)?;
            lw.emit(
                Op::NbaFromElem,
                [off, op.dst, op.idx_sig, op.w, op.two_state as u32],
            );
        }

        // ---- control -----------------------------------------------------
        T::BrFalse { s, t } => lw.branch(Op::BrFalse, [*s as u32, 0, 0, 0, 0], 1, *t),
        T::BrNz { s, t } => lw.branch(Op::BrNz, [*s as u32, 0, 0, 0, 0], 1, *t),
        T::BrSigFalse { sig, bit, t } => {
            lw.branch(Op::BrSigFalse, [*sig, *bit as u32, 0, 0, 0], 2, *t)
        }
        T::Jmp { t } => lw.branch(Op::Jmp, [0; 5], 0, *t),
        // A loop back-edge's Ctrl-C poll has no device meaning: the batch
        // runner bounds every dispatch with a fuel budget instead.
        T::JmpPoll { t } => lw.branch(Op::Jmp, [0; 5], 0, *t),
        T::LoopPoll => lw.emit(Op::Nop, [0; 5]),
        T::SaveSig { .. } => lw.emit(Op::Nop, [0; 5]),
        T::DropXz { .. } => lw.emit(Op::Nop, [0; 5]),

        // ---- case jump tables ---------------------------------------------
        T::CaseJmp { s, cj } => {
            let off = lw.jump_words.len() as u32;
            let len = cj.table.len() as u32;
            for &t in &cj.table {
                let slot = lw.jump_words.len() as u32;
                lw.jump_words.push(0);
                lw.table_fixups.push((slot, t));
            }
            lw.branch(Op::CaseJmp, [*s as u32, off, len, 0, 0], 3, cj.default);
        }
        T::CaseMaskJmp { s, mj: cm } => {
            let off = lw.jump_words.len() as u32;
            for &t in &cm.mj.table {
                let slot = lw.jump_words.len() as u32;
                lw.jump_words.push(0);
                lw.table_fixups.push((slot, t));
            }
            lw.emit(
                Op::CaseMaskJmp,
                [
                    *s as u32,
                    n32(cm.mask)?,
                    cm.lo as u32,
                    n32(cm.wmask)?,
                    off,
                ],
            );
        }

        // ---- fused pairs emitted by `lower_two_state` ---------------------
        // Each is the documented composition of its parts; expanding it here
        // keeps the device opcode set small and keeps one implementation of
        // each semantic in the shader.
        T::LoadSigNot { dl, d, sig } => {
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0]);
            lw.emit(Op::LogNot, [*d as u32, *dl as u32, 0, 0, 0]);
        }
        T::LoadSig2 { d1, sig1, d2, sig2 } => {
            lw.emit(Op::LoadSig, [*d1 as u32, *sig1, 0, 0, 0]);
            lw.emit(Op::LoadSig, [*d2 as u32, *sig2, 0, 0, 0]);
        }
        T::SigBit2 {
            d1,
            sig1,
            bit1,
            d2,
            sig2,
            bit2,
        } => {
            lw.emit(Op::SigBit, [*d1 as u32, *sig1, *bit1 as u32, 0, 0]);
            lw.emit(Op::SigBit, [*d2 as u32, *sig2, *bit2 as u32, 0, 0]);
        }
        T::SigBitNot { db, d, sig, bit } => {
            lw.emit(Op::SigBit, [*db as u32, *sig, *bit as u32, 0, 0]);
            lw.emit(Op::LogNot, [*d as u32, *db as u32, 0, 0, 0]);
        }
        T::SigRangeEqC {
            dr,
            d,
            sig,
            lo,
            w,
            k,
        } => {
            lw.emit(
                Op::SigRange,
                [*dr as u32, *sig, *lo as u32, mask_of(*w as u32), 0],
            );
            lw.emit(Op::EqC, [*d as u32, *dr as u32, n32(*k)?, 0, 0]);
        }
        T::SigRangeAnd {
            dr,
            sig,
            lo,
            mask,
            d,
            a,
            b,
        } => {
            lw.emit(Op::SigRange, [*dr as u32, *sig, *lo as u32, n32(*mask)?, 0]);
            lw.emit(Op::And, [*d as u32, *a as u32, *b as u32, 0, 0]);
        }
        T::SigRangeEq {
            dr,
            sig,
            lo,
            mask,
            d,
            a,
            b,
        } => {
            lw.emit(Op::SigRange, [*dr as u32, *sig, *lo as u32, n32(*mask)?, 0]);
            lw.emit(Op::Eq, [*d as u32, *a as u32, *b as u32, 0, 0]);
        }
        T::LoadSigLogAnd { dl, sig, d, a, b } => {
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0]);
            lw.emit(Op::LogAnd, [*d as u32, *a as u32, *b as u32, 0, 0]);
        }
        T::LoadSigLogOr { dl, sig, d, a, b } => {
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0]);
            lw.emit(Op::LogOr, [*d as u32, *a as u32, *b as u32, 0, 0]);
        }
        T::LoadSigAnd { dl, sig, d, a, b } => {
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0]);
            lw.emit(Op::And, [*d as u32, *a as u32, *b as u32, 0, 0]);
        }
        T::LoadSigSigRange {
            dl,
            sig,
            d,
            sig2,
            lo,
            mask,
        } => {
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0]);
            lw.emit(Op::SigRange, [*d as u32, *sig2, *lo as u32, n32(*mask)?, 0]);
        }
        T::LoadSigRepl {
            dl,
            sig,
            d,
            w,
            count,
        } => {
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0]);
            repl_into(lw, *d as u32, *dl as u32, *w, *count)?;
        }
        T::LogNotAnd { dn, s, d, a, b } => {
            lw.emit(Op::LogNot, [*dn as u32, *s as u32, 0, 0, 0]);
            lw.emit(Op::And, [*d as u32, *a as u32, *b as u32, 0, 0]);
        }
        T::LogNotLogAnd { dn, s, d, a, b } => {
            lw.emit(Op::LogNot, [*dn as u32, *s as u32, 0, 0, 0]);
            lw.emit(Op::LogAnd, [*d as u32, *a as u32, *b as u32, 0, 0]);
        }
        T::LogAndStore { d, a, b, sig, mask } => {
            lw.emit(Op::LogAnd, [*d as u32, *a as u32, *b as u32, 0, 0]);
            lw.emit(Op::Store, [*sig, *d as u32, n32(*mask)?, 0, 0]);
        }
        T::LogOrStore { d, a, b, sig, mask } => {
            lw.emit(Op::LogOr, [*d as u32, *a as u32, *b as u32, 0, 0]);
            lw.emit(Op::Store, [*sig, *d as u32, n32(*mask)?, 0, 0]);
        }
        T::AndOr {
            d1,
            a1,
            b1,
            d,
            a,
            b,
        } => {
            lw.emit(Op::And, [*d1 as u32, *a1 as u32, *b1 as u32, 0, 0]);
            lw.emit(Op::Or, [*d as u32, *a as u32, *b as u32, 0, 0]);
        }
        T::AndRangeStore {
            d,
            a,
            b,
            sig,
            hi,
            lo,
        } => {
            let mask = mask_of(*hi - *lo + 1);
            lw.emit(Op::And, [*d as u32, *a as u32, *b as u32, 0, 0]);
            lw.emit(Op::RangeStore, [*sig, *hi, *lo, *d as u32, mask]);
        }
        T::OrRangeStore {
            d,
            a,
            b,
            sig,
            hi,
            lo,
        } => {
            let mask = mask_of(*hi - *lo + 1);
            lw.emit(Op::Or, [*d as u32, *a as u32, *b as u32, 0, 0]);
            lw.emit(Op::RangeStore, [*sig, *hi, *lo, *d as u32, mask]);
        }
        T::ConstEq { dc, v, d, a, b } => {
            lw.emit(Op::Const, [*dc as u32, n32(*v)?, 0, 0, 0]);
            lw.emit(Op::Eq, [*d as u32, *a as u32, *b as u32, 0, 0]);
        }
        T::EqBrFalse { d, a, b, t } => {
            lw.emit(Op::Eq, [*d as u32, *a as u32, *b as u32, 0, 0]);
            lw.branch(Op::BrFalse, [*d as u32, 0, 0, 0, 0], 1, *t);
        }
        T::EqCBrFalse { d, s, k, t } => {
            lw.emit(Op::EqC, [*d as u32, *s as u32, n32(*k)?, 0, 0]);
            lw.branch(Op::BrFalse, [*d as u32, 0, 0, 0, 0], 1, *t);
        }
        T::LoadSigBrNz { dl, sig, t } => {
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0]);
            lw.branch(Op::BrNz, [*dl as u32, 0, 0, 0, 0], 1, *t);
        }
        T::BrFalseLoadSig { s, t, dl, sig } => {
            // The load only happens on the not-taken path, so the branch comes
            // first and the load sits after it.
            lw.branch(Op::BrFalse, [*s as u32, 0, 0, 0, 0], 1, *t);
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0]);
        }

        // ---- wide (65..=MAX_WIDTH-bit) two-state bank --------------------
        T::WLoadSig { d, sig } => {
            lw.emit(Op::WLoadSig, [*d as u32, *sig, 0, 0, 0]);
        }
        T::WConst { d, v } => {
            let offset = lw.const_words.len() as u32;
            let mut words = 0u32;
            for x in v.iter() {
                lw.const_words.push((*x & u64::from(u32::MAX)) as u32);
                lw.const_words.push((*x >> 32) as u32);
                words += 2;
            }
            lw.track_wide(v.len() as u32 * 64)?;
            lw.emit(Op::WConst, [*d as u32, offset, words, 0, 0]);
        }
        T::WXor { d, a, b } => lw.emit(Op::WXor, [*d as u32, *a as u32, *b as u32, 0, 0]),
        T::WAnd { d, a, b } => lw.emit(Op::WAnd, [*d as u32, *a as u32, *b as u32, 0, 0]),
        T::WOr { d, a, b } => lw.emit(Op::WOr, [*d as u32, *a as u32, *b as u32, 0, 0]),
        T::WNot { d, s, w } => {
            lw.track_wide(*w as u32)?;
            lw.emit(Op::WNot, [*d as u32, *s as u32, *w as u32, 0, 0]);
        }
        T::WSel { d, c, a, b } => {
            lw.emit(Op::WSel, [*d as u32, *c as u32, *a as u32, *b as u32, 0]);
        }
        T::WRedOr { d, s } => lw.emit(Op::WRedOr, [*d as u32, *s as u32, 0, 0, 0]),
        T::WRedAnd { d, s, w } => {
            lw.track_wide(*w as u32)?;
            lw.emit(Op::WRedAnd, [*d as u32, *s as u32, *w as u32, 0, 0]);
        }
        T::RangeFromW { d, s, lo, mask } => {
            lw.emit(Op::WRangeFromW, [*d as u32, *s as u32, *lo as u32, n32(*mask)?, 0]);
        }
        T::BitFromW { d, s, bit } => {
            lw.emit(Op::WBitFromW, [*d as u32, *s as u32, *bit as u32, 0, 0]);
        }
        T::WMask { d, w } => {
            lw.track_wide(*w as u32)?;
            lw.emit(Op::WMask, [*d as u32, 0, *w as u32, 0, 0]);
        }
        T::WFromN { r } => lw.emit(Op::WFromN, [*r as u32, 0, 0, 0, 0]),
        T::NFromW { r, mask } => lw.emit(Op::NFromW, [*r as u32, n32(*mask)?, 0, 0, 0]),
        T::WStore { sig, s } => lw.emit(Op::WStore, [*sig, *s as u32, 0, 0, 0]),
        T::WStoreNba { sig, s, w } => {
            lw.nba_writes += 1;
            lw.track_wide(*w)?;
            lw.emit(Op::WStoreNba, [*sig, *s as u32, *w, 0, 0]);
        }
        T::WRangeStore { sig, lo, s, w } => {
            lw.track_wide(*w)?;
            lw.emit(Op::WRangeStore, [*sig, *lo, *s as u32, *w, 0]);
        }
        T::WRangeStoreNba { sig, lo, s, w } => {
            lw.nba_writes += 1;
            lw.track_wide(*w)?;
            lw.emit(Op::WRangeStoreNba, [*sig, *lo, *s as u32, *w, 0]);
        }
        T::WSigRange { d, sig, lo, w } => {
            lw.track_wide(*w as u32)?;
            lw.emit(Op::WSigRange, [*d as u32, *sig, *lo as u32, *w as u32, 0]);
        }
        T::WRepl { d, s, w, count } => {
            let total = *w as u32 * *count as u32;
            lw.track_wide(total)?;
            lw.emit(Op::WRepl, [*d as u32, *s as u32, *w as u32, *count as u32, 0]);
        }
        T::WRange { d, s, lo, w } => {
            lw.track_wide(*w as u32)?;
            lw.emit(Op::WRange, [*d as u32, *s as u32, *lo as u32, *w as u32, 0]);
        }
        T::WAShr { d, s, amt, w } => {
            lw.track_wide(*w)?;
            lw.emit(Op::WAShr, [*d as u32, *s as u32, *amt as u32, *w, 0]);
        }
        T::WConcat { d, parts } => {
            let total: u32 = parts.iter().map(|(_, w, _)| *w as u32).sum();
            lw.track_wide(total)?;
            let acc = if parts.len() == 1 {
                *d as u32
            } else {
                lw.tmp()
            };
            for (idx, &(r, pw, wide)) in parts.iter().enumerate() {
                let seed = if idx == 0 { 1u32 } else { 0u32 };
                lw.emit(
                    Op::WConcatPart,
                    [acc, r as u32, pw as u32, wide as u32, seed],
                );
            }
            if acc != *d as u32 {
                lw.emit(Op::WCopy, [*d as u32, acc, 0, 0, 0]);
            }
        }

        // ---- explicitly unsupported ---------------------------------------
        T::Abort => return Err(Reject::Timing),
        T::Fallback(_) => return Err(Reject::AstFallback),
        T::WaitEdge { .. }
        | T::WaitDelayRaw { .. }
        | T::WaitDelayInt { .. }
        | T::DelayNba(_) => return Err(Reject::Timing),
        T::CovHit(_) | T::QualCheck(_) | T::QualViolation(_) => {
            return Err(Reject::Opcode("coverage/qualifier"));
        }
        T::DivS { .. } => return Err(Reject::Opcode("signed division/remainder")),
        T::FAdd { .. }
        | T::FSub { .. }
        | T::FMul { .. }
        | T::FDiv { .. }
        | T::FAddC { .. }
        | T::FSubC { .. }
        | T::FMulC { .. }
        | T::FCmp { .. }
        | T::FNeg { .. }
        | T::FNz { .. }
        | T::IToF { .. }
        | T::FToI { .. }
        | T::FMath { .. } => return Err(Reject::Opcode("real arithmetic")),
        T::RealTime { .. } | T::TimeInt { .. } => {
            return Err(Reject::Opcode("simulation time"));
        }
        T::FStore { .. } | T::FStoreNba { .. } => {
            return Err(Reject::Opcode("real store"));
        }
        T::FElemStore(..) => return Err(Reject::Element),
        T::SigBitW { .. }
        | T::SigRangeW { .. }
        | T::BitStoreNbaDyn { .. }
        | T::RangeFillXW { .. }
        | T::RangeFillNbaXW { .. }
        | T::RangeStoreX(_)
        | T::RangeStoreXW(_)
        | T::ConstStoreX { .. }
        | T::ConstStoreNbaX(_)
        | T::SaveSigW { .. }
        // Wide element banks stay out of Phase 1.
        | T::WElemLoad(_)
        | T::WElemStore(_)
        | T::WElemStoreNba(_)
        | T::WNbaFromElem(_) => return Err(Reject::Wide(0)),
    }
    Ok(())
}

/// `{count{src[w-1:0]}}` into `d`, using temporaries.
fn repl_into(lw: &mut Lowerer, d: u32, src: u32, w: u8, count: u8) -> Result<(), Reject> {
    let total = w as u32 * count.max(1) as u32;
    if total > 32 {
        return Err(Reject::Wide(total));
    }
    if count <= 1 {
        lw.emit(Op::Range, [d, src, 0, mask_of(w as u32), 0]);
        return Ok(());
    }
    // `Range` masks the part to `w` bits; each further repetition is one
    // concat of the accumulated value with the part.
    let part = lw.tmp();
    lw.emit(Op::Range, [part, src, 0, mask_of(w as u32), 0]);
    let mut acc = part;
    let mut acc_w = w as u32;
    for _ in 1..count {
        let next = lw.tmp();
        lw.emit(Op::Concat2, [next, acc, acc_w, part, w as u32]);
        acc = next;
        acc_w += w as u32;
    }
    lw.emit(Op::Range, [d, acc, 0, mask_of(acc_w), 0]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_narrow_at_32_bits() {
        assert_eq!(mask_of(1), 1);
        assert_eq!(mask_of(8), 0xFF);
        assert_eq!(mask_of(32), u32::MAX);
        assert!(n32(u32::MAX as u64).is_ok());
        assert!(n32(u32::MAX as u64 + 1).is_err());
    }
}
