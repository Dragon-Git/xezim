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
use crate::compiler::simulator::{is_packed_id, packed_seg_idx};

use super::ir::{
    Admission, ELEM_PACKED_FLAG, Insn, MAX_BLOCK_INSNS, MAX_WIDTH, MEM_MAX_SEGS, Op, Reject,
    words_for,
};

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
/// Ordinary arrays keep their signal-table id; packed-arena RAM segments use
/// [`ELEM_PACKED_FLAG`] with a compact segment index. Wide or
/// negative-bounds elements are rejected here.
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
    if lo < 0 || hi < lo || hi - lo > u32::MAX as i64 {
        return Err(Reject::Element);
    }
    let device_first = if is_packed_id(first) {
        let seg = packed_seg_idx(first);
        if seg >= MEM_MAX_SEGS as usize {
            return Err(Reject::Element);
        }
        ELEM_PACKED_FLAG | seg as u32
    } else if first > u32::MAX as usize {
        return Err(Reject::Element);
    } else {
        first as u32
    };
    let off = lw.elem_words.len() as u32;
    lw.elem_words.push(device_first);
    lw.elem_words.push(lo as u32);
    lw.elem_words.push(hi as u32);
    lw.elem_words.push(n32(mask)?);
    Ok(off)
}

/// Append a wide element descriptor `[first, lo, hi, width]`. Both ordinary
/// signal-table arrays and packed RAM cells are supported for blocking and
/// NBA element operations. The wide element path covers native 33..=64-bit
/// elements as well as the existing >64-bit vector/cache-line shapes.
fn wide_elem_desc(lw: &mut Lowerer, first: usize, lo: i64, hi: i64, w: u32) -> Result<u32, Reject> {
    if !(33..=MAX_WIDTH).contains(&w) {
        return Err(Reject::Wide(w));
    }
    if lo < 0 || hi < lo || hi - lo > u32::MAX as i64 {
        return Err(Reject::Element);
    }
    let device_first = if is_packed_id(first) {
        let seg = packed_seg_idx(first);
        if seg >= MEM_MAX_SEGS as usize {
            return Err(Reject::Element);
        }
        ELEM_PACKED_FLAG | seg as u32
    } else if first > u32::MAX as usize {
        return Err(Reject::Element);
    } else {
        first as u32
    };
    let off = lw.elem_words.len() as u32;
    lw.elem_words.push(device_first);
    lw.elem_words.push(lo as u32);
    lw.elem_words.push(hi as u32);
    lw.elem_words.push(w);
    Ok(off)
}

/// Lowerer state for one block.
struct Lowerer<'a> {
    out: Vec<Insn>,
    /// Static widths of the block's stream registers (GPU-only metadata).
    widths: &'a [u32],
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

impl<'a> Lowerer<'a> {
    fn emit(&mut self, op: Op, f: [u32; 7]) {
        self.out.push(Insn::new(op, f));
    }

    /// Emit a branch whose target is still a primitive index.
    fn branch(&mut self, op: Op, f: [u32; 7], field: u8, target: u32) {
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
        self.emit(Op::Const, [dst, v, 0, 0, 0, 0, 0]);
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

    fn reg_width(&self, r: u16) -> u32 {
        self.widths.get(r as usize).copied().unwrap_or(0)
    }

    /// A 33..=64-bit scalar register lives in the first two wide-bank words.
    fn is_wide64(&self, r: u16) -> bool {
        (33..=64).contains(&self.reg_width(r))
    }

    /// Ensure a source register is represented in the wide bank. Narrow
    /// unsigned values are zero-extended. Signed compares use
    /// [`Lowerer::ensure_signed_wide64`] because their extension differs.
    fn ensure_wide64(&mut self, r: u16) -> Result<u32, Reject> {
        let w = self.reg_width(r);
        if w == 0 {
            return Err(Reject::Opcode(
                "unknown register width for 64-bit scalar operation",
            ));
        }
        if w <= 32 {
            self.emit(Op::WFromN, [r as u32, 0, 0, 0, 0, 0, 0]);
        } else if w > 64 {
            return Err(Reject::Wide(w));
        }
        self.track_wide(64)?;
        Ok(w)
    }

    /// Ensure a signed narrow source is sign-extended into the two-word
    /// bank. `w` is its static width (1..=32).
    fn ensure_signed_wide64(&mut self, r: u16, w: u32) -> Result<(), Reject> {
        if !(1..=32).contains(&w) {
            return Err(Reject::Wide(w));
        }
        // f2=w selects sign extension rather than WFromN's zero extension.
        self.emit(Op::WFromN, [r as u32, w, 0, 0, 0, 0, 0]);
        self.track_wide(64)?;
        Ok(())
    }

    fn scalar64_width(&self, d: u16, mask: u64) -> Option<u32> {
        let w = self.reg_width(d);
        if w > 64 {
            return Some(w);
        }
        if (33..=64).contains(&w) || mask > u32::MAX as u64 {
            Some(if w == 0 { 64 } else { w })
        } else {
            None
        }
    }

    /// Emit equality against an integer constant, using the two-word
    /// comparison path when either the source or constant is 33..=64 bits.
    fn emit_eq_const(&mut self, d: u32, s: u16, k: u64) -> Result<(), Reject> {
        let source_w = self.reg_width(s);
        let const_w = u64::BITS - k.leading_zeros();
        let w = source_w.max(const_w);
        if w > 64 {
            return Err(Reject::Wide(w));
        }
        if (33..=64).contains(&w) {
            self.ensure_wide64(s)?;
            let tmp = self.tmp();
            self.emit_w_const_u64(tmp, k)?;
            self.emit(Op::WCmp64, [d, s as u32, tmp, 0, u32::MAX, 0, 0]);
        } else {
            self.emit(Op::EqC, [d, s as u32, n32(k)?, 0, 0, 0, 0]);
        }
        Ok(())
    }

    /// Width of a slice result represented by a contiguous low-bit mask.
    /// `explicit` carries the compiler's declared slice width when available.
    fn wide_slice_width(
        &self,
        d: u16,
        mask: u64,
        explicit: Option<u32>,
    ) -> Result<Option<u32>, Reject> {
        let mask_bits = u64::BITS - mask.leading_zeros();
        let w = [self.reg_width(d), mask_bits, explicit.unwrap_or(0)]
            .into_iter()
            .max()
            .unwrap_or(0);
        if w > 64 {
            return Err(Reject::Wide(w));
        }
        Ok((33..=64).contains(&w).then_some(w))
    }

    fn emit_wcmp64(
        &mut self,
        d: u16,
        a: u16,
        b: u16,
        kind: u32,
        signed: bool,
        sa: u8,
        sb: u8,
    ) -> Result<(), Reject> {
        if signed {
            for r in [a, b] {
                let w = self.reg_width(r);
                if w == 0 {
                    return Err(Reject::Opcode(
                        "unknown register width for signed 64-bit compare",
                    ));
                }
                if w <= 32 {
                    self.ensure_signed_wide64(r, w)?;
                } else {
                    self.ensure_wide64(r)?;
                }
            }
        } else {
            self.ensure_wide64(a)?;
            self.ensure_wide64(b)?;
        }
        self.track_wide(64)?;
        let flags = if signed {
            u32::from(sa) | (u32::from(sb) << 8)
        } else {
            u32::MAX
        };
        self.emit(Op::WCmp64, [d as u32, a as u32, b as u32, kind, flags, 0, 0]);
        Ok(())
    }

    fn emit_wconcat_parts(&mut self, d: u32, parts: &[(u16, u32)]) -> Result<(), Reject> {
        self.track_wide(64)?;
        for (idx, (r, w)) in parts.iter().enumerate() {
            let wide = self.is_wide64(*r);
            if wide {
                self.ensure_wide64(*r)?;
            }
            self.emit(
                Op::WConcatPart,
                [d, *r as u32, *w, u32::from(wide), u32::from(idx == 0), 0, 0],
            );
        }
        Ok(())
    }

    fn emit_w_const_u64(&mut self, d: u32, v: u64) -> Result<(), Reject> {
        let offset = self.const_words.len() as u32;
        self.const_words.push(v as u32);
        self.const_words.push((v >> 32) as u32);
        self.track_wide(64)?;
        self.emit(Op::WConst, [d as u32, offset, 2, 0, 0, 0, 0]);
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
        widths: &block.gpu_reg_widths,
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
        lw.emit(Op::Halt, [0; 7]);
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
    // Fuse the highest-frequency adjacent pairs and drop the redundant
    // trailing Halt, remapping all PC fields and case-jump table entries.
    super::peephole::optimize(&mut lw.out, &mut lw.jump_words);
    let widest_scalar64 = lw
        .widths
        .iter()
        .copied()
        .filter(|w| (33..=64).contains(w))
        .max()
        .unwrap_or(0);
    let max_width = lw.max_wide_width.max(widest_scalar64);
    let reg_words = if max_width == 0 {
        0
    } else {
        words_for(max_width)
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
        T::Const { d, v } => {
            let w = lw.reg_width(*d);
            if (33..=64).contains(&w) || *v > u32::MAX as u64 {
                lw.emit_w_const_u64(*d as u32, *v)?;
            } else {
                lw.emit(Op::Const, [*d as u32, n32(*v)?, 0, 0, 0, 0, 0]);
            }
        }
        T::AddC { d, s, k, mask } => {
            let w = lw.reg_width(*d);
            if (33..=64).contains(&w) || *mask > u32::MAX as u64 {
                lw.ensure_wide64(*s)?;
                let t = lw.tmp();
                lw.emit_w_const_u64(t, *k)?;
                lw.emit(Op::WAdd64, [*d as u32, *s as u32, t, w.max(64), 0, 0, 0]);
            } else {
                let t = lw.tmp();
                lw.const_into(t, n32(*k)?);
                lw.emit(Op::Add, [*d as u32, *s as u32, t, n32(*mask)?, 0, 0, 0]);
            }
        }
        T::LoadSig { d, sig } => {
            if lw.is_wide64(*d) {
                lw.track_wide(64)?;
                lw.emit(Op::WLoadSig, [*d as u32, *sig, 0, 0, 0, 0, 0]);
            } else {
                lw.emit(Op::LoadSig, [*d as u32, *sig, 0, 0, 0, 0, 0]);
            }
        }
        T::SigBit { d, sig, bit } => lw.emit(Op::SigBit, [*d as u32, *sig, *bit as u32, 0, 0, 0, 0]),
        T::SigRange { d, sig, lo, mask } => {
            if let Some(w) = lw.wide_slice_width(*d, *mask, None)? {
                lw.track_wide(w)?;
                lw.emit(Op::WSigRange, [*d as u32, *sig, *lo as u32, w, 0, 0, 0]);
            } else {
                lw.emit(Op::SigRange, [*d as u32, *sig, *lo as u32, n32(*mask)?, 0, 0, 0])
            }
        }
        T::SigBitW { d, sig, bit } => lw.emit(Op::SigBitWide, [*d as u32, *sig, *bit as u32, 0, 0, 0, 0]),
        T::SigRangeW {
            d,
            sig,
            lo,
            w,
            mask,
        } => {
            if let Some(out_w) = lw.wide_slice_width(*d, *mask, Some(*w as u32))? {
                lw.track_wide(out_w)?;
                lw.emit(Op::WSigRange, [*d as u32, *sig, *lo as u32, out_w, 0, 0, 0]);
            } else {
                lw.emit(
                    Op::SigRangeWide,
                    [*d as u32, *sig, *lo as u32, n32(*mask)?, *w as u32, 0, 0],
                )
            }
        }
        T::Bit { d, s, bit } => {
            if lw.is_wide64(*s) {
                lw.emit(Op::WBitFromW, [*d as u32, *s as u32, *bit as u32, 0, 0, 0, 0]);
            } else {
                lw.emit(Op::Bit, [*d as u32, *s as u32, *bit as u32, 0, 0, 0, 0]);
            }
        }
        T::Range { d, s, lo, mask } => {
            if let Some(w) = lw.wide_slice_width(*d, *mask, None)? {
                if !lw.is_wide64(*s) {
                    lw.ensure_wide64(*s)?;
                }
                lw.track_wide(w)?;
                lw.emit(Op::WRange, [*d as u32, *s as u32, *lo as u32, w, 0, 0, 0]);
            } else if lw.is_wide64(*s) {
                lw.emit(
                    Op::WRangeFromW,
                    [*d as u32, *s as u32, *lo as u32, n32(*mask)?, 0, 0, 0],
                );
            } else {
                lw.emit(
                    Op::Range,
                    [*d as u32, *s as u32, *lo as u32, n32(*mask)?, 0, 0, 0],
                );
            }
        }
        T::BitDyn { d, s, i, w } => lw.emit(Op::BitDyn, [*d as u32, *s as u32, *i as u32, *w, 0, 0, 0]),
        T::RangeSelW {
            d, s, i, w, down, ..
        } => lw.emit(
            Op::RangeSelW,
            [*d as u32, *s as u32, *i as u32, *w, *down as u32, 0, 0],
        ),
        T::Xor { d, a, b } => {
            if lw.is_wide64(*d) || lw.is_wide64(*a) || lw.is_wide64(*b) {
                lw.ensure_wide64(*a)?;
                lw.ensure_wide64(*b)?;
                lw.track_wide(64)?;
                lw.emit(Op::WXor, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            } else {
                lw.emit(Op::Xor, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            }
        }
        T::And { d, a, b } => {
            if lw.is_wide64(*d) || lw.is_wide64(*a) || lw.is_wide64(*b) {
                lw.ensure_wide64(*a)?;
                lw.ensure_wide64(*b)?;
                lw.track_wide(64)?;
                lw.emit(Op::WAnd, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            } else {
                lw.emit(Op::And, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            }
        }
        T::Or { d, a, b } => {
            if lw.is_wide64(*d) || lw.is_wide64(*a) || lw.is_wide64(*b) {
                lw.ensure_wide64(*a)?;
                lw.ensure_wide64(*b)?;
                lw.track_wide(64)?;
                lw.emit(Op::WOr, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            } else {
                lw.emit(Op::Or, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            }
        }
        T::Not { d, s, mask } => {
            if lw.is_wide64(*d) || lw.is_wide64(*s) || *mask > u32::MAX as u64 {
                let w = lw
                    .reg_width(*d)
                    .max(if *mask > u32::MAX as u64 { 64 } else { 0 });
                lw.ensure_wide64(*s)?;
                lw.emit(Op::WNot, [*d as u32, *s as u32, w, 0, 0, 0, 0]);
            } else {
                lw.emit(Op::Not, [*d as u32, *s as u32, n32(*mask)?, 0, 0, 0, 0]);
            }
        }
        T::XorC { d, s, k } => {
            if let Some(w) = lw.scalar64_width(*d, *k) {
                if w > 64 {
                    return Err(Reject::Wide(w));
                }
                lw.ensure_wide64(*s)?;
                let tmp = lw.tmp();
                lw.emit_w_const_u64(tmp, *k)?;
                lw.emit(Op::WXor, [*d as u32, *s as u32, tmp, 0, 0, 0, 0]);
                lw.emit(Op::WMask, [*d as u32, 0, w, 0, 0, 0, 0]);
            } else {
                lw.emit(Op::XorC, [*d as u32, *s as u32, n32(*k)?, 0, 0, 0, 0]);
            }
        }
        T::EqC { d, s, k } => lw.emit_eq_const(*d as u32, *s, *k)?,
        T::MaskEq { d, s, mask, v } => {
            // `casez`/`casex` compare: an X-free selector makes the masked
            // equality exact, which is precisely the admission the two-state
            // lowering already proved.
            lw.emit(Op::Range, [*d as u32, *s as u32, 0, n32(*mask)?, 0, 0, 0]);
            lw.emit(Op::EqC, [*d as u32, *d as u32, n32(*v)?, 0, 0, 0, 0]);
        }
        T::Add { d, a, b, mask } => {
            if let Some(w) = lw.scalar64_width(*d, *mask) {
                if w > 64 {
                    return Err(Reject::Wide(w));
                }
                lw.ensure_wide64(*a)?;
                lw.ensure_wide64(*b)?;
                lw.emit(Op::WAdd64, [*d as u32, *a as u32, *b as u32, w, 0, 0, 0]);
            } else {
                lw.emit(Op::Add, [*d as u32, *a as u32, *b as u32, n32(*mask)?, 0, 0, 0])
            }
        }
        T::Sub { d, a, b, mask } => {
            if let Some(w) = lw.scalar64_width(*d, *mask) {
                if w > 64 {
                    return Err(Reject::Wide(w));
                }
                lw.ensure_wide64(*a)?;
                lw.ensure_wide64(*b)?;
                lw.emit(Op::WSub64, [*d as u32, *a as u32, *b as u32, w, 0, 0, 0]);
            } else {
                lw.emit(Op::Sub, [*d as u32, *a as u32, *b as u32, n32(*mask)?, 0, 0, 0])
            }
        }
        T::Mul { d, a, b, mask } => {
            if let Some(w) = lw.scalar64_width(*d, *mask) {
                if w > 64 {
                    return Err(Reject::Wide(w));
                }
                lw.ensure_wide64(*a)?;
                lw.ensure_wide64(*b)?;
                lw.track_wide(w)?;
                lw.emit(Op::WMul64, [*d as u32, *a as u32, *b as u32, w, 0, 0, 0]);
            } else {
                lw.emit(Op::Mul, [*d as u32, *a as u32, *b as u32, n32(*mask)?, 0, 0, 0])
            }
        }
        T::Mod { d, a, b, mask } => {
            lw.emit(Op::Mod, [*d as u32, *a as u32, *b as u32, n32(*mask)?, 0, 0, 0])
        }
        T::Div { d, a, b, mask } => {
            lw.emit(Op::Div, [*d as u32, *a as u32, *b as u32, n32(*mask)?, 0, 0, 0])
        }
        T::DivS {
            d,
            a,
            b,
            sa,
            sb,
            rem,
            mask,
        } => {
            // The source `sa`/`sb` are 64-bit sign-extension counts. Below 32
            // the operand belongs to the wide register bank, which this narrow
            // arithmetic opcode does not serve.
            if (*sa as u32) < 32 || (*sb as u32) < 32 {
                return Err(Reject::Wide(0));
            }
            let sa32 = *sa as u32 - 32;
            let sb32 = *sb as u32 - 32;
            let control = (*rem as u32) | (sa32 << 1) | (sb32 << 10);
            lw.emit(
                Op::DivS,
                [*d as u32, *a as u32, *b as u32, control, n32(*mask)?, 0, 0],
            );
        }
        T::Negate { d, s, mask } => {
            if let Some(w) = lw.scalar64_width(*d, *mask) {
                if w > 64 {
                    return Err(Reject::Wide(w));
                }
                lw.ensure_wide64(*s)?;
                lw.emit(Op::WNeg64, [*d as u32, *s as u32, w, 0, 0, 0, 0]);
            } else {
                lw.emit(Op::Negate, [*d as u32, *s as u32, n32(*mask)?, 0, 0, 0, 0]);
            }
        }
        T::Mask { d, mask } => {
            if lw.is_wide64(*d) || *mask > u32::MAX as u64 {
                let w = if *mask == u64::MAX {
                    64
                } else {
                    64 - mask.leading_zeros()
                };
                lw.track_wide(w)?;
                lw.emit(Op::WMask, [*d as u32, 0, w, 0, 0, 0, 0]);
            } else {
                lw.emit(Op::Mask, [*d as u32, n32(*mask)?, 0, 0, 0, 0, 0]);
            }
        }
        T::Shl { d, a, b, w, mask } => {
            lw.emit(Op::Shl, [*d as u32, *a as u32, *b as u32, *w, n32(*mask)?, 0, 0])
        }
        T::Shr { d, a, b, w } => lw.emit(Op::Shr, [*d as u32, *a as u32, *b as u32, *w, 0, 0, 0]),
        T::AShr { d, s, amt, w } => lw.emit(Op::AShr, [*d as u32, *s as u32, *amt as u32, *w, 0, 0, 0]),
        T::Eq { d, a, b } => {
            if lw.is_wide64(*a) || lw.is_wide64(*b) {
                lw.emit_wcmp64(*d, *a, *b, 0, false, 0, 0)?;
            } else {
                lw.emit(Op::Eq, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            }
        }
        T::Neq { d, a, b } => {
            if lw.is_wide64(*a) || lw.is_wide64(*b) {
                lw.emit_wcmp64(*d, *a, *b, 1, false, 0, 0)?;
            } else {
                lw.emit(Op::Neq, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            }
        }
        T::Lt { d, a, b } => {
            if lw.is_wide64(*a) || lw.is_wide64(*b) {
                lw.emit_wcmp64(*d, *a, *b, 2, false, 0, 0)?;
            } else {
                lw.emit(Op::Lt, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            }
        }
        T::Leq { d, a, b } => {
            if lw.is_wide64(*a) || lw.is_wide64(*b) {
                lw.emit_wcmp64(*d, *a, *b, 3, false, 0, 0)?;
            } else {
                lw.emit(Op::Leq, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            }
        }
        T::Gt { d, a, b } => {
            if lw.is_wide64(*a) || lw.is_wide64(*b) {
                lw.emit_wcmp64(*d, *a, *b, 4, false, 0, 0)?;
            } else {
                lw.emit(Op::Gt, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            }
        }
        T::Geq { d, a, b } => {
            if lw.is_wide64(*a) || lw.is_wide64(*b) {
                lw.emit_wcmp64(*d, *a, *b, 5, false, 0, 0)?;
            } else {
                lw.emit(Op::Geq, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            }
        }
        T::CmpS {
            d,
            a,
            b,
            kind,
            sa,
            sb,
        } => {
            if lw.is_wide64(*a) || lw.is_wide64(*b) {
                // Narrow sources are already sign-extended into both words;
                // the high-word shift applies only to a native 33..=64 value.
                let sa64 = if lw.reg_width(*a) <= 32 { 0 } else { *sa };
                let sb64 = if lw.reg_width(*b) <= 32 { 0 } else { *sb };
                let wide_kind = match *kind {
                    0 => 2,
                    1 => 3,
                    2 => 4,
                    _ => 5,
                };
                lw.emit_wcmp64(*d, *a, *b, wide_kind, true, sa64, sb64)?;
            } else {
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
                        0,
                        0,],
                );
            }
        }
        T::Sel { d, c, a, b, m } => {
            if lw.is_wide64(*d) || lw.is_wide64(*a) || lw.is_wide64(*b) {
                lw.ensure_wide64(*a)?;
                lw.ensure_wide64(*b)?;
                lw.track_wide(64)?;
                lw.emit(Op::WSel, [*d as u32, *c as u32, *a as u32, *b as u32, 0, 0, 0]);
            } else {
                lw.emit(
                    Op::Sel,
                    [*d as u32, *c as u32, *a as u32, *b as u32, n32(*m)?, 0, 0],
                );
            }
        }
        T::LogNot { d, s } => lw.emit(Op::LogNot, [*d as u32, *s as u32, 0, 0, 0, 0, 0]),
        T::LogAnd { d, a, b } => lw.emit(Op::LogAnd, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]),
        T::LogOr { d, a, b } => lw.emit(Op::LogOr, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]),
        T::RedOr { d, s } => lw.emit(Op::RedOr, [*d as u32, *s as u32, 0, 0, 0, 0, 0]),
        T::RedAnd { d, s, mask } => lw.emit(Op::RedAnd, [*d as u32, *s as u32, n32(*mask)?, 0, 0, 0, 0]),
        T::RedXor { d, s } => lw.emit(Op::RedXor, [*d as u32, *s as u32, 0, 0, 0, 0, 0]),

        // ---- concatenation and replication -------------------------------
        T::Concat2 { d, a, wa, b, wb } => {
            let total = *wa as u32 + *wb as u32;
            if (33..=64).contains(&total) {
                lw.emit_wconcat_parts(*d as u32, &[(*a, *wa as u32), (*b, *wb as u32)])?;
            } else if total > 64 {
                return Err(Reject::Wide(total));
            } else {
                lw.emit(
                    Op::Concat2,
                    [*d as u32, *a as u32, *wa as u32, *b as u32, *wb as u32, 0, 0],
                );
            }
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
            let total = *wa as u32 + *wb as u32 + *wc as u32;
            if (33..=64).contains(&total) {
                lw.emit_wconcat_parts(
                    *d as u32,
                    &[(*a, *wa as u32), (*b, *wb as u32), (*c, *wc as u32)],
                )?;
                return Ok(());
            }
            if total > 64 || *wa as u32 + *wb as u32 > 32 {
                return Err(Reject::Wide(total));
            }
            // {a, b, c} = { {a, b}, c } — one temporary holds the high pair.
            let hi = lw.tmp();
            lw.emit(
                Op::Concat2,
                [hi, *a as u32, *wa as u32, *b as u32, *wb as u32, 0, 0],
            );
            lw.emit(
                Op::Concat2,
                [
                    *d as u32,
                    hi,
                    *wa as u32 + *wb as u32,
                    *c as u32,
                    *wc as u32,
                        0,
                        0,],
            );
        }
        T::Concat { d, parts } => {
            let total: u32 = parts.iter().map(|(_, w)| *w as u32).sum();
            if (33..=64).contains(&total) {
                let wide_parts: Vec<(u16, u32)> =
                    parts.iter().map(|(r, w)| (*r, *w as u32)).collect();
                lw.emit_wconcat_parts(*d as u32, &wide_parts)?;
                return Ok(());
            }
            if total > 64 {
                return Err(Reject::Wide(total));
            }
            if parts.is_empty() {
                lw.const_into(*d as u32, 0);
                return Ok(());
            }
            // Build from the least-significant part upward.
            let mut acc = lw.tmp();
            let (last, last_w) = parts[parts.len() - 1];
            lw.emit(Op::Range, [acc, last as u32, 0, mask_of(last_w as u32), 0, 0, 0]);
            let mut acc_w = last_w as u32;
            for (reg, w) in parts[..parts.len() - 1].iter().rev() {
                if acc_w + *w as u32 > 32 {
                    return Err(Reject::Wide(acc_w + *w as u32));
                }
                let next = lw.tmp();
                lw.emit(Op::Concat2, [next, *reg as u32, *w as u32, acc, acc_w, 0, 0]);
                acc = next;
                acc_w += *w as u32;
            }
            // The final range truncates to the declared width.
            lw.emit(Op::Range, [*d as u32, acc, 0, mask_of(acc_w), 0, 0, 0]);
        }
        T::Repl { d, s, w, count } => repl_into(lw, *d as u32, *s as u32, *w, *count)?,

        // ---- stores ------------------------------------------------------
        T::Store { sig, s, mask } => {
            let sw = lw.reg_width(*s);
            let low_contiguous = *mask != 0 && (*mask & mask.wrapping_add(1)) == 0;
            if (sw >= 33 || *mask > u32::MAX as u64) && low_contiguous {
                let bits = 64 - mask.leading_zeros();
                lw.track_wide(64)?;
                lw.emit(Op::WRangeStore, [*sig, 0, *s as u32, bits, 0, 0, 0]);
            } else {
                lw.emit(Op::Store, [*sig, *s as u32, n32(*mask)?, 0, 0, 0, 0]);
            }
        }
        T::StoreNba { sig, s, w, mask } => {
            lw.nba_writes += 1;
            let sw = lw.reg_width(*s);
            let low_contiguous = *mask != 0 && (*mask & mask.wrapping_add(1)) == 0;
            if (sw >= 33 || *mask > u32::MAX as u64) && low_contiguous {
                let bits = 64 - mask.leading_zeros();
                lw.track_wide(64)?;
                lw.emit(Op::WRangeStoreNba, [*sig, 0, *s as u32, bits, 0, 0, 0]);
            } else {
                lw.emit(Op::StoreNba, [*sig, *s as u32, *w, n32(*mask)?, 0, 0, 0]);
            }
        }
        T::ConstStoreNba { sig, v, w } => {
            lw.nba_writes += 1;
            if *w > 32 {
                // A 33..64-bit constant NBA must go through the wide bank:
                // the narrow opcode commits one word per entry, and the
                // narrow pad's zero mask would leave the upper word stale.
                if *w > 64 {
                    return Err(Reject::Wide(*w));
                }
                let t = lw.tmp();
                let offset = lw.const_words.len() as u32;
                lw.const_words.push((*v & u64::from(u32::MAX)) as u32);
                lw.const_words.push((*v >> 32) as u32);
                lw.track_wide(64)?;
                lw.emit(Op::WConst, [t, offset, 2, 0, 0, 0, 0]);
                lw.emit(Op::WStoreNba, [*sig, t, *w, 0, 0, 0, 0]);
            } else {
                lw.emit(Op::ConstStoreNba, [*sig, n32(*v)?, *w, 0, 0, 0, 0]);
            }
        }
        T::RangeStore {
            sig,
            hi,
            lo,
            s,
            mask,
        } => lw.emit(Op::RangeStore, [*sig, *hi, *lo, *s as u32, n32(*mask)?, 0, 0]),
        T::RangeStoreNba {
            sig,
            hi,
            lo,
            s,
            mask,
        } => {
            lw.nba_writes += 1;
            lw.emit(Op::RangeStoreNba, [*sig, *hi, *lo, *s as u32, n32(*mask)?, 0, 0])
        }
        // Constant fill of a wide signal window: `f3` carries the fill bit.
        T::RangeFillW { sig, hi, lo, bit } => {
            lw.emit(Op::RangeFillW, [*sig, *hi, *lo, *bit as u32, 0, 0, 0])
        }
        T::RangeFillNbaW { sig, hi, lo, bit } => {
            lw.nba_writes += 1;
            lw.emit(Op::RangeFillNbaW, [*sig, *hi, *lo, *bit as u32, 0, 0, 0])
        }
        T::RangeStoreW {
            sig,
            hi,
            lo,
            s,
            mask,
        } => lw.emit(Op::RangeStoreW, [*sig, *hi, *lo, *s as u32, n32(*mask)?, 0, 0]),
        T::RangeStoreNbaW {
            sig,
            hi,
            lo,
            s,
            mask,
        } => {
            lw.nba_writes += 1;
            lw.emit(Op::RangeStoreNbaW, [*sig, *hi, *lo, *s as u32, n32(*mask)?, 0, 0])
        }
        T::SigRangeDyn {
            d, sig, i, w, sw, ..
        } => lw.emit(
            Op::SigRangeDyn,
            [*d as u32, *sig, *i as u32, *w as u32, *sw, 0, 0],
        ),
        T::BitStoreDyn { sig, i, s, w } => {
            lw.emit(Op::BitStoreDyn, [*sig, *i as u32, *s as u32, *w, 0, 0, 0])
        }
        T::RangeStoreDyn {
            sig, i, s, w, sw, ..
        } => lw.emit(
            Op::RangeStoreDyn,
            [*sig, *i as u32, *s as u32, *w as u32, *sw, 0, 0],
        ),
        T::RangeStoreNbaDyn {
            sig, i, s, w, sw, ..
        } => {
            lw.nba_writes += 1;
            lw.emit(
                Op::RangeStoreNbaDyn,
                [*sig, *i as u32, *s as u32, *w as u32, *sw, 0, 0],
            );
        }

        // ---- dynamic array elements (signal-table arrays) --------------
        T::ElemLoad(op) => {
            if (33..=64).contains(&op.w) {
                // The two-word scalar bank also covers 33..=64-bit array cells.
                // Keep the narrow descriptor/mask ABI for <=32-bit elements;
                // wide descriptors carry the explicit cell width instead.
                let off = wide_elem_desc(lw, op.first, op.lo, op.hi, op.w)?;
                lw.track_wide(op.w)?;
                lw.emit(Op::WElemLoad, [off, op.idx as u32, op.s as u32, op.w, 0, 0, 0]);
            } else {
                let off = elem_desc(lw, op.first, op.lo, op.hi, op.mask, op.w)?;
                lw.emit(Op::ElemLoad, [off, op.idx as u32, op.s as u32, op.w, 0, 0, 0]);
            }
        }
        T::ElemStore(op) => {
            let off = elem_desc(lw, op.first, op.lo, op.hi, op.mask, op.w)?;
            lw.emit(Op::ElemStore, [off, op.idx as u32, op.s as u32, op.w, 0, 0, 0]);
        }
        T::ElemBitStore(b) => {
            let (first, lo, hi, idx, bit, s, w) = (&b.first, &b.lo, &b.hi, &b.idx, &b.bit, &b.s, &b.w);
            if *w == 0 || *w > 32 {
                return Err(Reject::Element);
            }
            let elem_mask = if *w == 32 { u32::MAX } else { (1u32 << *w) - 1 };
            let off = elem_desc(lw, *first, *lo, *hi, elem_mask as u64, *w)?;
            let t_old = lw.tmp();
            let t_one = lw.tmp();
            let t_sh = lw.tmp();
            let t_nsh = lw.tmp();
            let t_v = lw.tmp();
            lw.emit(Op::ElemLoad, [off, *idx as u32, t_old, *w, 0, 0, 0]);
            lw.emit(Op::Const, [t_one, 1, 0, 0, 0, 0, 0]);
            lw.emit(Op::Shl, [t_sh, t_one, *bit as u32, *w, elem_mask, 0, 0]);
            lw.emit(Op::Not, [t_nsh, t_sh, elem_mask, 0, 0, 0, 0]);
            lw.emit(Op::And, [t_old, t_old, t_nsh, 0, 0, 0, 0]);
            lw.emit(Op::Shl, [t_v, *s as u32, *bit as u32, *w, elem_mask, 0, 0]);
            lw.emit(Op::Or, [t_old, t_old, t_v, 0, 0, 0, 0]);
            lw.emit(Op::ElemStore, [off, *idx as u32, t_old, *w, 0, 0, 0]);
        }
        T::ElemStoreNba(op) => {
            lw.nba_writes += 1;
            let off = elem_desc(lw, op.first, op.lo, op.hi, op.mask, op.w)?;
            lw.emit(Op::ElemStoreNba, [off, op.idx as u32, op.s as u32, op.w, 0, 0, 0]);
        }
        T::ElemStoreNbaFromSig(f) => {
            lw.nba_writes += 1;
            let op = &f.op;
            let off = elem_desc(lw, op.first, op.lo, op.hi, op.mask, op.w)?;
            lw.emit(
                Op::ElemStoreNbaFromSig,
                [off, op.idx as u32, f.sig, f.dl as u32, op.w, 0, 0],
            );
        }
        T::NbaFromElem(op) => {
            lw.nba_writes += 1;
            let mask = mask_of(op.w) as u64;
            let off = elem_desc(lw, op.first, op.lo, op.hi, mask, op.w)?;
            lw.emit(
                Op::NbaFromElem,
                [off, op.dst, op.idx_sig, op.w, op.two_state as u32, 0, 0],
            );
        }
        T::WElemLoad(op) => {
            let off = wide_elem_desc(lw, op.first, op.lo, op.hi, op.w)?;
            lw.track_wide(op.w)?;
            lw.emit(Op::WElemLoad, [off, op.idx as u32, op.s as u32, op.w, 0, 0, 0]);
        }
        T::WElemStore(op) => {
            let off = wide_elem_desc(lw, op.first, op.lo, op.hi, op.w)?;
            lw.track_wide(op.w)?;
            lw.emit(Op::WElemStore, [off, op.idx as u32, op.s as u32, op.w, 0, 0, 0]);
        }
        T::WElemStoreNba(op) => {
            let off = wide_elem_desc(lw, op.first, op.lo, op.hi, op.w)?;
            lw.track_wide(op.w)?;
            lw.nba_writes += 1;
            lw.emit(
                Op::WElemStoreNba,
                [off, op.idx as u32, op.s as u32, op.w, 0, 0, 0],
            );
        }
        T::WNbaFromElem(op) => {
            let off = wide_elem_desc(lw, op.first, op.lo, op.hi, op.w)?;
            lw.track_wide(op.w)?;
            lw.nba_writes += 1;
            lw.emit(
                Op::WNbaFromElem,
                [off, op.dst, op.idx_sig, op.w, op.two_state as u32, 0, 0],
            );
        }

        // ---- control -----------------------------------------------------
        T::BrFalse { s, t } => lw.branch(Op::BrFalse, [*s as u32, 0, 0, 0, 0, 0, 0], 1, *t),
        T::BrNz { s, t } => lw.branch(Op::BrNz, [*s as u32, 0, 0, 0, 0, 0, 0], 1, *t),
        T::BrSigFalse { sig, bit, t } => {
            lw.branch(Op::BrSigFalse, [*sig, *bit as u32, 0, 0, 0, 0, 0], 2, *t)
        }
        T::Jmp { t } => lw.branch(Op::Jmp, [0; 7], 0, *t),
        // A loop back-edge's Ctrl-C poll has no device meaning: the batch
        // runner bounds every dispatch with a fuel budget instead.
        T::JmpPoll { t } => lw.branch(Op::Jmp, [0; 7], 0, *t),
        T::LoopPoll => lw.emit(Op::Nop, [0; 7]),
        T::SaveSig { .. } => lw.emit(Op::Nop, [0; 7]),
        T::DropXz { .. } => lw.emit(Op::Nop, [0; 7]),

        // ---- case jump tables ---------------------------------------------
        T::CaseJmp { s, cj } => {
            let off = lw.jump_words.len() as u32;
            let len = cj.table.len() as u32;
            for &t in &cj.table {
                let slot = lw.jump_words.len() as u32;
                lw.jump_words.push(0);
                lw.table_fixups.push((slot, t));
            }
            lw.branch(Op::CaseJmp, [*s as u32, off, len, 0, 0, 0, 0], 3, cj.default);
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
                [*s as u32, n32(cm.mask)?, cm.lo as u32, n32(cm.wmask)?, off, 0, 0],
            );
        }

        // ---- fused pairs emitted by `lower_two_state` ---------------------
        // Each is the documented composition of its parts; expanding it here
        // keeps the device opcode set small and keeps one implementation of
        // each semantic in the shader.
        T::LoadSigNot { dl, d, sig } => {
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0, 0, 0]);
            lw.emit(Op::LogNot, [*d as u32, *dl as u32, 0, 0, 0, 0, 0]);
        }
        T::LoadSig2 { d1, sig1, d2, sig2 } => {
            lw.emit(Op::LoadSig, [*d1 as u32, *sig1, 0, 0, 0, 0, 0]);
            lw.emit(Op::LoadSig, [*d2 as u32, *sig2, 0, 0, 0, 0, 0]);
        }
        T::SigBit2 {
            d1,
            sig1,
            bit1,
            d2,
            sig2,
            bit2,
        } => {
            lw.emit(Op::SigBit, [*d1 as u32, *sig1, *bit1 as u32, 0, 0, 0, 0]);
            lw.emit(Op::SigBit, [*d2 as u32, *sig2, *bit2 as u32, 0, 0, 0, 0]);
        }
        T::SigBitNot { db, d, sig, bit } => {
            lw.emit(Op::SigBit, [*db as u32, *sig, *bit as u32, 0, 0, 0, 0]);
            lw.emit(Op::LogNot, [*d as u32, *db as u32, 0, 0, 0, 0, 0]);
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
                [*dr as u32, *sig, *lo as u32, mask_of(*w as u32), 0, 0, 0],
            );
            lw.emit(Op::EqC, [*d as u32, *dr as u32, n32(*k)?, 0, 0, 0, 0]);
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
            lw.emit(Op::SigRange, [*dr as u32, *sig, *lo as u32, n32(*mask)?, 0, 0, 0]);
            lw.emit(Op::And, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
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
            lw.emit(Op::SigRange, [*dr as u32, *sig, *lo as u32, n32(*mask)?, 0, 0, 0]);
            lw.emit(Op::Eq, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
        }
        T::LoadSigLogAnd { dl, sig, d, a, b } => {
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0, 0, 0]);
            lw.emit(Op::LogAnd, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
        }
        T::LoadSigLogOr { dl, sig, d, a, b } => {
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0, 0, 0]);
            lw.emit(Op::LogOr, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
        }
        T::LoadSigAnd { dl, sig, d, a, b } => {
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0, 0, 0]);
            lw.emit(Op::And, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
        }
        T::LoadSigSigRange {
            dl,
            sig,
            d,
            sig2,
            lo,
            mask,
        } => {
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0, 0, 0]);
            lw.emit(Op::SigRange, [*d as u32, *sig2, *lo as u32, n32(*mask)?, 0, 0, 0]);
        }
        T::LoadSigRepl {
            dl,
            sig,
            d,
            w,
            count,
        } => {
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0, 0, 0]);
            repl_into(lw, *d as u32, *dl as u32, *w, *count)?;
        }
        T::LogNotAnd { dn, s, d, a, b } => {
            lw.emit(Op::LogNot, [*dn as u32, *s as u32, 0, 0, 0, 0, 0]);
            lw.emit(Op::And, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
        }
        T::LogNotLogAnd { dn, s, d, a, b } => {
            lw.emit(Op::LogNot, [*dn as u32, *s as u32, 0, 0, 0, 0, 0]);
            lw.emit(Op::LogAnd, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
        }
        T::LogAndStore { d, a, b, sig, mask } => {
            lw.emit(Op::LogAnd, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            lw.emit(Op::Store, [*sig, *d as u32, n32(*mask)?, 0, 0, 0, 0]);
        }
        T::LogOrStore { d, a, b, sig, mask } => {
            lw.emit(Op::LogOr, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            lw.emit(Op::Store, [*sig, *d as u32, n32(*mask)?, 0, 0, 0, 0]);
        }
        T::AndOr {
            d1,
            a1,
            b1,
            d,
            a,
            b,
        } => {
            lw.emit(Op::And, [*d1 as u32, *a1 as u32, *b1 as u32, 0, 0, 0, 0]);
            lw.emit(Op::Or, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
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
            lw.emit(Op::And, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            lw.emit(Op::RangeStore, [*sig, *hi, *lo, *d as u32, mask, 0, 0]);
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
            lw.emit(Op::Or, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            lw.emit(Op::RangeStore, [*sig, *hi, *lo, *d as u32, mask, 0, 0]);
        }
        T::ConstEq { dc, v, d, a, b } => {
            lw.emit(Op::Const, [*dc as u32, n32(*v)?, 0, 0, 0, 0, 0]);
            lw.emit(Op::Eq, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
        }
        T::EqBrFalse { d, a, b, t } => {
            lw.emit(Op::Eq, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]);
            lw.branch(Op::BrFalse, [*d as u32, 0, 0, 0, 0, 0, 0], 1, *t);
        }
        T::EqCBrFalse { d, s, k, t } => {
            lw.emit_eq_const(*d as u32, *s, *k)?;
            lw.branch(Op::BrFalse, [*d as u32, 0, 0, 0, 0, 0, 0], 1, *t);
        }
        T::LoadSigBrNz { dl, sig, t } => {
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0, 0, 0]);
            lw.branch(Op::BrNz, [*dl as u32, 0, 0, 0, 0, 0, 0], 1, *t);
        }
        T::BrFalseLoadSig { s, t, dl, sig } => {
            // The load only happens on the not-taken path, so the branch comes
            // first and the load sits after it.
            lw.branch(Op::BrFalse, [*s as u32, 0, 0, 0, 0, 0, 0], 1, *t);
            lw.emit(Op::LoadSig, [*dl as u32, *sig, 0, 0, 0, 0, 0]);
        }

        // ---- wide (65..=MAX_WIDTH-bit) two-state bank --------------------
        T::WLoadSig { d, sig } => {
            lw.emit(Op::WLoadSig, [*d as u32, *sig, 0, 0, 0, 0, 0]);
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
            lw.emit(Op::WConst, [*d as u32, offset, words, 0, 0, 0, 0]);
        }
        T::WXor { d, a, b } => lw.emit(Op::WXor, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]),
        T::WAnd { d, a, b } => lw.emit(Op::WAnd, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]),
        T::WOr { d, a, b } => lw.emit(Op::WOr, [*d as u32, *a as u32, *b as u32, 0, 0, 0, 0]),
        T::WNot { d, s, w } => {
            lw.track_wide(*w as u32)?;
            lw.emit(Op::WNot, [*d as u32, *s as u32, *w as u32, 0, 0, 0, 0]);
        }
        T::WSel { d, c, a, b } => {
            lw.emit(Op::WSel, [*d as u32, *c as u32, *a as u32, *b as u32, 0, 0, 0]);
        }
        T::WRedOr { d, s } => lw.emit(Op::WRedOr, [*d as u32, *s as u32, 0, 0, 0, 0, 0]),
        T::WRedXor { d, s } => lw.emit(Op::WRedXor, [*d as u32, *s as u32, 0, 0, 0, 0, 0]),
        T::Finish => lw.emit(Op::Finish, [0, 0, 0, 0, 0, 0, 0]),
        T::SExt { r, from, to } => {
            lw.track_wide(*to as u32)?;
            lw.emit(Op::SExt, [*r as u32, *from as u32, *to as u32, 0, 0, 0, 0]);
        }
        T::WRedAnd { d, s, w } => {
            lw.track_wide(*w as u32)?;
            lw.emit(Op::WRedAnd, [*d as u32, *s as u32, *w as u32, 0, 0, 0, 0]);
        }
        T::RangeFromW { d, s, lo, mask } => {
            lw.emit(
                Op::WRangeFromW,
                [*d as u32, *s as u32, *lo as u32, n32(*mask)?, 0, 0, 0],
            );
        }
        T::BitFromW { d, s, bit } => {
            lw.emit(Op::WBitFromW, [*d as u32, *s as u32, *bit as u32, 0, 0, 0, 0]);
        }
        T::WMask { d, w } => {
            lw.track_wide(*w as u32)?;
            lw.emit(Op::WMask, [*d as u32, 0, *w as u32, 0, 0, 0, 0]);
        }
        T::WFromN { r } => lw.emit(Op::WFromN, [*r as u32, 0, 0, 0, 0, 0, 0]),
        T::NFromW { r, mask } => lw.emit(Op::NFromW, [*r as u32, n32(*mask)?, 0, 0, 0, 0, 0]),
        T::WStore { sig, s } => lw.emit(Op::WStore, [*sig, *s as u32, 0, 0, 0, 0, 0]),
        T::WStoreNba { sig, s, w } => {
            lw.nba_writes += 1;
            lw.track_wide(*w)?;
            lw.emit(Op::WStoreNba, [*sig, *s as u32, *w, 0, 0, 0, 0]);
        }
        T::WRangeStore { sig, lo, s, w } => {
            lw.track_wide(*w)?;
            lw.emit(Op::WRangeStore, [*sig, *lo, *s as u32, *w, 0, 0, 0]);
        }
        T::WRangeStoreNba { sig, lo, s, w } => {
            lw.nba_writes += 1;
            lw.track_wide(*w)?;
            lw.emit(Op::WRangeStoreNba, [*sig, *lo, *s as u32, *w, 0, 0, 0]);
        }
        T::WSigRange { d, sig, lo, w } => {
            lw.track_wide(*w as u32)?;
            lw.emit(Op::WSigRange, [*d as u32, *sig, *lo as u32, *w as u32, 0, 0, 0]);
        }
        T::WRepl { d, s, w, count } => {
            let total = *w as u32 * *count as u32;
            lw.track_wide(total)?;
            lw.emit(
                Op::WRepl,
                [*d as u32, *s as u32, *w as u32, *count as u32, 0, 0, 0],
            );
        }
        T::WRange { d, s, lo, w } => {
            lw.track_wide(*w as u32)?;
            lw.emit(Op::WRange, [*d as u32, *s as u32, *lo as u32, *w as u32, 0, 0, 0]);
        }
        T::WAShr { d, s, amt, w } => {
            lw.track_wide(*w)?;
            lw.emit(Op::WAShr, [*d as u32, *s as u32, *amt as u32, *w, 0, 0, 0]);
        }
        T::WShl { d, a, b, w } => {
            lw.track_wide(*w as u32)?;
            lw.emit(Op::WShl, [*d as u32, *a as u32, *b as u32, *w as u32, 0, 0, 0]);
        }
        T::WShr { d, a, b, w } => {
            lw.track_wide(*w as u32)?;
            lw.emit(Op::WShr, [*d as u32, *a as u32, *b as u32, *w as u32, 0, 0, 0]);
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
                    [acc, r as u32, pw as u32, wide as u32, seed, 0, 0],
                );
            }
            if acc != *d as u32 {
                lw.emit(Op::WCopy, [*d as u32, acc, 0, 0, 0, 0, 0]);
            }
        }

        // ---- explicitly unsupported ---------------------------------------
        T::Abort => return Err(Reject::Timing),
        T::Fallback(_) => return Err(Reject::AstFallback),
        T::WaitEdge { .. } | T::WaitDelayRaw { .. } | T::WaitDelayInt { .. } | T::DelayNba(_) => {
            return Err(Reject::Timing);
        }
        T::CovHit(_) => return Err(Reject::Opcode("coverage")),
        // The host two-state executor evaluates qualifier overlap and reports
        // violations. The device batch path intentionally omits these checks:
        // they have no RTL state effect, and the CPU reference remains the
        // semantic oracle for functional mismatches.
        T::QualCheck(_) => {}
        T::QualViolation(_) => return Err(Reject::Opcode("qualifier violation")),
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
        T::BitStoreNbaDyn { .. }
        | T::RangeFillXW { .. }
        | T::RangeFillNbaXW { .. }
        | T::RangeStoreX(_)
        | T::RangeStoreXW(_)
        | T::ConstStoreX { .. }
        | T::ConstStoreNbaX(_)
        | T::SaveSigW { .. } => return Err(Reject::Wide(0)),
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
        lw.emit(Op::Range, [d, src, 0, mask_of(w as u32), 0, 0, 0]);
        return Ok(());
    }
    // `Range` masks the part to `w` bits; each further repetition is one
    // concat of the accumulated value with the part.
    let part = lw.tmp();
    lw.emit(Op::Range, [part, src, 0, mask_of(w as u32), 0, 0, 0]);
    let mut acc = part;
    let mut acc_w = w as u32;
    for _ in 1..count {
        let next = lw.tmp();
        lw.emit(Op::Concat2, [next, acc, acc_w, part, w as u32, 0, 0]);
        acc = next;
        acc_w += w as u32;
    }
    lw.emit(Op::Range, [d, acc, 0, mask_of(acc_w), 0, 0, 0]);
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

    fn width_block(insns: Vec<TsInsn>, widths: &[u32]) -> crate::compiler::bytecode::TwoStateBlock {
        crate::compiler::bytecode::TwoStateBlock {
            insns,
            num_regs: widths.len() as u32,
            gpu_reg_widths: widths.to_vec().into_boxed_slice(),
            ..Default::default()
        }
    }

    #[test]
    fn lowers_64bit_add_to_two_word_bank() {
        let block = width_block(
            vec![TsInsn::Add {
                d: 0,
                a: 1,
                b: 2,
                mask: u64::MAX,
            }],
            &[64, 64, 64],
        );
        let admission = lower_block(&block).expect("64-bit add admitted");
        assert!(
            admission
                .insns
                .iter()
                .any(|i| i.op == Op::WAdd64.code() && i.f[3] == 64)
        );
        assert_eq!(admission.reg_words, 2);
    }

    #[test]
    fn keeps_32bit_add_on_narrow_opcode() {
        let block = width_block(
            vec![TsInsn::Add {
                d: 0,
                a: 1,
                b: 2,
                mask: u32::MAX as u64,
            }],
            &[32, 32, 32],
        );
        let admission = lower_block(&block).expect("32-bit add admitted");
        assert!(admission.insns.iter().any(|i| i.op == Op::Add.code()));
        assert!(!admission.insns.iter().any(|i| i.op == Op::WAdd64.code()));
        assert_eq!(admission.reg_words, 0);
    }

    #[test]
    fn lowers_64bit_dynamic_element_load_to_wide_bank() {
        let op = crate::compiler::bytecode::TsElemOp {
            first: 6618,
            lo: 0,
            hi: 31,
            idx: 1,
            s: 0,
            w: 64,
            mask: 0,
            two_state: false,
            journal: false,
        };
        let block = width_block(vec![TsInsn::ElemLoad(Box::new(op))], &[64, 32]);
        let admission = lower_block(&block).expect("64-bit element load admitted");
        assert!(admission
            .insns
            .iter()
            .any(|i| i.op == Op::WElemLoad.code()
                && i.f[0] == 0
                && i.f[1] == 1
                && i.f[2] == 0
                && i.f[3] == 64));
        assert!(!admission
            .insns
            .iter()
            .any(|i| i.op == Op::ElemLoad.code()));
        assert_eq!(admission.elem_words, vec![6618, 0, 31, 64]);
        assert_eq!(admission.reg_words, 2);
    }

    #[test]
    fn keeps_32bit_dynamic_element_load_on_narrow_descriptor() {
        let op = crate::compiler::bytecode::TsElemOp {
            first: 12,
            lo: 0,
            hi: 3,
            idx: 1,
            s: 0,
            w: 32,
            mask: u32::MAX as u64,
            two_state: true,
            journal: false,
        };
        let block = width_block(vec![TsInsn::ElemLoad(Box::new(op))], &[32, 32]);
        let admission = lower_block(&block).expect("32-bit element load admitted");
        assert!(admission
            .insns
            .iter()
            .any(|i| i.op == Op::ElemLoad.code() && i.f[3] == 32));
        assert!(!admission
            .insns
            .iter()
            .any(|i| i.op == Op::WElemLoad.code()));
        assert_eq!(admission.elem_words, vec![12, 0, 3, u32::MAX]);
        assert_eq!(admission.reg_words, 0);
    }

    #[test]
    fn lowers_wide_const_xor_and_slice_shapes_to_wide_bank() {
        let mask33 = (1u64 << 33) - 1;
        let block = width_block(
            vec![
                TsInsn::XorC {
                    d: 0,
                    s: 1,
                    k: mask33,
                },
                TsInsn::Range {
                    d: 2,
                    s: 3,
                    lo: 0,
                    mask: mask33,
                },
                TsInsn::SigRange {
                    d: 4,
                    sig: 5,
                    lo: 79,
                    mask: mask33,
                },
                TsInsn::SigRangeW {
                    d: 6,
                    sig: 7,
                    lo: 79,
                    w: 33,
                    mask: mask33,
                },
            ],
            &[33, 33, 33, 33, 33, 33, 33, 33],
        );
        let admission = lower_block(&block).expect("33-bit slice/xor admitted");
        let ops: Vec<u32> = admission.insns.iter().map(|i| i.op).collect();
        assert!(ops.contains(&Op::WConst.code()), "{ops:?}");
        assert!(ops.contains(&Op::WXor.code()), "{ops:?}");
        assert!(ops.contains(&Op::WMask.code()), "{ops:?}");
        assert_eq!(
            admission
                .insns
                .iter()
                .filter(|i| i.op == Op::WRange.code())
                .count(),
            1,
            "{ops:?}"
        );
        assert_eq!(
            admission
                .insns
                .iter()
                .filter(|i| i.op == Op::WSigRange.code())
                .count(),
            2,
            "{ops:?}"
        );
        assert!(
            admission
                .insns
                .iter()
                .any(|i| i.op == Op::WRange.code() && i.f[3] == 33)
        );
        assert!(
            admission
                .insns
                .iter()
                .filter(|i| i.op == Op::WSigRange.code())
                .all(|i| i.f[3] == 33)
        );
        assert_eq!(admission.reg_words, 2);
    }

    #[test]
    fn lowers_wide_const_equality_through_two_word_compare() {
        let block = width_block(
            vec![TsInsn::EqC {
                d: 0,
                s: 1,
                k: 1u64 << 32,
            }],
            &[1, 64],
        );
        let admission = lower_block(&block).expect("wide equality admitted");
        let cmp = admission
            .insns
            .iter()
            .find(|i| i.op == Op::WCmp64.code())
            .expect("WCmp64 emitted");
        assert_eq!(cmp.f[0], 0);
        assert_eq!(cmp.f[1], 1);
        assert_eq!(cmp.f[3], 0);
        assert_eq!(cmp.f[4], u32::MAX);
        assert!(
            admission
                .insns
                .iter()
                .any(|i| i.op == Op::WConst.code() && i.f[2] == 2)
        );
        assert_eq!(admission.reg_words, 2);
    }

    #[test]
    fn keeps_narrow_slice_and_const_xor_on_device_opcodes() {
        let block = width_block(
            vec![
                TsInsn::XorC {
                    d: 0,
                    s: 1,
                    k: 0x5555_5555,
                },
                TsInsn::Range {
                    d: 2,
                    s: 3,
                    lo: 0,
                    mask: 0x5555_5555,
                },
                TsInsn::SigRange {
                    d: 4,
                    sig: 5,
                    lo: 0,
                    mask: 0x5555_5555,
                },
            ],
            &[32; 6],
        );
        let admission = lower_block(&block).expect("narrow slice admitted");
        let ops: Vec<u32> = admission.insns.iter().map(|i| i.op).collect();
        assert!(ops.contains(&Op::XorC.code()), "{ops:?}");
        assert!(ops.contains(&Op::Range.code()), "{ops:?}");
        assert!(ops.contains(&Op::SigRange.code()), "{ops:?}");
        assert!(!ops.contains(&Op::WXor.code()), "{ops:?}");
        assert!(!ops.contains(&Op::WRange.code()), "{ops:?}");
        assert!(!ops.contains(&Op::WSigRange.code()), "{ops:?}");
        assert_eq!(admission.reg_words, 0);
    }

    #[test]
    fn lowers_signed_64bit_compare_with_relation_and_sign_counts() {
        let block = width_block(
            vec![TsInsn::CmpS {
                d: 0,
                a: 1,
                b: 2,
                kind: 0,
                sa: 0,
                sb: 0,
            }],
            &[1, 32, 64],
        );
        let admission = lower_block(&block).expect("signed compare admitted");
        let cmp = admission
            .insns
            .iter()
            .find(|i| i.op == Op::WCmp64.code())
            .expect("WCmp64 emitted");
        assert_eq!(cmp.f[3], 2);
        assert_eq!(cmp.f[4], 0);
        assert!(
            admission
                .insns
                .iter()
                .any(|i| i.op == Op::WFromN.code() && i.f[1] == 32)
        );
    }
}
