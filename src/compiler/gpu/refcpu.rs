//! Rust oracle for the GPU program: a scalar per-lane interpreter that must
//! match both WGSL kernels word-for-word. The shaders port every arm here; any
//! semantic change must be mirrored in `shader.wgsl` and `shader_mem.wgsl`.

use super::commands::{CheckFailure, Command};
use super::ir::{
    ELEM_PACKED_FLAG, EVENT_RESET_EDGE_SHIFT, EVENT_RESET_SIG_MASK, MEM_MAX_SEGS, Op,
    PACKED_SEG_SHIFT, PACKED_SLOT_MASK, Program, RESET_EDGE_ANY, RESET_EDGE_NEGEDGE,
    RESET_EDGE_POSEDGE, words_for,
};

pub const ST_OK: u32 = 0;
pub const ST_FAULT: u32 = 1;
pub const ST_SETTLE: u32 = 2;
pub const ST_NBA_OVERFLOW: u32 = 3;
pub const ST_DIVERGED: u32 = 4;
/// `$finish`/`$stop` executed: the lane stops at the current cycle.
pub const ST_FINISH: u32 = 5;
/// A lane dirtied more packed-RAM pages than its sparse page quota.
pub const ST_RAM_OVERFLOW: u32 = 6;

/// One lane's outcome, matching the kernel's `lane_info` record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub status: u32,
    pub fault_pc: u32,
    pub cycles: u32,
}

#[derive(Clone, Debug, Default)]
pub struct RefRun {
    pub signals: Vec<u32>,
    pub mem: Vec<u32>,
    pub outcome: Option<Outcome>,
    pub check_failures: Vec<CheckFailure>,
    /// Parallel X/Z unknown-mask mirror of [`RefRun::signals`]. `None` on the
    /// two-state path; the mask plane is populated only for four-state programs.
    pub signals_xz: Option<Vec<u32>>,
    /// Parallel X/Z unknown-mask mirror of [`RefRun::mem`]. `None` two-state.
    pub mem_xz: Option<Vec<u32>>,
}

fn mask_of(w: u32) -> u32 {
    if w >= 32 { u32::MAX } else { (1u32 << w) - 1 }
}

/// Live mask of `word` within a `w`-bit value (little-endian `u32` words).
fn top_word_mask(w: u32, word: u32) -> u32 {
    // Words past the value's width mask to zero: reg_words is the lane-wide
    // maximum register width, and a narrower value's stale upper words must
    // not satisfy an all-ones reduction or survive a top mask.
    let bits = w.saturating_sub(word * 32);
    if bits >= 32 {
        u32::MAX
    } else {
        mask_of(bits)
    }
}

/// Sign-extend the high word of a `w`-bit value. `shift` is `64 - w` for a
/// native 33..=64-bit wide source and zero for a narrow source already extended
/// by `WFromN`.
fn signed_wide_high(hi: u32, shift: u32) -> u32 {
    if shift == 0 {
        return hi;
    }
    let valid = (1u32 << (32 - shift)) - 1;
    let sign_bit = 1u32 << (31 - shift);
    if hi & sign_bit != 0 {
        hi | !valid
    } else {
        hi & valid
    }
}

/// Read the 32-bit chunk starting at bit `bit` from a little-endian word image.
fn wget32(img: &[u32], bit: u32) -> u32 {
    let wi = (bit / 32) as usize;
    let bi = bit % 32;
    let lo = img.get(wi).copied().unwrap_or(0) >> bi;
    let hi = if bi == 0 {
        0
    } else {
        img.get(wi + 1).copied().unwrap_or(0) << (32 - bi)
    };
    lo | hi
}

/// Write the low `live` bits of `val` at bit `bit` in the little-endian image,
/// preserving the bits outside the live range.
fn wput32(img: &mut [u32], bit: u32, val: u32, live: u32) {
    let wi = (bit / 32) as usize;
    let bi = bit % 32;
    let vmask = mask_of(live);
    let val = val & vmask;
    if bi == 0 {
        if wi < img.len() {
            img[wi] = (img[wi] & !vmask) | val;
        }
    } else {
        let rem = 32 - bi;
        if wi < img.len() {
            img[wi] = (img[wi] & !(vmask << bi)) | (val << bi);
        }
        if wi + 1 < img.len() {
            img[wi + 1] = (img[wi + 1] & !(vmask >> rem)) | (val >> rem);
        }
    }
}

// ---- Four-state (X/Z) Kleene rules, mirrored from `simulator/ts_x.rs` -------
//
// The backend narrow bank holds one `u32` per register word; the helpers below
// are the 32-bit-domain counterpart of the `u64` rules in `ts_x.rs`. Each pair
// is `(value plane, unknown-mask plane)`: mask bit `i` is 1 when value bit `i`
// is X or Z.

fn t3(v: u32, x: u32) -> Option<bool> {
    if v & !x != 0 {
        Some(true)
    } else if x != 0 {
        None
    } else {
        Some(false)
    }
}

fn log_not_p(v: u32, x: u32) -> (u32, u32) {
    match t3(v, x) {
        Some(true) => (0, 0),
        Some(false) => (1, 0),
        None => (0, 1),
    }
}

fn log_and_p(av: u32, ax: u32, bv: u32, bx: u32) -> (u32, u32) {
    match (t3(av, ax), t3(bv, bx)) {
        (Some(false), _) | (_, Some(false)) => (0, 0),
        (Some(true), Some(true)) => (1, 0),
        _ => (0, 1),
    }
}

fn log_or_p(av: u32, ax: u32, bv: u32, bx: u32) -> (u32, u32) {
    match (t3(av, ax), t3(bv, bx)) {
        (Some(true), _) | (_, Some(true)) => (1, 0),
        (Some(false), Some(false)) => (0, 0),
        _ => (0, 1),
    }
}

fn and_p(av: u32, ax: u32, bv: u32, bx: u32) -> (u32, u32) {
    let any = ax | bx;
    (av & bv & !any, any & !((!av & !ax) | (!bv & !bx)))
}

fn or_p(av: u32, ax: u32, bv: u32, bx: u32) -> (u32, u32) {
    let known1 = (av & !ax) | (bv & !bx);
    (known1, (ax | bx) & !known1)
}

fn xor_p(av: u32, ax: u32, bv: u32, bx: u32) -> (u32, u32) {
    let rx = ax | bx;
    ((av ^ bv) & !rx, rx)
}

fn eq_p(av: u32, ax: u32, bv: u32, bx: u32) -> (u32, u32) {
    if ax | bx == 0 {
        ((av == bv) as u32, 0)
    } else if (av ^ bv) & !ax & !bx != 0 {
        (0, 0)
    } else {
        (0, 1)
    }
}

fn ne_p(av: u32, ax: u32, bv: u32, bx: u32) -> (u32, u32) {
    let (v, x) = eq_p(av, ax, bv, bx);
    if x != 0 { (0, 1) } else { (v ^ 1, 0) }
}

/// Select on a possibly-unknown condition: bits where both arms agree and are
/// known keep their value; everything else in `mask` becomes unknown.
fn merge_p(av: u32, ax: u32, bv: u32, bx: u32, mask: u32) -> (u32, u32) {
    let agree = !ax & !bx & !(av ^ bv);
    (av & agree, !agree & mask)
}

/// Resolved element destination/source: either an ordinary signal-table id
/// or a packed RAM segment plus lane-image slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ElemRef {
    packed: bool,
    seg: u32,
    slot: u32,
    sig: u32,
}

struct Lane<'a> {
    p: &'a Program,
    /// Per-lane signal image, lane-major words: `sig_word(sig, word)`.
    sigs: Vec<u32>,
    /// Per-lane packed RAM image, segment-major words.
    mem: Vec<u32>,
    /// Narrow register bank.
    regs: Vec<u32>,
    /// Wide register bank image: `wreg_word(r, word)`, empty when narrow-only.
    wregs: Vec<u32>,
    /// NBA queue entries; flat, `Program::nba_entry_words` words per entry.
    nba: Vec<u32>,
    /// Parallel X/Z unknown-mask mirrors; empty on the two-state path.
    sigs_xz: Vec<u32>,
    regs_xz: Vec<u32>,
    /// Parallel X/Z mirror of [`Lane::wregs`], one mask word per wide value word.
    wregs_xz: Vec<u32>,
    mem_xz: Vec<u32>,
    nba_xz: Vec<u32>,
    changed: bool,
    overflow: bool,
    /// Sparse packed-RAM paging mirror: one byte per logical page, the number
    /// of pool pages allocated so far, and the sticky quota-overflow flag.
    ram_seen: Vec<u8>,
    ram_count: u32,
    ram_overflow: bool,
    fault_pc: u32,
    settle_watch: Vec<u32>,
    /// Wavefront pruning state (empty vectors when pruning is off): signals
    /// whose plane value changed since their readers last ran, the incoming
    /// set each executing block contributes, and the blocks already executed
    /// in the current settle.
    dirty: Vec<u32>,
    /// Chronological deduplicated list of plane words whose `dirty` bit was
    /// set since the last settle (word -> readers event queue).
    dirty_list: Vec<u32>,
    prune: bool,
    /// Any net plane change since the current wavefront round started.
    round_changed: bool,
    /// Cumulative NBA entries / value+mask words committed (diagnostics).
    dbg_nba_entries: u64,
    dbg_nba_words: u64,
    dbg_block_runs: u64,
    dbg_insns: u64,
    dbg_exec: u64,
    dbg_ops: Vec<u64>,
}

impl<'a> Lane<'a> {
    fn sig_idx(&self, sig: u32, word: u32) -> usize {
        self.p.signals[sig as usize].offset as usize + word as usize
    }

    /// Read the 32-bit chunk starting at signal bit `bit`; bit 0 of the
    /// returned word corresponds to source bit `bit`.
    fn sig_get(&self, sig: u32, bit: u32) -> u32 {
        let meta = &self.p.signals[sig as usize];
        let wi = bit / 32;
        let bi = bit % 32;
        let base = self.sig_idx(sig, 0);
        let lo = self.sigs[base + wi as usize] >> bi;
        let hi = if bi == 0 || wi + 1 >= meta.words {
            0
        } else {
            self.sigs[base + wi as usize + 1] << (32 - bi)
        };
        lo | hi
    }

    /// Parallel X/Z mirror of [`Self::sig_get`].
    fn sig_get_x(&self, sig: u32, bit: u32) -> u32 {
        let meta = &self.p.signals[sig as usize];
        let wi = bit / 32;
        let bi = bit % 32;
        let base = self.sig_idx(sig, 0);
        let lo = self.sigs_xz[base + wi as usize] >> bi;
        let hi = if bi == 0 || wi + 1 >= meta.words {
            0
        } else {
            self.sigs_xz[base + wi as usize + 1] << (32 - bi)
        };
        lo | hi
    }

    fn wreg_idx(&self, reg: u32, word: u32) -> usize {
        (reg * self.p.reg_words + word) as usize
    }

    fn wreg_get(&self, reg: u32, word: u32) -> u32 {
        self.wregs[self.wreg_idx(reg, word)]
    }

    fn wreg_set(&mut self, reg: u32, word: u32, v: u32) {
        let idx = self.wreg_idx(reg, word);
        self.wregs[idx] = v;
    }

    fn rxz(&self, reg: u32) -> u32 {
        self.regs_xz[reg as usize]
    }

    fn set_rxz(&mut self, reg: u32, x: u32) {
        self.regs_xz[reg as usize] = x;
    }

    fn wxz(&self, reg: u32, word: u32) -> u32 {
        if !self.p.four_state {
            return 0;
        }
        self.wregs_xz[self.wreg_idx(reg, word)]
    }

    fn set_wxz(&mut self, reg: u32, word: u32, x: u32) {
        if !self.p.four_state {
            return;
        }
        let idx = self.wreg_idx(reg, word);
        self.wregs_xz[idx] = x;
    }

    fn poison_binary(&mut self, d: u32, a: u32, b: u32, mask: u32) {
        if !self.p.four_state {
            return;
        }
        if self.rxz(a) | self.rxz(b) != 0 {
            self.regs[d as usize] = 0;
            self.set_rxz(d, mask);
        } else {
            self.set_rxz(d, 0);
        }
    }

    fn nba_mask_base(&self) -> usize {
        let value_words = if self.p.reg_words == 0 {
            1
        } else {
            self.p.reg_words as usize
        };
        1 + value_words
    }

    /// Copy the whole wide register image of `src` into `dst`, mask plane included.
    fn wcopy(&mut self, dst: u32, src: u32) {
        let rw = self.p.reg_words;
        for word in 0..rw {
            let v = self.wreg_get(src, word);
            self.wreg_set(dst, word, v);
            self.set_wxz(dst, word, self.wxz(src, word));
        }
    }

    /// Mask `wreg[r]` to its `w`-bit width: top word masked, higher words zero.
    /// The value and mask planes are clipped together.
    fn wmask_top(&mut self, reg: u32, w: u32) {
        let rw = self.p.reg_words;
        for word in 0..rw {
            let idx = self.wreg_idx(reg, word);
            let live = top_word_mask(w, word);
            self.wregs[idx] &= live;
            self.wregs_xz[idx] &= live;
        }
    }

    /// Left-shift the wide register's mask plane by `bits`, mirroring
    /// [`Self::wshl_wide`] on the value plane.
    fn wshl_wide_x(&mut self, reg: u32, bits: u32) {
        if bits == 0 || !self.p.four_state {
            return;
        }
        let rw = self.p.reg_words;
        let wi = (bits / 32) as usize;
        let bi = bits % 32;
        let old: Vec<u32> = (0..rw).map(|w| self.wxz(reg, w)).collect();
        for i in 0..rw as usize {
            let mut v = 0u32;
            if i >= wi {
                let src = old[i - wi];
                if bi == 0 {
                    v = src;
                } else {
                    v = src << bi;
                    if i > wi {
                        v |= old[i - wi - 1] >> (32 - bi);
                    }
                }
            }
            self.set_wxz(reg, i as u32, v);
        }
    }

    /// Logical right-shift of the wide register's mask plane, mirroring
    /// [`Self::wshr_wide`] on the value plane.
    fn wshr_wide_x(&mut self, reg: u32, bits: u32) {
        if bits == 0 || !self.p.four_state {
            return;
        }
        let rw = self.p.reg_words;
        let wi = (bits / 32) as usize;
        let bi = bits % 32;
        let old: Vec<u32> = (0..rw).map(|w| self.wxz(reg, w)).collect();
        for i in 0..rw as usize {
            let src = i + wi;
            let mut v = 0u32;
            if src < rw as usize {
                v = old[src] >> bi;
                if bi != 0 && src + 1 < rw as usize {
                    v |= old[src + 1] << (32 - bi);
                }
            }
            self.set_wxz(reg, i as u32, v);
        }
    }

    /// Shift the wide register `reg` left by `bits`, word-wise little-endian.
    fn wshl_wide(&mut self, reg: u32, bits: u32) {
        if bits == 0 {
            return;
        }
        let rw = self.p.reg_words;
        let wi = (bits / 32) as usize;
        let bi = bits % 32;
        let old: Vec<u32> = (0..rw).map(|w| self.wreg_get(reg, w)).collect();
        for i in 0..rw as usize {
            let mut v = 0u32;
            if i >= wi {
                let src = old[i - wi];
                if bi == 0 {
                    v = src;
                } else {
                    v = src << bi;
                    if i > wi {
                        v |= old[i - wi - 1] >> (32 - bi);
                    }
                }
            }
            self.wreg_set(reg, i as u32, v);
        }
    }

    /// Logical right shift of wide register `reg` by `bits`, word-wise
    /// little-endian; bits shifted past the top word are dropped.
    fn wshr_wide(&mut self, reg: u32, bits: u32) {
        if bits == 0 {
            return;
        }
        let rw = self.p.reg_words;
        let wi = (bits / 32) as usize;
        let bi = bits % 32;
        let old: Vec<u32> = (0..rw).map(|w| self.wreg_get(reg, w)).collect();
        for i in 0..rw as usize {
            let src = i + wi;
            let mut v = 0u32;
            if src < rw as usize {
                v = old[src] >> bi;
                if bi != 0 && src + 1 < rw as usize {
                    v |= old[src + 1] << (32 - bi);
                }
            }
            self.wreg_set(reg, i as u32, v);
        }
    }

    fn nba_entries(&self) -> usize {
        let stride = self.nba_ref_entry_words();
        self.nba.len() / stride
    }

    /// Words per NBA entry in the reference model's own queue layout. The
    /// reference keeps its original `reg_words`-derived padding; the device
    /// layout is an independent implementation detail.
    fn nba_ref_entry_words(&self) -> usize {
        if self.p.reg_words == 0 {
            3
        } else {
            1 + 2 * self.p.reg_words as usize
        }
    }

    fn nba_slot(&self, sig: u32) -> Option<usize> {
        let stride = self.nba_ref_entry_words();
        self.nba.chunks(stride).position(|entry| entry[0] == sig)
    }

    fn seg_words(&self, seg: u32) -> u32 {
        words_for(self.p.mem_segs[seg as usize].width)
    }

    fn mem_cell_packed(&self, seg: u32, slot: u32) -> usize {
        self.p.mem_segs[seg as usize].base as usize + slot as usize * self.seg_words(seg) as usize
    }

    fn mem_cell(&self, r: &ElemRef) -> usize {
        self.mem_cell_packed(r.seg, r.slot)
    }

    /// Resolve an element descriptor to its signal or RAM cell; `None` when the
    /// runtime index is outside `[lo, hi]` (silent drop for stores, fault for
    /// loads).
    fn elem_ref(&self, off: u32, idx: i64) -> Option<ElemRef> {
        let w = &self.p.elem_words;
        let first = *w.get(off as usize)?;
        let lo = *w.get(off as usize + 1)? as i64;
        let hi = *w.get(off as usize + 2)? as i64;
        if idx < lo || idx > hi {
            return None;
        }
        let slot = (idx - lo) as u32;
        if first & ELEM_PACKED_FLAG == 0 {
            return Some(ElemRef {
                packed: false,
                seg: 0,
                slot,
                sig: first + slot,
            });
        }
        let seg = first & !ELEM_PACKED_FLAG;
        let meta = self.p.mem_segs.get(seg as usize)?;
        if slot >= meta.count {
            return None;
        }
        Some(ElemRef {
            packed: true,
            seg,
            slot,
            sig: 0,
        })
    }

    fn elem_read(&self, r: &ElemRef) -> u32 {
        if r.packed {
            self.mem[self.mem_cell(r)]
        } else {
            self.sigs[self.sig_idx(r.sig, 0)]
        }
    }

    fn elem_read_xz(&self, r: &ElemRef) -> u32 {
        if !self.p.four_state {
            return 0;
        }
        if r.packed {
            self.mem_xz[self.mem_cell(r)]
        } else {
            self.sigs_xz[self.sig_idx(r.sig, 0)]
        }
    }

    fn elem_write_xz(&mut self, r: &ElemRef, xval: u32, mask: u32) {
        if !self.p.four_state {
            return;
        }
        if r.packed {
            let idx = self.mem_cell(r);
            let live = self.mem_xz[idx];
            let merged = (live & !mask) | (xval & mask);
            if merged != live {
                self.ram_touch(idx);
                self.mem_xz[idx] = merged;
            }
        } else {
            self.store_sig_xz(r.sig, xval, mask);
        }
    }

    /// Account a packed-RAM write to logical word `idx` against the lane's
    /// page quota; once a fresh page would exceed it the lane faults.
    fn ram_touch(&mut self, idx: usize) -> bool {
        let page = idx >> super::ir::RAM_PAGE_SHIFT as usize;
        if page >= self.ram_seen.len() || self.ram_seen[page] != 0 {
            return true;
        }
        if self.ram_count >= self.p.ram_quota() {
            self.ram_overflow = true;
            return false;
        }
        self.ram_seen[page] = 1;
        self.ram_count += 1;
        true
    }

    fn elem_write(&mut self, r: &ElemRef, val: u32, mask: u32) {
        if r.packed {
            let idx = self.mem_cell(r);
            let nv = val & mask;
            if self.mem[idx] != nv {
                self.ram_touch(idx);
                self.mem[idx] = nv;
                self.changed = true;
            }
        } else {
            self.store_sig(r.sig, val, mask);
        }
    }

    fn packed_target(seg: u32, slot: u32) -> u32 {
        ELEM_PACKED_FLAG
            | ((seg & (MEM_MAX_SEGS - 1)) << PACKED_SEG_SHIFT)
            | (slot & PACKED_SLOT_MASK)
    }

    fn run_block(&mut self, bi: u32) -> u32 {
        self.dbg_block_runs += 1;
        self.dbg_insns += self.p.blocks[bi as usize].len as u64;
        if std::env::var_os("XEZIM_REF_DIAG").is_some() {
            eprintln!("[ref-diag] run_block bi={bi}");
        }
        let b = &self.p.blocks[bi as usize];
        let four = self.p.four_state;
        let mut pc = 0u32;
        let mut steps = 0u32;
        loop {
            if pc >= b.len {
                return ST_OK;
            }
            steps += 1;
            if steps > 1_048_576 {
                self.fault_pc = pc;
                if std::env::var_os("XEZIM_REF_DIAG").is_some() {
                    let insn = &self.p.insns[(b.start + pc) as usize];
                    eprintln!(
                        "[ref-diag] fault bi={bi} pc={pc} op={:?} f={:?}",
                        Op::from_code(insn.op),
                        insn.f
                    );
                }
                return ST_DIVERGED;
            }
            self.dbg_exec += 1;
            let insn = self.p.insns[(b.start + pc) as usize];
            if (insn.op as usize) < self.dbg_ops.len() {
                self.dbg_ops[insn.op as usize] += 1;
            }
            let f = insn.f;
            if std::env::var_os("XEZIM_REF_TRACE").is_some() {
                eprintln!("[ref-trace] bi={bi} pc={pc} op={:?} f={f:?}", Op::from_code(insn.op));
            }
            let mut next = pc + 1;
            match Op::from_code(insn.op) {
                Some(Op::Halt) => return ST_OK,
                Some(Op::Finish) => return ST_FINISH,
                // ---- Compile-time fused pairs (peephole::optimize) ----
                Some(Op::Const2) => {
                    self.regs[f[0] as usize] = f[1];
                    self.regs[f[2] as usize] = f[3];
                    if four {
                        self.set_rxz(f[0], 0);
                        self.set_rxz(f[2], 0);
                    }
                }
                Some(Op::ConstLoadSig) => {
                    self.regs[f[0] as usize] = f[1];
                    if four {
                        self.set_rxz(f[0], 0);
                    }
                    let idx = self.sig_idx(f[3], 0);
                    self.regs[f[2] as usize] = self.sigs[idx];
                    if four {
                        self.set_rxz(f[2], self.sigs_xz[idx]);
                    }
                }
                Some(Op::ConstStore) => {
                    self.regs[f[0] as usize] = f[1];
                    if four {
                        self.set_rxz(f[0], 0);
                    }
                    self.store_sig(f[2], f[1], f[3]);
                    if four {
                        self.store_sig_xz(f[2], 0, f[3]);
                    }
                }
                Some(Op::ConstStoreJmp) => {
                    self.regs[f[0] as usize] = f[1];
                    if four {
                        self.set_rxz(f[0], 0);
                    }
                    self.store_sig(f[2], f[1], f[3]);
                    if four {
                        self.store_sig_xz(f[2], 0, f[3]);
                    }
                    next = f[4];
                }
                Some(Op::SigStore) => {
                    let idx = self.sig_idx(f[1], 0);
                    let v = self.sigs[idx];
                    self.regs[f[0] as usize] = v;
                    if four {
                        self.set_rxz(f[0], self.sigs_xz[idx]);
                    }
                    self.store_sig(f[2], v, f[3]);
                    if four {
                        self.store_sig_xz(f[2], self.sigs_xz[idx], f[3]);
                    }
                }
                Some(Op::LoadSigBrNz) => {
                    let idx = self.sig_idx(f[1], 0);
                    let v = self.sigs[idx];
                    self.regs[f[0] as usize] = v;
                    if four {
                        self.set_rxz(f[0], self.sigs_xz[idx]);
                    }
                    if v != 0 {
                        next = f[2];
                    }
                }
                Some(Op::Concat3) => {
                    let hi = self.regs[f[1] as usize] & mask_of(f[2]);
                    let mid = self.regs[f[3] as usize] & mask_of(f[4]);
                    let lo = self.regs[f[5] as usize] & mask_of(f[6]);
                    self.regs[f[0] as usize] = ((hi << (f[4] + f[6])) | (mid << f[6])) | lo;
                    if four {
                        let hx = self.rxz(f[1]) & mask_of(f[2]);
                        let mx = self.rxz(f[3]) & mask_of(f[4]);
                        let lx = self.rxz(f[5]) & mask_of(f[6]);
                        let dx = (((hx << (f[4] + f[6])) | (mx << f[6])) | lx)
                            & mask_of(f[2] + f[4] + f[6]);
                        self.set_rxz(f[0], dx);
                    }
                }
                Some(Op::LoadSig2) => {
                    let idx1 = self.sig_idx(f[1], 0);
                    self.regs[f[0] as usize] = self.sigs[idx1];
                    let idx2 = self.sig_idx(f[3], 0);
                    self.regs[f[2] as usize] = self.sigs[idx2];
                    if four {
                        self.set_rxz(f[0], self.sigs_xz[idx1]);
                        self.set_rxz(f[2], self.sigs_xz[idx2]);
                    }
                }
                Some(Op::Const) => {
                    self.regs[f[0] as usize] = f[1];
                    if four {
                        self.set_rxz(f[0], 0);
                    }
                }
                Some(Op::LoadSig) => {
                    let v = self.sigs[self.sig_idx(f[1], 0)];
                    self.regs[f[0] as usize] = v;
                    if four {
                        self.set_rxz(f[0], self.sigs_xz[self.sig_idx(f[1], 0)]);
                    }
                }
                Some(Op::SigBit) => {
                    let base = self.sig_idx(f[1], 0);
                    self.regs[f[0] as usize] = (self.sigs[base] >> f[2]) & 1;
                    if four {
                        self.set_rxz(f[0], (self.sigs_xz[base] >> f[2]) & 1);
                    }
                }
                Some(Op::SigRange) => {
                    let base = self.sig_idx(f[1], 0);
                    self.regs[f[0] as usize] = (self.sigs[base] >> f[2]) & f[3];
                    if four {
                        self.set_rxz(f[0], (self.sigs_xz[base] >> f[2]) & f[3]);
                    }
                }
                Some(Op::SigBitWide) => {
                    self.regs[f[0] as usize] = self.sig_get(f[1], f[2]) & 1;
                    if four {
                        self.set_rxz(f[0], self.sig_get_x(f[1], f[2]) & 1);
                    }
                }
                Some(Op::SigRangeWide) => {
                    self.regs[f[0] as usize] = self.sig_get(f[1], f[2]) & f[3];
                    if four {
                        self.set_rxz(f[0], self.sig_get_x(f[1], f[2]) & f[3]);
                    }
                }
                Some(Op::Bit) => {
                    self.regs[f[0] as usize] = (self.regs[f[1] as usize] >> f[2]) & 1;
                    if four {
                        self.set_rxz(f[0], (self.rxz(f[1]) >> f[2]) & 1);
                    }
                }
                Some(Op::Range) => {
                    self.regs[f[0] as usize] = (self.regs[f[1] as usize] >> f[2]) & f[3];
                    if four {
                        self.set_rxz(f[0], (self.rxz(f[1]) >> f[2]) & f[3]);
                    }
                }
                Some(Op::Xor) => {
                    let a = self.regs[f[1] as usize];
                    let b = self.regs[f[2] as usize];
                    self.regs[f[0] as usize] = a ^ b;
                    if four {
                        let (v, x) = xor_p(a, self.rxz(f[1]), b, self.rxz(f[2]));
                        self.regs[f[0] as usize] = v;
                        self.set_rxz(f[0], x);
                    }
                }
                Some(Op::And) => {
                    let a = self.regs[f[1] as usize];
                    let b = self.regs[f[2] as usize];
                    self.regs[f[0] as usize] = a & b;
                    if four {
                        let (v, x) = and_p(a, self.rxz(f[1]), b, self.rxz(f[2]));
                        self.regs[f[0] as usize] = v;
                        self.set_rxz(f[0], x);
                    }
                }
                Some(Op::Or) => {
                    let a = self.regs[f[1] as usize];
                    let b = self.regs[f[2] as usize];
                    self.regs[f[0] as usize] = a | b;
                    if four {
                        let (v, x) = or_p(a, self.rxz(f[1]), b, self.rxz(f[2]));
                        self.regs[f[0] as usize] = v;
                        self.set_rxz(f[0], x);
                    }
                }
                Some(Op::Not) => {
                    let s = self.regs[f[1] as usize];
                    self.regs[f[0] as usize] = !s & f[2];
                    if four {
                        self.set_rxz(f[0], self.rxz(f[1]) & f[2]);
                    }
                }
                Some(Op::XorC) => self.regs[f[0] as usize] = self.regs[f[1] as usize] ^ f[2],
                Some(Op::EqC) => {
                    self.regs[f[0] as usize] = u32::from(self.regs[f[1] as usize] == f[2])
                }
                Some(Op::Add) => {
                    let a = self.regs[f[1] as usize];
                    let b = self.regs[f[2] as usize];
                    self.regs[f[0] as usize] = a.wrapping_add(b) & f[3];
                    if four {
                        if self.rxz(f[1]) | self.rxz(f[2]) != 0 {
                            self.regs[f[0] as usize] = 0;
                            self.set_rxz(f[0], f[3]);
                        } else {
                            self.set_rxz(f[0], 0);
                        }
                    }
                }
                Some(Op::Sub) => {
                    let a = self.regs[f[1] as usize];
                    let b = self.regs[f[2] as usize];
                    self.regs[f[0] as usize] = a.wrapping_sub(b) & f[3];
                    if four {
                        if self.rxz(f[1]) | self.rxz(f[2]) != 0 {
                            self.regs[f[0] as usize] = 0;
                            self.set_rxz(f[0], f[3]);
                        } else {
                            self.set_rxz(f[0], 0);
                        }
                    }
                }
                Some(Op::Mul) => {
                    let a = self.regs[f[1] as usize];
                    let b = self.regs[f[2] as usize];
                    self.regs[f[0] as usize] = a.wrapping_mul(b) & f[3];
                    if four {
                        if self.rxz(f[1]) | self.rxz(f[2]) != 0 {
                            self.regs[f[0] as usize] = 0;
                            self.set_rxz(f[0], f[3]);
                        } else {
                            self.set_rxz(f[0], 0);
                        }
                    }
                }
                Some(Op::Mod) | Some(Op::Div) => {
                    let rhs = self.regs[f[2] as usize];
                    if rhs == 0 {
                        self.fault_pc = pc;
                if std::env::var_os("XEZIM_REF_DIAG").is_some() {
                    let insn = &self.p.insns[(b.start + pc) as usize];
                    eprintln!(
                        "[ref-diag] fault bi={bi} pc={pc} op={:?} f={:?}",
                        Op::from_code(insn.op),
                        insn.f
                    );
                }
                        return ST_FAULT;
                    }
                    let lhs = self.regs[f[1] as usize];
                    let v = if matches!(Op::from_code(insn.op), Some(Op::Mod)) {
                        lhs % rhs
                    } else {
                        lhs / rhs
                    };
                    self.regs[f[0] as usize] = v & f[3];
                }
                Some(Op::DivS) => {
                    let rem = f[3] & 1 != 0;
                    let sa = (f[3] >> 1) & 0x3f;
                    let sb = (f[3] >> 10) & 0x3f;
                    let xr = self.regs[f[1] as usize];
                    let yr = self.regs[f[2] as usize];
                    let x = ((xr << sa) as i32) >> sa;
                    let y = ((yr << sb) as i32) >> sb;
                    if y == 0 {
                        self.fault_pc = pc;
                if std::env::var_os("XEZIM_REF_DIAG").is_some() {
                    let insn = &self.p.insns[(b.start + pc) as usize];
                    eprintln!(
                        "[ref-diag] fault bi={bi} pc={pc} op={:?} f={:?}",
                        Op::from_code(insn.op),
                        insn.f
                    );
                }
                        return ST_FAULT;
                    }
                    // Divide magnitudes in u32: the CPU oracle works in i64, so
                    // `INT_MIN / -1` must not go through i32 division, which
                    // overflows there.
                    let sx = x < 0;
                    let sy = y < 0;
                    let xu = x as u32;
                    let yu = y as u32;
                    let ax = if sx { 0u32.wrapping_sub(xu) } else { xu };
                    let ay = if sy { 0u32.wrapping_sub(yu) } else { yu };
                    let uq = ax / ay;
                    let ur = ax % ay;
                    let v = if rem {
                        if sx { 0u32.wrapping_sub(ur) } else { ur }
                    } else if sx != sy {
                        0u32.wrapping_sub(uq)
                    } else {
                        uq
                    };
                    self.regs[f[0] as usize] = v & f[4];
                }
                Some(Op::Negate) => {
                    self.regs[f[0] as usize] = 0u32.wrapping_sub(self.regs[f[1] as usize]) & f[2]
                }
                Some(Op::Mask) => self.regs[f[0] as usize] &= f[1],
                Some(Op::Shl) => {
                    let amt = self.regs[f[2] as usize];
                    self.regs[f[0] as usize] = if amt >= f[3] {
                        0
                    } else {
                        (self.regs[f[1] as usize] << amt) & f[4]
                    };
                    self.poison_binary(f[0], f[1], f[2], f[4]);
                }
                Some(Op::Shr) => {
                    let amt = self.regs[f[2] as usize];
                    self.regs[f[0] as usize] = if amt >= f[3] {
                        0
                    } else {
                        self.regs[f[1] as usize] >> amt
                    };
                    self.poison_binary(f[0], f[1], f[2], f[3]);
                }
                Some(Op::AShr) => {
                    let w = f[3];
                    let amt = self.regs[f[2] as usize];
                    let m = mask_of(w);
                    let sign = w > 0 && (self.regs[f[1] as usize] >> (w - 1)) & 1 != 0;
                    let v = self.regs[f[1] as usize];
                    self.regs[f[0] as usize] = if amt >= w {
                        if sign { m } else { 0 }
                    } else if !sign {
                        (v >> amt) & m
                    } else if amt == 0 {
                        // mask_of(0) << w would shift by the full width even
                        // though the filler is zero; debug builds panic on it.
                        v & m
                    } else {
                        let vac = w - amt;
                        ((v >> amt) | (mask_of(amt) << vac)) & m
                    };
                    self.poison_binary(f[0], f[1], f[2], m);
                }
                Some(Op::Eq) => {
                    let a = self.regs[f[1] as usize];
                    let b = self.regs[f[2] as usize];
                    self.regs[f[0] as usize] = u32::from(a == b);
                    if four {
                        let (v, x) = eq_p(a, self.rxz(f[1]), b, self.rxz(f[2]));
                        self.regs[f[0] as usize] = v;
                        self.set_rxz(f[0], x);
                    }
                }
                Some(Op::Neq) => {
                    let a = self.regs[f[1] as usize];
                    let b = self.regs[f[2] as usize];
                    self.regs[f[0] as usize] = u32::from(a != b);
                    if four {
                        let (v, x) = ne_p(a, self.rxz(f[1]), b, self.rxz(f[2]));
                        self.regs[f[0] as usize] = v;
                        self.set_rxz(f[0], x);
                    }
                }
                Some(Op::Lt) => {
                    let a = self.regs[f[1] as usize];
                    let b = self.regs[f[2] as usize];
                    self.regs[f[0] as usize] = u32::from(a < b);
                    self.poison_binary(f[0], f[1], f[2], 1);
                }
                Some(Op::Leq) => {
                    let a = self.regs[f[1] as usize];
                    let b = self.regs[f[2] as usize];
                    self.regs[f[0] as usize] = u32::from(a <= b);
                    self.poison_binary(f[0], f[1], f[2], 1);
                }
                Some(Op::Gt) => {
                    let a = self.regs[f[1] as usize];
                    let b = self.regs[f[2] as usize];
                    self.regs[f[0] as usize] = u32::from(a > b);
                    self.poison_binary(f[0], f[1], f[2], 1);
                }
                Some(Op::Geq) => {
                    let a = self.regs[f[1] as usize];
                    let b = self.regs[f[2] as usize];
                    self.regs[f[0] as usize] = u32::from(a >= b);
                    self.poison_binary(f[0], f[1], f[2], 1);
                }
                Some(Op::CmpS) => {
                    let sa = f[4] & 0xFF;
                    let sb = (f[4] >> 8) & 0xFF;
                    let x = ((self.regs[f[1] as usize] << sa) as i32) >> sa;
                    let y = ((self.regs[f[2] as usize] << sb) as i32) >> sb;
                    let r = match f[3] {
                        0 => x < y,
                        1 => x <= y,
                        2 => x > y,
                        _ => x >= y,
                    };
                    self.regs[f[0] as usize] = u32::from(r);
                    self.poison_binary(f[0], f[1], f[2], 1);
                }
                Some(Op::Sel) => {
                    let c = self.regs[f[1] as usize];
                    let a = self.regs[f[2] as usize];
                    let b = self.regs[f[3] as usize];
                    let v = if c != 0 { a } else { b };
                    self.regs[f[0] as usize] = v & f[4];
                    if four {
                        let xc = self.rxz(f[1]);
                        let (pv, px) = match t3(c, xc) {
                            Some(true) => (a, self.rxz(f[2])),
                            Some(false) => (b, self.rxz(f[3])),
                            None => merge_p(a, self.rxz(f[2]), b, self.rxz(f[3]), f[4]),
                        };
                        self.regs[f[0] as usize] = pv & f[4];
                        self.set_rxz(f[0], px & f[4]);
                    }
                }
                Some(Op::LogNot) => {
                    let (v, x) = log_not_p(self.regs[f[1] as usize], self.rxz(f[1]));
                    self.regs[f[0] as usize] = v;
                    if four {
                        self.set_rxz(f[0], x);
                    }
                }
                Some(Op::LogAnd) => {
                    let (v, x) = log_and_p(
                        self.regs[f[1] as usize],
                        self.rxz(f[1]),
                        self.regs[f[2] as usize],
                        self.rxz(f[2]),
                    );
                    self.regs[f[0] as usize] = v;
                    if four {
                        self.set_rxz(f[0], x);
                    }
                }
                Some(Op::LogOr) => {
                    let (v, x) = log_or_p(
                        self.regs[f[1] as usize],
                        self.rxz(f[1]),
                        self.regs[f[2] as usize],
                        self.rxz(f[2]),
                    );
                    self.regs[f[0] as usize] = v;
                    if four {
                        self.set_rxz(f[0], x);
                    }
                }
                Some(Op::RedOr) => {
                    let sv = self.regs[f[1] as usize];
                    let sx = self.rxz(f[1]);
                    self.regs[f[0] as usize] = u32::from(sv != 0);
                    if self.p.four_state {
                        if sx == 0 {
                            self.set_rxz(f[0], 0);
                        } else if sv & !sx != 0 {
                            self.regs[f[0] as usize] = 1;
                            self.set_rxz(f[0], 0);
                        } else {
                            self.regs[f[0] as usize] = 0;
                            self.set_rxz(f[0], 1);
                        }
                    }
                }
                Some(Op::RedAnd) => {
                    let sv = self.regs[f[1] as usize];
                    let sx = self.rxz(f[1]);
                    self.regs[f[0] as usize] = u32::from(sv == f[2]);
                    if self.p.four_state {
                        if (!sv & !sx & f[2]) != 0 {
                            self.regs[f[0] as usize] = 0;
                            self.set_rxz(f[0], 0);
                        } else if sx & f[2] != 0 {
                            self.regs[f[0] as usize] = 0;
                            self.set_rxz(f[0], 1);
                        } else {
                            self.set_rxz(f[0], 0);
                        }
                    }
                }
                Some(Op::RedXor) => {
                    let sv = self.regs[f[1] as usize];
                    let sx = self.rxz(f[1]);
                    self.regs[f[0] as usize] = sv.count_ones() & 1;
                    if self.p.four_state {
                        if sx != 0 {
                            self.regs[f[0] as usize] = 0;
                            self.set_rxz(f[0], 1);
                        } else {
                            self.set_rxz(f[0], 0);
                        }
                    }
                }
                Some(Op::Concat2) => {
                    let hi = self.regs[f[1] as usize] & mask_of(f[2]);
                    let lo = self.regs[f[3] as usize] & mask_of(f[4]);
                    self.regs[f[0] as usize] = (hi << f[4]) | lo;
                    if self.p.four_state {
                        let hx = self.rxz(f[1]) & mask_of(f[2]);
                        let lx = self.rxz(f[3]) & mask_of(f[4]);
                        let dx = ((hx << f[4]) | lx) & mask_of(f[2] + f[4]);
                        self.set_rxz(f[0], dx);
                    }
                }
                Some(Op::Store) => {
                    let s = f[1];
                    self.store_sig(f[0], self.regs[s as usize], f[2]);
                    if four {
                        self.store_sig_xz(f[0], self.rxz(s), f[2]);
                    }
                }
                Some(Op::StoreNba) => {
                    let s = f[1];
                    let v = self.regs[s as usize] & f[3];
                    let x = if four { self.rxz(s) & f[3] } else { 0 };
                    self.push_nba_narrow(f[0], v, f[3], x);
                }
                Some(Op::SigStoreNba) => {
                    let idx = self.sig_idx(f[1], 0);
                    let v = self.sigs[idx];
                    let x = if four { self.sigs_xz[idx] } else { 0 };
                    self.regs[f[0] as usize] = v;
                    if four {
                        self.set_rxz(f[0], x);
                    }
                    self.push_nba_narrow(f[2], v & f[3], f[3], x & f[3]);
                }
                Some(Op::ConstStoreNba) => {
                    if std::env::var_os("XEZIM_REF_DIAG").is_some() {
                        eprintln!("[ref-diag] ConstStoreNba pc={pc} f={f:?}");
                    }
                    let mask = mask_of(f[2]);
                    self.push_nba_narrow(f[0], f[1], mask, 0);
                }
                Some(Op::RangeStore) => {
                    let w = f[1] - f[2] + 1;
                    let wm = mask_of(w);
                    let lowmask = wm << f[2];
                    let cur = self.sigs[self.sig_idx(f[0], 0)];
                    let field = (self.regs[f[3] as usize] & wm) << f[2];
                    self.store_sig(f[0], (cur & !lowmask) | field, u32::MAX);
                    if four {
                        let xcur = self.sigs_xz[self.sig_idx(f[0], 0)];
                        let xfield = (self.rxz(f[3]) & wm) << f[2];
                        self.store_sig_xz(f[0], (xcur & !lowmask) | xfield, u32::MAX);
                    }
                }
                Some(Op::RangeStoreNba) => {
                    let w = f[1] - f[2] + 1;
                    let wm = mask_of(w);
                    let lowmask = wm << f[2];
                    let field = (self.regs[f[3] as usize] & wm) << f[2];
                    let stride = self.nba_ref_entry_words();
                    let mask_base = self.nba_mask_base();
                    if let Some(e) = self.nba.chunks_mut(stride).find(|e| e[0] == f[0]) {
                        e[1] = (e[1] & !lowmask) | field;
                        e[mask_base] = e[mask_base] | lowmask;
                        if four {
                            let xr = self.rxz(f[3]);
                            if let Some(xe) = self.nba_xz.chunks_mut(stride).find(|e| e[0] == f[0])
                            {
                                let xfield = (xr & wm) << f[2];
                                xe[1] = (xe[1] & !lowmask) | xfield;
                                xe[mask_base] = xe[mask_base] | lowmask;
                            }
                        }
                    } else {
                        let base = self.sigs[self.sig_idx(f[0], 0)];
                        let xfield = if four {
                            (self.rxz(f[3]) & wm) << f[2]
                        } else {
                            0
                        };
                        self.push_nba_narrow(f[0], (base & !lowmask) | field, lowmask, xfield);
                    }
                }

                Some(Op::RangeFillW) => self.wide_range_fill(f[0], f[2], f[1], f[3] != 0, false),
                Some(Op::RangeFillNbaW) => self.wide_range_fill(f[0], f[2], f[1], f[3] != 0, true),
                Some(Op::RangeStoreW) => {
                    self.narrow_range_store_w(f[0], f[2], f[1], f[3], f[4], false)
                }
                Some(Op::RangeStoreNbaW) => {
                    self.narrow_range_store_w(f[0], f[2], f[1], f[3], f[4], true)
                }

                // ---- wide bank -------------------------------------------------
                Some(Op::WLoadSig) => {
                    let sw = self.p.signals[f[1] as usize].words;
                    for word in 0..self.p.reg_words {
                        let v = if word < sw {
                            self.sigs[self.sig_idx(f[1], word)]
                        } else {
                            0
                        };
                        self.wreg_set(f[0], word, v);
                        let x = if self.p.four_state && word < sw {
                            self.sigs_xz[self.sig_idx(f[1], word)]
                        } else {
                            0
                        };
                        self.set_wxz(f[0], word, x);
                    }
                }
                Some(Op::WConst) => {
                    let off = f[1] as usize;
                    let words = f[2];
                    for word in 0..self.p.reg_words {
                        let v = if word < words {
                            self.p.const_words[off + word as usize]
                        } else {
                            0
                        };
                        self.wreg_set(f[0], word, v);
                        self.set_wxz(f[0], word, 0);
                    }
                }
                Some(Op::WXor) => {
                    for word in 0..self.p.reg_words {
                        let av = self.wreg_get(f[1], word);
                        let ax = self.wxz(f[1], word);
                        let bv = self.wreg_get(f[2], word);
                        let bx = self.wxz(f[2], word);
                        let (v, x) = xor_p(av, ax, bv, bx);
                        self.wreg_set(f[0], word, v);
                        self.set_wxz(f[0], word, x);
                    }
                }
                Some(Op::WAnd) => {
                    for word in 0..self.p.reg_words {
                        let av = self.wreg_get(f[1], word);
                        let ax = self.wxz(f[1], word);
                        let bv = self.wreg_get(f[2], word);
                        let bx = self.wxz(f[2], word);
                        let (v, x) = and_p(av, ax, bv, bx);
                        self.wreg_set(f[0], word, v);
                        self.set_wxz(f[0], word, x);
                    }
                }
                Some(Op::WOr) => {
                    for word in 0..self.p.reg_words {
                        let av = self.wreg_get(f[1], word);
                        let ax = self.wxz(f[1], word);
                        let bv = self.wreg_get(f[2], word);
                        let bx = self.wxz(f[2], word);
                        let (v, x) = or_p(av, ax, bv, bx);
                        self.wreg_set(f[0], word, v);
                        self.set_wxz(f[0], word, x);
                    }
                }
                Some(Op::WAdd64) | Some(Op::WSub64) | Some(Op::WNeg64) => {
                    let a0 = self.wreg_get(f[1], 0);
                    let a1 = self.wreg_get(f[1], 1);
                    let a = u64::from(a0) | (u64::from(a1) << 32);
                    let (value, unknown) = if insn.op == Op::WNeg64.code() {
                        (a.wrapping_neg(), self.wxz(f[1], 0) | self.wxz(f[1], 1))
                    } else {
                        let b0 = self.wreg_get(f[2], 0);
                        let b1 = self.wreg_get(f[2], 1);
                        let b = u64::from(b0) | (u64::from(b1) << 32);
                        let unknown = self.wxz(f[1], 0)
                            | self.wxz(f[1], 1)
                            | self.wxz(f[2], 0)
                            | self.wxz(f[2], 1);
                        let value = if insn.op == Op::WSub64.code() {
                            a.wrapping_sub(b)
                        } else {
                            a.wrapping_add(b)
                        };
                        (value, unknown)
                    };
                    self.wreg_set(f[0], 0, value as u32);
                    self.wreg_set(f[0], 1, (value >> 32) as u32);
                    for word in 0..self.p.reg_words {
                        self.set_wxz(f[0], word, if unknown != 0 { u32::MAX } else { 0 });
                    }
                    let width = if insn.op == Op::WNeg64.code() {
                        f[2]
                    } else {
                        f[3]
                    };
                    self.wmask_top(f[0], width);
                }
                Some(Op::WCmp64) => {
                    let a0 = self.wreg_get(f[1], 0);
                    let a1 = self.wreg_get(f[1], 1);
                    let b0 = self.wreg_get(f[2], 0);
                    let b1 = self.wreg_get(f[2], 1);
                    let unknown = self.wxz(f[1], 0)
                        | self.wxz(f[1], 1)
                        | self.wxz(f[2], 0)
                        | self.wxz(f[2], 1);
                    let signed = f[4] != u32::MAX;
                    let sa = f[4] & 0xff;
                    let sb = (f[4] >> 8) & 0xff;
                    let (ah, bh) = if signed {
                        (signed_wide_high(a1, sa), signed_wide_high(b1, sb))
                    } else {
                        (a1, b1)
                    };
                    let eq = ah == bh && a0 == b0;
                    let lt = if ah == bh {
                        a0 < b0
                    } else if signed {
                        (ah as i32) < (bh as i32)
                    } else {
                        ah < bh
                    };
                    let result = match f[3] {
                        0 => eq,
                        1 => !eq,
                        2 => lt,
                        3 => lt || eq,
                        4 => !lt && !eq,
                        _ => !lt,
                    };
                    self.regs[f[0] as usize] = u32::from(result);
                    self.set_rxz(f[0], u32::from(unknown != 0));
                }
                Some(Op::WNot) => {
                    let w = f[2];
                    for word in 0..self.p.reg_words {
                        self.wreg_set(f[0], word, !self.wreg_get(f[1], word));
                        self.set_wxz(f[0], word, self.wxz(f[1], word));
                    }
                    self.wmask_top(f[0], w);
                }
                Some(Op::WSel) => {
                    let cond = t3(self.regs[f[1] as usize], self.rxz(f[1]));
                    match cond {
                        Some(true) => self.wcopy(f[0], f[2]),
                        Some(false) => self.wcopy(f[0], f[3]),
                        None => {
                            for word in 0..self.p.reg_words {
                                let av = self.wreg_get(f[2], word);
                                let ax = self.wxz(f[2], word);
                                let bv = self.wreg_get(f[3], word);
                                let bx = self.wxz(f[3], word);
                                let (v, x) = merge_p(av, ax, bv, bx, u32::MAX);
                                self.wreg_set(f[0], word, v);
                                self.set_wxz(f[0], word, x);
                            }
                        }
                    }
                }
                Some(Op::WConcatPart) => {
                    let acc = f[0];
                    let part = f[1];
                    let pw = f[2];
                    let wide = f[3] != 0;
                    if f[4] == 1 {
                        if wide {
                            self.wcopy(acc, part);
                        } else {
                            self.wreg_set(acc, 0, self.regs[part as usize]);
                            self.set_wxz(acc, 0, self.rxz(part));
                            for word in 1..self.p.reg_words {
                                self.wreg_set(acc, word, 0);
                                self.set_wxz(acc, word, 0);
                            }
                        }
                    } else {
                        self.wshl_wide(acc, pw);
                        self.wshl_wide_x(acc, pw);
                        if wide {
                            for word in 0..self.p.reg_words {
                                let v = self.wreg_get(acc, word) | self.wreg_get(part, word);
                                self.wreg_set(acc, word, v);
                                let x = self.wxz(acc, word) | self.wxz(part, word);
                                self.set_wxz(acc, word, x);
                            }
                        } else {
                            let v = self.wreg_get(acc, 0) | self.regs[part as usize];
                            self.wreg_set(acc, 0, v);
                            let x = self.wxz(acc, 0) | self.rxz(part);
                            self.set_wxz(acc, 0, x);
                        }
                    }
                }
                Some(Op::WMask) => self.wmask_top(f[0], f[2]),
                Some(Op::WSigRange) => {
                    let sig = f[1];
                    let lo = f[2];
                    let w = f[3];
                    let sw = self.p.signals[sig as usize].words;
                    let off = self.p.signals[sig as usize].offset;
                    for word in 0..self.p.reg_words {
                        // reg_words is the lane-wide maximum register width;
                        // this target can be much narrower, so words past its
                        // end must read as zero instead of wrapping.
                        let live = w.saturating_sub(word * 32);
                        let v = if live == 0 {
                            0
                        } else {
                            let bit = lo + word * 32;
                            let chunk = wget32(&self.sigs[off as usize..], bit);
                            chunk & mask_of(live.min(32))
                        };
                        self.wreg_set(f[0], word, v);
                        let x = if !self.p.four_state || live == 0 {
                            0
                        } else {
                            let bit = lo + word * 32;
                            let chunk = wget32(&self.sigs_xz[off as usize..], bit);
                            chunk & mask_of(live.min(32))
                        };
                        self.set_wxz(f[0], word, x);
                    }
                    let _ = sw;
                }
                Some(Op::WRepl) => {
                    let part = self.regs[f[1] as usize] & mask_of(f[2]);
                    let part_x = if self.p.four_state {
                        self.rxz(f[1]) & mask_of(f[2])
                    } else {
                        0
                    };
                    let count = f[3];
                    let mut acc = vec![0u32; self.p.reg_words as usize];
                    let mut acc_x = vec![0u32; self.p.reg_words as usize];
                    for copy in 0..count {
                        wput32(&mut acc, copy * f[2], part, f[2]);
                        wput32(&mut acc_x, copy * f[2], part_x, f[2]);
                    }
                    for word in 0..self.p.reg_words {
                        self.wreg_set(f[0], word, acc[word as usize]);
                        self.set_wxz(f[0], word, acc_x[word as usize]);
                    }
                }
                Some(Op::WStore) => {
                    let sw = self.p.signals[f[0] as usize].words;
                    for word in 0..sw {
                        let idx = self.sig_idx(f[0], word);
                        let v = self.wreg_get(f[1], word);
                        if self.sigs[idx] != v {
                            self.sigs[idx] = v;
                            self.changed = true;
                            self.mark_dirty(idx as u32);
                        }
                        if self.p.four_state {
                            self.sigs_xz[idx] = self.wxz(f[1], word);
                        }
                    }
                }
                Some(Op::WStoreNba) => self.push_nba_wide(f[0], f[1]),
                Some(Op::WRangeStore) => self.wide_range_store(f[0], f[1], f[2], f[3], false),
                Some(Op::WRangeStoreNba) => self.wide_range_store(f[0], f[1], f[2], f[3], true),
                Some(Op::WRedOr) => {
                    let mut any = false;
                    let mut unknown = false;
                    for word in 0..self.p.reg_words {
                        let v = self.wreg_get(f[1], word);
                        let x = self.wxz(f[1], word);
                        unknown |= x != 0;
                        any |= (v & !x) != 0;
                    }
                    self.regs[f[0] as usize] = u32::from(any);
                    if self.p.four_state {
                        if any {
                            self.set_rxz(f[0], 0);
                        } else if unknown {
                            self.regs[f[0] as usize] = 0;
                            self.set_rxz(f[0], 1);
                        } else {
                            self.set_rxz(f[0], 0);
                        }
                    }
                }
                Some(Op::WMul64) => {
                    let w = f[3];
                    let mk = |hi: u32, lo: u32| ((hi as u64) << 32) | lo as u64;
                    let a = mk(self.wreg_get(f[1], 1), self.wreg_get(f[1], 0));
                    let b = mk(self.wreg_get(f[2], 1), self.wreg_get(f[2], 0));
                    let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                    let p = a.wrapping_mul(b) & mask;
                    self.wreg_set(f[0], 0, p as u32);
                    self.wreg_set(f[0], 1, (p >> 32) as u32);
                }
                Some(Op::SExt) => {
                    let from = f[1];
                    let to = f[2];
                    let mut w0 = self.wreg_get(f[0], 0);
                    let mut w1 = self.wreg_get(f[0], 1);
                    if from > 32 {
                        let sign = (w1 >> (from - 33)) & 1;
                        let valid = (from - 32).min(32);
                        let low_mask = if valid >= 32 { u32::MAX } else { (1u32 << valid) - 1 };
                        let tb = (to.saturating_sub(32)).min(32);
                        let tmask = if tb >= 32 { u32::MAX } else { (1u32 << tb) - 1 };
                        w1 = if sign != 0 {
                            (w1 | !low_mask) & tmask
                        } else {
                            w1 & tmask
                        };
                    } else {
                        // Source narrower than 33 bits lives in the narrow
                        // register file (R), not the wide bank.
                        let raw = self.regs[f[0] as usize];
                        let sign = (raw >> (from - 1)) & 1;
                        let low_mask = if from >= 32 { u32::MAX } else { (1u32 << from) - 1 };
                        let tb0 = to.min(32);
                        let tmask0 = if tb0 >= 32 { u32::MAX } else { (1u32 << tb0) - 1 };
                        w0 = if sign != 0 {
                            (raw | !low_mask) & tmask0
                        } else {
                            raw & tmask0
                        };
                        if to > 32 {
                            let tb = (to - 32).min(32);
                            let tmask = if tb >= 32 { u32::MAX } else { (1u32 << tb) - 1 };
                            w1 = if sign != 0 { tmask } else { 0 };
                        } else {
                            w1 = 0;
                        }
                    }
                    self.wreg_set(f[0], 0, w0);
                    self.wreg_set(f[0], 1, w1);
                }
                Some(Op::WRedXor) => {
                    let mut parity = 0u32;
                    let mut unknown = false;
                    for word in 0..self.p.reg_words {
                        let v = self.wreg_get(f[1], word);
                        let x = self.wxz(f[1], word);
                        unknown |= x != 0;
                        parity ^= (v & !x).count_ones() & 1;
                    }
                    self.regs[f[0] as usize] = parity;
                    if self.p.four_state {
                        if unknown {
                            self.regs[f[0] as usize] = 0;
                            self.set_rxz(f[0], 1);
                        } else {
                            self.set_rxz(f[0], 0);
                        }
                    }
                }
                Some(Op::WRedAnd) => {
                    let w = f[2];
                    let mut all = true;
                    let mut unknown = false;
                    let mut known_zero = false;
                    for word in 0..self.p.reg_words {
                        let expect = top_word_mask(w, word);
                        let v = self.wreg_get(f[1], word);
                        let x = self.wxz(f[1], word) & expect;
                        if v != expect {
                            all = false;
                        }
                        unknown |= x != 0;
                        known_zero |= ((!v) & !x & expect) != 0;
                    }
                    self.regs[f[0] as usize] = u32::from(all);
                    if self.p.four_state {
                        if known_zero {
                            self.regs[f[0] as usize] = 0;
                            self.set_rxz(f[0], 0);
                        } else if unknown {
                            self.regs[f[0] as usize] = 0;
                            self.set_rxz(f[0], 1);
                        } else {
                            self.set_rxz(f[0], 0);
                        }
                    }
                }
                Some(Op::WRangeFromW) => {
                    let lo = f[2];
                    let base = self.wreg_idx(f[1], 0);
                    let v = wget32(&self.wregs[base..], lo) & f[3];
                    self.regs[f[0] as usize] = v;
                    if self.p.four_state {
                        let x = wget32(&self.wregs_xz[base..], lo) & f[3];
                        self.set_rxz(f[0], x);
                    }
                }
                Some(Op::WRange) => {
                    let lo = f[2];
                    let w = f[3];
                    self.wcopy(f[0], f[1]);
                    self.wshr_wide(f[0], lo);
                    self.wshr_wide_x(f[0], lo);
                    self.wmask_top(f[0], w);
                }
                Some(Op::WAShr) => {
                    let src = f[1];
                    let amt_reg = f[2];
                    let w = f[3];
                    let n = self.regs[amt_reg as usize];
                    let sign = (wget32(&self.wregs[self.wreg_idx(src, 0)..], w - 1) & 1) != 0;
                    let rw = self.p.reg_words;
                    let amtx = self.p.four_state && self.rxz(amt_reg) != 0;
                    let signx = self.p.four_state
                        && n > 0
                        && w > 0
                        && ((self.wxz(src, (w - 1) / 32) >> ((w - 1) % 32)) & 1) != 0;
                    let poison = amtx || signx;
                    if n >= w {
                        for word in 0..rw {
                            self.wreg_set(f[0], word, if sign { u32::MAX } else { 0 });
                        }
                    } else if sign {
                        self.wcopy(f[0], src);
                        self.wshr_wide(f[0], n);
                        // Sign-fill bits [w - n, w): set that live band to one.
                        let mut img: Vec<u32> =
                            (0..rw).map(|word| self.wreg_get(f[0], word)).collect();
                        wput32(&mut img, w - n, u32::MAX, n);
                        for word in 0..rw {
                            self.wreg_set(f[0], word, img[word as usize]);
                        }
                    } else {
                        self.wcopy(f[0], src);
                        self.wshr_wide(f[0], n);
                    }
                    if self.p.four_state {
                        if poison {
                            for word in 0..rw {
                                self.wreg_set(f[0], word, 0);
                                self.set_wxz(f[0], word, top_word_mask(w, word));
                            }
                        } else if n < w {
                            self.wshr_wide_x(f[0], n);
                            self.wmask_top(f[0], w);
                        } else {
                            for word in 0..rw {
                                self.set_wxz(f[0], word, 0);
                            }
                        }
                    } else {
                        self.wmask_top(f[0], w);
                    }
                }
                Some(Op::WShr) => {
                    // Logical shift of a 33..=64-bit wide-bank value; mirrors
                    // Op::WAShr's structure without the sign fill.
                    let src = f[1];
                    let w = f[3];
                    let n = self.regs[f[2] as usize];
                    let rw = self.p.reg_words;
                    let amtx = self.p.four_state && self.rxz(f[2]) != 0;
                    if n >= w {
                        for word in 0..rw {
                            self.wreg_set(f[0], word, 0);
                        }
                    } else {
                        self.wcopy(f[0], src);
                        self.wshr_wide(f[0], n);
                    }
                    if self.p.four_state {
                        if amtx && n > 0 {
                            for word in 0..rw {
                                self.wreg_set(f[0], word, 0);
                                self.set_wxz(f[0], word, top_word_mask(w, word));
                            }
                        } else if n < w {
                            self.wshr_wide_x(f[0], n);
                            self.wmask_top(f[0], w);
                        } else {
                            for word in 0..rw {
                                self.set_wxz(f[0], word, 0);
                            }
                        }
                    } else {
                        self.wmask_top(f[0], w);
                    }
                }
                Some(Op::WShl) => {
                    let src = f[1];
                    let w = f[3];
                    let n = self.regs[f[2] as usize];
                    let rw = self.p.reg_words;
                    let amtx = self.p.four_state && self.rxz(f[2]) != 0;
                    if n >= w {
                        for word in 0..rw {
                            self.wreg_set(f[0], word, 0);
                        }
                    } else {
                        self.wcopy(f[0], src);
                        self.wshl_wide(f[0], n);
                    }
                    if self.p.four_state {
                        if amtx && n > 0 {
                            for word in 0..rw {
                                self.wreg_set(f[0], word, 0);
                                self.set_wxz(f[0], word, top_word_mask(w, word));
                            }
                        } else if n < w {
                            self.wshl_wide_x(f[0], n);
                            self.wmask_top(f[0], w);
                        } else {
                            for word in 0..rw {
                                self.set_wxz(f[0], word, 0);
                            }
                        }
                    } else {
                        self.wmask_top(f[0], w);
                    }
                }
                Some(Op::WBitFromW) => {
                    let bit = f[2];
                    let v = (self.wreg_get(f[1], bit / 32) >> (bit % 32)) & 1;
                    self.regs[f[0] as usize] = v;
                    if self.p.four_state {
                        let x = (self.wxz(f[1], bit / 32) >> (bit % 32)) & 1;
                        self.set_rxz(f[0], x);
                    }
                }
                Some(Op::WFromN) => {
                    let src = f[0];
                    let raw = self.regs[src as usize];
                    let width = f[1];
                    let (lo, hi) = if (1..=32).contains(&width) && raw & (1u32 << (width - 1)) != 0
                    {
                        let low_mask = if width == 32 {
                            u32::MAX
                        } else {
                            (1u32 << width) - 1
                        };
                        (raw | !low_mask, u32::MAX)
                    } else {
                        (raw, 0)
                    };
                    self.wreg_set(f[0], 0, lo);
                    self.set_wxz(f[0], 0, self.rxz(src));
                    for word in 1..self.p.reg_words {
                        self.wreg_set(f[0], word, if word == 1 { hi } else { 0 });
                        self.set_wxz(f[0], word, 0);
                    }
                }
                Some(Op::NFromW) => {
                    self.regs[f[0] as usize] = self.wreg_get(f[0], 0) & f[1];
                    if self.p.four_state {
                        self.set_rxz(f[0], self.wxz(f[0], 0) & f[1]);
                    }
                }
                Some(Op::WCopy) => self.wcopy(f[0], f[1]),

                Some(Op::BrFalse) => {
                    if self.regs[f[0] as usize] == 0 {
                        next = f[1];
                    }
                }
                Some(Op::BrNz) => {
                    if self.regs[f[0] as usize] != 0 {
                        next = f[1];
                    }
                }
                Some(Op::BrSigFalse) => {
                    // f[1] == u32::MAX is a whole-value truthiness test; any
                    // other value is a bit index that can reach word 1 of a
                    // 33..64-bit signal — locate the word instead of shifting
                    // a single word by the full bit index.
                    let any = if f[1] == u32::MAX {
                        let meta = &self.p.signals[f[0] as usize];
                        let off = meta.offset as usize;
                        (0..meta.words as usize).any(|w| self.sigs[off + w] != 0)
                    } else {
                        let base = self.sig_idx(f[0], f[1] / 32);
                        (self.sigs[base] >> (f[1] % 32)) & 1 != 0
                    };
                    if !any {
                        next = f[2];
                    }
                }
                Some(Op::Jmp) => next = f[0],
                Some(Op::CaseJmp) => {
                    let idx = self.regs[f[0] as usize];
                    next = if idx < f[2] {
                        self.p.jump_words[(f[1] + idx) as usize]
                    } else {
                        f[3]
                    };
                }
                Some(Op::CaseMaskJmp) => {
                    let v = self.regs[f[0] as usize] & f[1];
                    let idx = (v >> f[2]) & f[3];
                    next = self.p.jump_words[(f[4] + idx) as usize];
                }
                Some(Op::BitDyn) => {
                    let idx_x = if four { self.rxz(f[2]) } else { 0 };
                    if four && idx_x != 0 {
                        self.regs[f[0] as usize] = 0;
                        self.set_rxz(f[0], 1);
                    } else {
                        let idx = self.regs[f[2] as usize];
                        if idx >= f[3] {
                            self.fault_pc = pc;
                if std::env::var_os("XEZIM_REF_DIAG").is_some() {
                    let insn = &self.p.insns[(b.start + pc) as usize];
                    eprintln!(
                        "[ref-diag] fault bi={bi} pc={pc} op={:?} f={:?}",
                        Op::from_code(insn.op),
                        insn.f
                    );
                }
                            return ST_FAULT;
                        }
                        self.regs[f[0] as usize] = (self.regs[f[1] as usize] >> idx) & 1;
                        if four {
                            self.set_rxz(f[0], (self.rxz(f[1]) >> idx) & 1);
                        }
                    }
                }
                Some(Op::RangeSelW) => {
                    let idx_x = if four { self.rxz(f[2]) } else { 0 };
                    let mask = mask_of(f[3]);
                    if four && idx_x != 0 {
                        self.regs[f[0] as usize] = 0;
                        self.set_rxz(f[0], mask);
                    } else {
                        let idx = self.regs[f[2] as usize] as i64;
                        let w = f[3] as i64;
                        let mut lo = if f[4] != 0 { idx - (w - 1) } else { idx };
                        if lo < 0 {
                            lo = 0;
                        }
                        if lo < 32 {
                            self.regs[f[0] as usize] =
                                (self.regs[f[1] as usize] >> lo as u32) & mask;
                            if four {
                                self.set_rxz(f[0], (self.rxz(f[1]) >> lo as u32) & mask);
                            }
                        } else {
                            self.regs[f[0] as usize] = 0;
                            if four {
                                self.set_rxz(f[0], mask);
                            }
                        }
                    }
                }
                Some(Op::SigRangeDyn) => {
                    let lo = self.regs[f[2] as usize];
                    let w = f[3];
                    let sw = f[4];
                    let mask = mask_of(w);
                    let idx_x = if four { self.rxz(f[2]) } else { 0 };
                    if four && idx_x != 0 {
                        self.regs[f[0] as usize] = 0;
                        self.set_rxz(f[0], mask);
                    } else {
                        if lo.saturating_add(w) > sw {
                            self.fault_pc = pc;
                if std::env::var_os("XEZIM_REF_DIAG").is_some() {
                    let insn = &self.p.insns[(b.start + pc) as usize];
                    eprintln!(
                        "[ref-diag] fault bi={bi} pc={pc} op={:?} f={:?}",
                        Op::from_code(insn.op),
                        insn.f
                    );
                }
                            return ST_FAULT;
                        }
                        let base = self.p.signals[f[1] as usize].offset;
                        let v = wget32(&self.sigs[base as usize..], lo) & mask;
                        self.regs[f[0] as usize] = v;
                        if four {
                            let x = wget32(&self.sigs_xz[base as usize..], lo) & mask;
                            self.set_rxz(f[0], x);
                        }
                    }
                }
                Some(Op::BitStoreDyn) => {
                    let idx_x = if four { self.rxz(f[1]) } else { 0 };
                    if !(four && idx_x != 0) {
                        let idx = self.regs[f[1] as usize];
                        let w = f[3];
                        if idx < w {
                            let b = self.regs[f[2] as usize] & 1;
                            let bx = if four { self.rxz(f[2]) & 1 } else { 0 };
                            let base = self.p.signals[f[0] as usize].offset;
                            let wi = (base + idx / 32) as usize;
                            let old_v = self.sigs[wi];
                            let old_x = if four { self.sigs_xz[wi] } else { 0 };
                            wput32(&mut self.sigs[base as usize..], idx, b, 1);
                            if four {
                                wput32(&mut self.sigs_xz[base as usize..], idx, bx, 1);
                            }
                            let dirty = self.sigs[wi] != old_v
                                || (four && self.sigs_xz[wi] != old_x);
                            if dirty {
                                self.changed = true;
                                // Dynamic index: conservatively dirty every
                                // word of the target signal.
                                let sw = self.p.signals[f[0] as usize].words;
                                for word in 0..sw {
                                    self.mark_dirty(base + word);
                                }
                            }
                        }
                    }
                }
                Some(Op::RangeStoreDyn) => {
                    let idx_x = if four { self.rxz(f[1]) } else { 0 };
                    if !(four && idx_x != 0) {
                        let lo = self.regs[f[1] as usize];
                        let w = f[3];
                        let sw = f[4];
                        if lo.saturating_add(w) > sw {
                            self.fault_pc = pc;
                if std::env::var_os("XEZIM_REF_DIAG").is_some() {
                    let insn = &self.p.insns[(b.start + pc) as usize];
                    eprintln!(
                        "[ref-diag] fault bi={bi} pc={pc} op={:?} f={:?}",
                        Op::from_code(insn.op),
                        insn.f
                    );
                }
                            return ST_FAULT;
                        }
                        let v = self.regs[f[2] as usize] & mask_of(w);
                        let x = if four { self.rxz(f[2]) & mask_of(w) } else { 0 };
                        let base = self.p.signals[f[0] as usize].offset;
                        // Snapshot the touched words (at most two) so the
                        // dirty mark only fires on a real net change.
                        let w0 = (lo / 32) as usize;
                        let w1 = ((lo + w - 1) / 32) as usize;
                        let old_v0 = self.sigs[base as usize + w0];
                        let old_v1 = if w1 != w0 { self.sigs[base as usize + w1] } else { 0 };
                        let old_x0 = if four { self.sigs_xz[base as usize + w0] } else { 0 };
                        let old_x1 = if four && w1 != w0 { self.sigs_xz[base as usize + w1] } else { 0 };
                        wput32(&mut self.sigs[base as usize..], lo, v, w);
                        if four {
                            wput32(&mut self.sigs_xz[base as usize..], lo, x, w);
                        }
                        let dirty = self.sigs[base as usize + w0] != old_v0
                            || (w1 != w0 && self.sigs[base as usize + w1] != old_v1)
                            || (four
                                && (self.sigs_xz[base as usize + w0] != old_x0
                                    || (w1 != w0 && self.sigs_xz[base as usize + w1] != old_x1)));
                        if dirty {
                            self.changed = true;
                            // Dynamic index: conservatively dirty every word
                            // of the target signal.
                            let sw = self.p.signals[f[0] as usize].words;
                            for word in 0..sw {
                                self.mark_dirty(base + word);
                            }
                        }
                    }
                }
                Some(Op::RangeStoreNbaDyn) => {
                    let idx_x = if four { self.rxz(f[1]) } else { 0 };
                    if !(four && idx_x != 0) {
                        let lo = self.regs[f[1] as usize];
                        let w = f[3];
                        let sw = f[4];
                        if lo.saturating_add(w) > sw {
                            self.fault_pc = pc;
                if std::env::var_os("XEZIM_REF_DIAG").is_some() {
                    let insn = &self.p.insns[(b.start + pc) as usize];
                    eprintln!(
                        "[ref-diag] fault bi={bi} pc={pc} op={:?} f={:?}",
                        Op::from_code(insn.op),
                        insn.f
                    );
                }
                            return ST_FAULT;
                        }
                        let v = self.regs[f[2] as usize] & mask_of(w);
                        let x = if four { self.rxz(f[2]) & mask_of(w) } else { 0 };
                        self.dyn_range_store_nba(f[0], lo, v, w, x);
                    }
                }
                Some(Op::ElemLoad) => {
                    let idx_reg = f[1];
                    let idx = self.regs[idx_reg as usize] as i64;
                    let idx_x = if four { self.rxz(idx_reg) } else { 0 };
                    if four && idx_x != 0 {
                        let mask = self.elem_mask(f[0]);
                        self.regs[f[2] as usize] = 0;
                        self.set_rxz(f[2], mask);
                    } else if let Some(r) = self.elem_ref(f[0], idx) {
                        self.regs[f[2] as usize] = self.elem_read(&r);
                        self.set_rxz(f[2], self.elem_read_xz(&r));
                    } else {
                        // An out-of-range or internally-X index reads as zero
                        // on the two-state device (no X exists to expose);
                        // the four-state plane masks the cell width as X.
                        self.regs[f[2] as usize] = 0;
                        self.set_rxz(f[2], if four { self.elem_mask(f[0]) } else { 0 });
                    }
                }
                Some(Op::ElemStore) => {
                    let idx_reg = f[1];
                    let idx = self.regs[idx_reg as usize] as i64;
                    let idx_x = if four { self.rxz(idx_reg) } else { 0 };
                    if idx_x == 0 {
                        if let Some(r) = self.elem_ref(f[0], idx) {
                            let mask = self.elem_mask(f[0]);
                            self.elem_write(&r, self.regs[f[2] as usize], mask);
                            self.elem_write_xz(&r, self.rxz(f[2]), mask);
                        }
                    }
                }
                Some(Op::WElemLoad) => {
                    let idx = self.regs[f[1] as usize] as i64;
                    let idx_x = if four { self.rxz(f[1]) } else { 0 };
                    if four && idx_x != 0 {
                        for word in 0..self.p.reg_words {
                            self.wreg_set(f[2], word, 0);
                            self.set_wxz(f[2], word, u32::MAX);
                        }
                    } else {
                        let Some(r) = self.elem_ref(f[0], idx) else {
                            self.fault_pc = pc;
                if std::env::var_os("XEZIM_REF_DIAG").is_some() {
                    let insn = &self.p.insns[(b.start + pc) as usize];
                    eprintln!(
                        "[ref-diag] fault bi={bi} pc={pc} op={:?} f={:?}",
                        Op::from_code(insn.op),
                        insn.f
                    );
                }
                            return ST_FAULT;
                        };
                        if r.packed {
                            let mw = self.seg_words(r.seg);
                            let base = self.mem_cell(&r);
                            for word in 0..self.p.reg_words {
                                let v = if word < mw {
                                    self.mem[base + word as usize]
                                } else {
                                    0
                                };
                                let x = if four && word < mw {
                                    self.mem_xz[base + word as usize]
                                } else {
                                    0
                                };
                                self.wreg_set(f[2], word, v);
                                self.set_wxz(f[2], word, x);
                            }
                        } else {
                            let sw = self.p.signals[r.sig as usize].words;
                            for word in 0..self.p.reg_words {
                                let v = if word < sw {
                                    self.sigs[self.sig_idx(r.sig, word)]
                                } else {
                                    0
                                };
                                let x = if four && word < sw {
                                    self.sigs_xz[self.sig_idx(r.sig, word)]
                                } else {
                                    0
                                };
                                self.wreg_set(f[2], word, v);
                                self.set_wxz(f[2], word, x);
                            }
                        }
                    }
                }
                Some(Op::WElemStore) => {
                    let idx = self.regs[f[1] as usize] as i64;
                    let idx_x = if four { self.rxz(f[1]) } else { 0 };
                    if idx_x == 0 {
                        if let Some(r) = self.elem_ref(f[0], idx) {
                            if r.packed {
                                let mw = self.seg_words(r.seg);
                                let base = self.mem_cell(&r);
                                for word in 0..mw {
                                    let mem_idx = base + word as usize;
                                    let v = self.wreg_get(f[2], word);
                                    if self.mem[mem_idx] != v {
                                        self.ram_touch(mem_idx);
                                        self.mem[mem_idx] = v;
                                        self.changed = true;
                                    }
                                    if four {
                                        let xv = self.wxz(f[2], word);
                                        if self.mem_xz[mem_idx] != xv {
                                            self.ram_touch(mem_idx);
                                            self.mem_xz[mem_idx] = xv;
                                        }
                                    }
                                }
                            } else {
                                let sw = self.p.signals[r.sig as usize].words;
                                for word in 0..sw {
                                    let sig_idx = self.sig_idx(r.sig, word);
                                    let v = self.wreg_get(f[2], word);
                                    if self.sigs[sig_idx] != v {
                                        self.sigs[sig_idx] = v;
                                        self.changed = true;
                                        self.mark_dirty(sig_idx as u32);
                                    }
                                    if four {
                                        self.sigs_xz[sig_idx] = self.wxz(f[2], word);
                                    }
                                }
                            }
                        }
                    }
                }
                Some(Op::WElemStoreNba) => {
                    let idx = self.regs[f[1] as usize] as i64;
                    let idx_x = if four { self.rxz(f[1]) } else { 0 };
                    if idx_x == 0 {
                        if let Some(r) = self.elem_ref(f[0], idx) {
                            if r.packed {
                                self.push_nba_wide_packed(r.seg, r.slot, f[2]);
                            } else {
                                self.push_nba_wide(r.sig, f[2]);
                            }
                        }
                    }
                }
                Some(Op::ElemStoreNba) => {
                    let idx_reg = f[1];
                    let idx = self.regs[idx_reg as usize] as i64;
                    let idx_x = if four { self.rxz(idx_reg) } else { 0 };
                    if idx_x == 0 {
                        if let Some(r) = self.elem_ref(f[0], idx) {
                            let mask = self.elem_mask(f[0]);
                            let target = if r.packed {
                                Self::packed_target(r.seg, r.slot)
                            } else {
                                r.sig
                            };
                            let s = f[2];
                            self.push_nba_narrow(
                                target,
                                self.regs[s as usize] & mask,
                                mask,
                                self.rxz(s) & mask,
                            );
                        }
                    }
                }
                Some(Op::ElemStoreNbaFromSig) => {
                    let idx_reg = f[1];
                    let idx = self.regs[idx_reg as usize] as i64;
                    let idx_x = if four { self.rxz(idx_reg) } else { 0 };
                    let v = self.sigs[self.sig_idx(f[2], 0)];
                    let xv = self
                        .sigs_xz
                        .get(self.sig_idx(f[2], 0))
                        .copied()
                        .unwrap_or(0);
                    self.regs[f[3] as usize] = v;
                    self.set_rxz(f[3], xv);
                    if idx_x == 0 {
                        if let Some(r) = self.elem_ref(f[0], idx) {
                            let mask = self.elem_mask(f[0]);
                            let target = if r.packed {
                                Self::packed_target(r.seg, r.slot)
                            } else {
                                r.sig
                            };
                            self.push_nba_narrow(target, v & mask, mask, xv & mask);
                        }
                    }
                }
                Some(Op::NbaFromElem) => {
                    let idx_sig = f[2];
                    let idx = self.sigs[self.sig_idx(idx_sig, 0)] as i64;
                    let idx_x = if four {
                        self.sigs_xz[self.sig_idx(idx_sig, 0)]
                    } else {
                        0
                    };
                    let mask = mask_of(f[3]);
                    if idx_x != 0 {
                        let poison_x = if f[4] == 0 { mask } else { 0 };
                        self.push_nba_narrow(f[1], 0, mask, poison_x);
                    } else {
                        let Some(r) = self.elem_ref(f[0], idx) else {
                            self.fault_pc = pc;
                if std::env::var_os("XEZIM_REF_DIAG").is_some() {
                    let insn = &self.p.insns[(b.start + pc) as usize];
                    eprintln!(
                        "[ref-diag] fault bi={bi} pc={pc} op={:?} f={:?}",
                        Op::from_code(insn.op),
                        insn.f
                    );
                }
                            return ST_FAULT;
                        };
                        let ev = self.elem_read(&r);
                        let ex = self.elem_read_xz(&r);
                        self.push_nba_narrow(f[1], ev & mask, mask, ex & mask);
                    }
                }
                Some(Op::WNbaFromElem) => {
                    let idx = self.sigs[self.sig_idx(f[2], 0)] as i64;
                    let idx_x = if four {
                        self.sigs_xz[self.sig_idx(f[2], 0)]
                    } else {
                        0
                    };
                    if idx_x != 0 {
                        self.push_nba_wide_poison(f[1], f[4]);
                    } else {
                        let Some(r) = self.elem_ref(f[0], idx) else {
                            self.fault_pc = pc;
                if std::env::var_os("XEZIM_REF_DIAG").is_some() {
                    let insn = &self.p.insns[(b.start + pc) as usize];
                    eprintln!(
                        "[ref-diag] fault bi={bi} pc={pc} op={:?} f={:?}",
                        Op::from_code(insn.op),
                        insn.f
                    );
                }
                            return ST_FAULT;
                        };
                        if r.packed {
                            self.push_nba_wide_packed_src(f[1], &r);
                        } else {
                            self.push_nba_wide_sig(f[1], r.sig);
                        }
                    }
                }
                Some(Op::Nop) => {}
                None => {
                    self.fault_pc = pc;
                if std::env::var_os("XEZIM_REF_DIAG").is_some() {
                    let insn = &self.p.insns[(b.start + pc) as usize];
                    eprintln!(
                        "[ref-diag] fault bi={bi} pc={pc} op={:?} f={:?}",
                        Op::from_code(insn.op),
                        insn.f
                    );
                }
                    return ST_FAULT;
                }
            }
            if self.overflow {
                self.fault_pc = pc;
                if std::env::var_os("XEZIM_REF_DIAG").is_some() {
                    let insn = &self.p.insns[(b.start + pc) as usize];
                    eprintln!(
                        "[ref-diag] fault bi={bi} pc={pc} op={:?} f={:?}",
                        Op::from_code(insn.op),
                        insn.f
                    );
                }
                return ST_NBA_OVERFLOW;
            }
            if self.ram_overflow {
                self.fault_pc = pc;
                return ST_RAM_OVERFLOW;
            }
            pc = next;
        }
    }

    /// Splice the low `w` bits of wide register `s` into signal `sig` at `lo`;
    /// NBA variant queues the merged whole-signal snapshot instead of writing now.
    fn wide_range_store(&mut self, sig: u32, lo: u32, s: u32, w: u32, nba: bool) {
        let sw = self.p.signals[sig as usize].words;
        let mut merged: Vec<u32> = (0..sw)
            .map(|word| self.sigs[self.sig_idx(sig, word)])
            .collect();
        let mut pending_mask: Vec<u32> = vec![0; sw as usize];
        let mut merged_x: Vec<u32> = if self.p.four_state {
            (0..sw)
                .map(|word| self.sigs_xz[self.sig_idx(sig, word)])
                .collect()
        } else {
            Vec::new()
        };
        // Wide-source semantics: the value comes from the WIDE register bank
        // (Op::WRangeStore / Op::WRangeStoreNba). The narrow-source window
        // splice lives in `narrow_range_store_w` (Op::RangeStoreW).
        let chunks = words_for(w);
        for i in 0..chunks {
            let live = w - i * 32;
            let live = live.min(32);
            let val = wget32(&self.wregs[self.wreg_idx(s, 0)..], i * 32);
            wput32(&mut merged, lo + i * 32, val, live);
            wput32(&mut pending_mask, lo + i * 32, u32::MAX, live);
            if self.p.four_state {
                let xval = wget32(&self.wregs_xz[self.wreg_idx(s, 0)..], i * 32);
                wput32(&mut merged_x, lo + i * 32, xval, live);
            }
        }
        if nba {
            // Merge into an existing pending entry for this signal (the
            // kernels' `find_nba` semantics): repeated range stores in one
            // block must not grow the queue or the batch overflows where the
            // device path does not.
            let stride = self.nba_ref_entry_words();
            let mask_base = self.nba_mask_base();
            if let Some(slot) = self.nba_slot(sig) {
                let e = &mut self.nba[slot * stride..(slot + 1) * stride];
                for word in 0..sw as usize {
                    e[1 + word] = (e[1 + word] & !pending_mask[word])
                        | (merged[word] & pending_mask[word]);
                    e[mask_base + word] |= pending_mask[word];
                }
                if self.p.four_state {
                    let xe = &mut self.nba_xz[slot * stride..(slot + 1) * stride];
                    for word in 0..sw as usize {
                        xe[1 + word] = (xe[1 + word] & !pending_mask[word])
                            | (merged_x[word] & pending_mask[word]);
                        xe[mask_base + word] |= pending_mask[word];
                    }
                }
                return;
            }
            if self.nba_entries() >= self.p.nba_cap as usize {
                self.overflow = true;
                return;
            }
            self.nba.push(sig);
            for word in 0..self.p.reg_words {
                let v = if word < sw { merged[word as usize] } else { 0 };
                self.nba.push(v);
            }
            for word in 0..self.p.reg_words {
                let m = if word < sw {
                    pending_mask[word as usize]
                } else {
                    0
                };
                self.nba.push(m);
            }
            if self.p.four_state {
                self.nba_xz.push(sig);
                for word in 0..self.p.reg_words {
                    let x = if word < sw {
                        merged_x[word as usize]
                    } else {
                        0
                    };
                    self.nba_xz.push(x);
                }
                for word in 0..self.p.reg_words {
                    let m = if word < sw {
                        pending_mask[word as usize]
                    } else {
                        0
                    };
                    self.nba_xz.push(m);
                }
            }
        } else {
            for word in 0..sw {
                let idx = self.sig_idx(sig, word);
                if self.sigs[idx] != merged[word as usize] {
                    self.sigs[idx] = merged[word as usize];
                    self.changed = true;
                    self.mark_dirty(idx as u32);
                }
                if self.p.four_state && self.sigs_xz[idx] != merged_x[word as usize] {
                    self.sigs_xz[idx] = merged_x[word as usize];
                    self.changed = true;
                    self.mark_dirty(idx as u32);
                }
            }
        }
    }

    /// Splice the low `w` bits of narrow register `s` into signal `sig` at
    /// `lo`; the NBA variant queues the merged snapshot instead of writing live.
    fn narrow_range_store_w(&mut self, sig: u32, lo: u32, hi: u32, s: u32, mask: u32, nba: bool) {
        let four = self.p.four_state;
        let sw = self.p.signals[sig as usize].words;
        let w = hi - lo + 1;
        let live = w.min(32);
        let val = self.regs[s as usize] & mask;
        let xval = if four { self.rxz(s) & mask } else { 0 };
        let mut merged: Vec<u32> = (0..sw)
            .map(|word| self.sigs[self.sig_idx(sig, word)])
            .collect();
        let mut merged_x: Vec<u32> = if four {
            (0..sw)
                .map(|word| self.sigs_xz[self.sig_idx(sig, word)])
                .collect()
        } else {
            Vec::new()
        };
        let mut pending_mask: Vec<u32> = vec![0; sw as usize];
        wput32(&mut merged, lo, val, live);
        wput32(&mut pending_mask, lo, u32::MAX, live);
        if four {
            wput32(&mut merged_x, lo, xval, live);
        }
        if nba {
            let slot = self.nba_slot(sig);
            let stride = self.nba_ref_entry_words();
            let mask_base = self.nba_mask_base();
            if let Some(slot) = slot {
                let e = &mut self.nba[slot * stride..(slot + 1) * stride];
                wput32(&mut e[1..], lo, val, live);
                wput32(&mut e[mask_base..], lo, u32::MAX, live);
                if four {
                    let xe = &mut self.nba_xz[slot * stride..(slot + 1) * stride];
                    wput32(&mut xe[1..], lo, xval, live);
                    wput32(&mut xe[mask_base..], lo, u32::MAX, live);
                }
            } else {
                if self.nba_entries() >= self.p.nba_cap as usize {
                    self.overflow = true;
                    return;
                }
                self.nba.push(sig);
                for word in 0..self.p.reg_words {
                    let v = if word < sw { merged[word as usize] } else { 0 };
                    self.nba.push(v);
                }
                for word in 0..self.p.reg_words {
                    let m = if word < sw {
                        pending_mask[word as usize]
                    } else {
                        0
                    };
                    self.nba.push(m);
                }
                if four {
                    self.nba_xz.push(sig);
                    for word in 0..self.p.reg_words {
                        let x = if word < sw {
                            merged_x[word as usize]
                        } else {
                            0
                        };
                        self.nba_xz.push(x);
                    }
                    for word in 0..self.p.reg_words {
                        let m = if word < sw {
                            pending_mask[word as usize]
                        } else {
                            0
                        };
                        self.nba_xz.push(m);
                    }
                }
            }
        } else {
            for word in 0..sw {
                let idx = self.sig_idx(sig, word);
                if self.sigs[idx] != merged[word as usize] {
                    self.sigs[idx] = merged[word as usize];
                    self.changed = true;
                    self.mark_dirty(idx as u32);
                }
                if four && self.sigs_xz[idx] != merged_x[word as usize] {
                    self.sigs_xz[idx] = merged_x[word as usize];
                    self.changed = true;
                    self.mark_dirty(idx as u32);
                }
            }
        }
    }

    /// Fill signal `sig` window `lo..=hi` with the constant fill bit; NBA
    /// variant queues the merged whole-signal snapshot instead of writing now.
    /// The oracle tracks final values only: no dirty-mirror bookkeeping.
    fn wide_range_fill(&mut self, sig: u32, lo: u32, hi: u32, bit: bool, nba: bool) {
        let four = self.p.four_state;
        let sw = self.p.signals[sig as usize].words;
        let w = hi - lo + 1;
        let chunks = words_for(w);
        let fill = if bit { u32::MAX } else { 0 };
        if nba {
            let slot = self.nba_slot(sig);
            let stride = self.nba_ref_entry_words();
            let mask_base = self.nba_mask_base();
            if let Some(slot) = slot {
                {
                    let e = &mut self.nba[slot * stride..(slot + 1) * stride];
                    for i in 0..chunks {
                        let live = (w - i * 32).min(32);
                        wput32(&mut e[1..], lo + i * 32, fill, live);
                        wput32(&mut e[mask_base..], lo + i * 32, u32::MAX, live);
                    }
                }
                if four {
                    let xe = &mut self.nba_xz[slot * stride..(slot + 1) * stride];
                    for i in 0..chunks {
                        let live = (w - i * 32).min(32);
                        wput32(&mut xe[1..], lo + i * 32, 0, live);
                        wput32(&mut xe[mask_base..], lo + i * 32, u32::MAX, live);
                    }
                }
            } else {
                if self.nba_entries() >= self.p.nba_cap as usize {
                    self.overflow = true;
                    return;
                }
                let mut merged: Vec<u32> = (0..sw)
                    .map(|word| self.sigs[self.sig_idx(sig, word)])
                    .collect();
                let mut merged_x: Vec<u32> = if four {
                    (0..sw)
                        .map(|word| self.sigs_xz[self.sig_idx(sig, word)])
                        .collect()
                } else {
                    Vec::new()
                };
                let mut pending_mask: Vec<u32> = vec![0; sw as usize];
                for i in 0..chunks {
                    let live = (w - i * 32).min(32);
                    let bitpos = lo + i * 32;
                    wput32(&mut merged, bitpos, fill, live);
                    wput32(&mut pending_mask, bitpos, u32::MAX, live);
                    if four {
                        wput32(&mut merged_x, bitpos, 0, live);
                    }
                }
                self.nba.push(sig);
                for word in 0..self.p.reg_words {
                    let v = if word < sw { merged[word as usize] } else { 0 };
                    self.nba.push(v);
                }
                for word in 0..self.p.reg_words {
                    let m = if word < sw {
                        pending_mask[word as usize]
                    } else {
                        0
                    };
                    self.nba.push(m);
                }
                if four {
                    self.nba_xz.push(sig);
                    for word in 0..self.p.reg_words {
                        let x = if word < sw {
                            merged_x[word as usize]
                        } else {
                            0
                        };
                        self.nba_xz.push(x);
                    }
                    for word in 0..self.p.reg_words {
                        let m = if word < sw {
                            pending_mask[word as usize]
                        } else {
                            0
                        };
                        self.nba_xz.push(m);
                    }
                }
            }
        } else {
            let mut merged: Vec<u32> = (0..sw)
                .map(|word| self.sigs[self.sig_idx(sig, word)])
                .collect();
            let mut merged_x: Vec<u32> = if four {
                (0..sw)
                    .map(|word| self.sigs_xz[self.sig_idx(sig, word)])
                    .collect()
            } else {
                Vec::new()
            };
            for i in 0..chunks {
                let live = (w - i * 32).min(32);
                let bitpos = lo + i * 32;
                wput32(&mut merged, bitpos, fill, live);
                if four {
                    wput32(&mut merged_x, bitpos, 0, live);
                }
            }
            let mut touched = false;
            for word in 0..sw {
                let idx = self.sig_idx(sig, word);
                if self.sigs[idx] != merged[word as usize] {
                    self.sigs[idx] = merged[word as usize];
                    self.changed = true;
                    self.mark_dirty(idx as u32);
                }
                if four && self.sigs_xz[idx] != merged_x[word as usize] {
                    self.sigs_xz[idx] = merged_x[word as usize];
                    self.changed = true;
                    self.mark_dirty(idx as u32);
                }
            }
        }
    }

    /// Queue a dynamic-offset slice store to `sig`; NBA entry format mirrors
    /// the static wide/narrow snapshot split used by [`Self::wide_range_store`].
    fn dyn_range_store_nba(&mut self, sig: u32, lo: u32, val: u32, w: u32, xval: u32) {
        let meta = &self.p.signals[sig as usize];
        let sw = meta.words;
        let mut merged: Vec<u32> = (0..sw)
            .map(|word| self.sigs[self.sig_idx(sig, word)])
            .collect();
        let mut merged_x: Vec<u32> = (0..sw)
            .map(|word| {
                self.sigs_xz
                    .get(self.sig_idx(sig, word) as usize)
                    .copied()
                    .unwrap_or(0)
            })
            .collect();
        let mut pending_mask: Vec<u32> = vec![0; sw as usize];
        wput32(&mut merged, lo, val, w);
        wput32(&mut merged_x, lo, xval, w);
        wput32(&mut pending_mask, lo, u32::MAX, w);
        if self.nba_entries() >= self.p.nba_cap as usize {
            self.overflow = true;
            return;
        }
        if self.p.reg_words > 0 {
            self.nba.push(sig);
            self.nba_xz.push(sig);
            for word in 0..self.p.reg_words {
                let v = if word < sw { merged[word as usize] } else { 0 };
                let xv = if word < sw {
                    merged_x[word as usize]
                } else {
                    0
                };
                self.nba.push(v);
                self.nba_xz.push(xv);
            }
            for word in 0..self.p.reg_words {
                let m = if word < sw {
                    pending_mask[word as usize]
                } else {
                    0
                };
                self.nba.push(m);
                self.nba_xz.push(m);
            }
        } else {
            let lowmask = mask_of(w) << lo;
            self.push_nba_narrow(sig, merged[0], lowmask, merged_x[0]);
        }
    }

    /// Flag a signal-plane word whose value just changed: its comb readers
    /// become wavefront candidates. Writes land in `dirty_next`; the caller
    /// merges it into `dirty` at wavefront layer boundaries. `word` is the
    /// plane index (`sig_offset + word`), matching the pruning tables.
    fn mark_dirty(&mut self, word: u32) {
        if self.prune {
            let w = (word / 32) as usize;
            let bit = 1u32 << (word % 32);
            if self.dirty[w] & bit == 0 {
                self.dirty[w] |= bit;
                self.dirty_list.push(word);
            }
            self.round_changed = true;
        }
    }

    fn store_sig(&mut self, sig: u32, val: u32, mask: u32) {
        let idx = self.sig_idx(sig, 0);
        let nv = val & mask;
        if self.sigs[idx] != nv {
            self.sigs[idx] = nv;
            self.changed = true;
            self.mark_dirty(idx as u32);
        }
    }

    /// Mirror [`store_sig`] onto the parallel unknown-mask plane.
    fn store_sig_xz(&mut self, sig: u32, xval: u32, mask: u32) {
        let idx = self.sig_idx(sig, 0);
        let nx = xval & mask;
        if self.sigs_xz[idx] != nx {
            self.sigs_xz[idx] = nx;
            self.changed = true;
            self.mark_dirty(idx as u32);
        }
    }

    /// Element store mask from descriptor pool word 3.
    fn elem_mask(&self, off: u32) -> u32 {
        self.p
            .elem_words
            .get(off as usize + 3)
            .copied()
            .unwrap_or(u32::MAX)
    }

    fn push_nba_narrow(&mut self, sig: u32, val: u32, mask: u32, xval: u32) {
        if self.nba_entries() >= self.p.nba_cap as usize {
            self.overflow = true;
            return;
        }
        self.nba.push(sig);
        self.nba_xz.push(sig);
        if self.p.reg_words == 0 {
            self.nba.push(val);
            self.nba.push(mask);
            self.nba_xz.push(xval);
            self.nba_xz.push(mask);
        } else {
            // Wide programs commit every entry with the fixed stride
            // 1 + 2*reg_words, so a narrow write must be padded into that
            // layout: value and mask occupy word 0 of their planes, every
            // other word carries a zero mask and is never committed. The
            // kernels locate entry slots by offset and pad implicitly; this
            // append-mode reference has to match them explicitly, or later
            // entries shift and commit reads garbage as a packed target.
            self.nba.push(val);
            self.nba_xz.push(xval);
            for _ in 1..self.p.reg_words {
                self.nba.push(0);
                self.nba_xz.push(0);
            }
            self.nba.push(mask);
            self.nba_xz.push(mask);
            for _ in 1..self.p.reg_words {
                self.nba.push(0);
                self.nba_xz.push(0);
            }
        }
    }

    fn push_nba_wide(&mut self, sig: u32, src: u32) {
        if self.nba_entries() >= self.p.nba_cap as usize {
            self.overflow = true;
            return;
        }
        let sw = self.p.signals[sig as usize].words;
        self.nba.push(sig);
        self.nba_xz.push(sig);
        for word in 0..self.p.reg_words {
            let v = if word < sw {
                self.wreg_get(src, word)
            } else {
                0
            };
            let xv = if word < sw { self.wxz(src, word) } else { 0 };
            self.nba.push(v);
            self.nba_xz.push(xv);
        }
        for word in 0..self.p.reg_words {
            let m = if word < sw { u32::MAX } else { 0 };
            self.nba.push(m);
            self.nba_xz.push(m);
        }
    }

    fn push_nba_wide_sig(&mut self, target: u32, src: u32) {
        if self.nba_entries() >= self.p.nba_cap as usize {
            self.overflow = true;
            return;
        }
        let sw = self.p.signals[src as usize].words;
        self.nba.push(target);
        self.nba_xz.push(target);
        for word in 0..self.p.reg_words {
            let v = if word < sw {
                self.sigs[self.sig_idx(src, word)]
            } else {
                0
            };
            self.nba.push(v);
            let xv = if word < sw {
                self.sigs_xz
                    .get(self.sig_idx(src, word))
                    .copied()
                    .unwrap_or(0)
            } else {
                0
            };
            self.nba_xz.push(xv);
        }
        for word in 0..self.p.reg_words {
            let m = if word < sw { u32::MAX } else { 0 };
            self.nba.push(m);
            self.nba_xz.push(m);
        }
    }

    fn push_nba_wide_packed(&mut self, seg: u32, slot: u32, src: u32) {
        if self.nba_entries() >= self.p.nba_cap as usize {
            self.overflow = true;
            return;
        }
        let mw = self.seg_words(seg);
        let target = Self::packed_target(seg, slot);
        self.nba.push(target);
        self.nba_xz.push(target);
        for word in 0..self.p.reg_words {
            let v = if word < mw {
                self.wreg_get(src, word)
            } else {
                0
            };
            let xv = if word < mw { self.wxz(src, word) } else { 0 };
            self.nba.push(v);
            self.nba_xz.push(xv);
        }
        for word in 0..self.p.reg_words {
            let m = if word < mw { u32::MAX } else { 0 };
            self.nba.push(m);
            self.nba_xz.push(m);
        }
    }

    fn push_nba_wide_poison(&mut self, target: u32, two_state: u32) {
        if self.nba_entries() >= self.p.nba_cap as usize {
            self.overflow = true;
            return;
        }
        let sw = self.p.signals[target as usize].words;
        let poison_x = if two_state == 0 { u32::MAX } else { 0 };
        self.nba.push(target);
        self.nba_xz.push(target);
        for _word in 0..self.p.reg_words {
            self.nba.push(0);
        }
        for word in 0..self.p.reg_words {
            let m = if word < sw { u32::MAX } else { 0 };
            self.nba.push(m);
            self.nba_xz.push(poison_x & m);
        }
        for word in 0..self.p.reg_words {
            let m = if word < sw { u32::MAX } else { 0 };
            self.nba_xz.push(m);
        }
    }

    fn push_nba_wide_packed_src(&mut self, target: u32, r: &ElemRef) {
        if self.nba_entries() >= self.p.nba_cap as usize {
            self.overflow = true;
            return;
        }
        let mw = self.seg_words(r.seg);
        let base = self.mem_cell(r);
        self.nba.push(target);
        self.nba_xz.push(target);
        for word in 0..self.p.reg_words {
            let v = if word < mw {
                self.mem[base + word as usize]
            } else {
                0
            };
            self.nba.push(v);
            let xv = if word < mw {
                self.mem_xz.get(base + word as usize).copied().unwrap_or(0)
            } else {
                0
            };
            self.nba_xz.push(xv);
        }
        for word in 0..self.p.reg_words {
            let m = if word < mw { u32::MAX } else { 0 };
            self.nba.push(m);
            self.nba_xz.push(m);
        }
    }

    fn commit_nba(&mut self) {
        let stride = self.nba_ref_entry_words();
        let wide = self.p.reg_words > 0;
        let mask_base = self.nba_mask_base();
        // Snapshot: the commit loop calls mark_dirty, which needs &mut self.
        let nba_snapshot = self.nba.clone();
        let mut n_ent = 0u64;
        let mut n_w = 0u64;
        for entry in nba_snapshot.chunks(stride) {
            let sig = entry[0];
            n_ent += 1;
            if sig & ELEM_PACKED_FLAG != 0 {
                let seg = ((sig & !ELEM_PACKED_FLAG) >> PACKED_SEG_SHIFT) & (MEM_MAX_SEGS - 1);
                n_w += self.seg_words(seg) as u64;
            } else {
                n_w += self.p.signals[sig as usize].words as u64;
            }
            if sig & ELEM_PACKED_FLAG != 0 {
                let seg = ((sig & !ELEM_PACKED_FLAG) >> PACKED_SEG_SHIFT) & (MEM_MAX_SEGS - 1);
                let slot = sig & PACKED_SLOT_MASK;
                let mw = self.seg_words(seg);
                let base = self.mem_cell_packed(seg, slot);
                for word in 0..mw {
                    let idx = base + word as usize;
                    let live = self.mem[idx];
                    let pending = entry[1 + word as usize];
                    let mask = entry[mask_base + word as usize];
                    let merged = (live & !mask) | (pending & mask);
                    if merged != live {
                        self.ram_touch(idx);
                        self.mem[idx] = merged;
                    }
                }
                continue;
            }
            let offset = self.p.signals[sig as usize].offset;
            let sw = self.p.signals[sig as usize].words;
            if wide {
                for word in 0..sw {
                    let idx = (offset + word) as usize;
                    let live = self.sigs[idx];
                    let pending = entry[1 + word as usize];
                    let mask = entry[mask_base + word as usize];
                    let nv = (live & !mask) | (pending & mask);
                    if self.sigs[idx] != nv {
                        self.sigs[idx] = nv;
                        self.mark_dirty(idx as u32);
                    }
                }
            } else {
                let live = self.sigs[offset as usize];
                let pending = entry[1];
                let mask = entry[mask_base];
                let nv = (live & !mask) | (pending & mask);
                if self.sigs[offset as usize] != nv {
                    self.sigs[offset as usize] = nv;
                    self.mark_dirty(offset);
                }
            }
        }
        self.nba.clear();
        if self.p.four_state {
            let xz_snapshot = self.nba_xz.clone();
            for xentry in xz_snapshot.chunks(stride) {
                let sig = xentry[0];
                if sig & ELEM_PACKED_FLAG != 0 {
                    let seg = ((sig & !ELEM_PACKED_FLAG) >> PACKED_SEG_SHIFT) & (MEM_MAX_SEGS - 1);
                    n_w += self.seg_words(seg) as u64;
                } else {
                    n_w += self.p.signals[sig as usize].words as u64;
                }
                if sig & ELEM_PACKED_FLAG != 0 {
                    let seg = ((sig & !ELEM_PACKED_FLAG) >> PACKED_SEG_SHIFT) & (MEM_MAX_SEGS - 1);
                    let slot = sig & PACKED_SLOT_MASK;
                    let mw = self.seg_words(seg);
                    let base = self.mem_cell_packed(seg, slot);
                    for word in 0..mw {
                        let idx = base + word as usize;
                        let live = self.mem_xz[idx];
                        let pending = xentry[1 + word as usize];
                        let mask = xentry[mask_base + word as usize];
                        let merged = (live & !mask) | (pending & mask);
                        if merged != live {
                            self.ram_touch(idx);
                            self.mem_xz[idx] = merged;
                        }
                    }
                    continue;
                }
                let offset = self.p.signals[sig as usize].offset;
                let sw = self.p.signals[sig as usize].words;
                if wide {
                    for word in 0..sw {
                        let idx = (offset + word) as usize;
                        let live = self.sigs_xz[idx];
                        let pending = xentry[1 + word as usize];
                        let mask = xentry[mask_base + word as usize];
                        let nv = (live & !mask) | (pending & mask);
                        if self.sigs_xz[idx] != nv {
                            self.sigs_xz[idx] = nv;
                            self.mark_dirty(idx as u32);
                        }
                    }
                } else {
                    let live = self.sigs_xz[offset as usize];
                    let pending = xentry[1];
                    let mask = xentry[mask_base];
                    let nv = (live & !mask) | (pending & mask);
                    if self.sigs_xz[offset as usize] != nv {
                        self.sigs_xz[offset as usize] = nv;
                        self.mark_dirty(offset);
                    }
                }
            }
        }
        self.nba_xz.clear();
        self.dbg_nba_entries += n_ent;
        self.dbg_nba_words += n_w;
    }
}

fn n_layers_dbg(program: &Program) -> usize {
    program.max_comb_layer as usize
}

fn edge_plane_words(program: &Program) -> usize {
    ((program.signals.len() + 31) / 32).max(1)
}

fn edge_bit_at(state: &[u32], plane_words: usize, sig: u32, unknown: bool) -> bool {
    let word = (sig >> 5) as usize;
    let bit = sig & 31;
    let base = if unknown { plane_words } else { 0 };
    state.get(base + word).copied().unwrap_or(0) & (1 << bit) != 0
}

fn set_edge_bit_at(state: &mut [u32], plane_words: usize, sig: u32, unknown: bool, value: bool) {
    let word = (sig >> 5) as usize;
    let base = if unknown { plane_words } else { 0 };
    let Some(bits) = state.get_mut(base + word) else {
        return;
    };
    let mask = 1u32 << (sig & 31);
    if value {
        *bits |= mask;
    } else {
        *bits &= !mask;
    }
}

fn edge_bit(state: &[u32], plane_words: usize, sig: u32) -> bool {
    edge_bit_at(state, plane_words, sig, false)
}

fn set_edge_bit(state: &mut [u32], plane_words: usize, sig: u32, value: bool) {
    set_edge_bit_at(state, plane_words, sig, false, value);
}

fn reset_event_signal(event: u32) -> Option<(u32, u32)> {
    if event == 0 {
        return None;
    }
    Some((
        event & EVENT_RESET_SIG_MASK,
        (event >> EVENT_RESET_EDGE_SHIFT) & 3,
    ))
}

fn known_scalar_lsb(sigs: &[u32], xz: Option<&[u32]>, offset: usize) -> Option<bool> {
    if let Some(mask) = xz
        && mask.get(offset).copied().unwrap_or(0) != 0
    {
        return None;
    }
    sigs.get(offset).map(|v| v & 1 == 1)
}

/// Run one lane for `cycles` cycles without preloaded commands.
pub fn run_lane(program: &Program, init: &[u32], cycles: u32) -> RefRun {
    run_lane_with_commands(program, init, cycles, &[])
}

/// Run one lane after applying validated per-cycle pokes and recording expected-value
/// check failures. Pokes apply before the cycle's clocked blocks; checks compare the
/// settled signal image after that cycle.
pub fn run_lane_with_commands(
    program: &Program,
    init: &[u32],
    cycles: u32,
    commands: &[Command],
) -> RefRun {
    // Wavefront pruning: comb blocks grouped by topological layer, executing
    // a block only when one of its read signals changed since its readers
    // last ran. Requires an acyclic network (pruning tables present) and no
    // XEZIM_NO_PRUNE override; otherwise the layered/legacy full-block settle
    // below runs instead.
    let prune = !program.layer_blocks.is_empty()
        && std::env::var_os("XEZIM_NO_PRUNE").is_none()
        && std::env::var_os("XEZIM_REF_NO_PRUNE").is_none();
    let dirty_words = (program.sig_stride as usize + 31) / 32;
    let mut sigs = vec![0u32; program.sig_stride as usize];
    for sig in 0..program.signals.len() {
        let meta = &program.signals[sig];
        for word in 0..meta.words {
            let idx = (meta.offset + word) as usize;
            let v = init.get(idx).copied().unwrap_or(0);
            sigs[idx] = v & top_word_mask(meta.width, word);
        }
    }
    let wreg_stride = program.wreg_stride() as usize;
    let sigs_xz = if program.four_state {
        program.sig_xz_init.clone()
    } else {
        Vec::new()
    };
    let mem_xz = if program.four_state {
        program.mem_xz_init.clone()
    } else {
        Vec::new()
    };
    let mut lane = Lane {
        p: program,
        sigs,
        mem: program.mem_init.clone(),
        regs: vec![0u32; program.num_regs as usize],
        wregs: vec![0u32; wreg_stride],
        nba: Vec::with_capacity(program.nba_cap as usize * (if program.reg_words == 0 { 3 } else { 1 + 2 * program.reg_words as usize })),
        sigs_xz,
        regs_xz: vec![0u32; program.num_regs as usize],
        wregs_xz: vec![0u32; wreg_stride],
        mem_xz,
        nba_xz: Vec::with_capacity(program.nba_cap as usize * (if program.reg_words == 0 { 3 } else { 1 + 2 * program.reg_words as usize })),
        changed: false,
        overflow: false,
        ram_seen: vec![0u8; program.ram_pages() as usize],
        ram_count: 0,
        ram_overflow: false,
        fault_pc: 0,
        settle_watch: Vec::new(),
        dirty: vec![0u32; dirty_words],
        dirty_list: Vec::new(),
        prune,
        round_changed: false,
        dbg_nba_entries: 0,
        dbg_nba_words: 0,
        dbg_block_runs: 0,
        dbg_insns: 0,
        dbg_exec: 0,
        dbg_ops: vec![0u64; 128],
    };
    let n_clocked = program.clocked_blocks().count() as u32;
    // One-pass settle: comb blocks in topological (layer, block-id) order so
    // every block runs exactly once per cycle for acyclic comb networks.
    // Cycle designs, un-layered programs or XEZIM_NO_TOPO keep the legacy
    // block-id order (bit-identical to the pre-layering behavior).
    let settle_seq: Vec<u32> = if program.has_comb_cycle
        || program.settle_order.is_empty()
        || std::env::var_os("XEZIM_NO_TOPO").is_some()
    {
        (n_clocked..program.blocks.len() as u32).collect()
    } else {
        program.settle_order.clone()
    };
    // Per-cycle settle iteration counts, reported by XEZIM_SETTLE_STATS.
    let mut settle_iters: Vec<u32> = Vec::new();
    // Per-cycle wavefront activations (blocks actually executed); only
    // collected when pruning is on.
    let mut settle_actives: Vec<u64> = Vec::new();
    let mut dbg_acyc = 0u64;
    let mut dbg_cyc = 0u64;
    let mut dbg_passes = 0u64;
    let mut dbg_rounds = 0u64;
    let mut dbg_clk_exec = 0u64;
    let mut dbg_cyc_exec = 0u64;
    let mut dbg_all_exec = 0u64;
    let mut dbg_layer_runs: Vec<u64> = Vec::new();
    let mut dbg_layer_passes: Vec<u64> = Vec::new();
    let event_mode = program.event_mode();
    let edge_plane = edge_plane_words(program);
    let mut edge_state = vec![0u32; program.edge_state_words() as usize];
    if event_mode {
        for sig in 0..program.signals.len() as u32 {
            let meta = &program.signals[sig as usize];
            let idx = meta.offset as usize;
            let unknown = program.four_state && lane.sigs_xz[idx] != 0;
            if unknown {
                set_edge_bit_at(&mut edge_state, edge_plane, sig, true, true);
            } else {
                set_edge_bit(&mut edge_state, edge_plane, sig, lane.sigs[idx] & 1 == 1);
            }
        }
    }
    let mut status = ST_OK;
    let mut fault = u32::MAX;
    let mut done = 0u32;
    let mut check_failures = Vec::new();
    'cycles: for cycle in 0..cycles {
        for cmd in commands {
            let Command::Poke { value, .. } = cmd else {
                continue;
            };
            if cmd.cycle() != cycle {
                continue;
            }
            let meta = &program.signals[cmd.signal() as usize];
            let idx = (meta.offset + cmd.word()) as usize;
            let mask = cmd.mask();
            let nv = (lane.sigs[idx] & !mask) | (value & mask);
            if lane.sigs[idx] != nv {
                lane.sigs[idx] = nv;
                lane.mark_dirty(idx as u32);
            }
            if program.four_state {
                lane.sigs_xz[idx] &= !mask;
            }
        }

        lane.nba.clear();
        lane.nba_xz.clear();
        lane.overflow = false;
        let exec_cycle_start = lane.dbg_exec;
        let exec_clk_start = lane.dbg_exec;
        for k in 0..n_clocked {
            if event_mode {
                let block = &program.blocks[k as usize];
                let clock_xz = if program.four_state {
                    Some(lane.sigs_xz.as_slice())
                } else {
                    None
                };
                let mut fires = false;
                if block.edge != 0 && block.clock_sig != u32::MAX {
                    let clock_offset = program.signals[block.clock_sig as usize].offset as usize;
                    if let Some(current) = known_scalar_lsb(&lane.sigs, clock_xz, clock_offset) {
                        let previous = edge_bit(&edge_state, edge_plane, block.clock_sig);
                        let previous_unknown =
                            edge_bit_at(&edge_state, edge_plane, block.clock_sig, true);
                        fires |= match block.edge {
                            1 => current && (!previous || previous_unknown),
                            2 => !current && (previous || previous_unknown),
                            _ => false,
                        };
                    }
                }
                if let Some((reset_sig, reset_edge)) = reset_event_signal(block.event) {
                    let reset_offset = program.signals[reset_sig as usize].offset as usize;
                    let reset_xz = if program.four_state {
                        Some(lane.sigs_xz.as_slice())
                    } else {
                        None
                    };
                    if let Some(current) = known_scalar_lsb(&lane.sigs, reset_xz, reset_offset) {
                        let previous = edge_bit(&edge_state, edge_plane, reset_sig);
                        let previous_unknown =
                            edge_bit_at(&edge_state, edge_plane, reset_sig, true);
                        fires |= match reset_edge {
                            RESET_EDGE_POSEDGE => current && (!previous || previous_unknown),
                            RESET_EDGE_NEGEDGE => !current && (previous || previous_unknown),
                            RESET_EDGE_ANY => previous_unknown || previous != current,
                            _ => false,
                        };
                        // A reset already active at time zero has no preceding
                        // edge. The first GPU/CPU cycle evaluates its active
                        // level once; later assertion/release is edge driven.
                        if cycle == 0 {
                            fires |= match reset_edge {
                                RESET_EDGE_POSEDGE => current,
                                RESET_EDGE_NEGEDGE => !current,
                                _ => false,
                            };
                        }
                    }
                }
                if !fires {
                    continue;
                }
            }
            let rc = lane.run_block(k);
            if rc != ST_OK {
                status = rc;
                fault = lane.fault_pc;
                break 'cycles;
            }
        }
        lane.commit_nba();
        if lane.ram_overflow {
            status = ST_RAM_OVERFLOW;
            fault = lane.fault_pc;
            break 'cycles;
        }
        dbg_clk_exec += lane.dbg_exec - exec_clk_start;
        let mut settled = false;
        let mut settle_it = 0u32;
        let mut active_blocks = 0u64;
        let mut c_acyc = 0u64;
        let mut c_cyc = 0u64;
        let mut c_passes = 0u64;
        let mut c_rounds = 0u64;
        // The packed time-zero image carries CPU-side values for registers
        // only; comb outputs stay unmaterialized (0) until first evaluated.
        // The legacy full-block settle rebuilt them on the first pass; the
        // wavefront does the same once, on cycle 0.
        let first_settle = cycle == 0;
        if prune {
            // Wavefront settle mirroring the GPU kernels: layers in SCC
            // condensation order; each layer runs only blocks woken by dirty
            // plane words through the reverse (word -> readers) index. A layer
            // holding a cyclic SCC component iterates its active list to a
            // local fixed point before the sweep continues. The sweep repeats
            // only when a late event wakes a block in an already-passed layer.
            let n_blocks = program.blocks.len();
            let n_layers = program.max_comb_layer as usize;
            let mut layer_active: Vec<Vec<u32>> = vec![Vec::new(); n_layers];
            let mut seen = vec![false; n_blocks];
            let mut layer_cyclic = vec![false; n_layers];
            if dbg_layer_runs.len() < n_layers {
                dbg_layer_runs.resize(n_layers, 0);
                dbg_layer_passes.resize(n_layers, 0);
            }
            for layer in 0..n_layers {
                let lo = program.layer_block_offs[layer] as usize;
                let hi = program.layer_block_offs[layer + 1] as usize;
                for &k in &program.layer_blocks[lo..hi] {
                    let k = k as usize;
                    if (program.cycle_member_bits[k / 32] >> (k % 32)) & 1 != 0 {
                        layer_cyclic[layer] = true;
                    }
                }
            }
            let mut round = 0u32;
            let mut settled_ok = false;
            'wave: loop {
                round += 1;
                c_rounds += 1;
                if round > program.max_settle {
                    break;
                }
                for v in layer_active.iter_mut() {
                    v.clear();
                }
                seen.fill(false);
                let mut late = false;
                // Seed: the first settle evaluates every comb block (packed
                // time-zero images leave comb outputs unmaterialized);
                // runtime-index readers stay permanently active.
                if first_settle {
                    for layer in 0..n_layers {
                        let lo = program.layer_block_offs[layer] as usize;
                        let hi = program.layer_block_offs[layer + 1] as usize;
                        for &k in &program.layer_blocks[lo..hi] {
                            let ki = k as usize;
                            if !seen[ki] {
                                seen[ki] = true;
                                layer_active[layer].push(k);
                            }
                        }
                    }
                }
                for (bi, w) in program.dynamic_read_bits.iter().enumerate() {
                    let mut bits = *w;
                    while bits != 0 {
                        let bit = bits.trailing_zeros();
                        let b = (bi * 32) as u32 + bit;
                        let bi2 = b as usize;
                        if bi2 < n_blocks && !seen[bi2] {
                            seen[bi2] = true;
                            let l = program.block_layer[bi2] as usize;
                            layer_active[l].push(b);
                        }
                        bits &= bits - 1;
                    }
                }
                let mut cursor = 0usize;
                let mut failed = false;
                for layer in 0..n_layers {
                    while cursor < lane.dirty_list.len() {
                        let pw = lane.dirty_list[cursor] as usize;
                        cursor += 1;
                        if pw + 1 >= program.word_readers_offs.len() {
                            continue;
                        }
                        let r0 = program.word_readers_offs[pw] as usize;
                        let r1 = program.word_readers_offs[pw + 1] as usize;
                        for &b in &program.word_readers[r0..r1] {
                            let bi = b as usize;
                            if seen[bi] {
                                continue;
                            }
                            seen[bi] = true;
                            let l = program.block_layer[bi] as usize;
                            if l < layer {
                                late = true;
                            }
                            layer_active[l].push(b);
                        }
                    }
                    if layer_active[layer].is_empty() {
                        continue;
                    }
                    if layer_cyclic[layer] {
                        let mut inner = 0u32;
                        loop {
                            let n0 = layer_active[layer].len();
                            if n0 == 0 {
                                break;
                            }
                            inner += 1;
                            c_passes += 1;
                            dbg_layer_passes[layer] += 1;
                            if inner > program.max_settle {
                                failed = true;
                                break;
                            }
                            let snap_v = lane.sigs.clone();
                            let snap_x = if program.four_state {
                                lane.sigs_xz.clone()
                            } else {
                                Vec::new()
                            };
                            for idx in 0..n0 {
                                let k = layer_active[layer][idx];
                                active_blocks += 1;
                                c_cyc += 1;
                                dbg_layer_runs[layer] += 1;
                                let rc = lane.run_block(k);
                                if rc != ST_OK {
                                    status = rc;
                                    fault = lane.fault_pc;
                                    break 'wave;
                                }
                            }
                            // Delta pass: re-wake only blocks reading words
                            // whose net value changed in this pass.
                            for idx in 0..n0 {
                                let b = layer_active[layer][idx] as usize;
                                seen[b] = false;
                            }
                            layer_active[layer].clear();
                            let pstride = program.sig_stride as usize;
                            for w in 0..pstride {
                                let changed = lane.sigs[w] != snap_v[w]
                                    || (program.four_state && lane.sigs_xz[w] != snap_x[w]);
                                if !changed || w + 1 >= program.word_readers_offs.len() {
                                    continue;
                                }
                                let r0 = program.word_readers_offs[w] as usize;
                                let r1 = program.word_readers_offs[w + 1] as usize;
                                for &b in &program.word_readers[r0..r1] {
                                    let bi = b as usize;
                                    if seen[bi] {
                                        continue;
                                    }
                                    seen[bi] = true;
                                    let l = program.block_layer[bi] as usize;
                                    if l < layer {
                                        late = true;
                                    }
                                    layer_active[l].push(b);
                                }
                            }
                            if layer_active[layer].is_empty() {
                                break;
                            }
                        }
                        if failed {
                            break;
                        }
                        cursor = lane.dirty_list.len();
                    } else {
                        let n0 = layer_active[layer].len();
                        for idx in 0..n0 {
                            let k = layer_active[layer][idx];
                            active_blocks += 1;
                            c_acyc += 1;
                            dbg_layer_runs[layer] += 1;
                            let rc = lane.run_block(k);
                            if rc != ST_OK {
                                status = rc;
                                fault = lane.fault_pc;
                                break 'wave;
                            }
                        }
                        while cursor < lane.dirty_list.len() {
                            let pw = lane.dirty_list[cursor] as usize;
                            cursor += 1;
                            if pw + 1 >= program.word_readers_offs.len() {
                                continue;
                            }
                            let r0 = program.word_readers_offs[pw] as usize;
                            let r1 = program.word_readers_offs[pw + 1] as usize;
                            for &b in &program.word_readers[r0..r1] {
                                let bi = b as usize;
                                if seen[bi] {
                                    continue;
                                }
                                seen[bi] = true;
                                let l = program.block_layer[bi] as usize;
                                if l < layer {
                                    late = true;
                                }
                                layer_active[l].push(b);
                            }
                        }
                    }
                }
                if failed {
                    break;
                }
                if !late {
                    settled_ok = true;
                    break;
                }
            }
            settled = settled_ok;
            settle_it = round;
            lane.dirty.fill(0);
            lane.dirty_list.clear();
            if std::env::var_os("XEZIM_SETTLE_STATS").is_some() {
                settle_actives.push(active_blocks);
                dbg_acyc += c_acyc;
                dbg_cyc += c_cyc;
                dbg_passes += c_passes;
                dbg_rounds += c_rounds;
                dbg_all_exec += lane.dbg_exec - exec_cycle_start;
            }
        } else {
            // Snapshot of the signal plane taken at the top of each settle pass:
            // convergence is the NET change over the pass, so a clear-then-rewrite
            // block's intermediate stores cannot fake progress (the Ibex
            // mhpmevent loop). Combinational writes to packed RAM are refused at
            // admission, so the mem plane cannot change during settle.
            let mut settle_snapshot: Vec<u32> = Vec::with_capacity(lane.sigs.len());
            for _ in 0..program.max_settle {
                settle_it += 1;
                lane.changed = false;
                if std::env::var_os("XEZIM_SETTLE_DIAG").is_none() {
                    settle_snapshot.clear();
                    settle_snapshot.extend_from_slice(&lane.sigs);
                }
                for &k in &settle_seq {
                    let rc = lane.run_block(k);
                    if rc != ST_OK {
                        status = rc;
                        fault = lane.fault_pc;
                        break 'cycles;
                    }
                }
                if std::env::var_os("XEZIM_SETTLE_DIAG").is_none() {
                    lane.changed = settle_snapshot != lane.sigs;
                }
                if !lane.changed {
                    settled = true;
                    break;
                }
                if std::env::var_os("XEZIM_SETTLE_DIAG").is_some() && settle_it <= 6 {
                    let mut counts: std::collections::BTreeMap<u32, usize> =
                        std::collections::BTreeMap::new();
                    for sg in &lane.settle_watch {
                        *counts.entry(*sg).or_insert(0) += 1;
                    }
                    let top: Vec<_> = counts.iter().rev().take(8).collect();
                    eprintln!(
                        "[settle-diag] it={settle_it} changed={:?}",
                        top
                    );
                }
                lane.settle_watch.clear();
            }
        }
        if std::env::var_os("XEZIM_SETTLE_STATS").is_some() {
            settle_iters.push(settle_it);
        }
        if !settled {
            if status == ST_OK {
                status = ST_SETTLE;
            }
            break;
        }
        lane.settle_watch.clear();
        if event_mode {
            for k in 0..n_clocked {
                let block = &program.blocks[k as usize];
                let update = |sig: u32, state: &mut [u32]| {
                    if sig == u32::MAX {
                        return;
                    }
                    let offset = program.signals[sig as usize].offset as usize;
                    let xz = if program.four_state {
                        Some(lane.sigs_xz.as_slice())
                    } else {
                        None
                    };
                    match known_scalar_lsb(&lane.sigs, xz, offset) {
                        Some(value) => {
                            set_edge_bit_at(state, edge_plane, sig, true, false);
                            set_edge_bit(state, edge_plane, sig, value);
                        }
                        None => {
                            set_edge_bit_at(state, edge_plane, sig, true, true);
                        }
                    }
                };
                update(block.clock_sig, &mut edge_state);
                if let Some((reset_sig, _)) = reset_event_signal(block.event) {
                    update(reset_sig, &mut edge_state);
                }
            }
        }
        for cmd in commands {
            if cmd.cycle() != cycle {
                continue;
            }
            let Command::Check {
                expected,
                signal,
                word,
                mask,
                ..
            } = cmd
            else {
                continue;
            };
            let meta = &program.signals[*signal as usize];
            let idx = (meta.offset + word) as usize;
            let actual = lane.sigs[idx] & mask;
            let expected = expected & mask;
            if actual != expected {
                check_failures.push(CheckFailure {
                    cycle,
                    signal: *signal,
                    word: *word,
                    expected,
                    actual,
                    mask: *mask,
                });
            }
        }
        done += 1;
    }
    if std::env::var_os("XEZIM_SETTLE_STATS").is_some() && !settle_iters.is_empty() {
        let mut hist: std::collections::BTreeMap<u32, u64> = std::collections::BTreeMap::new();
        for &it in &settle_iters {
            *hist.entry(it).or_insert(0) += 1;
        }
        let sum: u64 = settle_iters.iter().map(|&i| i as u64).sum();
        let n_comb = program.blocks.len() as u64 - n_clocked as u64;
        let active_sum: u64 = settle_actives.iter().sum();
        eprintln!(
            "[settle-stats] cycles={} mean={:.3} max={} topo={} hist={:?} prune={} n_comb={} active_mean={:.1} active_ratio={:.3} acyc_mean={:.1} cyc_mean={:.1} passes_mean={:.2} rounds_mean={:.2}",
            settle_iters.len(),
            sum as f64 / settle_iters.len() as f64,
            *settle_iters.iter().max().unwrap_or(&0),
            program.settle_order.len(),
            hist,
            prune,
            n_comb,
            if settle_actives.is_empty() { 0.0 } else { active_sum as f64 / settle_actives.len() as f64 },
            if settle_actives.is_empty() || n_comb == 0 {
                0.0
            } else {
                (active_sum as f64 / settle_actives.len() as f64) / n_comb as f64
            },
            dbg_acyc as f64 / settle_iters.len().max(1) as f64,
            dbg_cyc as f64 / settle_iters.len().max(1) as f64,
            dbg_passes as f64 / settle_iters.len().max(1) as f64,
            dbg_rounds as f64 / settle_iters.len().max(1) as f64,
        );
        let n_cyc_static: u64 = {
            let mut tot = 0u64;
            for (bi, b) in program.blocks.iter().enumerate() {
                if (program.cycle_member_bits.get(bi / 32).copied().unwrap_or(0) >> (bi % 32)) & 1 != 0 {
                    tot += b.len as u64;
                }
            }
            tot
        };
        let n_clk_static: u64 = program
            .blocks
            .iter()
            .take(n_clocked as usize)
            .map(|b| b.len as u64)
            .sum();
        let n_cyc_blocks: u64 = program
            .cycle_member_bits
            .iter()
            .map(|w| w.count_ones() as u64)
            .sum();
        eprintln!(
            "[work-stats] blocks_mean={:.1} insns_mean={:.1} clocked_static={} insns ({} blocks) cyc_static={} insns ({} blocks) total_static={}",
            lane.dbg_block_runs as f64 / settle_iters.len().max(1) as f64,
            lane.dbg_insns as f64 / settle_iters.len().max(1) as f64,
            n_clk_static,
            n_clocked,
            n_cyc_static,
            n_cyc_blocks,
            program.insns.len(),
        );
        let ncyc = settle_iters.len().max(1) as f64;
        eprintln!(
            "[dyn-stats] clk_exec={:.1} ac_exec={:.1} cyc_exec={:.1} total_exec={:.1} per_cycle",
            dbg_clk_exec as f64 / ncyc,
            dbg_all_exec.saturating_sub(dbg_clk_exec).saturating_sub(dbg_cyc_exec) as f64 / ncyc,
            dbg_cyc_exec as f64 / ncyc,
            dbg_all_exec as f64 / ncyc,
        );
        if n_layers_dbg(&program) > 0 {
            let per: Vec<String> = (0..dbg_layer_runs.len())
                .filter(|&l| dbg_layer_runs[l] > 0)
                .map(|l| {
                    format!(
                        "L{}:runs={}/passes={}",
                        l,
                        dbg_layer_runs[l] as f64 / settle_iters.len().max(1) as f64,
                        dbg_layer_passes[l] as f64 / settle_iters.len().max(1) as f64
                    )
                })
                .collect();
            eprintln!("[layer-runs] {}", per.join(" "));
        }
        {
            let total: u64 = lane.dbg_ops.iter().sum::<u64>().max(1);
            let mut idx: Vec<usize> = (0..lane.dbg_ops.len()).collect();
            idx.sort_by_key(|&i| std::cmp::Reverse(lane.dbg_ops[i]));
            let top: Vec<String> = idx
                .into_iter()
                .take(18)
                .filter(|&i| lane.dbg_ops[i] > 0)
                .map(|i| {
                    let name = crate::compiler::gpu::ir::Op::from_code(i as u32)
                        .map(|o| format!("{o:?}"))
                        .unwrap_or_else(|| format!("?{i}"));
                    format!(
                        "{name}:{:.1}({:.0}%)",
                        lane.dbg_ops[i] as f64 / settle_iters.len().max(1) as f64,
                        100.0 * lane.dbg_ops[i] as f64 / total as f64
                    )
                })
                .collect();
            eprintln!("[op-stats] {}", top.join(" "));
        }
        eprintln!(
            "[nba-stats] entries_mean={:.1} words_mean={:.1} (over {} cycles)",
            lane.dbg_nba_entries as f64 / settle_iters.len().max(1) as f64,
            lane.dbg_nba_words as f64 / settle_iters.len().max(1) as f64,
            settle_iters.len()
        );
    }
    RefRun {
        signals: lane.sigs,
        mem: lane.mem,
        outcome: Some(Outcome {
            status,
            fault_pc: fault,
            cycles: done,
        }),
        check_failures,
        signals_xz: if program.four_state {
            Some(lane.sigs_xz)
        } else {
            None
        },
        mem_xz: if program.four_state {
            Some(lane.mem_xz)
        } else {
            None
        },
    }
}
