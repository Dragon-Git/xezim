//! Rust oracle for the GPU program: a scalar per-lane interpreter that must
//! match both WGSL kernels word-for-word. The shaders port every arm here; any
//! semantic change must be mirrored in `shader.wgsl` and `shader_mem.wgsl`.

use super::ir::{Op, Program, words_for};

pub const ST_OK: u32 = 0;
pub const ST_FAULT: u32 = 1;
pub const ST_SETTLE: u32 = 2;
pub const ST_NBA_OVERFLOW: u32 = 3;
pub const ST_DIVERGED: u32 = 4;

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
    pub outcome: Option<Outcome>,
}

fn mask_of(w: u32) -> u32 {
    if w >= 32 { u32::MAX } else { (1u32 << w) - 1 }
}

/// Live mask of `word` within a `w`-bit value (little-endian `u32` words).
fn top_word_mask(w: u32, word: u32) -> u32 {
    let words = words_for(w);
    if word + 1 < words {
        u32::MAX
    } else {
        let live = w - (words - 1) * 32;
        if live >= 32 { u32::MAX } else { (1u32 << live) - 1 }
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

struct Lane<'a> {
    p: &'a Program,
    /// Per-lane signal image, lane-major words: `sig_word(sig, word)`.
    sigs: Vec<u32>,
    /// Narrow register bank.
    regs: Vec<u32>,
    /// Wide register bank image: `wreg_word(r, word)`, empty when narrow-only.
    wregs: Vec<u32>,
    /// NBA queue entries; flat, `Program::nba_entry_words` words per entry.
    nba: Vec<u32>,
    changed: bool,
    overflow: bool,
    fault_pc: u32,
}

impl<'a> Lane<'a> {
    fn sig_idx(&self, sig: u32, word: u32) -> usize {
        self.p.signals[sig as usize].offset as usize + word as usize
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

    fn nba_mask_base(&self) -> usize {
        let value_words = if self.p.reg_words == 0 {
            1
        } else {
            self.p.reg_words as usize
        };
        1 + value_words
    }

    /// Copy the whole wide register image of `src` into `dst`.
    fn wcopy(&mut self, dst: u32, src: u32) {
        let rw = self.p.reg_words;
        for word in 0..rw {
            let v = self.wreg_get(src, word);
            self.wreg_set(dst, word, v);
        }
    }

    /// Mask `wreg[r]` to its `w`-bit width: top word masked, higher words zero.
    fn wmask_top(&mut self, reg: u32, w: u32) {
        let rw = self.p.reg_words;
        for word in 0..rw {
            let idx = self.wreg_idx(reg, word);
            self.wregs[idx] &= top_word_mask(w, word);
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
        let stride = self.p.nba_entry_words() as usize;
        self.nba.len() / stride
    }

    fn nba_slot(&self, sig: u32) -> Option<usize> {
        let stride = self.p.nba_entry_words() as usize;
        self.nba.chunks(stride).position(|entry| entry[0] == sig)
    }

    fn run_block(&mut self, bi: u32) -> u32 {
        let b = &self.p.blocks[bi as usize];
        let mut pc = 0u32;
        let mut steps = 0u32;
        loop {
            if pc >= b.len {
                return ST_OK;
            }
            steps += 1;
            if steps > 1_048_576 {
                self.fault_pc = pc;
                return ST_DIVERGED;
            }
            let insn = self.p.insns[(b.start + pc) as usize];
            let f = insn.f;
            let mut next = pc + 1;
            match Op::from_code(insn.op) {
                Some(Op::Halt) => return ST_OK,
                Some(Op::Const) => self.regs[f[0] as usize] = f[1],
                Some(Op::LoadSig) => self.regs[f[0] as usize] = self.sigs[self.sig_idx(f[1], 0)],
                Some(Op::SigBit) => {
                    let base = self.sig_idx(f[1], 0);
                    self.regs[f[0] as usize] = (self.sigs[base] >> f[2]) & 1
                }
                Some(Op::SigRange) => {
                    let base = self.sig_idx(f[1], 0);
                    self.regs[f[0] as usize] = (self.sigs[base] >> f[2]) & f[3]
                }
                Some(Op::Bit) => self.regs[f[0] as usize] = (self.regs[f[1] as usize] >> f[2]) & 1,
                Some(Op::Range) => {
                    self.regs[f[0] as usize] = (self.regs[f[1] as usize] >> f[2]) & f[3]
                }
                Some(Op::Xor) => {
                    self.regs[f[0] as usize] = self.regs[f[1] as usize] ^ self.regs[f[2] as usize]
                }
                Some(Op::And) => {
                    self.regs[f[0] as usize] = self.regs[f[1] as usize] & self.regs[f[2] as usize]
                }
                Some(Op::Or) => {
                    self.regs[f[0] as usize] = self.regs[f[1] as usize] | self.regs[f[2] as usize]
                }
                Some(Op::Not) => self.regs[f[0] as usize] = !self.regs[f[1] as usize] & f[2],
                Some(Op::XorC) => self.regs[f[0] as usize] = self.regs[f[1] as usize] ^ f[2],
                Some(Op::EqC) => {
                    self.regs[f[0] as usize] = u32::from(self.regs[f[1] as usize] == f[2])
                }
                Some(Op::Add) => {
                    self.regs[f[0] as usize] =
                        self.regs[f[1] as usize].wrapping_add(self.regs[f[2] as usize]) & f[3]
                }
                Some(Op::Sub) => {
                    self.regs[f[0] as usize] =
                        self.regs[f[1] as usize].wrapping_sub(self.regs[f[2] as usize]) & f[3]
                }
                Some(Op::Mul) => {
                    self.regs[f[0] as usize] =
                        self.regs[f[1] as usize].wrapping_mul(self.regs[f[2] as usize]) & f[3]
                }
                Some(Op::Mod) | Some(Op::Div) => {
                    let rhs = self.regs[f[2] as usize];
                    if rhs == 0 {
                        self.fault_pc = pc;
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
                }
                Some(Op::Shr) => {
                    let amt = self.regs[f[2] as usize];
                    self.regs[f[0] as usize] = if amt >= f[3] {
                        0
                    } else {
                        self.regs[f[1] as usize] >> amt
                    };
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
                    } else {
                        let vac = w - amt;
                        ((v >> amt) | (mask_of(amt) << vac)) & m
                    };
                }
                Some(Op::Eq) => {
                    self.regs[f[0] as usize] =
                        u32::from(self.regs[f[1] as usize] == self.regs[f[2] as usize])
                }
                Some(Op::Neq) => {
                    self.regs[f[0] as usize] =
                        u32::from(self.regs[f[1] as usize] != self.regs[f[2] as usize])
                }
                Some(Op::Lt) => {
                    self.regs[f[0] as usize] =
                        u32::from(self.regs[f[1] as usize] < self.regs[f[2] as usize])
                }
                Some(Op::Leq) => {
                    self.regs[f[0] as usize] =
                        u32::from(self.regs[f[1] as usize] <= self.regs[f[2] as usize])
                }
                Some(Op::Gt) => {
                    self.regs[f[0] as usize] =
                        u32::from(self.regs[f[1] as usize] > self.regs[f[2] as usize])
                }
                Some(Op::Geq) => {
                    self.regs[f[0] as usize] =
                        u32::from(self.regs[f[1] as usize] >= self.regs[f[2] as usize])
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
                }
                Some(Op::Sel) => {
                    let v = if self.regs[f[1] as usize] != 0 {
                        self.regs[f[2] as usize]
                    } else {
                        self.regs[f[3] as usize]
                    };
                    self.regs[f[0] as usize] = v & f[4];
                }
                Some(Op::LogNot) => {
                    self.regs[f[0] as usize] = u32::from(self.regs[f[1] as usize] == 0)
                }
                Some(Op::LogAnd) => {
                    let x = self.regs[f[1] as usize] != 0;
                    let y = self.regs[f[2] as usize] != 0;
                    self.regs[f[0] as usize] = u32::from(x && y);
                }
                Some(Op::LogOr) => {
                    let x = self.regs[f[1] as usize] != 0;
                    let y = self.regs[f[2] as usize] != 0;
                    self.regs[f[0] as usize] = u32::from(x || y);
                }
                Some(Op::RedOr) => {
                    self.regs[f[0] as usize] = u32::from(self.regs[f[1] as usize] != 0)
                }
                Some(Op::RedAnd) => {
                    self.regs[f[0] as usize] = u32::from(self.regs[f[1] as usize] == f[2])
                }
                Some(Op::RedXor) => {
                    self.regs[f[0] as usize] = self.regs[f[1] as usize].count_ones() & 1
                }
                Some(Op::Concat2) => {
                    let hi = self.regs[f[1] as usize] & mask_of(f[2]);
                    let lo = self.regs[f[3] as usize] & mask_of(f[4]);
                    self.regs[f[0] as usize] = (hi << f[4]) | lo;
                }
                Some(Op::Store) => self.store_sig(f[0], self.regs[f[1] as usize], f[2]),
                Some(Op::StoreNba) => {
                    let v = self.regs[f[1] as usize] & f[3];
                    self.push_nba_narrow(f[0], v, f[3]);
                }
                Some(Op::ConstStoreNba) => {
                    let mask = mask_of(f[2]);
                    self.push_nba_narrow(f[0], f[1], mask);
                }
                Some(Op::RangeStore) => {
                    let w = f[1] - f[2] + 1;
                    let wm = mask_of(w);
                    let cur = self.sigs[self.sig_idx(f[0], 0)];
                    let v = (cur & !(wm << f[2])) | ((self.regs[f[3] as usize] & wm) << f[2]);
                    self.store_sig(f[0], v, u32::MAX);
                }
                Some(Op::RangeStoreNba) => {
                    let w = f[1] - f[2] + 1;
                    let wm = mask_of(w);
                    let lowmask = wm << f[2];
                    let field = (self.regs[f[3] as usize] & wm) << f[2];
                    let stride = self.p.nba_entry_words() as usize;
                    let mask_base = self.nba_mask_base();
                    if let Some(e) = self.nba.chunks_mut(stride).find(|e| e[0] == f[0]) {
                        e[1] = (e[1] & !lowmask) | field;
                        e[mask_base] = e[mask_base] | lowmask;
                    } else {
                        let base = self.sigs[self.sig_idx(f[0], 0)];
                        self.push_nba_narrow(f[0], (base & !lowmask) | field, lowmask);
                    }
                }

                Some(Op::RangeFillW) => {
                    self.wide_range_fill(f[0], f[2], f[1], f[3] != 0, false)
                }
                Some(Op::RangeFillNbaW) => {
                    self.wide_range_fill(f[0], f[2], f[1], f[3] != 0, true)
                }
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
                    }
                }
                Some(Op::WXor) => {
                    for word in 0..self.p.reg_words {
                        let v = self.wreg_get(f[1], word) ^ self.wreg_get(f[2], word);
                        self.wreg_set(f[0], word, v);
                    }
                }
                Some(Op::WAnd) => {
                    for word in 0..self.p.reg_words {
                        let v = self.wreg_get(f[1], word) & self.wreg_get(f[2], word);
                        self.wreg_set(f[0], word, v);
                    }
                }
                Some(Op::WOr) => {
                    for word in 0..self.p.reg_words {
                        let v = self.wreg_get(f[1], word) | self.wreg_get(f[2], word);
                        self.wreg_set(f[0], word, v);
                    }
                }
                Some(Op::WNot) => {
                    let w = f[2];
                    for word in 0..self.p.reg_words {
                        self.wreg_set(f[0], word, !self.wreg_get(f[1], word));
                    }
                    self.wmask_top(f[0], w);
                }
                Some(Op::WSel) => {
                    let (a, b) = if self.regs[f[1] as usize] != 0 {
                        (f[2], f[3])
                    } else {
                        (f[3], f[2])
                    };
                    self.wcopy(f[0], a);
                    // `b` branch still materialised to keep bank reads symmetric.
                    let _ = b;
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
                            for word in 1..self.p.reg_words {
                                self.wreg_set(acc, word, 0);
                            }
                        }
                    } else {
                        self.wshl_wide(acc, pw);
                        if wide {
                            for word in 0..self.p.reg_words {
                                let v = self.wreg_get(acc, word) | self.wreg_get(part, word);
                                self.wreg_set(acc, word, v);
                            }
                        } else {
                            let v = self.wreg_get(acc, 0) | self.regs[part as usize];
                            self.wreg_set(acc, 0, v);
                        }
                    }
                }
                Some(Op::WMask) => self.wmask_top(f[0], f[2]),
                Some(Op::WSigRange) => {
                    let sig = f[1];
                    let lo = f[2];
                    let w = f[3];
                    let sw = self.p.signals[sig as usize].words;
                    for word in 0..self.p.reg_words {
                        let live = w - word * 32;
                        let v = if live <= 0 {
                            0
                        } else {
                            let bit = lo + word * 32;
                            let off = self.p.signals[sig as usize].offset;
                            let chunk = wget32(&self.sigs[off as usize..], bit);
                            chunk & mask_of(live.min(32))
                        };
                        self.wreg_set(f[0], word, v);
                    }
                    let _ = sw;
                }
                Some(Op::WRepl) => {
                    let part = self.regs[f[1] as usize] & mask_of(f[2]);
                    let count = f[3];
                    let mut acc = vec![0u32; self.p.reg_words as usize];
                    for copy in 0..count {
                        wput32(&mut acc, copy * f[2], part, f[2]);
                    }
                    for word in 0..self.p.reg_words {
                        self.wreg_set(f[0], word, acc[word as usize]);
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
                        }
                    }
                }
                Some(Op::WStoreNba) => {
                    let sw = self.p.signals[f[0] as usize].words;
                    if self.nba_entries() >= self.p.nba_cap as usize {
                        self.overflow = true;
                    } else {
                        self.nba.push(f[0]);
                        for word in 0..self.p.reg_words {
                            let v = if word < sw { self.wreg_get(f[1], word) } else { 0 };
                            self.nba.push(v);
                        }
                        for word in 0..self.p.reg_words {
                            let m = if word < sw { u32::MAX } else { 0 };
                            self.nba.push(m);
                        }
                    }
                }
                Some(Op::WRangeStore) => self.wide_range_store(f[0], f[1], f[2], f[3], false),
                Some(Op::WRangeStoreNba) => self.wide_range_store(f[0], f[1], f[2], f[3], true),
                Some(Op::WRedOr) => {
                    let mut any = false;
                    for word in 0..self.p.reg_words {
                        if self.wreg_get(f[1], word) != 0 {
                            any = true;
                        }
                    }
                    self.regs[f[0] as usize] = u32::from(any);
                }
                Some(Op::WRedAnd) => {
                    let w = f[2];
                    let mut all = true;
                    for word in 0..self.p.reg_words {
                        let expect = top_word_mask(w, word);
                        if self.wreg_get(f[1], word) != expect {
                            all = false;
                        }
                    }
                    self.regs[f[0] as usize] = u32::from(all);
                }
                Some(Op::WRangeFromW) => {
                    let lo = f[2];
                    let v = wget32(
                        &self.wregs[self.wreg_idx(f[1], 0)..],
                        lo,
                    ) & f[3];
                    self.regs[f[0] as usize] = v;
                }
                Some(Op::WRange) => {
                    let lo = f[2];
                    let w = f[3];
                    self.wcopy(f[0], f[1]);
                    self.wshr_wide(f[0], lo);
                    self.wmask_top(f[0], w);
                }
                Some(Op::WAShr) => {
                    let src = f[1];
                    let amt_reg = f[2];
                    let w = f[3];
                    let n = self.regs[amt_reg as usize];
                    let sign = (wget32(&self.wregs[self.wreg_idx(src, 0)..], w - 1) & 1) != 0;
                    let rw = self.p.reg_words;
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
                    self.wmask_top(f[0], w);
                }
                Some(Op::WBitFromW) => {
                    let bit = f[2];
                    let v = (self.wreg_get(f[1], bit / 32) >> (bit % 32)) & 1;
                    self.regs[f[0] as usize] = v;
                }
                Some(Op::WFromN) => {
                    self.wreg_set(f[0], 0, self.regs[f[0] as usize]);
                    for word in 1..self.p.reg_words {
                        self.wreg_set(f[0], word, 0);
                    }
                }
                Some(Op::NFromW) => {
                    self.regs[f[0] as usize] = self.wreg_get(f[0], 0) & f[1];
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
                    let base = self.sig_idx(f[0], 0);
                    if (self.sigs[base] >> f[1]) & 1 == 0 {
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
                    let idx = self.regs[f[2] as usize];
                    if idx >= f[3] {
                        self.fault_pc = pc;
                        return ST_FAULT;
                    }
                    self.regs[f[0] as usize] = (self.regs[f[1] as usize] >> idx) & 1;
                }
                Some(Op::RangeSelW) => {
                    let idx = self.regs[f[2] as usize] as i64;
                    let w = f[3] as i64;
                    let mut lo = if f[4] != 0 { idx - (w - 1) } else { idx };
                    if lo < 0 {
                        lo = 0;
                    }
                    self.regs[f[0] as usize] = if lo < 32 {
                        (self.regs[f[1] as usize] >> lo as u32) & mask_of(f[3])
                    } else {
                        0
                    };
                }
                Some(Op::SigRangeDyn) => {
                    let lo = self.regs[f[2] as usize];
                    let w = f[3];
                    let sw = f[4];
                    if lo.saturating_add(w) > sw {
                        self.fault_pc = pc;
                        return ST_FAULT;
                    }
                    let base = self.p.signals[f[1] as usize].offset;
                    let v = wget32(&self.sigs[base as usize..], lo) & mask_of(w);
                    self.regs[f[0] as usize] = v;
                }
                Some(Op::BitStoreDyn) => {
                    let idx = self.regs[f[1] as usize];
                    let w = f[3];
                    if idx < w {
                        let b = self.regs[f[2] as usize] & 1;
                        let base = self.p.signals[f[0] as usize].offset;
                        wput32(&mut self.sigs[base as usize..], idx, b, 1);
                        self.changed = true;
                    }
                }
                Some(Op::RangeStoreDyn) => {
                    let lo = self.regs[f[1] as usize];
                    let w = f[3];
                    let sw = f[4];
                    if lo.saturating_add(w) > sw {
                        self.fault_pc = pc;
                        return ST_FAULT;
                    }
                    let v = self.regs[f[2] as usize] & mask_of(w);
                    let base = self.p.signals[f[0] as usize].offset;
                    wput32(&mut self.sigs[base as usize..], lo, v, w);
                    self.changed = true;
                }
                Some(Op::RangeStoreNbaDyn) => {
                    let lo = self.regs[f[1] as usize];
                    let w = f[3];
                    let sw = f[4];
                    if lo.saturating_add(w) > sw {
                        self.fault_pc = pc;
                        return ST_FAULT;
                    }
                    let v = self.regs[f[2] as usize] & mask_of(w);
                    self.dyn_range_store_nba(f[0], lo, v, w);
                }
                Some(Op::ElemLoad) => {
                    let idx = self.regs[f[1] as usize] as i64;
                    let Some(eid) = self.elem_eid(f[0], idx) else {
                        self.fault_pc = pc;
                        return ST_FAULT;
                    };
                    self.regs[f[2] as usize] = self.sigs[self.sig_idx(eid, 0)];
                }
                Some(Op::ElemStore) => {
                    let idx = self.regs[f[1] as usize] as i64;
                    if let Some(eid) = self.elem_eid(f[0], idx) {
                        let mask = self.elem_mask(f[0]);
                        self.store_sig(eid, self.regs[f[2] as usize], mask);
                    }
                }
                Some(Op::ElemStoreNba) => {
                    let idx = self.regs[f[1] as usize] as i64;
                    if let Some(eid) = self.elem_eid(f[0], idx) {
                        let mask = self.elem_mask(f[0]);
                        self.push_nba_narrow(eid, self.regs[f[2] as usize] & mask, mask);
                    }
                }
                Some(Op::ElemStoreNbaFromSig) => {
                    let idx = self.regs[f[1] as usize] as i64;
                    if let Some(eid) = self.elem_eid(f[0], idx) {
                        let mask = self.elem_mask(f[0]);
                        let v = self.sigs[self.sig_idx(f[2], 0)];
                        self.push_nba_narrow(eid, v & mask, mask);
                    }
                }
                Some(Op::NbaFromElem) => {
                    let idx = self.sigs[self.sig_idx(f[2], 0)] as i64;
                    let Some(eid) = self.elem_eid(f[0], idx) else {
                        self.fault_pc = pc;
                        return ST_FAULT;
                    };
                    let ev = self.sigs[self.sig_idx(eid, 0)];
                    let mask = mask_of(f[3]);
                    self.push_nba_narrow(f[1], ev & mask, mask);
                }
                Some(Op::Nop) => {}
                None => {
                    self.fault_pc = pc;
                    return ST_FAULT;
                }
            }
            if self.overflow {
                self.fault_pc = pc;
                return ST_NBA_OVERFLOW;
            }
            pc = next;
        }
    }

    /// Splice the low `w` bits of wide register `s` into signal `sig` at `lo`;
    /// NBA variant queues the merged whole-signal snapshot instead of writing now.
    fn wide_range_store(&mut self, sig: u32, lo: u32, s: u32, w: u32, nba: bool) {
        let sw = self.p.signals[sig as usize].words;
        let mut merged: Vec<u32> = (0..sw).map(|word| self.sigs[self.sig_idx(sig, word)]).collect();
        let mut pending_mask: Vec<u32> = vec![0; sw as usize];
        let chunks = words_for(w);
        for i in 0..chunks {
            let live = w - i * 32;
            let live = live.min(32);
            let val = wget32(
                &self.wregs[self.wreg_idx(s, 0)..],
                i * 32,
            );
            wput32(&mut merged, lo + i * 32, val, live);
            wput32(&mut pending_mask, lo + i * 32, u32::MAX, live);
        }
        if nba {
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
                let m = if word < sw { pending_mask[word as usize] } else { 0 };
                self.nba.push(m);
            }
        } else {
            for word in 0..sw {
                let idx = self.sig_idx(sig, word);
                if self.sigs[idx] != merged[word as usize] {
                    self.sigs[idx] = merged[word as usize];
                    self.changed = true;
                }
            }
        }
    }

    /// Splice the low `w` bits of narrow register `s` into signal `sig` at
    /// `lo`; the NBA variant queues the merged snapshot instead of writing live.
    fn narrow_range_store_w(&mut self, sig: u32, lo: u32, hi: u32, s: u32, mask: u32, nba: bool) {
        let sw = self.p.signals[sig as usize].words;
        let w = hi - lo + 1;
        let live = w.min(32);
        let val = self.regs[s as usize] & mask;
        let mut merged: Vec<u32> = (0..sw).map(|word| self.sigs[self.sig_idx(sig, word)]).collect();
        let mut pending_mask: Vec<u32> = vec![0; sw as usize];
        wput32(&mut merged, lo, val, live);
        wput32(&mut pending_mask, lo, u32::MAX, live);
        if nba {
            let slot = self.nba_slot(sig);
            let stride = self.p.nba_entry_words() as usize;
            let mask_base = self.nba_mask_base();
            if let Some(slot) = slot {
                let e = &mut self.nba[slot * stride..(slot + 1) * stride];
                wput32(&mut e[1..], lo, val, live);
                wput32(&mut e[mask_base..], lo, u32::MAX, live);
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
                    let m = if word < sw { pending_mask[word as usize] } else { 0 };
                    self.nba.push(m);
                }
            }
        } else {
            for word in 0..sw {
                let idx = self.sig_idx(sig, word);
                if self.sigs[idx] != merged[word as usize] {
                    self.sigs[idx] = merged[word as usize];
                    self.changed = true;
                }
            }
        }
    }

    /// Fill signal `sig` window `lo..=hi` with the constant fill bit; NBA
    /// variant queues the merged whole-signal snapshot instead of writing now.
    /// The oracle tracks final values only: no dirty-mirror bookkeeping.
    fn wide_range_fill(&mut self, sig: u32, lo: u32, hi: u32, bit: bool, nba: bool) {
        let sw = self.p.signals[sig as usize].words;
        let w = hi - lo + 1;
        let chunks = words_for(w);
        let fill = if bit { u32::MAX } else { 0 };
        if nba {
            let slot = self.nba_slot(sig);
            let stride = self.p.nba_entry_words() as usize;
            let mask_base = self.nba_mask_base();
            if let Some(slot) = slot {
                let e = &mut self.nba[slot * stride..(slot + 1) * stride];
                for i in 0..chunks {
                    let live = (w - i * 32).min(32);
                    wput32(&mut e[1..], lo + i * 32, fill, live);
                    wput32(&mut e[mask_base..], lo + i * 32, u32::MAX, live);
                }
            } else {
                if self.nba_entries() >= self.p.nba_cap as usize {
                    self.overflow = true;
                    return;
                }
                let mut merged: Vec<u32> =
                    (0..sw).map(|word| self.sigs[self.sig_idx(sig, word)]).collect();
                let mut pending_mask: Vec<u32> = vec![0; sw as usize];
                for i in 0..chunks {
                    let live = (w - i * 32).min(32);
                    wput32(&mut merged, lo + i * 32, fill, live);
                    wput32(&mut pending_mask, lo + i * 32, u32::MAX, live);
                }
                self.nba.push(sig);
                for word in 0..self.p.reg_words {
                    let v = if word < sw { merged[word as usize] } else { 0 };
                    self.nba.push(v);
                }
                for word in 0..self.p.reg_words {
                    let m = if word < sw { pending_mask[word as usize] } else { 0 };
                    self.nba.push(m);
                }
            }
        } else {
            let mut merged: Vec<u32> =
                (0..sw).map(|word| self.sigs[self.sig_idx(sig, word)]).collect();
            for i in 0..chunks {
                let live = (w - i * 32).min(32);
                wput32(&mut merged, lo + i * 32, fill, live);
            }
            for word in 0..sw {
                let idx = self.sig_idx(sig, word);
                if self.sigs[idx] != merged[word as usize] {
                    self.sigs[idx] = merged[word as usize];
                    self.changed = true;
                }
            }
        }
    }

    /// Queue a dynamic-offset slice store to `sig`; NBA entry format mirrors
    /// the static wide/narrow snapshot split used by [`Self::wide_range_store`].
    fn dyn_range_store_nba(&mut self, sig: u32, lo: u32, val: u32, w: u32) {
        let meta = &self.p.signals[sig as usize];
        let sw = meta.words;
        let mut merged: Vec<u32> = (0..sw)
            .map(|word| self.sigs[self.sig_idx(sig, word)])
            .collect();
        let mut pending_mask: Vec<u32> = vec![0; sw as usize];
        wput32(&mut merged, lo, val, w);
        wput32(&mut pending_mask, lo, u32::MAX, w);
        if self.nba_entries() >= self.p.nba_cap as usize {
            self.overflow = true;
            return;
        }
        if self.p.reg_words > 0 {
            self.nba.push(sig);
            for word in 0..self.p.reg_words {
                let v = if word < sw { merged[word as usize] } else { 0 };
                self.nba.push(v);
            }
            for word in 0..self.p.reg_words {
                let m = if word < sw { pending_mask[word as usize] } else { 0 };
                self.nba.push(m);
            }
        } else {
            let lowmask = mask_of(w) << lo;
            self.push_nba_narrow(sig, merged[0], lowmask);
        }
    }

    fn store_sig(&mut self, sig: u32, val: u32, mask: u32) {
        let idx = self.sig_idx(sig, 0);
        let nv = val & mask;
        if self.sigs[idx] != nv {
            self.sigs[idx] = nv;
            self.changed = true;
        }
    }

    /// Resolve an element descriptor to its signal id; `None` when the runtime
    /// index is outside `[lo, hi]` (silent drop for stores, fault for loads).
    fn elem_eid(&self, off: u32, idx: i64) -> Option<u32> {
        let w = &self.p.elem_words;
        let first = *w.get(off as usize)?;
        let lo = *w.get(off as usize + 1)? as i64;
        let hi = *w.get(off as usize + 2)? as i64;
        if idx < lo || idx > hi {
            return None;
        }
        Some(first + (idx - lo) as u32)
    }

    /// Element store mask from descriptor pool word 3.
    fn elem_mask(&self, off: u32) -> u32 {
        self.p
            .elem_words
            .get(off as usize + 3)
            .copied()
            .unwrap_or(u32::MAX)
    }

    fn push_nba_narrow(&mut self, sig: u32, val: u32, mask: u32) {
        if self.nba_entries() >= self.p.nba_cap as usize {
            self.overflow = true;
            return;
        }
        self.nba.push(sig);
        self.nba.push(val);
        self.nba.push(mask);
    }

    fn commit_nba(&mut self) {
        let stride = self.p.nba_entry_words() as usize;
        let wide = self.p.reg_words > 0;
        let mask_base = self.nba_mask_base();
        for entry in self.nba.chunks(stride) {
            let sig = entry[0];
            let offset = self.p.signals[sig as usize].offset;
            let sw = self.p.signals[sig as usize].words;
            if wide {
                for word in 0..sw {
                    let idx = (offset + word) as usize;
                    let live = self.sigs[idx];
                    let pending = entry[1 + word as usize];
                    let mask = entry[mask_base + word as usize];
                    self.sigs[idx] = (live & !mask) | (pending & mask);
                }
            } else {
                let live = self.sigs[offset as usize];
                let pending = entry[1];
                let mask = entry[mask_base];
                self.sigs[offset as usize] = (live & !mask) | (pending & mask);
            }
        }
        self.nba.clear();
    }
}

/// Run one lane for `cycles` cycles and return its signal image.
pub fn run_lane(program: &Program, init: &[u32], cycles: u32) -> RefRun {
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
    let mut lane = Lane {
        p: program,
        sigs,
        regs: vec![0u32; program.num_regs as usize],
        wregs: vec![0u32; wreg_stride],
        nba: Vec::with_capacity(program.nba_cap as usize * program.nba_entry_words() as usize),
        changed: false,
        overflow: false,
        fault_pc: 0,
    };
    let n_clocked = program.clocked_blocks().count() as u32;
    let mut status = ST_OK;
    let mut fault = u32::MAX;
    let mut done = 0u32;
    'cycles: for _ in 0..cycles {
        lane.nba.clear();
        lane.overflow = false;
        for k in 0..n_clocked {
            let rc = lane.run_block(k);
            if rc != ST_OK {
                status = rc;
                fault = lane.fault_pc;
                break 'cycles;
            }
        }
        lane.commit_nba();
        let mut settled = false;
        for _ in 0..program.max_settle {
            lane.changed = false;
            for k in n_clocked..program.blocks.len() as u32 {
                let rc = lane.run_block(k);
                if rc != ST_OK {
                    status = rc;
                    fault = lane.fault_pc;
                    break 'cycles;
                }
            }
            if !lane.changed {
                settled = true;
                break;
            }
        }
        if !settled {
            status = ST_SETTLE;
            break;
        }
        done += 1;
    }
    RefRun {
        signals: lane.sigs,
        outcome: Some(Outcome {
            status,
            fault_pc: fault,
            cycles: done,
        }),
    }
}
