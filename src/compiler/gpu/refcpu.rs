//! Reference implementation of the device interpreter, in Rust.
//!
//! This is the semantic oracle for the WGSL kernel: same instruction set, same
//! cycle contract, an independent implementation so a mistake in one does not
//! hide in the other. It also runs where no GPU exists, which lets the lowering
//! be tested on machines without an adapter.
//!
//! The opcode semantics here are the two-state bytecode semantics of
//! `Simulator` (`simulator/two_state.rs`), narrowed to the 32-bit device
//! domain.

use super::ir::{Op, Program};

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

struct Lane<'a> {
    p: &'a Program,
    sigs: Vec<u32>,
    regs: Vec<u32>,
    nba: Vec<(u32, u32)>,
    changed: bool,
    overflow: bool,
    fault_pc: u32,
}

impl<'a> Lane<'a> {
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
                Some(Op::LoadSig) => self.regs[f[0] as usize] = self.sigs[f[1] as usize],
                Some(Op::SigBit) => {
                    self.regs[f[0] as usize] = (self.sigs[f[1] as usize] >> f[2]) & 1
                }
                Some(Op::SigRange) => {
                    self.regs[f[0] as usize] = (self.sigs[f[1] as usize] >> f[2]) & f[3]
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
                    self.push_nba(f[0], v);
                }
                Some(Op::ConstStoreNba) => self.push_nba(f[0], f[1]),
                Some(Op::RangeStore) => {
                    let w = f[1] - f[2] + 1;
                    let wm = mask_of(w);
                    let cur = self.sigs[f[0] as usize];
                    let v = (cur & !(wm << f[2])) | ((self.regs[f[3] as usize] & wm) << f[2]);
                    self.store_sig(f[0], v, u32::MAX);
                }
                Some(Op::RangeStoreNba) => {
                    let w = f[1] - f[2] + 1;
                    let wm = mask_of(w);
                    let lowmask = wm << f[2];
                    let field = (self.regs[f[3] as usize] & wm) << f[2];
                    if let Some(e) = self.nba.iter_mut().find(|e| e.0 == f[0]) {
                        e.1 = (e.1 & !lowmask) | field;
                    } else {
                        let base = self.sigs[f[0] as usize];
                        self.push_nba(f[0], (base & !lowmask) | field);
                    }
                }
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
                    if (self.sigs[f[0] as usize] >> f[1]) & 1 == 0 {
                        next = f[2];
                    }
                }
                Some(Op::Jmp) => next = f[0],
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

    fn store_sig(&mut self, sig: u32, val: u32, mask: u32) {
        let nv = val & mask;
        if self.sigs[sig as usize] != nv {
            self.sigs[sig as usize] = nv;
            self.changed = true;
        }
    }

    fn push_nba(&mut self, sig: u32, val: u32) {
        if self.nba.len() as u32 >= self.p.nba_cap {
            self.overflow = true;
            return;
        }
        self.nba.push((sig, val));
    }

    fn commit_nba(&mut self) {
        for (sig, val) in std::mem::take(&mut self.nba) {
            self.sigs[sig as usize] = val;
        }
    }
}

/// Run one lane for `cycles` cycles and return its signal image.
pub fn run_lane(program: &Program, init: &[u32], cycles: u32) -> RefRun {
    let n_sigs = program.signals.len();
    let mut sigs = vec![0u32; n_sigs];
    for (i, v) in init.iter().enumerate().take(n_sigs) {
        sigs[i] = v & mask_of(program.signals[i].width);
    }
    let mut lane = Lane {
        p: program,
        sigs,
        regs: vec![0u32; program.num_regs as usize],
        nba: Vec::with_capacity(program.nba_cap as usize),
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
