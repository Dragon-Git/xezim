//! Device-side program format for the optional wgpu regression backend.
//!
//! This module is deliberately free of `Simulator` types: it is the stable
//! contract between the host-side lowerer ([`super::lower`]) and the WGSL
//! interpreter (`shader.wgsl`). Everything a shader indexes is a `u32`.
//!
//! # Why a separate IR
//!
//! The interpreter's [`crate::compiler::bytecode::Insn`] is a four-state
//! `Value` machine with heap payloads; `TsInsn` carries `u64` masks, boxed
//! jump tables and interleaved wide banks. Neither can be reinterpreted as a
//! device buffer. The lowering therefore *re-encodes* the admitted two-state
//! stream into fixed-width records with explicit register/signal indices and
//! `u32` operands.
//!
//! # Width contract
//!
//! Backend version 1 executes **≤32-bit** values in **two-state** mode only.
//! A wider signal makes the whole block inadmissible (`Reject::Wide`), it is
//! never silently truncated.

/// ABI version. Bumped whenever record layout or opcode meaning changes;
/// a cached program with a different version must be relowered.
pub const ABI_VERSION: u32 = 1;

/// Words per instruction record: `op` plus five operand words.
pub const INSN_WORDS: usize = 6;

/// Maximum number of lanes the host will allocate in one batch by default.
/// The actual limit is further bounded by adapter buffer limits.
pub const DEFAULT_MAX_LANES: u32 = 4096;
/// Private-memory bound in the kernel: `array<u32, MAX_SIGS>`.
pub const MAX_SIGS: u32 = 512;
/// Private-memory bound in the kernel: `array<u32, MAX_REGS>`.
pub const MAX_REGS: u32 = 512;

/// Per-lane NBA queue depth. A block that can queue more nonblocking writes
/// than this in one cycle makes the whole program inadmissible.
pub const NBA_CAP: u32 = 64;

/// Consecutive combinational re-evaluation passes before a lane is declared
/// unable to settle. RTL with a real combinational loop is rejected here
/// rather than silently converging on an arbitrary intermediate value.
pub const MAX_SETTLE: u32 = 128;

/// Opcodes. Append-only within one [`ABI_VERSION`]; the shader rejects any
/// value it does not know instead of treating it as a no-op.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum Op {
    /// End of a block body.
    Halt = 0,
    /// `reg[d] = imm`
    Const = 1,
    /// `reg[d] = sig[sig]`
    LoadSig = 2,
    /// `reg[d] = (sig >> bit) & 1`
    SigBit = 3,
    /// `reg[d] = (sig >> lo) & mask`
    SigRange = 4,
    /// `reg[d] = (reg[s] >> bit) & 1`
    Bit = 5,
    /// `reg[d] = (reg[s] >> lo) & mask`
    Range = 6,
    Xor = 7,
    And = 8,
    Or = 9,
    /// `reg[d] = !reg[s] & mask`
    Not = 10,
    /// `reg[d] = reg[s] ^ imm`
    XorC = 11,
    /// `reg[d] = (reg[s] == imm)`
    EqC = 12,
    /// `reg[d] = (reg[a] + reg[b]) & mask`
    Add = 13,
    /// `reg[d] = (reg[a] - reg[b]) & mask`
    Sub = 14,
    /// `reg[d] = (reg[a] * reg[b]) & mask`
    Mul = 15,
    /// `reg[d] = reg[a] % reg[b]` (`b == 0` is a lane fault)
    Mod = 16,
    /// `reg[d] = reg[a] / reg[b]` (`b == 0` is a lane fault)
    Div = 17,
    /// `reg[d] = (-reg[s]) & mask`
    Negate = 18,
    /// `reg[d] = reg[d] & mask` (truncation to a narrower width)
    Mask = 19,
    /// `reg[d] = (reg[a] << reg[b]) & mask`
    Shl = 20,
    /// `reg[d] = reg[a] >> reg[b]`
    Shr = 21,
    /// `reg[d] = $signed(reg[a]) >>> reg[b]`, width `w` in `f[3]`
    AShr = 22,
    Eq = 23,
    Neq = 24,
    Lt = 25,
    Leq = 26,
    Gt = 27,
    Geq = 28,
    /// Signed relational compare; `f[3]` = kind (0 lt, 1 le, 2 gt, 3 ge),
    /// `f[4]` = sign-extension counts `sa | sb << 8`.
    CmpS = 29,
    /// `reg[d] = reg[c] != 0 ? reg[a] : reg[b]`, masked by `f[4]`
    Sel = 30,
    /// `reg[d] = (reg[s] == 0)`
    LogNot = 31,
    /// `reg[d] = (reg[a] != 0) & (reg[b] != 0)`
    LogAnd = 32,
    /// `reg[d] = (reg[a] != 0) | (reg[b] != 0)`
    LogOr = 33,
    /// Reduction OR, masked by `f[2]`
    RedOr = 34,
    /// Reduction AND: `reg[s] == mask`
    RedAnd = 35,
    /// Reduction XOR (1-bit parity), masked by `f[2]`
    RedXor = 36,
    /// `reg[d] = {reg[a][wa-1:0], reg[b][wb-1:0]}`
    Concat2 = 37,
    /// `sig[sig] = reg[s] & mask` (blocking, participates in settle)
    Store = 38,
    /// Queue `reg[s] & mask` (width `f[2]`) for the NBA region
    StoreNba = 39,
    /// Queue a constant (`sig <= imm`)
    ConstStoreNba = 40,
    /// `sig[hi:lo] = reg[s]`
    RangeStore = 41,
    /// `sig[hi:lo] <= reg[s]`
    RangeStoreNba = 42,
    /// `if reg[s] == 0 { pc = t }`
    BrFalse = 43,
    /// `if reg[s] != 0 { pc = t }`
    BrNz = 44,
    /// `if sig[sig][bit] == 0 { pc = t }`
    BrSigFalse = 45,
    /// `pc = t`
    Jmp = 46,
    /// Block-local no-op kept for index fidelity (`SaveSig`, `DropXz`).
    Nop = 47,
}

impl Op {
    pub fn code(self) -> u32 {
        self as u32
    }

    /// Decode, or `None` for a word this build does not know. A shader that
    /// sees such a word faults instead of skipping it.
    pub fn from_code(code: u32) -> Option<Op> {
        if code > Op::Nop.code() {
            return None;
        }
        // SAFETY-free: the enum is `repr(u32)` with contiguous discriminants
        // from 0, and the range check above bounds the value.
        Some(unsafe { std::mem::transmute::<u32, Op>(code) })
    }
}

/// One instruction record. Fields are named `f0..f4` because their meaning is
/// per-opcode; see the [`Op`] docs for each variant's operand assignment.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Insn {
    pub op: u32,
    pub f: [u32; 5],
}

impl Insn {
    pub fn new(op: Op, f: [u32; 5]) -> Self {
        Self { op: op.code(), f }
    }
}

/// Where a block runs in the per-cycle schedule.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum BlockKind {
    /// Evaluated once per cycle at the clock edge.
    Clocked = 0,
    /// Evaluated in the settle loop until no signal changes.
    Comb = 1,
}

/// One lowered block: a slice of [`Program::insns`].
#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub start: u32,
    pub len: u32,
    pub kind: BlockKind,
    /// Signal id of the clock, or `u32::MAX` when the block has no clock.
    pub clock_sig: u32,
    /// 1 = posedge, 2 = negedge, 0 = level/none.
    pub edge: u32,
}

/// Host-side signal metadata, parallel to the shader's `sig_widths` array.
#[derive(Clone, Copy, Debug)]
pub struct Signal {
    pub width: u32,
    pub signed: bool,
}

/// A complete device program: everything one dispatch needs, and nothing that
/// depends on host pointers.
#[derive(Clone, Debug)]
pub struct Program {
    pub insns: Vec<Insn>,
    pub blocks: Vec<Block>,
    /// Registers reserved per lane (maximum over blocks).
    pub num_regs: u32,
    pub signals: Vec<Signal>,
    pub nba_cap: u32,
    pub max_settle: u32,
}

impl Program {
    /// Flatten instructions into shader words (`INSN_WORDS` per record).
    pub fn insn_words(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.insns.len() * INSN_WORDS);
        for insn in &self.insns {
            out.push(insn.op);
            out.extend_from_slice(&insn.f);
        }
        out
    }

    /// Blocks as `vec4` records: `(start, len, kind, clock_sig, edge)` packed
    /// into five words, padded to six for a `vec4` + `vec2` pair.
    pub fn block_words(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.blocks.len() * 6);
        for b in &self.blocks {
            out.push(b.start);
            out.push(b.len);
            out.push(b.kind as u32);
            out.push(b.clock_sig);
            out.push(b.edge);
            out.push(0);
        }
        out
    }

    pub fn sig_widths(&self) -> Vec<u32> {
        self.signals.iter().map(|s| s.width).collect()
    }

    pub fn clocked_blocks(&self) -> impl Iterator<Item = (usize, &Block)> {
        self.blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.kind == BlockKind::Clocked)
    }

    pub fn comb_blocks(&self) -> impl Iterator<Item = (usize, &Block)> {
        self.blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.kind == BlockKind::Comb)
    }
}

/// Why a block could not be lowered. Every variant is user-visible through
/// the capability report: a GPU run never degrades silently.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reject {
    /// The two-state lowering declined the block (X/Z, unsupported shape).
    NotTwoState,
    /// A signal or intermediate value is wider than 32 bits.
    Wide(u32),
    /// An opcode outside the backend's set, by name.
    Opcode(&'static str),
    /// An AST fallback statement is present.
    AstFallback,
    /// Dynamic array/element addressing.
    Element,
    /// A delay, wait, or event control inside the body.
    Timing,
    /// A `case` jump table (not yet encoded).
    JumpTable,
    /// More instruction words than the plan allows.
    TooLarge,
}

impl Reject {
    pub fn describe(&self) -> String {
        match self {
            Reject::NotTwoState => {
                "block is not two-state lowerable (X/Z or unsupported shape)".into()
            }
            Reject::Wide(w) => format!("value width {w} exceeds the 32-bit backend limit"),
            Reject::Opcode(name) => format!("opcode `{name}` is not in the device set"),
            Reject::AstFallback => "block contains an AST fallback statement".into(),
            Reject::Element => "block performs dynamic array/element addressing".into(),
            Reject::Timing => "block contains a delay, wait, or event control".into(),
            Reject::JumpTable => "block contains an unencoded case jump table".into(),
            Reject::TooLarge => "block exceeds the per-block instruction budget".into(),
        }
    }
}

/// Result of trying to admit one block.
pub struct Admission {
    pub insns: Vec<Insn>,
    pub num_regs: u32,
    /// NBA writes the block can queue per execution, if statically bounded.
    pub nba_writes: u32,
}

/// Maximum instruction words one block may occupy. Keeps a single divergent
/// lane from monopolising a dispatch and bounds the shader's branch table.
pub const MAX_BLOCK_INSNS: usize = 8192;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insn_words_are_six_per_record() {
        let program = Program {
            insns: vec![
                Insn::new(Op::Halt, [0; 5]),
                Insn::new(Op::Const, [1, 7, 0, 0, 0]),
            ],
            blocks: vec![Block {
                start: 0,
                len: 2,
                kind: BlockKind::Clocked,
                clock_sig: 0,
                edge: 1,
            }],
            num_regs: 2,
            signals: vec![Signal {
                width: 8,
                signed: false,
            }],
            nba_cap: NBA_CAP,
            max_settle: MAX_SETTLE,
        };
        assert_eq!(program.insn_words().len(), 2 * INSN_WORDS);
        assert_eq!(program.block_words().len(), 6);
        assert_eq!(program.sig_widths(), vec![8]);
    }

    #[test]
    fn rejects_describe_the_reason() {
        assert!(Reject::Wide(64).describe().contains("64"));
        assert!(Reject::Opcode("Wide").describe().contains("Wide"));
    }
}
