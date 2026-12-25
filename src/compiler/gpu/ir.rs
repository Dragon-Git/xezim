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
pub const ABI_VERSION: u32 = 7;

/// Words per instruction record: `op` plus five operand words.
pub const INSN_WORDS: usize = 6;

/// Maximum number of lanes the host will allocate in one batch by default.
/// The actual limit is further bounded by adapter buffer limits.
pub const DEFAULT_MAX_LANES: u32 = 4096;
/// Private-memory bound in the kernel: `array<u32, MAX_SIGS>`.
pub const MAX_SIGS: u32 = 512;
/// Private-memory bound in the kernel: `array<u32, MAX_REGS>`.
pub const MAX_REGS: u32 = 512;

/// Per-lane NBA queue depth supported by the private-memory kernel. The
/// device-memory kernel sizes its queue from the program's actual NBA writes.
pub const NBA_CAP: u32 = 64;

/// Maximum signal / wide-register width the two-state wide backend admits, in
/// bits. Widths above this are rejected (`Reject::Wide`), never truncated.
pub const MAX_WIDTH: u32 = 1024;
/// Maximum number of `u32` words a `MAX_WIDTH`-bit value occupies:
/// `ceil(1024 / 32) = 32`.
pub const MAX_WORDS: u32 = 32;
/// Private-memory bound: total signal words staged per lane. Programs above
/// this fall back to the device-memory kernel, which has no per-thread array.
pub const MAX_SIG_WORDS: u32 = 4096;
/// Private-memory bound: total wide-bank words staged per lane.
pub const MAX_WREG_WORDS: u32 = 4096;

/// Per-invocation private (thread-local) footprint caps for the private-memory
/// kernel. Metal budgets a fixed stack for the compute entry point, so these
/// array sizes are compile-time thread storage; programs above them fall back
/// to the device-memory kernel rather than being truncated.
pub const PRIVATE_SIG_WORDS: u32 = 1024;
pub const PRIVATE_WREG_WORDS: u32 = 256;
pub const PRIVATE_NBA_WORDS: u32 = 512;

/// Number of `u32` words a `width`-bit value occupies in the wide image.
pub fn words_for(width: u32) -> u32 {
    (width.max(1) + 31) / 32
}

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

    // ---- Wide (65..=MAX_WIDTH-bit) two-state bank -----------------------
    // The wide register bank shares the narrow register's index space but
    // lives in its own lane-major word image; each wide register occupies
    // `Program::reg_words` `u32` words, little-endian (word 0 = bits 31..0).
    /// `wreg[d] = sig[sig]` (whole signal, all words).
    WLoadSig = 48,
    /// `wreg[d] = const_words[const_off .. const_off + words]`.
    WConst = 49,
    /// `wreg[d] = wreg[a] ^ wreg[b]`, word-wise.
    WXor = 50,
    /// `wreg[d] = wreg[a] & wreg[b]`, word-wise.
    WAnd = 51,
    /// `wreg[d] = wreg[a] | wreg[b]`, word-wise.
    WOr = 52,
    /// `wreg[d] = !wreg[s]`, top word masked to width `f[2]`.
    WNot = 53,
    /// `wreg[d] = reg[c] != 0 ? wreg[a] : wreg[b]`.
    WSel = 54,
    /// Wide concat part: `wreg[d] = (wreg[d] << f[2]) | part`; `f[3]` marks
    /// a wide (1) or narrow (0) source register.
    WConcatPart = 55,
    /// Truncate `wreg[d]` to width `f[1]`: mask top word, zero higher words.
    WMask = 56,
    /// `wreg[d] = sig[sig][f[2]+f[3]-1 : f[2]]` (wide slice, all words).
    WSigRange = 57,
    /// `wreg[d] = {count{reg[s][f[2]-1:0]}}`, replicated narrow part.
    WRepl = 58,
    /// `sig[sig] = wreg[s]` (whole wide store).
    WStore = 59,
    /// Queue `wreg[s]` (width `f[2]`) for the NBA region.
    WStoreNba = 60,
    /// `sig[sig][f[1]+f[3]-1 : f[1]] = wreg[f[2]]`.
    WRangeStore = 61,
    /// Non-blocking twin of [`Op::WRangeStore`].
    WRangeStoreNba = 62,
    /// `reg[d] = OR-reduction of every `wreg[s]` word (0/1).
    WRedOr = 63,
    /// `reg[d] = AND-reduction of `wreg[s]` against the `f[2]`-bit mask.
    WRedAnd = 64,
    /// `reg[d] = (wreg[s] >> f[2]) & f[3]` (≤32-bit narrow slice).
    WRangeFromW = 65,
    /// `reg[d] = bit `f[2]` of `wreg[s]`.
    WBitFromW = 66,
    /// Wide←narrow bank move: `wreg[r][0] = reg[r]`, higher words zeroed.
    WFromN = 67,
    /// Narrow←wide bank move: `reg[r] = wreg[r][0] & f[1]`.
    NFromW = 68,
    /// `wreg[d] = wreg[s]`, whole register image copy.
    WCopy = 69,
    /// Case jump table: `pc = jump_words[f[1] + regs[f[0]]]` when the index is
    /// below `f[2]`, otherwise block-local target `f[3]`.
    CaseJmp = 70,
    /// Masked case jump: window value `(regs[f[0]] & f[1]) >> f[2] & f[3]`
    /// indexes `jump_words[f[4] + idx]`.
    CaseMaskJmp = 71,
    /// `regs[d] = bit regs[regs[i]] of regs[s]`; an index ≥ `w` faults.
    BitDyn = 72,
    /// Dynamic part-select of a narrow register: `regs[d] = regs[s] >> lo`,
    /// masked to `w` bits; `f[4]` = 1 for `-:` (downward) select.
    RangeSelW = 73,
    /// `regs[d] = sig[sig][regs[i] +: f[3]] & mask`; a slice past the signal
    /// faults. `f[4]` = signal width `sw`.
    SigRangeDyn = 74,
    /// `sig[sig][regs[i]] = regs[s] & 1`; out-of-range indices are dropped.
    BitStoreDyn = 75,
    /// `sig[sig][regs[i] +: f[3]] = regs[s]` (blocking); slice past `sw` faults.
    RangeStoreDyn = 76,
    /// Nonblocking twin of [`Op::RangeStoreDyn`].
    RangeStoreNbaDyn = 77,
    /// Dynamic element load: `regs[f2] = mem[regs[f1]]`; a runtime index
    /// outside `[lo, hi]` faults. Descriptor pool record at `f0`:
    /// `[first, lo, hi, mask]`.
    ElemLoad = 78,
    /// Blocking dynamic element store: `mem[regs[f1]] = regs[f2] & mask`;
    /// an out-of-range index is dropped silently. Same descriptor layout.
    ElemStore = 79,
    /// Nonblocking twin of [`Op::ElemStore`]; queues the element snapshot.
    ElemStoreNba = 80,
    /// NBA element store sourced from a signal: `mem[regs[f1]] <= sig[f2]`;
    /// `f3` is the scratch register the fused load used.
    ElemStoreNbaFromSig = 81,
    /// Queue `mem[sig[f2]]` into NBA destination `sig[f1]`; an out-of-range
    /// index faults. `f4` = two-state flag (kept for CPU parity, unreachable
    /// in an X-free admitted program).
    NbaFromElem = 82,
    /// Wide→wide slice: `wreg[f0] = (wreg[f1] >> f2) & mask(f3)`, result
    /// width `f3`; `f2` is the low bit offset.
    WRange = 83,
    /// Wide arithmetic shift right: `wreg[f0] = wreg[f1] >> R[f2]` with sign
    /// fill from bit `f3 - 1`; result width `f3`. Amount `>= f3` saturates to
    /// all-zero (non-negative) or all-ones (negative), matching the CPU VM.
    WAShr = 84,
    /// Constant fill of a wide signal window: `sig[f0][f1:f2] = {f3{1'b1}}`
    /// (blocking). `f3` is the fill bit (0 or 1); outside the window unchanged.
    RangeFillW = 85,
    /// Nonblocking twin of [`Op::RangeFillW`]; queues the merged signal snapshot.
    RangeFillNbaW = 86,
    /// Narrow-register source slice store into a wide signal:
    /// `sig[f0][f1:f2] = regs[f3] & f4`.
    RangeStoreW = 87,
    /// Nonblocking twin of [`Op::RangeStoreW`]; queues the merged signal snapshot.
    RangeStoreNbaW = 88,
}

impl Op {
    pub fn code(self) -> u32 {
        self as u32
    }

    /// Decode, or `None` for a word this build does not know. A shader that
    /// sees such a word faults instead of skipping it.
    pub fn from_code(code: u32) -> Option<Op> {
        if code > Op::RangeStoreNbaW.code() {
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

/// Host-side signal metadata, parallel to the shader's signal word image.
///
/// Signals are lane-major multi-word: signal `i` occupies `words` `u32` words
/// starting at `offset` within the per-lane signal image (`sig_stride` words
/// total per lane).
#[derive(Clone, Copy, Debug)]
pub struct Signal {
    pub width: u32,
    pub signed: bool,
    /// `ceil(width / 32)` words in the signal image.
    pub words: u32,
    /// Word offset of this signal's first word in the per-lane image.
    pub offset: u32,
}

impl Signal {
    /// Build a signal metadata record, leaving `offset` for [`Program::finalize`].
    pub fn new(width: u32, signed: bool) -> Self {
        Self {
            width,
            signed,
            words: words_for(width),
            offset: 0,
        }
    }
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
    /// Wide-bank words per wide register (0 when the program has no wide op).
    pub reg_words: u32,
    /// Total signal words in one lane's image.
    pub sig_stride: u32,
    /// Wide constant pool: little-endian `u32` words referenced by `WConst`.
    pub const_words: Vec<u32>,
    /// Case-jump table pool: block-local PCs referenced by [`Op::CaseJmp`]
    /// and [`Op::CaseMaskJmp`].
    pub jump_words: Vec<u32>,
    /// Element descriptor pool: four-word records `[first, lo, hi, mask]`
    /// referenced by the element opcodes [`Op::ElemLoad`] .. [`Op::NbaFromElem`].
    pub elem_words: Vec<u32>,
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

    /// Word offset of wide register `r`'s first word in the lane's wide image.
    pub fn wreg_offset(&self, r: u32) -> u32 {
        r * self.reg_words
    }

    /// Total wide-bank words in one lane's image.
    pub fn wreg_stride(&self) -> u32 {
        self.num_regs * self.reg_words
    }

    /// Words occupied by one NBA queue entry. Each entry stores the signal id,
    /// the pending value words, and one mask word per pending value word. The
    /// mask lets a slice NBA commit only its assigned bits without overwriting
    /// blocking assignments to the remaining bits in the same active region.
    pub fn nba_entry_words(&self) -> u32 {
        if self.reg_words == 0 {
            3
        } else {
            1 + 2 * self.reg_words
        }
    }

    /// Per-entry NBA queue words for the whole lane image.
    pub fn nba_stride(&self) -> u32 {
        self.nba_cap * self.nba_entry_words()
    }

    /// Signal word index in the per-lane image.
    pub fn sig_word(&self, sig: u32, word: u32) -> u32 {
        self.signals[sig as usize].offset + word
    }

    /// Fill `Signal::offset`, `sig_stride` and `reg_words`-independent layout.
    /// Call after the signal list and wide-bank width are set; must run
    /// before the driver sizes buffers or the shader reads offsets.
    pub fn finalize(&mut self) {
        let mut off = 0u32;
        for s in &mut self.signals {
            s.offset = off;
            off += s.words;
        }
        self.sig_stride = off;
        if self.reg_words > 0 {
            self.reg_words = self.reg_words.max(1);
        }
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

    /// Reject a program whose metadata exceeds the kernel's static bounds. The
    /// admission list lives on [`super::Design`]; this checks only program-local
    /// limits that the dispatch buffer layout cannot represent safely.
    pub fn validate(&self) -> Result<(), String> {
        for (i, sig) in self.signals.iter().enumerate() {
            if sig.width > MAX_WIDTH {
                return Err(format!(
                    "signal {i} width {} exceeds the {MAX_WIDTH}-bit kernel limit",
                    sig.width
                ));
            }
            if sig.words > MAX_SIG_WORDS {
                return Err(format!(
                    "signal {i} word count {} exceeds the {MAX_SIG_WORDS}-word kernel limit",
                    sig.words
                ));
            }
        }
        Ok(())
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
            Reject::Wide(w) => format!("value width {w} exceeds the {MAX_WIDTH}-bit backend limit"),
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
    /// Wide-bank words per wide register needed by this block (0: narrow).
    pub reg_words: u32,
    /// Wide constant pool words contributed by this block.
    pub const_words: Vec<u32>,
    /// Case-jump table pool words contributed by this block.
    pub jump_words: Vec<u32>,
    /// Element descriptor pool words contributed by this block.
    pub elem_words: Vec<u32>,
}

/// Maximum instruction words one block may occupy. Keeps a single divergent
/// lane from monopolising a dispatch and bounds the shader's branch table.
pub const MAX_BLOCK_INSNS: usize = 8192;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insn_words_are_six_per_record() {
        let mut program = Program {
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
            signals: vec![Signal::new(8, false)],
            nba_cap: NBA_CAP,
            max_settle: MAX_SETTLE,
            reg_words: 0,
            sig_stride: 0,
            const_words: Vec::new(),
            jump_words: Vec::new(),
            elem_words: Vec::new(),
        };
        program.finalize();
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
