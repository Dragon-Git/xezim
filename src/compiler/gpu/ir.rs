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
//! The backend executes admitted **two-state** values up to [`MAX_WIDTH`]
//! bits. Narrow operands live in the 32-bit register bank; wider operands live
//! in the multi-word wide bank. A signal or value above the width limit makes
//! the whole block inadmissible (`Reject::Wide`); it is never silently truncated.

/// ABI version. Bumped whenever record layout or opcode meaning changes;
/// a cached program with a different version must be relowered.
pub const ABI_VERSION: u32 = 23;

/// Shader instruction record width: two 16-byte-aligned `vec4<u32>` words
/// (`op, f0..f6`) for coalesced 128-bit loads.
pub const INSN_WORDS: usize = 8;

/// Sparse packed-RAM paging: page size is `1 << RAM_PAGE_SHIFT` logical words
/// (4 KiB at 10). A lane allocates a physical pool slot on the first write to
/// a page (copying that page's shared init image) and reads untouched pages
/// straight from the shared init region, so a lane's *backing* footprint is
/// `quota` pages instead of the full logical stride.
pub const RAM_PAGE_SHIFT: u32 = 10;
/// Logical words per RAM page.
pub const RAM_PAGE_WORDS: u32 = 1 << RAM_PAGE_SHIFT;
/// Per-lane dirty-page quota: a lane may allocate at most this many pool
/// pages; touching one more page faults with `ST_RAM_OVERFLOW`. Designs whose
/// logical stride fits in the quota never page at all (dense-equivalent).
pub const RAM_QUOTA_PAGES: u32 = 16;

/// Maximum number of lanes the host will allocate in one batch by default.
/// The actual limit is further bounded by adapter buffer limits. Raised to
/// 16384 now that the sparse page table and lane-fastest layout keep device
/// and host images linear in lanes; the host word budget below still bounds
/// total batch size.
pub const DEFAULT_MAX_LANES: u32 = 16384;
/// Upper bound on requested cycles in one host dispatch. It limits both the
/// interpreter loop and accidental long workloads; chunks still control dispatch
/// frequency.
pub const MAX_BATCH_CYCLES: u32 = 1 << 24;
/// Host-side per-batch `u32` word budget: per-lane signal/RAM images plus
/// immutable program pools (2 GiB). Device buffers have separate
/// adapter-limit checks; a batch above this budget is refused before any
/// adapter work unless `XEZIM_HOST_BATCH_WORDS` overrides it.
pub const HOST_BATCH_WORDS: u64 = 512 << 20;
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

/// Descriptor/target bit marking a packed-arena RAM segment instead of the
/// ordinary signal table. The low 30 descriptor bits hold the segment index.
pub const ELEM_PACKED_FLAG: u32 = 1 << 31;
/// First-phase packed RAM limit: one segment addresses at most this many cells.
pub const MEM_MAX_COUNT: u32 = 1 << 24;
/// Maximum number of packed RAM segments carried in one device program.
pub const MEM_MAX_SEGS: u32 = 1 << 7;
/// Target encoding: bits 24..30 hold the segment index, bits 0..23 the slot.
pub const PACKED_SEG_SHIFT: u32 = 24;
pub const PACKED_SLOT_MASK: u32 = (1 << 24) - 1;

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
    /// Signed `/` (`f[3] & 1` = 0) or `%` (= 1). `f[3]` also packs the
    /// operand sign-extension counts: `sa << 1`, `sb << 10`; `f[4]` is the
    /// result mask.
    DivS = 89,
    /// Wide dynamic element load: `wreg[f2] = sig[elem(f0, regs[f1])]`, whole
    /// signal image. Descriptor record at `f0`: `[first, lo, hi, width]`.
    WElemLoad = 90,
    /// Wide blocking dynamic element store: `sig[elem(f0, regs[f1])] = wreg[f2]`.
    /// Same descriptor layout as [`Op::WElemLoad`].
    WElemStore = 91,
    /// Wide NBA dynamic element store: queue `wreg[f2]` for
    /// `sig[elem(f0, regs[f1])]` or a packed RAM cell. Out-of-range indices
    /// are dropped.
    WElemStoreNba = 92,
    /// Wide NBA element read: queue the ordinary element or packed RAM cell
    /// selected by signal `f2` into destination signal `f1`. Descriptor
    /// record at `f0` holds `[first, lo, hi, width]`; `f4` preserves the
    /// two-state admission flag.
    WNbaFromElem = 93,
    /// `reg[d] = bit f[2] of signal f[1]`; the source signal may be wider
    /// than the narrow register bank.
    SigBitWide = 94,
    /// `reg[d] = (sig[f[1]] >> f[2]) & f[3]`; a ≤32-bit slice of a wide
    /// source signal.
    SigRangeWide = 95,
    /// Two-word add for 33..=64-bit values. `f[3]` is the destination width;
    /// the top result word is masked to that width.
    WAdd64 = 96,
    /// Two-word subtract for 33..=64-bit values. `f[3]` is the destination
    /// width; the top result word is masked to that width.
    WSub64 = 97,
    /// Two-word compare for 33..=64-bit values. `f[3]` is the relation
    /// (`0` eq, `1` ne, `2` lt, `3` le, `4` gt, `5` ge); `f[4]` packs the
    /// signed sign-extension shifts `sa | (sb << 8)`, with `sa=sb=255`
    /// marking unsigned comparison.
    WCmp64 = 98,
    /// Two-word two's-complement negation for 33..=64-bit values. `f[2]` is
    /// the destination width.
    WNeg64 = 99,
    /// `reg[d] = XOR-reduction of every word of wreg[s] (0/1)`.
    WRedXor = 100,
    /// In-place sign extension of a 33..=64-bit wide-bank scalar:
    /// `wreg[r]` becomes sign_extend(wreg[r], f[1]) masked to `f[2]` bits.
    SExt = 101,
    /// `wreg[d] = (wreg[a] * wreg[b]) mod 2^w` (low 64 bits of a 33..=64-bit
    /// product, masked to `f[3]` bits).
    WMul64 = 102,
    /// The lane executed `$finish`/`$stop`: the interpreter returns
    /// `ST_FINISH` and the batch run stops the lane at the current cycle.
    Finish = 103,
    /// `wreg[d] = wreg[a] << regs[b]`, masked to `f[3]` bits (wide bank).
    WShl = 104,
    /// `wreg[d] = wreg[a] >> regs[b]` (logical), masked to `f[3]` bits.
    WShr = 105,

    // ---- Compile-time fused pairs (peephole::optimize) -------------------
    // These are emitted only by the host-side peephole pass after lowering;
    // each is bit-for-bit equivalent to its constituent pair.
    /// `Const d1,v1; Const d2,v2`: `f=[d1, v1, d2, v2, 0]`.
    Const2 = 106,
    /// `Const d1,v1; LoadSig d2,sig`: `f=[d1, v1, d2, sig, 0]`.
    ConstLoadSig = 107,
    /// `Const d,v; Store sig,d,mask`: `f=[d, v, sig, mask, 0]`.
    ConstStore = 108,
    /// `LoadSig d,sig; Store sig2,d,mask`: `f=[d, sig, sig2, mask, 0]`.
    SigStore = 109,
    /// `LoadSig d,sig; BrNz d,t`: `f=[d, sig, t, 0, 0]`.
    LoadSigBrNz = 110,
    /// `Concat2 d,hi,hw,lo1,lw1; Concat2 d2,dd,lw2,lo2,lw` chain:
    /// `f=[d, s1, w1, s2, w2, s3, w3]` with
    /// `reg[d] = (r1&w1) << (w2+w3) | (r2&w2) << w3 | (r3&w3)`.
    Concat3 = 111,
    /// `LoadSig d1,sig1; LoadSig d2,sig2`: `f=[d1, sig1, d2, sig2, 0]`.
    LoadSig2 = 112,
    /// `ConstStore ...; Jmp target`: `f=[d, val, sig, mask, target]`.
    ConstStoreJmp = 113,
    /// `LoadSig d,sig; StoreNba dst,d,w,mask`: `f=[d, sig, dst, mask]`.
    SigStoreNba = 114,
}

impl Op {
    pub fn code(self) -> u32 {
        self as u32
    }

    /// Decode, or `None` for a word this build does not know. A shader that
    /// sees such a word faults instead of skipping it.
    pub fn from_code(code: u32) -> Option<Op> {
        if code > Op::SigStoreNba.code() {
            return None;
        }
        // SAFETY-free: the enum is `repr(u32)` with contiguous discriminants
        // from 0, and the range check above bounds the value.
        Some(unsafe { std::mem::transmute::<u32, Op>(code) })
    }
}

/// One instruction record. Fields are named `f0..f6` because their meaning is
/// per-opcode; see the [`Op`] docs for each variant's operand assignment.
/// Seven operand words fill the second `vec4<u32>` fetch word exactly.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Insn {
    pub op: u32,
    pub f: [u32; 7],
}

impl Insn {
    pub fn new(op: Op, f: [u32; 7]) -> Self {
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

/// Reset event encoding in the sixth block descriptor word.
///
/// The low 16 bits hold the reset signal id. Bits 16..=17 encode the reset
/// sensitivity: 1 for posedge, 2 for negedge and 3 for any change. Zero means
/// the block has no asynchronous reset term.
pub const EVENT_RESET_SIG_MASK: u32 = 0xffff;
pub const EVENT_RESET_EDGE_SHIFT: u32 = 16;
pub const RESET_EDGE_POSEDGE: u32 = 1;
pub const RESET_EDGE_NEGEDGE: u32 = 2;
pub const RESET_EDGE_ANY: u32 = 3;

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
    /// Asynchronous reset descriptor packed in the former padding word.
    pub event: u32,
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

/// Metadata for one packed-arena RAM segment in the lane's RAM image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemSeg {
    /// Word offset of cell 0 in the per-lane RAM image.
    pub base: u32,
    /// Number of cells in this segment.
    pub count: u32,
    /// Element width in bits.
    pub width: u32,
    /// Live element mask for ≤32-bit elements; zero for multi-word cells.
    pub mask: u32,
}

/// A complete device program: everything one dispatch needs, and nothing that
/// depends on host pointers.
#[derive(Clone, Debug)]
pub struct Program {
    pub insns: Vec<Insn>,
    pub blocks: Vec<Block>,
    /// Registers reserved per lane (maximum over blocks).
    pub num_regs: u32,
    /// Value words per NBA queue entry plane (the mask plane mirrors it):
    /// 0 means "derive from `reg_words`" for hand-built programs.
    pub nba_words: u32,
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
    /// Packed-arena RAM segment metadata.
    pub mem_segs: Vec<MemSeg>,
    /// Per-lane RAM initial words, laid out segment by segment.
    pub mem_init: Vec<u32>,
    /// Total RAM words in one lane's image.
    pub mem_stride: u32,
    /// Per-lane unknown-mask (X/Z) seed mirroring the signal value plane.
    /// Empty on the two-state path; length equals [`Program::sig_stride`]
    /// when [`Program::four_state`] is set.
    pub sig_xz_init: Vec<u32>,
    /// Per-lane unknown-mask seed mirroring the packed-RAM value plane. Empty
    /// on the two-state path; length equals [`Program::mem_stride`] otherwise.
    pub mem_xz_init: Vec<u32>,
    /// Four-state (X/Z) program: an unknown-mask plane mirrors every value
    /// plane. `false` on the two-state path: no unknown plane is allocated,
    /// bound, or read back, and this flag does not participate in
    /// [`program_hash`](super::manifest::program_hash), so two-state hashes
    /// stay byte-identical to the pre-four-state baseline.
    pub four_state: bool,
    /// Comb blocks in (topological layer, block id) order: executing the
    /// settle loop in this order converges in one pass for acyclic comb
    /// networks. Empty on cycle fallback or when layering has not run; the
    /// executors then keep the legacy block-id order.
    pub settle_order: Vec<u32>,
    /// A comb read-write self-loop or a signal-level pseudo-cycle exists, so
    /// one-pass settle is impossible: `settle_order` is block-id sorted and
    /// the settle loop keeps its iterative fallback passes.
    pub has_comb_cycle: bool,
    /// Wavefront pruning tables, empty when layering is unavailable (cycle
    /// fallback): comb blocks grouped by topological layer
    /// (`layer_blocks[layer_block_offs[L]..layer_block_offs[L + 1]]`) and
    /// each comb block's signal-plane read set
    /// (`block_reads[block_reads_offs[b]..block_reads_offs[b + 1]]`,
    /// clocked blocks hold empty ranges). A block executes in layer L only
    /// when one of its read signals carries a dirty bit.
    pub layer_block_offs: Vec<u32>,
    pub layer_blocks: Vec<u32>,
    pub block_reads_offs: Vec<u32>,
    pub block_reads: Vec<u32>,
    pub max_comb_layer: u32,
    /// Per-block bitmap: blocks holding a runtime-index read op always
    /// execute in their wavefront layer (see [`Program::block_reads`]).
    pub dynamic_read_bits: Vec<u32>,
    /// Per-block bitmap of wavefront cycle members: they always execute in
    /// their layer and re-run every wavefront round until the values stop
    /// changing (delta-cycle semantics).
    pub cycle_member_bits: Vec<u32>,
    /// Per-block topological layer (clocked blocks = 0).
    pub block_layer: Vec<u32>,
    /// Reverse of `block_reads`: plane word -> reader comb blocks in
    /// `(layer, block)` order. Enables sparse dirty-word event dispatch.
    pub word_readers_offs: Vec<u32>,
    pub word_readers: Vec<u32>,
    /// The design is driven by one externally supplied clock network (every
    /// clocked block belongs to it and no clock is generated sequentially):
    /// the executors treat one device cycle as one clock period and run all
    /// clocked blocks each cycle instead of waiting for clock/reset edges the
    /// device never toggles.
    pub auto_clock: bool,
}

impl Program {
    /// Flatten instructions into shader words (`INSN_WORDS` per record):
    /// `op` plus the seven operand words (two aligned `vec4<u32>` fetches).
    pub fn insn_words(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.insns.len() * INSN_WORDS);
        for insn in &self.insns {
            out.push(insn.op);
            out.extend_from_slice(&insn.f);
        }
        out
    }

    /// Blocks as six-word records:
    /// `(start, len, kind, clock_sig, edge, async_reset_event)`.
    pub fn block_words(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.blocks.len() * 6);
        for b in &self.blocks {
            out.push(b.start);
            out.push(b.len);
            out.push(b.kind as u32);
            out.push(b.clock_sig);
            out.push(b.edge);
            out.push(b.event);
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

    // ---- Four-state (X/Z) unknown-mask plane strides -----------------------
    //
    // The mask plane mirrors the value plane word-for-word: one mask `u32`
    // per value `u32`. These accessors describe that mirror layout; the
    // buffers themselves exist only when [`Program::four_state`] is set, and
    // stay empty on the two-state path.

    /// Unknown-mask words mirroring the per-lane signal image: one mask word
    /// per signal value word, stride equal to [`Program::sig_stride`].
    pub fn sig_xz_stride(&self) -> u32 {
        self.sig_stride
    }

    /// Unknown-mask words for the narrow register bank: one mask word per
    /// narrow register (the narrow bank is ≤32 bits, so one word each).
    pub fn narrow_reg_xz_words(&self) -> u32 {
        self.num_regs
    }

    /// Unknown-mask words mirroring the wide register bank: one mask word
    /// per wide-bank value word, stride equal to [`Program::wreg_stride`].
    pub fn wreg_xz_stride(&self) -> u32 {
        self.wreg_stride()
    }

    /// Unknown-mask words mirroring the packed-arena RAM image: one mask word
    /// per RAM value word, stride equal to [`Program::mem_stride`].
    pub fn mem_xz_stride(&self) -> u32 {
        self.mem_stride
    }

    /// Logical RAM pages per lane (0 when the program has no packed RAM).
    pub fn ram_pages(&self) -> u32 {
        if self.mem_stride == 0 {
            0
        } else {
            self.mem_stride.div_ceil(RAM_PAGE_WORDS)
        }
    }

    /// Per-lane page quota actually in force: the smaller of the logical page
    /// count and [`RAM_QUOTA_PAGES`], so small RAMs never fault on paging.
    pub fn ram_quota(&self) -> u32 {
        self.ram_pages().min(RAM_QUOTA_PAGES)
    }

    /// Physical pool words backing one lane: `quota` pages.
    pub fn ram_pool_stride(&self) -> u32 {
        self.ram_quota().saturating_mul(RAM_PAGE_WORDS)
    }

    /// Words occupied by one NBA queue entry. Each entry stores the signal id,
    /// the pending value words, and one mask word per pending value word. The
    /// mask lets a slice NBA commit only its assigned bits without overwriting
    /// blocking assignments to the remaining bits in the same active region.
    /// Value words per NBA entry plane; hand-built programs leave
    /// `nba_words == 0` to keep the legacy `reg_words`-derived layout.
    pub fn nba_plane_words(&self) -> u32 {
        if self.nba_words != 0 {
            self.nba_words
        } else if self.reg_words != 0 {
            self.reg_words
        } else {
            1
        }
    }

    /// Words occupied by one NBA queue entry: the signal id, then the value
    /// word(s) and the store-enable mask word(s).
    pub fn nba_entry_words(&self) -> u32 {
        1 + 2 * self.nba_plane_words()
    }

    /// Per-lane open-addressed hash table size (power of two) used by the
    /// Memory kernel to find pending NBA entries in O(1).
    pub fn nba_ht_size(&self) -> u32 {
        self.nba_cap.saturating_mul(2).max(64).next_power_of_two()
    }

    /// Words per lane appended to the value NBA plane for the hash index and
    /// its per-entry home-slot table (Memory placement only).
    pub fn nba_index_words(&self) -> u32 {
        self.nba_ht_size() + self.nba_cap
    }

    /// Per-entry NBA queue words for the whole lane image.
    pub fn nba_stride(&self) -> u32 {
        self.nba_cap * self.nba_entry_words()
    }

    /// Signal word index in the per-lane image.
    pub fn sig_word(&self, sig: u32, word: u32) -> u32 {
        self.signals[sig as usize].offset + word
    }

    /// Fill `Signal::offset`, `sig_stride`, RAM segment bases and
    /// `reg_words`-independent layout. Call after the signal list, wide-bank
    /// width and RAM segments are set; must run before the driver sizes buffers
    /// or the shader reads offsets.
    pub fn finalize(&mut self) {
        let mut off = 0u32;
        for s in &mut self.signals {
            s.offset = off;
            off += s.words;
        }
        self.sig_stride = off;
        let mut mem_off = 0u32;
        for seg in &mut self.mem_segs {
            seg.base = mem_off;
            mem_off = mem_off.saturating_add(seg.count * words_for(seg.width));
        }
        self.mem_stride = mem_off;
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

    /// True when the kernel must evaluate per-block clock/reset events. The
    /// legacy single-clock, reset-free schedule runs all clocked blocks once
    /// per tick and keeps its original hot path and buffer layout.
    pub fn event_mode(&self) -> bool {
        if self.auto_clock {
            return false;
        }
        let mut clocks = Vec::new();
        for b in self.clocked_blocks().map(|(_, b)| b) {
            if b.event != 0 {
                return true;
            }
            let key = (b.clock_sig, b.edge);
            if !clocks.contains(&key) {
                clocks.push(key);
            }
        }
        clocks.len() > 1
    }

    /// Number of compact per-lane words for event edge history. The first
    /// plane stores the previous known LSB and the second plane marks signals
    /// whose previous value was X/Z. Only monitored clock/reset bits are read,
    /// but a full signal bitmap keeps signal-id indexing direct and is at most
    /// 32 words/lane for the two planes.
    pub fn edge_state_words(&self) -> u32 {
        (((self.signals.len() + 31) / 32).max(1) * 2) as u32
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
        if self.mem_segs.len() > MEM_MAX_SEGS as usize {
            return Err(format!(
                "RAM segment count {} exceeds the {MEM_MAX_SEGS}-segment limit",
                self.mem_segs.len()
            ));
        }
        for (i, seg) in self.mem_segs.iter().enumerate() {
            if seg.count == 0 || seg.count > MEM_MAX_COUNT {
                return Err(format!(
                    "RAM segment {i} count {} exceeds the {MEM_MAX_COUNT}-cell limit",
                    seg.count
                ));
            }
            if seg.width == 0 || seg.width > MAX_WIDTH {
                return Err(format!(
                    "RAM segment {i} width {} exceeds the {MAX_WIDTH}-bit element limit",
                    seg.width
                ));
            }
            if words_for(seg.width) > MAX_WORDS {
                return Err(format!(
                    "RAM segment {i} element words {} exceed the {MAX_WORDS}-word kernel limit",
                    words_for(seg.width)
                ));
            }
            if seg.width <= 32 && seg.mask == 0 {
                return Err(format!("RAM segment {i} has an empty element mask"));
            }
        }
        if self.mem_init.len() != self.mem_stride as usize {
            return Err(format!(
                "RAM initial image has {} words but the lane stride is {}",
                self.mem_init.len(),
                self.mem_stride
            ));
        }
        if self.four_state {
            if self.sig_xz_init.len() != self.sig_stride as usize {
                return Err(format!(
                    "four-state signal mask seed has {} words but the signal stride is {}",
                    self.sig_xz_init.len(),
                    self.sig_stride
                ));
            }
            if self.mem_xz_init.len() != self.mem_stride as usize {
                return Err(format!(
                    "four-state RAM mask seed has {} words but the RAM stride is {}",
                    self.mem_xz_init.len(),
                    self.mem_stride
                ));
            }
        } else if !self.sig_xz_init.is_empty() || !self.mem_xz_init.is_empty() {
            return Err("two-state program must carry no unknown-mask seed plane".into());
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
            Reject::Wide(w) => {
                if *w > MAX_WIDTH {
                    format!("signal/value width {w} exceeds the {MAX_WIDTH}-bit device domain")
                } else {
                    format!(
                        "narrow scalar GPU opcode path cannot lower a {w}-bit operand/result; \
                         wide-word lowering is not available for this shape"
                    )
                }
            }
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
    fn insn_words_are_eight_per_record() {
        let mut program = Program {
            insns: vec![
                Insn::new(Op::Halt, [0; 7]),
                Insn::new(Op::Const, [1, 7, 0, 0, 0, 0, 0]),
            ],
            blocks: vec![Block {
                start: 0,
                len: 2,
                kind: BlockKind::Clocked,
                clock_sig: 0,
                edge: 1,
                event: 0,
            }],
            num_regs: 2,
            signals: vec![Signal::new(8, false)],
            nba_cap: NBA_CAP,
            nba_words: 0,
            max_settle: MAX_SETTLE,
            reg_words: 0,
            sig_stride: 0,
            const_words: Vec::new(),
            jump_words: Vec::new(),
            elem_words: Vec::new(),
            mem_segs: Vec::new(),
            mem_init: Vec::new(),
            mem_stride: 0,
            sig_xz_init: Vec::new(),
            mem_xz_init: Vec::new(),
            four_state: false,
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
                auto_clock: false,
        };
        program.finalize();
        let words = program.insn_words();
        assert_eq!(words.len(), 2 * INSN_WORDS);
        assert_eq!(&words[INSN_WORDS..INSN_WORDS + 5], &[1, 1, 7, 0, 0]);
        assert_eq!(&words[INSN_WORDS + 5..2 * INSN_WORDS], &[0, 0, 0]);
        assert_eq!(program.block_words().len(), 6);
        assert_eq!(program.sig_widths(), vec![8]);
    }

    #[test]
    fn rejects_describe_the_reason() {
        let narrow = Reject::Wide(64).describe();
        assert!(narrow.contains("64"));
        assert!(narrow.contains("narrow scalar GPU opcode path"));
        let domain = Reject::Wide(MAX_WIDTH + 1).describe();
        assert!(domain.contains("1025"));
        assert!(domain.contains("device domain"));
        assert!(Reject::Opcode("Wide").describe().contains("Wide"));
    }
}
