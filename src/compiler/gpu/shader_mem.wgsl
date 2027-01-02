// Device-side interpreter for the optional wgpu regression backend (device
// memory placement). Identical semantics to shader.wgsl; lane state lives in
// `lane * stride` slices of the storage buffers instead of private arrays.

struct Params {
    n_lanes: u32,
    n_cycles: u32,
    n_blocks: u32,
    n_insns: u32,
    n_regs: u32,
    n_sigs: u32,
    nba_cap: u32,
    max_settle: u32,
    n_clocked: u32,
    base_cycle: u32,
    sig_stride: u32,
    reg_words: u32,
    mem_stride: u32,
    n_commands: u32,
    n_checks: u32,
    // 1 when the program carries an unknown-mask plane; runtime-only dispatch
    // flag, not part of the cached program record.
    four_state: u32,
    event_mode: u32,
    // Comb blocks in (topological layer, block id) order. 0 disables the
    // layered settle: the loop falls back to the legacy block-id order.
    n_comb: u32,
    // 1 enables the wavefront settle (pruning tables + cycle-member
    // iteration); 0 keeps the layered full-block settle.
    n_prune: u32,
    max_comb_layer: u32,
    dirty_words: u32,
    dirty_stride: u32,
    // Segment offsets of the packed prune-tables buffer (binding 24).
    t_layer_off: u32,
    t_layer_blocks: u32,
    t_reads_offs: u32,
    t_reads: u32,
    t_dyn_bits: u32,
    t_cyc_bits: u32,
    t_word_readers_offs: u32,
    t_word_readers: u32,
    t_block_layer: u32,
    active_seen_words: u32,
    d_dirty_list: u32,
    d_dirty_len: u32,
    d_active_seen: u32,
    d_layer_len: u32,
    d_layer_blocks: u32,
    private_regs: u32,
    // Sparse packed-RAM paging (binding 27): logical pages per lane, the
    // per-lane pool page quota, and pool words backing one lane.
    ram_pages: u32,
    ram_quota: u32,
    ram_pool_stride: u32,
    // Sparse touched-word summary for the cyclic-layer delta snapshot
    // (bitmask over the touched-bitmap words, in the former dirty_next area).
    d_touch_summary: u32,
    // NBA geometry: value words per entry plane, hash index base/size and
    // per-entry home-slot array base (in the same per-lane value plane).
    nba_words: u32,
    nba_ht_base: u32,
    nba_ht_size: u32,
    nba_home_base: u32,
    // Segment offset of the per-layer cyclic-member bitmap in `tables`.
    t_layer_cyclic: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
// Eight u32 per instruction: two 16-byte-aligned vec4 loads (op, f0..f4, pad).
@group(0) @binding(1) var<storage, read> insns: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> blocks: array<u32>;
@group(0) @binding(3) var<storage, read_write> sigs: array<u32>;
@group(0) @binding(4) var<storage, read_write> regs: array<u32>;
@group(0) @binding(5) var<storage, read_write> nba: array<u32>;
@group(0) @binding(6) var<storage, read_write> lane_info: array<u32>;
@group(0) @binding(7) var<storage, read_write> wregs: array<u32>;
@group(0) @binding(8) var<storage, read> sig_meta: array<u32>;
@group(0) @binding(9) var<storage, read> const_pool: array<u32>;
@group(0) @binding(10) var<storage, read> jump_pool: array<u32>;
// Element descriptor pool: four-word records [first, lo, hi, mask].
@group(0) @binding(11) var<storage, read> elem_pool: array<u32>;
// Packed RAM segment metadata: four-word records [base, count, width, mask].
@group(0) @binding(12) var<storage, read> mem_meta: array<u32>;
// Per-lane packed RAM image, lane * mem_stride words.
@group(0) @binding(13) var<storage, read_write> rams: array<u32>;
// Six-word Poke/Check records: kind, cycle, signal, word, value/expected, mask.
@group(0) @binding(14) var<storage, read> commands: array<u32>;
// Per-lane checker failures: one count word followed by six-word records.
@group(0) @binding(15) var<storage, read_write> failures: array<u32>;
// Unknown-mask (X/Z) mirrors. On the two-state path these bind a one-word zero
// dummy and are never indexed. The wide-bank mirror (binding 20) tracks one
// mask word per wide value word on the four-state path only.
@group(0) @binding(16) var<storage, read_write> sigs_xz: array<u32>;
@group(0) @binding(17) var<storage, read_write> regs_xz: array<u32>;
@group(0) @binding(18) var<storage, read_write> rams_xz: array<u32>;
@group(0) @binding(19) var<storage, read_write> nba_xz: array<u32>;
@group(0) @binding(20) var<storage, read_write> wregs_xz: array<u32>;
// Per-lane previous LSB bitmap for clock/reset event detection.
@group(0) @binding(21) var<storage, read_write> edge_state: array<u32>;
// Per-lane settle snapshot of the signal plane: convergence is the NET
// change across a settle pass, not the first store (a clear-then-rewrite
// block keeps intermediate stores from faking progress).
@group(0) @binding(22) var<storage, read_write> settle_shadow: array<u32>;
// Comb blocks in (topological layer, block id) order: executing the settle
// loop in this order converges in one pass for acyclic comb networks.
@group(0) @binding(23) var<storage, read> settle_order: array<u32>;
// Wavefront pruning: all six read-only tables packed into one buffer
// (segment offsets in Params), plus the per-lane dirty bitmap pair
// (dirty + dirty_next, `dirty_stride` words per lane).
@group(0) @binding(24) var<storage, read> tables: array<u32>;
@group(0) @binding(25) var<storage, read_write> prune_dirty: array<u32>;
// Sparse packed-RAM page table: per lane, `ram_pages` slot entries (0xFFFFFFFF
// = absent) followed by the lane's allocated-page count.
@group(0) @binding(27) var<storage, read_write> ram_tables: array<u32>;

const CMD_POKE: u32 = 0u;
const CMD_CHECK: u32 = 1u;

const OP_HALT: u32 = 0u;
const OP_CONST: u32 = 1u;
const OP_LOADSIG: u32 = 2u;
const OP_SIGBIT: u32 = 3u;
const OP_SIGRANGE: u32 = 4u;
const OP_BIT: u32 = 5u;
const OP_RANGE: u32 = 6u;
const OP_XOR: u32 = 7u;
const OP_AND: u32 = 8u;
const OP_OR: u32 = 9u;
const OP_NOT: u32 = 10u;
const OP_XORC: u32 = 11u;
const OP_EQC: u32 = 12u;
const OP_ADD: u32 = 13u;
const OP_SUB: u32 = 14u;
const OP_MUL: u32 = 15u;
const OP_MOD: u32 = 16u;
const OP_DIV: u32 = 17u;
const OP_NEGATE: u32 = 18u;
const OP_MASK: u32 = 19u;
const OP_SHL: u32 = 20u;
const OP_SHR: u32 = 21u;
const OP_ASHR: u32 = 22u;
const OP_EQ: u32 = 23u;
const OP_NEQ: u32 = 24u;
const OP_LT: u32 = 25u;
const OP_LEQ: u32 = 26u;
const OP_GT: u32 = 27u;
const OP_GEQ: u32 = 28u;
const OP_CMPS: u32 = 29u;
const OP_SEL: u32 = 30u;
const OP_LOGNOT: u32 = 31u;
const OP_LOGAND: u32 = 32u;
const OP_LOGOR: u32 = 33u;
const OP_REDOR: u32 = 34u;
const OP_REDAND: u32 = 35u;
const OP_REDXOR: u32 = 36u;
const OP_CONCAT2: u32 = 37u;
const OP_STORE: u32 = 38u;
const OP_STORENBA: u32 = 39u;
const OP_CONSTNBA: u32 = 40u;
const OP_RANGESTORE: u32 = 41u;
const OP_RANGESTORENBA: u32 = 42u;
const OP_BRFALSE: u32 = 43u;
const OP_BRNZ: u32 = 44u;
const OP_BRSIGFALSE: u32 = 45u;
const OP_JMP: u32 = 46u;
const OP_NOP: u32 = 47u;
const OP_WLOADSIG: u32 = 48u;
const OP_WCONST: u32 = 49u;
const OP_WXOR: u32 = 50u;
const OP_WAND: u32 = 51u;
const OP_WOR: u32 = 52u;
const OP_WNOT: u32 = 53u;
const OP_WSEL: u32 = 54u;
const OP_WCONCATPART: u32 = 55u;
const OP_WMASK: u32 = 56u;
const OP_WSIGRANGE: u32 = 57u;
const OP_WREPL: u32 = 58u;
const OP_WSTORE: u32 = 59u;
const OP_WSTORENBA: u32 = 60u;
const OP_WRANGESTORE: u32 = 61u;
const OP_WRANGESTORENBA: u32 = 62u;
const OP_WREDOR: u32 = 63u;
const OP_WREDAND: u32 = 64u;
const OP_WREDXOR: u32 = 100u;
const OP_SEXT: u32 = 101u;
const OP_WMUL64: u32 = 102u;
const OP_FINISH: u32 = 103u;
const OP_WSHL: u32 = 104u;
const OP_WSHR: u32 = 105u;
// Compile-time fused pairs (peephole::optimize).
const OP_CONST2: u32 = 106u;
const OP_CONSTLOADSIG: u32 = 107u;
const OP_CONSTSTORE: u32 = 108u;
const OP_SIGSTORE: u32 = 109u;
const OP_LOADSIGBRNZ: u32 = 110u;
const OP_CONCAT3: u32 = 111u;
const OP_LOADSIG2: u32 = 112u;
const OP_CONSTSTOREJMP: u32 = 113u;
const OP_SIGSTORENBA: u32 = 114u;
const OP_WRANGEFROMW: u32 = 65u;
const OP_WBITFROMW: u32 = 66u;
const OP_WFROMN: u32 = 67u;
const OP_NFROMW: u32 = 68u;
const OP_WCOPY: u32 = 69u;
const OP_CASEJMP: u32 = 70u;
const OP_CASEMASKJMP: u32 = 71u;
const OP_BITDYN: u32 = 72u;
const OP_RANGESELW: u32 = 73u;
const OP_SIGRANGEDYN: u32 = 74u;
const OP_BITSTOREDYN: u32 = 75u;
const OP_RANGESTOREDYN: u32 = 76u;
const OP_RANGESTORENBADYN: u32 = 77u;
const OP_ELEMLOAD: u32 = 78u;
const OP_ELEMSTORE: u32 = 79u;
const OP_ELEMSTORENBA: u32 = 80u;
const OP_ELEMSTORENBAFROMSIG: u32 = 81u;
const OP_NBAFROMELEM: u32 = 82u;
const OP_WRANGE: u32 = 83u;
const OP_WASHR: u32 = 84u;
const OP_RANGEFILLW: u32 = 85u;
const OP_RANGEFILLNBAW: u32 = 86u;
const OP_RANGESTOREW: u32 = 87u;
const OP_RANGESTORENBAW: u32 = 88u;
const OP_DIVS: u32 = 89u;
const OP_WELEMLOAD: u32 = 90u;
const OP_WELEMSTORE: u32 = 91u;
const OP_WELEMSTORENBA: u32 = 92u;
const OP_WNBAFROMELEM: u32 = 93u;
const OP_SIGBITWIDE: u32 = 94u;
const OP_SIGRANGEWIDE: u32 = 95u;
const OP_WADD64: u32 = 96u;
const OP_WSUB64: u32 = 97u;
const OP_WCMP64: u32 = 98u;
const OP_WNEG64: u32 = 99u;

const ST_RAM_OVERFLOW: u32 = 6u;
const RAM_PAGE_SHIFT: u32 = 10u;
const RAM_PAGE_WORDS: u32 = 1024u;
const RAM_PAGE_MASK: u32 = 1023u;
const ST_OK: u32 = 0u;
const ST_FAULT: u32 = 1u;
const ST_SETTLE: u32 = 2u;
const ST_NBA_OVERFLOW: u32 = 3u;
const ST_DIVERGED: u32 = 4u;
const ST_FINISH: u32 = 5u;

// Specialized per program by the driver from the design's actual wide-bank
// word count; no fixed upper bound on the design.
const MAX_WREG_WORDS: u32 = @XEZIM_OLDW_WORDS@u;
const PACKED_FLAG: u32 = 0x80000000u;
const PACKED_SEG_MASK: u32 = 0x7Fu;
const PACKED_SLOT_MASK: u32 = 0xFFFFFFu;

struct ElemRef {
    valid: u32,
    packed: u32,
    sig: u32,
    seg: u32,
    slot: u32,
}

var<private> lane: u32;
var<private> changed: u32;
var<private> round_changed: u32;
var<private> wf_layer: u32 = 0xFFFFFFFFu;
var<private> wf_late: u32 = 0u;
var<private> wf_waking: u32 = 0u;
var<private> wf_snap: u32 = 0u;
var<private> nba_len: u32;
var<private> overflow: u32;
var<private> ram_over: u32;
var<private> fault_pc: u32;
var<private> fail_n: u32;
var<private> wf_in_settle: u32 = 0u;

// Narrow register window staged in thread-private storage when the design
// fits the private stack budget; the driver specializes the array length to
// `program.num_regs` and clears `P.private_regs` for larger designs so they
// transparently stay on the lane storage bank.
const MEM_PRIVATE_REGS: u32 = @XEZIM_PRIVATE_REGS@u;
var<private> R: array<u32, MEM_PRIVATE_REGS>;

fn entry_words() -> u32 {
    return 1u + 2u * P.nba_words;
}
fn nba_mask_base(base: u32) -> u32 {
    return base + 1u + P.nba_words;
}
// A signal operand is either a raw signal id (meta lookup) or a resolved
// reference packed by the driver as tag|offset|words<<21, which removes the
// dependent sig_meta load from the hot path.
const SIGREF_TAG: u32 = 0x40000000u;
const SIGREF_OFF_MASK: u32 = 0x1FFFFFu;
fn sig_off(sig: u32) -> u32 {
    if (sig & SIGREF_TAG) != 0u { return sig & SIGREF_OFF_MASK; }
    return sig_meta[sig * 2u];
}
fn sig_w(sig: u32) -> u32 {
    if (sig & SIGREF_TAG) != 0u { return (sig >> 21u) & 0x3Fu; }
    return sig_meta[sig * 2u + 1u];
}
fn sig_ref(id: u32) -> u32 {
    let off = sig_meta[id * 2u];
    let w = sig_meta[id * 2u + 1u];
    return SIGREF_TAG | off | (w << 21u);
}
fn w_off(r: u32) -> u32 { return r * @XEZIM_REG_WORDS@u; }
fn failure_stride() -> u32 { return 1u + P.n_checks * 6u; }

fn apply_pokes(global_cycle: u32) {
    for (var i: u32 = 0u; i < P.n_commands; i = i + 1u) {
        let base = i * 6u;
        if (commands[base] == CMD_POKE && commands[base + 1u] == global_cycle) {
            let signal = commands[base + 2u];
            let word = commands[base + 3u];
            let value = commands[base + 4u];
            let mask = commands[base + 5u];
            let idx = sig_off(signal) + word;
            let old = sget(idx);
            sset(idx, (old & ~mask) | (value & mask));
            sxset(idx, sxget(idx) & ~mask);
        }
    }
}

fn apply_checks(global_cycle: u32) {
    for (var i: u32 = 0u; i < P.n_commands; i = i + 1u) {
        let base = i * 6u;
        if (commands[base] == CMD_CHECK && commands[base + 1u] == global_cycle) {
            let signal = commands[base + 2u];
            let word = commands[base + 3u];
            let expected = commands[base + 4u] & commands[base + 5u];
            let actual = sget(sig_off(signal) + word) & commands[base + 5u];
            if (actual != expected) {
                let rec = 1u + fail_n * 6u;
                failures[lidx(rec)] = global_cycle;
                failures[lidx(rec + 1u)] = signal;
                failures[lidx(rec + 2u)] = word;
                failures[lidx(rec + 3u)] = expected;
                failures[lidx(rec + 4u)] = actual;
                failures[lidx(rec + 5u)] = commands[base + 5u];
                fail_n = fail_n + 1u;
            }
        }
    }
}

fn sget(i: u32) -> u32 {
    return sigs[lidx(i)];
}
fn sset(i: u32, v: u32) {
    let old = sigs[lidx(i)];
    if (four() != 0u) {
        let oldx = sigs_xz[lidx(i)];
        if (old != v) {
            snap_touch(i, old, oldx);
            sigs[lidx(i)] = v;
        }
    } else if (old != v) {
        snap_touch(i, old, 0u);
        sigs[lidx(i)] = v;
    }
}
fn sset_old(i: u32, old: u32, v: u32) {
    if (old != v) {
        snap_touch(i, old, sxget(i));
        sigs[lidx(i)] = v;
    }
}
// Update value and X/Z mask of one signal word from known old values.
fn sset_pair_old(i: u32, ov: u32, ox: u32, nv: u32, nx: u32) {
    if (four() != 0u) {
        if (ov != nv || ox != nx) {
            snap_touch(i, ov, ox);
            sigs[lidx(i)] = nv;
            if (ox != nx) { sigs_xz[lidx(i)] = nx; }
            changed = 1u;
        }
    } else if (ov != nv) {
        snap_touch(i, ov, 0u);
        sigs[lidx(i)] = nv;
        changed = 1u;
    }
}
fn sset_pair(i: u32, nv: u32, nx: u32) {
    let ov = sigs[lidx(i)];
    if (four() != 0u) {
        let ox = sigs_xz[lidx(i)];
        sset_pair_old(i, ov, ox, nv, nx);
    } else {
        sset_pair_old(i, ov, 0u, nv, 0u);
    }
}
// Combined dirty-word snapshot + sparse event record. During settle (when
// wf_in_settle != 0) the first change of a plane word saves its pre-pass value
// and X/Z mask into settle_shadow and marks it in the touched bitmap; the word
// is also appended once to the sparse dirty-word list for event dispatch.
fn snap_touch(idx: u32, oldv: u32, oldx: u32) {
    if (@XEZIM_PRUNE_ON@ == 0u) { return; }
    let w = idx / 32u;
    let bit = 1u << (idx % 32u);
    let sb = 2u * P.dirty_words + w;
    // Issue the three bitmap reads together: their addresses do not depend on
    // each other, so one memory round-trip replaces three chained ones.
    if (wf_snap != 0u) {
        let touched = prune_dirty[lidx(sb)];
        if ((touched & bit) == 0u) {
            prune_dirty[lidx(sb)] = touched | bit;
            settle_shadow[lidx(idx)] = oldv;
            if (four() != 0u) {
                settle_shadow[lidx(P.sig_stride + idx)] = oldx;
            }
            // Mark the touched-bitmap word in the per-pass summary so
            // snap_net visits only nonzero groups instead of the whole plane.
            let si = P.d_touch_summary + (w / 32u);
            let sbit = 1u << (w % 32u);
            let sv = prune_dirty[lidx(si)];
            if ((sv & sbit) == 0u) {
                prune_dirty[lidx(si)] = sv | sbit;
            }
        }
    }
    let cur = prune_dirty[lidx(w)];
    let len = prune_dirty[lidx(P.d_dirty_len)];
    if ((cur & bit) == 0u) {
        prune_dirty[lidx(w)] = cur | bit;
        if (len < P.sig_stride) {
            prune_dirty[lidx(P.d_dirty_list + len)] = idx;
            prune_dirty[lidx(P.d_dirty_len)] = len + 1u;
        }
    }
    round_changed = 1u;
}
fn wf_wake_word(idx: u32) {
    let r0 = tables[P.t_word_readers_offs + idx];
    let r1 = tables[P.t_word_readers_offs + idx + 1u];
    for (var r: u32 = r0; r < r1; r = r + 1u) {
        wf_push_block(tables[P.t_word_readers + r]);
    }
}
fn snap_bits(w: u32, bits: u32) -> u32 {
    if (bits == 0u) { return 0u; }
    prune_dirty[lidx(2u * P.dirty_words + w)] = 0u;
    var net = 0u;
    var b = bits;
    loop {
        let tz = countTrailingZeros(b);
        let idx = w * 32u + tz;
        var changed = 0u;
        if (settle_shadow[lidx(idx)] != sigs[lidx(idx)]) { changed = 1u; }
        if (four() != 0u) {
            if (settle_shadow[lidx(P.sig_stride + idx)] != sigs_xz[lidx(idx)]) { changed = 1u; }
        }
        if (changed != 0u) {
            net = 1u;
            if (wf_waking != 0u) { wf_wake_word(idx); }
        }
        b = b & (b - 1u);
        if (b == 0u) { break; }
    }
    return net;
}
fn snap_net() -> u32 {
    var net = 0u;
    let nsum = (P.dirty_words + 31u) / 32u;
    for (var s: u32 = 0u; s < nsum; s = s + 1u) {
        let sw = P.d_touch_summary + s;
        var sum = prune_dirty[lidx(sw)];
        if (sum == 0u) { continue; }
        prune_dirty[lidx(sw)] = 0u;
        loop {
            let g = s * 32u + countTrailingZeros(sum);
            let bits = prune_dirty[lidx(2u * P.dirty_words + g)];
            net = net | snap_bits(g, bits);
            sum = sum & (sum - 1u);
            if (sum == 0u) { break; }
        }
    }
    return net;
}
fn rget(i: u32) -> u32 {
    if (@XEZIM_PRIVATE_REGS_ON@ != 0u) { return R[i]; }
    return regs[lidx(i)];
}
fn rset(i: u32, v: u32) {
    if (@XEZIM_PRIVATE_REGS_ON@ != 0u) {
        R[i] = v;
    } else {
        regs[lidx(i)] = v;
    }
}
fn wget(r: u32, word: u32) -> u32 {
    return wregs[lidx(w_off(r) + word)];
}
fn wset(r: u32, word: u32, v: u32) {
    wregs[lidx(w_off(r) + word)] = v;
}
fn nba_stride() -> u32 {
    return P.nba_cap * entry_words();
}
fn nget(i: u32) -> u32 {
    return nba[lidx(i)];
}
fn nset(i: u32, v: u32) {
    nba[lidx(i)] = v;
}

// ---- Unknown-mask (X/Z) plane accessors ------------------------------------
// Every mask accessor is a no-op / zero on the two-state path, so the dummy
// one-word bindings are never indexed beyond their single word.

fn four() -> u32 {
    return @XEZIM_FOUR_STATE@u;
}
// Per-lane arrays are stored lane-fastest: word `i` of lane `l` lives at
// `i * n_lanes + l`, so the 32 lanes of a warp touch adjacent words
// (coalesced 128-byte transactions instead of 32 scattered cache lines).
fn lidx(i: u32) -> u32 { return i * P.n_lanes + lane; }
fn sxget(i: u32) -> u32 {
    if (four() == 0u) { return 0u; }
    return sigs_xz[lidx(i)];
}
fn sxset(i: u32, v: u32) {
    if (four() != 0u) {
        let oldx = sigs_xz[lidx(i)];
        let oldv = sigs[lidx(i)];
        if (oldx != v) {
            snap_touch(i, oldv, oldx);
            sigs_xz[lidx(i)] = v;
        }
    }
}

// ---- Per-block clock/reset event scheduling -------------------------------
const EVENT_RESET_SIG_MASK: u32 = 0xffffu;
const EVENT_RESET_EDGE_SHIFT: u32 = 16u;
const RESET_EDGE_POSEDGE: u32 = 1u;
const RESET_EDGE_NEGEDGE: u32 = 2u;
const RESET_EDGE_ANY: u32 = 3u;

fn edge_stride() -> u32 { return (P.n_sigs + 31u) / 32u; }
fn edge_bit(sig: u32, unknown: bool) -> bool {
    let word = sig >> 5u;
    let bit = sig & 31u;
    let plane = select(0u, edge_stride(), unknown);
    return (edge_state[lidx(plane + word)] & (1u << bit)) != 0u;
}
fn set_edge_bit(sig: u32, unknown: bool, value: bool) {
    let word = sig >> 5u;
    let bit = sig & 31u;
    let plane = select(0u, edge_stride(), unknown);
    let mask = 1u << bit;
    let at = lidx(plane + word);
    if (value) {
        edge_state[at] = edge_state[at] | mask;
    } else {
        edge_state[at] = edge_state[at] & ~mask;
    }
}
fn scalar_known(sig: u32) -> bool {
    if (sig == 0xffffffffu) { return false; }
    return sxget(sig_off(sig)) == 0u;
}
fn scalar_high(sig: u32) -> bool {
    return (sget(sig_off(sig)) & 1u) != 0u;
}
fn block_event_fires(k: u32, cycle: u32) -> bool {
    let base = k * 6u;
    let clock_sig = blocks[base + 3u];
    let clock_edge = blocks[base + 4u];
    let event = blocks[base + 5u];
    var fires = false;

    if (scalar_known(clock_sig)) {
        let current = scalar_high(clock_sig);
        let previous = edge_bit(clock_sig, false);
        let previous_unknown = edge_bit(clock_sig, true);
        if (clock_edge == 1u) {
            fires = fires || (current && (!previous || previous_unknown));
        } else if (clock_edge == 2u) {
            fires = fires || (!current && (previous || previous_unknown));
        }
    }

    if (event != 0u) {
        let reset_sig = event & EVENT_RESET_SIG_MASK;
        let reset_edge = (event >> EVENT_RESET_EDGE_SHIFT) & 3u;
        if (scalar_known(reset_sig)) {
            let current = scalar_high(reset_sig);
            let previous = edge_bit(reset_sig, false);
            let previous_unknown = edge_bit(reset_sig, true);
            if (reset_edge == RESET_EDGE_POSEDGE) {
                fires = fires || (current && (!previous || previous_unknown));
                if (cycle == 0u) { fires = fires || current; }
            } else if (reset_edge == RESET_EDGE_NEGEDGE) {
                fires = fires || (!current && (previous || previous_unknown));
                if (cycle == 0u) { fires = fires || !current; }
            } else if (reset_edge == RESET_EDGE_ANY) {
                fires = fires || (previous_unknown || (previous != current));
            }
        }
    }
    return fires;
}
fn update_monitored_edge(sig: u32) {
    if (sig == 0xffffffffu) { return; }
    if (scalar_known(sig)) {
        set_edge_bit(sig, true, false);
        set_edge_bit(sig, false, scalar_high(sig));
    } else {
        set_edge_bit(sig, true, true);
    }
}
fn update_block_edges(k: u32) {
    let base = k * 6u;
    let clock_sig = blocks[base + 3u];
    let event = blocks[base + 5u];
    update_monitored_edge(clock_sig);
    if (event != 0u) {
        let reset_sig = event & EVENT_RESET_SIG_MASK;
        update_monitored_edge(reset_sig);
    }
}

fn rxget(i: u32) -> u32 {
    if (four() == 0u) { return 0u; }
    return regs_xz[lidx(i)];
}
fn rxset(i: u32, v: u32) {
    if (four() != 0u) {
        regs_xz[lidx(i)] = v;
    }
}
fn wxget(r: u32, word: u32) -> u32 {
    if (four() == 0u) { return 0u; }
    return wregs_xz[lidx(w_off(r) + word)];
}
fn wxset(r: u32, word: u32, v: u32) {
    if (four() != 0u) {
        wregs_xz[lidx(w_off(r) + word)] = v;
    }
}
fn poison_binary(d: u32, a: u32, b: u32, mask: u32) {
    if (four() == 0u) { return; }
    if ((rxget(a) | rxget(b)) != 0u) {
        rset(d, 0u);
        rxset(d, mask);
    } else {
        rxset(d, 0u);
    }
}fn mxget(seg: u32, slot: u32) -> u32 {
    if (four() == 0u) { return 0u; }
    return mram_read(mem_cell(seg, slot));
}
fn mxget_word(seg: u32, slot: u32, word: u32) -> u32 {
    if (four() == 0u) { return 0u; }
    return mram_read(mem_cell(seg, slot) + word);
}
fn mxset(seg: u32, slot: u32, v: u32) {
    if (four() != 0u) {
        mram_write(mem_cell(seg, slot), v);
    }
}
fn mxset_word(seg: u32, slot: u32, word: u32, v: u32) {
    if (four() != 0u) {
        mram_write(mem_cell(seg, slot) + word, v);
    }
}
fn elem_xz(r: ElemRef) -> u32 {
    if (four() == 0u) { return 0u; }
    return select(sxget(sig_off(r.sig)), mxget(r.seg, r.slot), r.packed == 1u);
}
fn nxget(i: u32) -> u32 {
    if (four() == 0u) { return 0u; }
    return nba_xz[lidx(i)];
}
fn nxset(i: u32, v: u32) {
    if (four() != 0u) {
        nba_xz[lidx(i)] = v;
    }
}

// Kleene unknown-mask rules, mirrored from `refcpu.rs` / `simulator/ts_x.rs`.
// Each pair is (value plane, unknown-mask plane); mask bit i is 1 when value
// bit i is X or Z.
fn and_p(av: u32, ax: u32, bv: u32, bx: u32) -> vec2<u32> {
    let any = ax | bx;
    return vec2<u32>(av & bv & ~any, any & ~((~av & ~ax) | (~bv & ~bx)));
}
fn or_p(av: u32, ax: u32, bv: u32, bx: u32) -> vec2<u32> {
    let known1 = (av & ~ax) | (bv & ~bx);
    return vec2<u32>(known1, (ax | bx) & ~known1);
}
fn xor_p(av: u32, ax: u32, bv: u32, bx: u32) -> vec2<u32> {
    let rx = ax | bx;
    return vec2<u32>((av ^ bv) & ~rx, rx);
}
fn eq_p(av: u32, ax: u32, bv: u32, bx: u32) -> vec2<u32> {
    if ((ax | bx) == 0u) {
        return vec2<u32>(select(0u, 1u, av == bv), 0u);
    }
    if (((av ^ bv) & ~ax & ~bx) != 0u) {
        return vec2<u32>(0u, 0u);
    }
    return vec2<u32>(0u, 1u);
}
fn ne_p(av: u32, ax: u32, bv: u32, bx: u32) -> vec2<u32> {
    let q = eq_p(av, ax, bv, bx);
    if (q.y != 0u) {
        return vec2<u32>(0u, 1u);
    }
    return vec2<u32>(q.x ^ 1u, 0u);
}
fn merge_p(av: u32, ax: u32, bv: u32, bx: u32, mask: u32) -> vec2<u32> {
    let agree = ~ax & ~bx & ~(av ^ bv);
    return vec2<u32>(av & agree, ~agree & mask);
}
// Resolved condition: 1 known true, 0 known false, 2 unknown.
fn t3(c: u32, x: u32) -> u32 {
    if ((c & ~x) != 0u) { return 1u; }
    if (x != 0u) { return 2u; }
    return 0u;
}

// Blocking write: participates in the settle loop's change detection.
fn store_sig(sig: u32, val: u32, mask: u32) {
    let idx = sig_off(sig);
    let nv = val & mask;
    let old = sigs[lidx(idx)];
    if (old != nv) {
        snap_touch(idx, old, sxget(idx));
        sigs[lidx(idx)] = nv;
        changed = 1u;
    }
}

fn store_sig_xz(sig: u32, xval: u32, mask: u32) {
    let idx = sig_off(sig);
    let live = sxget(idx);
    let nv = (live & ~mask) | (xval & mask);
    if (nv != live) {
        snap_touch(idx, sget(idx), live);
        sigs_xz[lidx(idx)] = nv;
        changed = 1u;
    }
}

// Combined value + X/Z store from one pair of loads and one dirty touch.
fn store_sig_pair(sig: u32, val: u32, xval: u32, mask: u32) {
    let idx = sig_off(sig);
    let nv = val & mask;
    let nx = xval & mask;
    let ov = sigs[lidx(idx)];
    if (four() == 0u) {
        sset_pair_old(idx, ov, 0u, nv, 0u);
        return;
    }
    let ox = sigs_xz[lidx(idx)];
    sset_pair_old(idx, ov, ox, nv, nx);
}

fn mem_count(seg: u32) -> u32 {
    return mem_meta[seg * 4u + 1u];
}
fn mem_words(seg: u32) -> u32 {
    return (max(mem_meta[seg * 4u + 2u], 1u) + 31u) / 32u;
}
fn mem_cell(seg: u32, slot: u32) -> u32 {
    return mem_meta[seg * 4u] + slot * mem_words(seg);
}
// ---- Sparse packed-RAM paging ------------------------------------------
// `rams[0..mem_stride)` is the shared read-only init image; each lane's pool
// follows at `mem_stride + lane * ram_pool_stride` (quota pages). A logical
// word maps to the lane's pool slot once its page has been written, else to
// the shared init word. `rams_xz` mirrors the same layout on the four-state
// path; a page allocates in both planes in lockstep.
// The shared init region `rams[0..mem_stride)` is lane-independent; the pool
// is lane-fastest per pool word: `mem_stride + pool_word * n_lanes + lane`.
fn ram_pool_at(pool_word: u32) -> u32 {
    return P.mem_stride + pool_word * P.n_lanes + lane;
}
fn ram_read(idx: u32) -> u32 {
    let slot = ram_tables[lidx(idx >> RAM_PAGE_SHIFT)];
    if (slot == 0xFFFFFFFFu) {
        return rams[idx];
    }
    return rams[ram_pool_at((slot << RAM_PAGE_SHIFT) + (idx & RAM_PAGE_MASK))];
}
// Ensure `idx`'s page has a pool slot, then return the physical word index
// for writing (0xFFFFFFFF when the lane's page quota is exhausted).
fn ram_touch(idx: u32) -> u32 {
    let page = idx >> RAM_PAGE_SHIFT;
    var slot = ram_tables[lidx(page)];
    if (slot == 0xFFFFFFFFu) {
        let count = ram_tables[lidx(P.ram_pages)];
        if (count >= P.ram_quota) {
            ram_over = 1u;
            return 0xFFFFFFFFu;
        }
        slot = count;
        ram_tables[lidx(P.ram_pages)] = count + 1u;
        ram_tables[lidx(page)] = slot;
        // Copy-on-write: seed the fresh pool page from the shared init image.
        let src = page << RAM_PAGE_SHIFT;
        let dst_w = slot << RAM_PAGE_SHIFT;
        let n = min(RAM_PAGE_WORDS, P.mem_stride - src);
        for (var w: u32 = 0u; w < n; w = w + 1u) {
            rams[ram_pool_at(dst_w + w)] = rams[src + w];
            if (four() != 0u) {
                rams_xz[ram_pool_at(dst_w + w)] = rams_xz[src + w];
            }
        }
    }
    return ram_pool_at((slot << RAM_PAGE_SHIFT) + (idx & RAM_PAGE_MASK));
}
fn ram_write(idx: u32, v: u32) -> bool {
    let phys = ram_touch(idx);
    if (phys == 0xFFFFFFFFu) { return false; }
    rams[phys] = v;
    return true;
}
fn mram_read(idx: u32) -> u32 {
    let slot = ram_tables[lidx(idx >> RAM_PAGE_SHIFT)];
    if (slot == 0xFFFFFFFFu) {
        return rams_xz[idx];
    }
    return rams_xz[ram_pool_at((slot << RAM_PAGE_SHIFT) + (idx & RAM_PAGE_MASK))];
}
fn mram_write(idx: u32, v: u32) {
    let phys = ram_touch(idx);
    if (phys == 0xFFFFFFFFu) { return; }
    rams_xz[phys] = v;
}
fn mem_get(seg: u32, slot: u32) -> u32 {
    return ram_read(mem_cell(seg, slot));
}
fn mem_set(seg: u32, slot: u32, value: u32) {
    let idx = mem_cell(seg, slot);
    if (ram_read(idx) != value) {
        if (ram_write(idx, value)) {
            changed = 1u;
        }
    }
}
fn packed_target(seg: u32, slot: u32) -> u32 {
    return PACKED_FLAG | ((seg & PACKED_SEG_MASK) << 24u) | (slot & PACKED_SLOT_MASK);
}

// Resolve an element descriptor to an ordinary signal or packed RAM cell.
fn elem_ref(off: u32, idx: u32) -> ElemRef {
    let first = elem_pool[off];
    let lo = elem_pool[off + 1u];
    let hi = elem_pool[off + 2u];
    if (idx < lo || idx > hi) {
        return ElemRef(0u, 0u, 0xFFFFFFFFu, 0u, 0u);
    }
    let slot = idx - lo;
    if (first & PACKED_FLAG) == 0u {
        return ElemRef(1u, 0u, sig_ref(first + slot), 0u, slot);
    }
    let seg = first & ~PACKED_FLAG;
    if slot >= mem_count(seg) {
        return ElemRef(0u, 1u, 0xFFFFFFFFu, seg, slot);
    }
    return ElemRef(1u, 1u, 0u, seg, slot);
}

fn elem_mask(off: u32) -> u32 {
    return elem_pool[off + 3u];
}

// ---- NBA queue: hash-indexed, program-width entries ------------------------
// Pending entries live in one fixed-stride array sized to the widest signal
// any NBA operation can target. A per-lane open-addressed hash table keyed by
// the signal's plane offset (sig_off) maps to the entry slot, making the
// merge lookup O(1); `home[slot]` records the table position so commit clears
// it in O(1). Packed-RAM targets and duplicate-signal appends are not indexed
// and fall back to a linear scan.
fn nba_ht_hash(key: u32) -> u32 {
    let k = key * 2654435761u;
    return (k ^ (k >> 15u)) & (P.nba_ht_size - 1u);
}

fn nba_ht_register(slot: u32, sig: u32) {
    if (P.nba_ht_size == 0u || (sig & PACKED_FLAG) != 0u) {
        nset(P.nba_home_base + slot, 0xFFFFFFFFu);
        return;
    }
    let key = sig_off(sig);
    let mask = P.nba_ht_size - 1u;
    let ew = entry_words();
    var h = nba_ht_hash(key);
    var done = 0u;
    loop {
        let v = nget(P.nba_ht_base + h);
        if (v == 0u) {
            nset(P.nba_ht_base + h, slot + 1u);
            nset(P.nba_home_base + slot, h);
            done = 1u;
        } else {
            let esig = nget((v - 1u) * ew);
            if ((esig & PACKED_FLAG) == 0u && sig_off(esig) == key) {
                // Keep the earliest slot for a signal, matching the old
                // first-match linear scan.
                nset(P.nba_home_base + slot, 0xFFFFFFFFu);
                done = 1u;
            }
        }
        if (done != 0u) { break; }
        h = (h + 1u) & mask;
    }
}

fn find_nba(sig: u32) -> u32 {
    var result = 0xFFFFFFFFu;
    if (P.nba_ht_size == 0u || (sig & PACKED_FLAG) != 0u) {
        let ew = entry_words();
        for (var i: u32 = 0u; i < nba_len; i = i + 1u) {
            if (result == 0xFFFFFFFFu && nget(i * ew) == sig) {
                result = i;
            }
        }
        return result;
    }
    let key = sig_off(sig);
    let mask = P.nba_ht_size - 1u;
    let ew = entry_words();
    var h = nba_ht_hash(key);
    var done = 0u;
    loop {
        let v = nget(P.nba_ht_base + h);
        if (v == 0u) {
            done = 1u;
        } else {
            let slot = v - 1u;
            let esig = nget(slot * ew);
            if ((esig & PACKED_FLAG) == 0u && sig_off(esig) == key) {
                result = slot;
                done = 1u;
            }
        }
        if (done != 0u) { break; }
        h = (h + 1u) & mask;
    }
    return result;
}

fn push_nba(sig: u32, val: u32, mask: u32) {
    if (nba_len >= P.nba_cap) {
        overflow = 1u;
        return;
    }
    let ew = entry_words();
    let base = nba_len * ew;
    nset(base, sig);
    nset(base + 1u, val);
    nset(nba_mask_base(base), mask);
    nba_ht_register(nba_len, sig);
    nba_len = nba_len + 1u;
}

// Queue the narrow unknown-mask twin of a value NBA entry. The entry layout
// matches the value entry (signal, value words, store-enable mask words); the
// store-enable mask is a separate concept from the unknown-mask bits it
// accompanies and must not be conflated with them.
fn push_nba_xz_narrow(sig: u32, xval: u32, mask: u32) {
    if (four() == 0u || overflow != 0u) {
        return;
    }
    // Called after the value twin has been queued: mirror that same entry.
    let ew = entry_words();
    let base = (nba_len - 1u) * ew;
    nxset(base, sig);
    nxset(base + 1u, xval);
    nxset(nba_mask_base(base), mask);
}

fn push_nba_xz_wide_reg(base: u32, dst: u32, src: u32, live: u32) {
    nxset(base, dst);
    for (var word: u32 = 0u; word < P.nba_words; word = word + 1u) {
        let xv = select(0u, wxget(src, word), word < live);
        nxset(base + 1u + word, xv);
        nxset(nba_mask_base(base) + word, select(0u, 0xFFFFFFFFu, word < live));
    }
}

fn push_nba_xz_wide_sig(base: u32, dst: u32, src: u32, live: u32) {
    nxset(base, dst);
    for (var word: u32 = 0u; word < P.nba_words; word = word + 1u) {
        let xv = select(0u, sxget(sig_off(src) + word), word < live);
        nxset(base + 1u + word, xv);
        nxset(nba_mask_base(base) + word, select(0u, 0xFFFFFFFFu, word < live));
    }
}

fn push_nba_xz_wide_mem(base: u32, dst: u32, seg: u32, slot: u32, live: u32) {
    nxset(base, dst);
    for (var word: u32 = 0u; word < P.nba_words; word = word + 1u) {
        let xv = select(0u, mxget_word(seg, slot, word), word < live);
        nxset(base + 1u + word, xv);
        nxset(nba_mask_base(base) + word, select(0u, 0xFFFFFFFFu, word < live));
    }
}

fn push_nba_wide(sig: u32, src: u32) {
    if (nba_len >= P.nba_cap) {
        overflow = 1u;
        return;
    }
    let ew = entry_words();
    let base = nba_len * ew;
    let sw = sig_w(sig);
    nset(base, sig);
    for (var word: u32 = 0u; word < P.nba_words; word = word + 1u) {
        nset(base + 1u + word, wget(src, word));
        nset(nba_mask_base(base) + word, select(0u, 0xFFFFFFFFu, word < sw));
    }
    if (four() != 0u) {
        push_nba_xz_wide_reg(base, sig, src, sw);
    }
    nba_ht_register(nba_len, sig);
    nba_len = nba_len + 1u;
}

fn push_nba_wide_sig(dst: u32, src: u32) {
    if (nba_len >= P.nba_cap) {
        overflow = 1u;
        return;
    }
    let ew = entry_words();
    let base = nba_len * ew;
    let sw = sig_w(src);
    nset(base, dst);
    for (var word: u32 = 0u; word < P.nba_words; word = word + 1u) {
        nset(base + 1u + word, select(0u, sget(sig_off(src) + word), word < sw));
        nset(nba_mask_base(base) + word, select(0u, 0xFFFFFFFFu, word < sw));
    }
    if (four() != 0u) {
        push_nba_xz_wide_sig(base, dst, src, sw);
    }
    nba_ht_register(nba_len, dst);
    nba_len = nba_len + 1u;
}

fn push_nba_wide_packed(seg: u32, slot: u32, src: u32) {
    if (nba_len >= P.nba_cap) {
        overflow = 1u;
        return;
    }
    let ew = entry_words();
    let base = nba_len * ew;
    let mw = mem_words(seg);
    let ptgt = packed_target(seg, slot);
    nset(base, ptgt);
    for (var word: u32 = 0u; word < P.nba_words; word = word + 1u) {
        nset(base + 1u + word, select(0u, wget(src, word), word < mw));
        nset(nba_mask_base(base) + word, select(0u, 0xFFFFFFFFu, word < mw));
    }
    if (four() != 0u) {
        push_nba_xz_wide_reg(base, ptgt, src, mw);
    }
    nba_ht_register(nba_len, ptgt);
    nba_len = nba_len + 1u;
}

fn push_nba_wide_packed_src(dst: u32, r: ElemRef) {
    if (nba_len >= P.nba_cap) {
        overflow = 1u;
        return;
    }
    let ew = entry_words();
    let base = nba_len * ew;
    let mw = mem_words(r.seg);
    let cell = mem_cell(r.seg, r.slot);
    nset(base, dst);
    for (var word: u32 = 0u; word < P.nba_words; word = word + 1u) {
        let v = select(0u, ram_read(cell + word), word < mw);
        nset(base + 1u + word, v);
        nset(nba_mask_base(base) + word, select(0u, 0xFFFFFFFFu, word < mw));
    }
    if (four() != 0u) {
        push_nba_xz_wide_mem(base, dst, r.seg, r.slot, mw);
    }
    nba_ht_register(nba_len, dst);
    nba_len = nba_len + 1u;
}

fn push_nba_wide_poison(dst: u32, two_state: u32) {
    if (nba_len >= P.nba_cap) {
        overflow = 1u;
        return;
    }
    let ew = entry_words();
    let base = nba_len * ew;
    let sw = sig_w(dst);
    let poison_x = select(0u, 0xFFFFFFFFu, two_state == 0u);
    nset(base, dst);
    for (var word: u32 = 0u; word < P.nba_words; word = word + 1u) {
        let mask = select(0u, 0xFFFFFFFFu, word < sw);
        nset(base + 1u + word, 0u);
        nset(nba_mask_base(base) + word, mask);
    }
    if (four() != 0u) {
        nxset(base, dst);
        for (var word: u32 = 0u; word < P.nba_words; word = word + 1u) {
            let mask = select(0u, 0xFFFFFFFFu, word < sw);
            nxset(base + 1u + word, poison_x & mask);
            nxset(nba_mask_base(base) + word, mask);
        }
    }
    nba_ht_register(nba_len, dst);
    nba_len = nba_len + 1u;
}

// Queue a snapshot of the current signal words (used by NBA wide range store).
// The mask starts empty; `nba_entry_put` records only the bits this NBA event
// assigns.
fn push_nba_sig(sig: u32) {
    if (nba_len >= P.nba_cap) {
        overflow = 1u;
        return;
    }
    let ew = entry_words();
    let base = nba_len * ew;
    let off = sig_off(sig);
    let sw = sig_w(sig);
    nset(base, sig);
    for (var word: u32 = 0u; word < P.nba_words; word = word + 1u) {
        let v = select(0u, sget(off + word), word < sw);
        nset(base + 1u + word, v);
        nset(nba_mask_base(base) + word, 0u);
    }
    if (four() != 0u) {
        nxset(base, sig);
        for (var word: u32 = 0u; word < P.nba_words; word = word + 1u) {
            let xv = select(0u, sxget(off + word), word < sw);
            nxset(base + 1u + word, xv);
            nxset(nba_mask_base(base) + word, 0u);
        }
    }
    nba_ht_register(nba_len, sig);
    nba_len = nba_len + 1u;
}

fn commit_nba() {
    let ew = entry_words();
    for (var i: u32 = 0u; i < nba_len; i = i + 1u) {
        let base = i * ew;
        let sig = nget(base);
        if (P.nba_ht_size != 0u) {
            let home = nget(P.nba_home_base + i);
            if (home != 0xFFFFFFFFu) {
                nset(P.nba_ht_base + home, 0u);
            }
        }
        if (sig & PACKED_FLAG) != 0u {
            let seg = ((sig & ~PACKED_FLAG) >> 24u) & PACKED_SEG_MASK;
            let slot = sig & PACKED_SLOT_MASK;
            let mw = mem_words(seg);
            let cell = mem_cell(seg, slot);
            for (var word: u32 = 0u; word < mw; word = word + 1u) {
                let idx = cell + word;
                let live = ram_read(idx);
                let pending = nget(base + 1u + word);
                let mask = nget(nba_mask_base(base) + word);
                let merged = (live & ~mask) | (pending & mask);
                if (merged != live) {
                    ram_write(idx, merged);
                }
            }
            continue;
        }
        let off = sig_off(sig);
        let sw = sig_w(sig);
        if (four() == 0u) {
            for (var word: u32 = 0u; word < sw; word = word + 1u) {
                let live = sget(off + word);
                let pending = nget(base + 1u + word);
                let mask = nget(nba_mask_base(base) + word);
                sset_old(off + word, live, (live & ~mask) | (pending & mask));
            }
        } else {
            // Four-state: merge value and X/Z commits per word so each word
            // takes one pair load/store and one dirty-touch call.
            for (var word: u32 = 0u; word < sw; word = word + 1u) {
                let idx = off + word;
                let live = sget(idx);
                let livex = sxget(idx);
                let pending = nget(base + 1u + word);
                let mask = nget(nba_mask_base(base) + word);
                let px = nxget(base + 1u + word);
                let mx = nxget(nba_mask_base(base) + word);
                sset_pair(
                    idx,
                    (live & ~mask) | (pending & mask),
                    (livex & ~mx) | (px & mx),
                );
            }
        }
    }
    // Packed-RAM X/Z masks still commit in a second pass (rare entries only).
    if (four() != 0u) {
        for (var i: u32 = 0u; i < nba_len; i = i + 1u) {
            let base = i * ew;
            let sig = nxget(base);
            if (sig & PACKED_FLAG) == 0u {
                continue;
            }
            let seg = ((sig & ~PACKED_FLAG) >> 24u) & PACKED_SEG_MASK;
            let slot = sig & PACKED_SLOT_MASK;
            let mw = mem_words(seg);
            let cell = mem_cell(seg, slot);
            for (var word: u32 = 0u; word < mw; word = word + 1u) {
                let idx = cell + word;
                let live = mram_read(idx);
                let pending = nxget(base + 1u + word);
                let mask = nxget(nba_mask_base(base) + word);
                let merged = (live & ~mask) | (pending & mask);
                if (merged != live) {
                    mram_write(idx, merged);
                }
            }
        }
    }
    nba_len = 0u;
}

fn mask_of(w: u32) -> u32 {
    if (w >= 32u) {
        return 0xFFFFFFFFu;
    }
    return (1u << w) - 1u;
}

fn top_mask(w: u32, word: u32) -> u32 {
    // Words past the value's width mask to zero: reg_words is the lane-wide
    // maximum register width, and a narrower value's stale upper words must
    // not satisfy an all-ones reduction or survive a top mask.
    let bits = select(0u, w - word * 32u, w > word * 32u);
    if (bits >= 32u) {
        return 0xFFFFFFFFu;
    }
    return mask_of(bits);
}

fn wmask_top(r: u32, w: u32) {
    for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
        let live = top_mask(w, word);
        wset(r, word, wget(r, word) & live);
        wxset(r, word, wxget(r, word) & live);
    }
}

fn w64_unknown(a: u32, b: u32) -> u32 {
    return wxget(a, 0u) | wxget(a, 1u) | wxget(b, 0u) | wxget(b, 1u);
}

fn w64_poison(dst: u32, unknown: u32, w: u32) {
    for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
        var x = 0u;
        if (unknown != 0u) {
            x = 0xFFFFFFFFu;
        }
        wxset(dst, word, x);
    }
    wmask_top(dst, w);
}

fn wadd64(dst: u32, a: u32, b: u32, w: u32) {
    let a0 = wget(a, 0u);
    let a1 = wget(a, 1u);
    let b0 = wget(b, 0u);
    let b1 = wget(b, 1u);
    let lo = a0 + b0;
    let carry = lo < a0;
    let hi = a1 + b1 + u32(carry);
    wset(dst, 0u, lo);
    wset(dst, 1u, hi);
    w64_poison(dst, w64_unknown(a, b), w);
}

fn wsub64(dst: u32, a: u32, b: u32, w: u32) {
    let a0 = wget(a, 0u);
    let a1 = wget(a, 1u);
    let b0 = wget(b, 0u);
    let b1 = wget(b, 1u);
    let lo = a0 - b0;
    let borrow = a0 < b0;
    let hi = a1 - b1 - u32(borrow);
    wset(dst, 0u, lo);
    wset(dst, 1u, hi);
    w64_poison(dst, w64_unknown(a, b), w);
}

fn wneg64(dst: u32, a: u32, w: u32) {
    let a0 = wget(a, 0u);
    let a1 = wget(a, 1u);
    let lo = 0u - a0;
    let borrow = a0 != 0u;
    let hi = 0u - a1 - u32(borrow);
    wset(dst, 0u, lo);
    wset(dst, 1u, hi);
    w64_poison(dst, wxget(a, 0u) | wxget(a, 1u), w);
}

fn w64_signed_high(hi: u32, shift: u32) -> u32 {
    if (shift == 0u) {
        return hi;
    }
    let valid = (1u << (32u - shift)) - 1u;
    let sign_bit = 1u << (31u - shift);
    if ((hi & sign_bit) != 0u) {
        return hi | ~valid;
    }
    return hi & valid;
}

fn wcmp64_result(a: u32, b: u32, kind: u32, flags: u32) -> u32 {
    let a0 = wget(a, 0u);
    let a1 = wget(a, 1u);
    let b0 = wget(b, 0u);
    let b1 = wget(b, 1u);
    var ah = a1;
    var bh = b1;
    if (flags != 0xFFFFFFFFu) {
        let sa = flags & 0xFFu;
        let sb = (flags >> 8u) & 0xFFu;
        ah = w64_signed_high(a1, sa);
        bh = w64_signed_high(b1, sb);
    }
    let signed = flags != 0xFFFFFFFFu;
    let eq = ah == bh && a0 == b0;
    var lt = false;
    if (ah == bh) {
        lt = a0 < b0;
    } else if (signed) {
        lt = i32(ah) < i32(bh);
    } else {
        lt = ah < bh;
    }
    var result = false;
    switch (kind) {
        case 0u: { result = eq; }
        case 1u: { result = !eq; }
        case 2u: { result = lt; }
        case 3u: { result = lt || eq; }
        case 4u: { result = !lt && !eq; }
        default: { result = !lt; }
    }
    return u32(result);
}

fn wcopy(dst: u32, src: u32) {
    for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
        wset(dst, word, wget(src, word));
        wxset(dst, word, wxget(src, word));
    }
}

fn wget_w(r: u32, bit: u32) -> u32 {
    let wi = bit / 32u;
    let bi = bit % 32u;
    let lo = wget(r, wi) >> bi;
    var hi: u32 = 0u;
    if (bi > 0u && wi + 1u < P.reg_words) {
        hi = wget(r, wi + 1u) << (32u - bi);
    }
    return lo | hi;
}

fn wget_w_x(r: u32, bit: u32) -> u32 {
    if (four() == 0u) { return 0u; }
    let wi = bit / 32u;
    let bi = bit % 32u;
    let lo = wxget(r, wi) >> bi;
    var hi: u32 = 0u;
    if (bi > 0u && wi + 1u < P.reg_words) {
        hi = wxget(r, wi + 1u) << (32u - bi);
    }
    return lo | hi;
}

fn wget_s(sig: u32, bit: u32) -> u32 {
    let off = sig_off(sig);
    let wi = bit / 32u;
    let bi = bit % 32u;
    let lo = sget(off + wi) >> bi;
    var hi: u32 = 0u;
    if (bi > 0u && wi + 1u < sig_w(sig)) {
        hi = sget(off + wi + 1u) << (32u - bi);
    }
    return lo | hi;
}

fn wget_s_x(sig: u32, bit: u32) -> u32 {
    let off = sig_off(sig);
    let wi = bit / 32u;
    let bi = bit % 32u;
    let lo = sxget(off + wi) >> bi;
    var hi: u32 = 0u;
    if (bi > 0u && wi + 1u < sig_w(sig)) {
        hi = sxget(off + wi + 1u) << (32u - bi);
    }
    return lo | hi;
}

fn wput_s(sig: u32, bit: u32, val: u32, live: u32) {
    let off = sig_off(sig);
    let wi = bit / 32u;
    let bi = bit % 32u;
    let vmask = mask_of(live);
    let v = val & vmask;
    if (bi == 0u) {
        let old = sget(off + wi);
        let nv = (old & ~vmask) | v;
        if (nv != old) {
            snap_touch(off + wi, old, sxget(off + wi));
            sigs[lidx(off + wi)] = nv;
            changed = 1u;
        }
    } else {
        let rem = 32u - bi;
        let old0 = sget(off + wi);
        let nv0 = (old0 & ~(vmask << bi)) | (v << bi);
        if (nv0 != old0) {
            snap_touch(off + wi, old0, sxget(off + wi));
            sigs[lidx(off + wi)] = nv0;
            changed = 1u;
        }
        if (wi + 1u < sig_w(sig)) {
            let old1 = sget(off + wi + 1u);
            let nv1 = (old1 & ~(vmask >> rem)) | (v >> rem);
            if (nv1 != old1) {
                snap_touch(off + wi + 1u, old1, sxget(off + wi + 1u));
                sigs[lidx(off + wi + 1u)] = nv1;
                changed = 1u;
            }
        }
    }
}

fn wput_s_x(sig: u32, bit: u32, val: u32, live: u32) {
    let off = sig_off(sig);
    let wi = bit / 32u;
    let bi = bit % 32u;
    let vmask = mask_of(live);
    let v = val & vmask;
    if (bi == 0u) {
        let old = sxget(off + wi);
        let nv = (old & ~vmask) | v;
        if (nv != old) {
            snap_touch(off + wi, sget(off + wi), old);
            sigs_xz[lidx(off + wi)] = nv;
            changed = 1u;
        }
    } else {
        let rem = 32u - bi;
        let old0 = sxget(off + wi);
        let nv0 = (old0 & ~(vmask << bi)) | (v << bi);
        if (nv0 != old0) {
            snap_touch(off + wi, sget(off + wi), old0);
            sigs_xz[lidx(off + wi)] = nv0;
            changed = 1u;
        }
        if (wi + 1u < sig_w(sig)) {
            let old1 = sxget(off + wi + 1u);
            let nv1 = (old1 & ~(vmask >> rem)) | (v >> rem);
            if (nv1 != old1) {
                snap_touch(off + wi + 1u, sget(off + wi + 1u), old1);
                sigs_xz[lidx(off + wi + 1u)] = nv1;
                changed = 1u;
            }
        }
    }
}

fn wput_w(r: u32, bit: u32, val: u32, live: u32) {
    let wi = bit / 32u;
    if (wi >= P.reg_words) { return; }
    let bi = bit % 32u;
    let vmask = mask_of(live);
    let v = val & vmask;
    if (bi == 0u) {
        wset(r, wi, (wget(r, wi) & ~vmask) | v);
    } else {
        let rem = 32u - bi;
        wset(r, wi, (wget(r, wi) & ~(vmask << bi)) | (v << bi));
        if (wi + 1u < P.nba_words) {
            wset(r, wi + 1u, (wget(r, wi + 1u) & ~(vmask >> rem)) | (v >> rem));
        }
    }
}

fn wput_w_x(r: u32, bit: u32, val: u32, live: u32) {
    if (four() == 0u) { return; }
    let wi = bit / 32u;
    if (wi >= P.reg_words) { return; }
    let bi = bit % 32u;
    let vmask = mask_of(live);
    let v = val & vmask;
    if (bi == 0u) {
        wxset(r, wi, (wxget(r, wi) & ~vmask) | v);
    } else {
        let rem = 32u - bi;
        wxset(r, wi, (wxget(r, wi) & ~(vmask << bi)) | (v << bi));
        if (wi + 1u < P.nba_words) {
            wxset(r, wi + 1u, (wxget(r, wi + 1u) & ~(vmask >> rem)) | (v >> rem));
        }
    }
}

fn wshl_wide(r: u32, bits: u32) {
    if (bits == 0u) {
        return;
    }
    let wi = bits / 32u;
    let bi = bits % 32u;
    // Descending in place: word i only reads i-wi and i-wi-1 (both not yet
    // overwritten), so no private scratch image is needed.
    for (var idx: u32 = 0u; idx < P.reg_words; idx = idx + 1u) {
        let i = P.reg_words - 1u - idx;
        var v: u32 = 0u;
        if (i >= wi) {
            let src = wget(r, i - wi);
            if (bi == 0u) {
                v = src;
            } else {
                v = src << bi;
                if (i > wi) {
                    v = v | (wget(r, i - wi - 1u) >> (32u - bi));
                }
            }
        }
        wset(r, i, v);
    }
}

fn wshr_wide(r: u32, bits: u32) {
    if (bits == 0u) {
        return;
    }
    let wi = bits / 32u;
    let bi = bits % 32u;
    for (var i: u32 = 0u; i < P.reg_words; i = i + 1u) {
        let src = i + wi;
        var v: u32 = 0u;
        if (src < P.reg_words) {
            v = wget(r, src) >> bi;
            if (bi > 0u && src + 1u < P.reg_words) {
                v = v | (wget(r, src + 1u) << (32u - bi));
            }
        }
        wset(r, i, v);
    }
}

fn wshl_wide_x(r: u32, bits: u32) {
    if (bits == 0u || four() == 0u) {
        return;
    }
    let wi = bits / 32u;
    let bi = bits % 32u;
    for (var idx: u32 = 0u; idx < P.reg_words; idx = idx + 1u) {
        let i = P.reg_words - 1u - idx;
        var v: u32 = 0u;
        if (i >= wi) {
            let src = wxget(r, i - wi);
            if (bi == 0u) {
                v = src;
            } else {
                v = src << bi;
                if (i > wi) {
                    v = v | (wxget(r, i - wi - 1u) >> (32u - bi));
                }
            }
        }
        wxset(r, i, v);
    }
}

fn wshr_wide_x(r: u32, bits: u32) {
    if (bits == 0u || four() == 0u) {
        return;
    }
    let wi = bits / 32u;
    let bi = bits % 32u;
    for (var i: u32 = 0u; i < P.reg_words; i = i + 1u) {
        let src = i + wi;
        var v: u32 = 0u;
        if (src < P.reg_words) {
            v = wxget(r, src) >> bi;
            if (bi > 0u && src + 1u < P.reg_words) {
                v = v | (wxget(r, src + 1u) << (32u - bi));
            }
        }
        wxset(r, i, v);
    }
}

fn shl_masked(a: u32, b: u32, w: u32, mask: u32) -> u32 {
    if (b >= w) {
        return 0u;
    }
    return (a << b) & mask;
}

fn shr_masked(a: u32, b: u32, w: u32) -> u32 {
    if (b >= w) {
        return 0u;
    }
    return a >> b;
}

fn ashr(a: u32, b: u32, w: u32) -> u32 {
    let m = mask_of(w);
    var sign = 0u;
    if (w > 0u && ((a >> (w - 1u)) & 1u) != 0u) {
        sign = 1u;
    }
    if (b >= w) {
        if (sign != 0u) {
            return m;
        }
        return 0u;
    }
    let shifted = a >> b;
    if (sign == 0u) {
        return shifted & m;
    }
    let vac = w - b;
    return (shifted | ((mask_of(b)) << vac)) & m;
}

fn cmp_signed_x(a: u32, sa: u32) -> i32 {
    return bitcast<i32>(a << sa) >> sa;
}

fn cmp_signed_y(b: u32, sb: u32) -> i32 {
    return bitcast<i32>(b << sb) >> sb;
}

fn sext(a: u32, sc: u32) -> i32 {
    return bitcast<i32>(a << sc) >> sc;
}

fn parity(v: u32, mask: u32) -> u32 {
    var x = v & mask;
    x = x ^ (x >> 16u);
    x = x ^ (x >> 8u);
    x = x ^ (x >> 4u);
    x = x ^ (x >> 2u);
    x = x ^ (x >> 1u);
    return x & 1u;
}

fn wide_range_store(sig: u32, lo: u32, src: u32, w: u32, nba: u32) {
    let chunks = (max(w, 1u) + 31u) / 32u;
    if (nba != 0u) {
        let slot = find_nba(sig);
        if (slot != 0xFFFFFFFFu) {
            let ew = entry_words();
            let base = slot * ew;
            for (var i: u32 = 0u; i < chunks; i = i + 1u) {
                let live = min(w - i * 32u, 32u);
                let bitpos = lo + i * 32u;
                nba_entry_put(base, bitpos, wget_w(src, i * 32u), live);
                if (four() != 0u) {
                    nba_entry_put_xz(base, bitpos, wget_w_x(src, i * 32u), live);
                }
            }
        } else {
            push_nba_sig(sig);
            if (overflow == 0u) {
                let ew = entry_words();
                let base = (nba_len - 1u) * ew;
                for (var i: u32 = 0u; i < chunks; i = i + 1u) {
                    let live = min(w - i * 32u, 32u);
                    let bitpos = lo + i * 32u;
                    nba_entry_put(base, bitpos, wget_w(src, i * 32u), live);
                    if (four() != 0u) {
                        nba_entry_put_xz(base, bitpos, wget_w_x(src, i * 32u), live);
                    }
                }
            }
        }
    } else {
        for (var i: u32 = 0u; i < chunks; i = i + 1u) {
            let live = min(w - i * 32u, 32u);
            wput_s(sig, lo + i * 32u, wget_w(src, i * 32u), live);
            wput_s_x(sig, lo + i * 32u, wget_w_x(src, i * 32u), live);
        }
    }
}

// Narrow-source window splice (<=32 bits from a narrow register) into any
// bit position of a multi-word signal; the wide-bank variants (WRangeStore)
// cover >32-bit windows.
fn narrow_range_store_w(sig: u32, lo: u32, hi: u32, src: u32, mask: u32, nba: u32) {
    let w = hi - lo + 1u;
    let live = min(w, 32u);
    let val = rget(src) & mask;
    let xval = rxget(src) & mask;
    if (nba != 0u) {
        let slot = find_nba(sig);
        if (slot != 0xFFFFFFFFu) {
            let ew = entry_words();
            let base = slot * ew;
            nba_entry_put(base, lo, val, live);
            if (four() != 0u) {
                nba_entry_put_xz(base, lo, xval, live);
            }
        } else {
            push_nba_sig(sig);
            if (overflow == 0u) {
                let ew = entry_words();
                let base = (nba_len - 1u) * ew;
                nba_entry_put(base, lo, val, live);
                if (four() != 0u) {
                    nba_entry_put_xz(base, lo, xval, live);
                }
            }
        }
    } else {
        wput_s(sig, lo, val, live);
        if (four() != 0u) {
            wput_s_x(sig, lo, xval, live);
        }
    }
}

// Splice `val` (low `live` bits) at bit `bit` into an NBA entry snapshot, and
// record the assigned bits in that entry's mask.
fn nba_entry_put(base: u32, bit: u32, val: u32, live: u32) {
    let wi = bit / 32u;
    let bi = bit % 32u;
    let mb = nba_mask_base(base);
    let vmask = mask_of(live);
    let v = val & vmask;
    if (bi == 0u) {
        nset(base + 1u + wi, (nget(base + 1u + wi) & ~vmask) | v);
        nset(mb + wi, nget(mb + wi) | vmask);
    } else {
        let rem = 32u - bi;
        nset(base + 1u + wi, (nget(base + 1u + wi) & ~(vmask << bi)) | (v << bi));
        nset(mb + wi, nget(mb + wi) | (vmask << bi));
        if (wi + 1u < P.reg_words) {
            nset(base + 1u + wi + 1u, (nget(base + 1u + wi + 1u) & ~(vmask >> rem)) | (v >> rem));
            nset(mb + wi + 1u, nget(mb + wi + 1u) | (vmask >> rem));
        }
    }
}

// Mirror [`nba_entry_put`] on the parallel unknown-mask NBA twin.
fn nba_entry_put_xz(base: u32, bit: u32, xval: u32, live: u32) {
    let wi = bit / 32u;
    let bi = bit % 32u;
    let mb = nba_mask_base(base);
    let xmask = mask_of(live);
    let x = xval & xmask;
    if (bi == 0u) {
        nxset(base + 1u + wi, (nxget(base + 1u + wi) & ~xmask) | x);
        nxset(mb + wi, nxget(mb + wi) | xmask);
    } else {
        let rem = 32u - bi;
        nxset(base + 1u + wi, (nxget(base + 1u + wi) & ~(xmask << bi)) | (x << bi));
        nxset(mb + wi, nxget(mb + wi) | (xmask << bi));
        if (wi + 1u < P.reg_words) {
            nxset(base + 1u + wi + 1u, (nxget(base + 1u + wi + 1u) & ~(xmask >> rem)) | (x >> rem));
            nxset(mb + wi + 1u, nxget(mb + wi + 1u) | (xmask >> rem));
        }
    }
}

// Fill signal `sig` window `lo..=hi` with the constant fill bit; the NBA twin
// queues the merged whole-signal snapshot instead of writing the live plane.
fn wide_range_fill(sig: u32, lo: u32, hi: u32, bit: u32, nba: u32) {
    let w = hi - lo + 1u;
    let chunks = (max(w, 1u) + 31u) / 32u;
    let fill = select(0u, 0xFFFFFFFFu, bit != 0u);
    if (nba != 0u) {
        let slot = find_nba(sig);
        if (slot != 0xFFFFFFFFu) {
            let ew = entry_words();
            let base = slot * ew;
            for (var i: u32 = 0u; i < chunks; i = i + 1u) {
                let live = min(w - i * 32u, 32u);
                let bitpos = lo + i * 32u;
                nba_entry_put(base, bitpos, fill, live);
                if (four() != 0u) {
                    nba_entry_put_xz(base, bitpos, 0u, live);
                }
            }
        } else {
            push_nba_sig(sig);
            if (overflow == 0u) {
                let ew = entry_words();
                let base = (nba_len - 1u) * ew;
                for (var i: u32 = 0u; i < chunks; i = i + 1u) {
                    let live = min(w - i * 32u, 32u);
                    let bitpos = lo + i * 32u;
                    nba_entry_put(base, bitpos, fill, live);
                    if (four() != 0u) {
                        nba_entry_put_xz(base, bitpos, 0u, live);
                    }
                }
            }
        }
    } else {
        var dirty: u32 = 0u;
        let off = sig_off(sig);
        for (var i: u32 = 0u; i < chunks; i = i + 1u) {
            let live = min(w - i * 32u, 32u);
            let bitpos = lo + i * 32u;
            let wi = bitpos / 32u;
            let bi = bitpos % 32u;
            let crosses = bi + live > 32u;
            let old0 = sget(off + wi);
            var old1 = 0u;
            if (crosses) { old1 = sget(off + wi + 1u); }
            wput_s(sig, bitpos, fill, live);
            if (four() != 0u) {
                wput_s_x(sig, bitpos, 0u, live);
            }
            if (sget(off + wi) != old0) { dirty = 1u; }
            if (crosses && sget(off + wi + 1u) != old1) { dirty = 1u; }
        }
        changed = changed | dirty;
    }
}

// Queue a dynamic-offset slice store; wide programs snapshot the whole signal,
// narrow programs queue the merged single word without touching the live plane.
fn dyn_range_store_nba(sig: u32, lo: u32, val: u32, w: u32, xval: u32) {
    if (sig_w(sig) > 1u) {
        push_nba_sig(sig);
        if (overflow == 0u) {
            let base = (nba_len - 1u) * entry_words();
            nba_entry_put(base, lo, val, w);
            nba_entry_put_xz(base, lo, xval, w);
        }
    } else {
        let cur = sget(sig_off(sig));
        let cur_x = sxget(sig_off(sig));
        let lowmask = mask_of(w) << lo;
        let merged = (cur & ~lowmask) | ((val & mask_of(w)) << lo);
        let merged_x = (cur_x & ~lowmask) | ((xval & mask_of(w)) << lo);
        push_nba(sig, merged, lowmask);
        push_nba_xz_narrow(sig, merged_x, lowmask);
    }
}

fn run_block(bi: u32) -> u32 {
    let base = bi * 6u;
    let start = blocks[base];
    let len = blocks[base + 1u];
    var p: u32 = 0u;
    var guard: u32 = 0u;
    loop {
        if (p >= len) {
            break;
        }
        let ip = (start + p) * 2u;
        let i0 = insns[ip];
        let i1 = insns[ip + 1u];
        let op = i0.x;
        let f0 = i0.y;
        let f1 = i0.z;
        let f2 = i0.w;
        let f3 = i1.x;
        let f4 = i1.y;
        let f5 = i1.z;
        let f6 = i1.w;
        var np = p + 1u;
        switch op {
            case OP_HALT: {
                return ST_OK;
            }
            case OP_FINISH: {
                return ST_FINISH;
            }
            // ---- Compile-time fused pairs (peephole::optimize) ----
            case OP_CONST2: {
                rset(f0, f1);
                rxset(f0, 0u);
                rset(f2, f3);
                rxset(f2, 0u);
            }
            case OP_CONSTLOADSIG: {
                rset(f0, f1);
                rxset(f0, 0u);
                let off = sig_off(f3);
                rset(f2, sget(off));
                rxset(f2, sxget(off));
            }
            case OP_CONSTSTORE: {
                rset(f0, f1);
                rxset(f0, 0u);
                store_sig_pair(f2, f1, 0u, f3);
            }
            case OP_SIGSTORE: {
                let off = sig_off(f1);
                let v = sget(off);
                let ax = sxget(off);
                rset(f0, v);
                rxset(f0, ax);
                store_sig_pair(f2, v, ax, f3);
            }
            case OP_LOADSIGBRNZ: {
                let off = sig_off(f1);
                let v = sget(off);
                rset(f0, v);
                rxset(f0, sxget(off));
                if (v != 0u) {
                    np = f2;
                }
            }
            case OP_CONCAT3: {
                let hi = rget(f1) & mask_of(f2);
                let mid = rget(f3) & mask_of(f4);
                let lo = rget(f5) & mask_of(f6);
                rset(f0, ((hi << (f4 + f6)) | (mid << f6)) | lo);
                if (four() != 0u) {
                    let hx = rxget(f1) & mask_of(f2);
                    let mx = rxget(f3) & mask_of(f4);
                    let lx = rxget(f5) & mask_of(f6);
                    let dx = (((hx << (f4 + f6)) | (mx << f6)) | lx) & mask_of(f2 + f4 + f6);
                    rxset(f0, dx);
                }
            }
            case OP_LOADSIG2: {
                let off1 = sig_off(f1);
                rset(f0, sget(off1));
                rxset(f0, sxget(off1));
                let off2 = sig_off(f3);
                rset(f2, sget(off2));
                rxset(f2, sxget(off2));
            }
            case OP_CONSTSTOREJMP: {
                rset(f0, f1);
                rxset(f0, 0u);
                store_sig_pair(f2, f1, 0u, f3);
                np = f4;
            }
            case OP_SIGSTORENBA: {
                let off = sig_off(f1);
                let v = sget(off);
                let ax = sxget(off);
                rset(f0, v);
                rxset(f0, ax);
                push_nba(f2, v & f3, f3);
                push_nba_xz_narrow(f2, ax & f3, f3);
            }
            case OP_CONST: {
                rset(f0, f1);
                rxset(f0, 0u);
            }
            case OP_LOADSIG: {
                let off = sig_off(f1);
                rset(f0, sget(off));
                rxset(f0, sxget(off));
            }
            case OP_SIGBIT: {
                let base = sig_off(f1);
                rset(f0, (sget(base) >> f2) & 1u);
                rxset(f0, (sxget(base) >> f2) & 1u);
            }
            case OP_SIGRANGE: {
                let base = sig_off(f1);
                rset(f0, (sget(base) >> f2) & f3);
                rxset(f0, (sxget(base) >> f2) & f3);
            }
            case OP_SIGBITWIDE: {
                rset(f0, wget_s(f1, f2) & 1u);
                rxset(f0, wget_s_x(f1, f2) & 1u);
            }
            case OP_SIGRANGEWIDE: {
                rset(f0, wget_s(f1, f2) & f3);
                rxset(f0, wget_s_x(f1, f2) & f3);
            }
            case OP_BIT: {
                rset(f0, (rget(f1) >> f2) & 1u);
                rxset(f0, (rxget(f1) >> f2) & 1u);
            }
            case OP_RANGE: {
                rset(f0, (rget(f1) >> f2) & f3);
                rxset(f0, (rxget(f1) >> f2) & f3);
            }
            case OP_XOR: {
                let a = rget(f1);
                let ax = rxget(f1);
                let b = rget(f2);
                let bx = rxget(f2);
                let q = xor_p(a, ax, b, bx);
                rset(f0, q.x);
                rxset(f0, q.y);
            }
            case OP_AND: {
                let a = rget(f1);
                let ax = rxget(f1);
                let b = rget(f2);
                let bx = rxget(f2);
                let q = and_p(a, ax, b, bx);
                rset(f0, q.x);
                rxset(f0, q.y);
            }
            case OP_OR: {
                let a = rget(f1);
                let ax = rxget(f1);
                let b = rget(f2);
                let bx = rxget(f2);
                let q = or_p(a, ax, b, bx);
                rset(f0, q.x);
                rxset(f0, q.y);
            }
            case OP_NOT: {
                let ax = rxget(f1);
                rset(f0, (~rget(f1)) & f2);
                rxset(f0, ax & f2);
            }
            case OP_XORC: {
                rset(f0, rget(f1) ^ f2);
            }
            case OP_EQC: {
                if (rget(f1) == f2) {
                    rset(f0, 1u);
                } else {
                    rset(f0, 0u);
                }
            }
            case OP_ADD: {
                let a = rget(f1);
                let ax = rxget(f1);
                let b = rget(f2);
                let bx = rxget(f2);
                if ((ax | bx) != 0u) {
                    rset(f0, 0u);
                    rxset(f0, f3);
                } else {
                    rset(f0, (a + b) & f3);
                    rxset(f0, 0u);
                }
            }
            case OP_SUB: {
                let a = rget(f1);
                let ax = rxget(f1);
                let b = rget(f2);
                let bx = rxget(f2);
                if ((ax | bx) != 0u) {
                    rset(f0, 0u);
                    rxset(f0, f3);
                } else {
                    rset(f0, (a - b) & f3);
                    rxset(f0, 0u);
                }
            }
            case OP_MUL: {
                let a = rget(f1);
                let ax = rxget(f1);
                let b = rget(f2);
                let bx = rxget(f2);
                if ((ax | bx) != 0u) {
                    rset(f0, 0u);
                    rxset(f0, f3);
                } else {
                    rset(f0, (a * b) & f3);
                    rxset(f0, 0u);
                }
            }
            case OP_MOD: {
                let b = rget(f2);
                if (b == 0u) {
                    fault_pc = p;
                    return ST_FAULT;
                }
                rset(f0, (rget(f1) % b) & f3);
            }
            case OP_DIV: {
                let b = rget(f2);
                if (b == 0u) {
                    fault_pc = p;
                    return ST_FAULT;
                }
                rset(f0, (rget(f1) / b) & f3);
            }
            case OP_DIVS: {
                let rem = f3 & 1u;
                let sa = (f3 >> 1u) & 0x3fu;
                let sb = (f3 >> 10u) & 0x3fu;
                let xr = rget(f1);
                let yr = rget(f2);
                let x = sext(xr, sa);
                let y = sext(yr, sb);
                if (y == 0) {
                    fault_pc = p;
                    return ST_FAULT;
                }
                let sx = x < 0;
                let sy = y < 0;
                var ax = bitcast<u32>(x);
                var ay = bitcast<u32>(y);
                if (sx) { ax = 0u - ax; }
                if (sy) { ay = 0u - ay; }
                let uq = ax / ay;
                let ur = ax % ay;
                var z: u32;
                if (rem != 0u) {
                    z = ur;
                    if (sx) { z = 0u - z; }
                } else {
                    z = uq;
                    if (sx != sy) { z = 0u - z; }
                }
                rset(f0, z & f4);
            }
            case OP_NEGATE: {
                rset(f0, (0u - rget(f1)) & f2);
            }
            case OP_MASK: {
                rset(f0, rget(f0) & f1);
            }
            case OP_SHL: {
                rset(f0, shl_masked(rget(f1), rget(f2), f3, f4));
                poison_binary(f0, f1, f2, f4);
            }
            case OP_SHR: {
                rset(f0, shr_masked(rget(f1), rget(f2), f3));
                poison_binary(f0, f1, f2, f3);
            }
            case OP_ASHR: {
                rset(f0, ashr(rget(f1), rget(f2), f3));
                poison_binary(f0, f1, f2, mask_of(f3));
            }
            case OP_EQ: {
                let a = rget(f1);
                let ax = rxget(f1);
                let b = rget(f2);
                let bx = rxget(f2);
                let q = eq_p(a, ax, b, bx);
                rset(f0, q.x);
                rxset(f0, q.y);
            }
            case OP_NEQ: {
                let a = rget(f1);
                let ax = rxget(f1);
                let b = rget(f2);
                let bx = rxget(f2);
                let q = ne_p(a, ax, b, bx);
                rset(f0, q.x);
                rxset(f0, q.y);
            }
            case OP_LT: {
                rset(f0, select(0u, 1u, rget(f1) < rget(f2)));
                poison_binary(f0, f1, f2, 1u);
            }
            case OP_LEQ: {
                rset(f0, select(0u, 1u, rget(f1) <= rget(f2)));
                poison_binary(f0, f1, f2, 1u);
            }
            case OP_GT: {
                rset(f0, select(0u, 1u, rget(f1) > rget(f2)));
                poison_binary(f0, f1, f2, 1u);
            }
            case OP_GEQ: {
                rset(f0, select(0u, 1u, rget(f1) >= rget(f2)));
                poison_binary(f0, f1, f2, 1u);
            }
            case OP_CMPS: {
                let sa = f4 & 0xFFu;
                let sb = (f4 >> 8u) & 0xFFu;
                let x = cmp_signed_x(rget(f1), sa);
                let y = cmp_signed_y(rget(f2), sb);
                var r = 0u;
                if (f3 == 0u) {
                    r = select(0u, 1u, x < y);
                } else if (f3 == 1u) {
                    r = select(0u, 1u, x <= y);
                } else if (f3 == 2u) {
                    r = select(0u, 1u, x > y);
                } else {
                    r = select(0u, 1u, x >= y);
                }
                rset(f0, r);
                poison_binary(f0, f1, f2, 1u);
            }
            case OP_SEL: {
                let c = rget(f1);
                let cx = rxget(f1);
                let a = rget(f3);
                let ax = rxget(f3);
                let b = rget(f2);
                let bx = rxget(f2);
                let cond = t3(c, cx);
                var v: u32 = a;
                var vx: u32 = ax;
                if (cond == 1u) {
                    v = b;
                    vx = bx;
                } else if (cond == 2u) {
                    let m = merge_p(b, bx, a, ax, f4);
                    v = m.x;
                    vx = m.y;
                }
                rset(f0, v & f4);
                rxset(f0, vx);
            }
            case OP_LOGNOT: {
                let sv = rget(f1);
                let sx = rxget(f1);
                let known_true = (sv & ~sx) != 0u;
                let known_false = sx == 0u && sv == 0u;
                if (known_true) {
                    rset(f0, 0u);
                    rxset(f0, 0u);
                } else if (known_false) {
                    rset(f0, 1u);
                    rxset(f0, 0u);
                } else {
                    rset(f0, 0u);
                    rxset(f0, 1u);
                }
            }
            case OP_LOGAND: {
                let av = rget(f1);
                let ax = rxget(f1);
                let bv = rget(f2);
                let bx = rxget(f2);
                let a_true = (av & ~ax) != 0u;
                let a_false = ax == 0u && av == 0u;
                let b_true = (bv & ~bx) != 0u;
                let b_false = bx == 0u && bv == 0u;
                if ((!a_true && a_false) || (!b_true && b_false)) {
                    rset(f0, 0u);
                    rxset(f0, 0u);
                } else if (a_true && b_true) {
                    rset(f0, 1u);
                    rxset(f0, 0u);
                } else {
                    rset(f0, 0u);
                    rxset(f0, 1u);
                }
            }
            case OP_LOGOR: {
                let av = rget(f1);
                let ax = rxget(f1);
                let bv = rget(f2);
                let bx = rxget(f2);
                let a_true = (av & ~ax) != 0u;
                let a_false = ax == 0u && av == 0u;
                let b_true = (bv & ~bx) != 0u;
                let b_false = bx == 0u && bv == 0u;
                if (a_true || b_true) {
                    rset(f0, 1u);
                    rxset(f0, 0u);
                } else if (a_false && b_false) {
                    rset(f0, 0u);
                    rxset(f0, 0u);
                } else {
                    rset(f0, 0u);
                    rxset(f0, 1u);
                }
            }
            case OP_REDOR: {
                let sv = rget(f1);
                let sx = rxget(f1);
                rset(f0, select(0u, 1u, sv != 0u));
                if (four() != 0u) {
                    if (sx == 0u) {
                        rxset(f0, 0u);
                    } else if ((sv & ~sx) != 0u) {
                        rset(f0, 1u);
                        rxset(f0, 0u);
                    } else {
                        rset(f0, 0u);
                        rxset(f0, 1u);
                    }
                }
            }
            case OP_REDAND: {
                let sv = rget(f1);
                let sx = rxget(f1);
                rset(f0, select(0u, 1u, sv == f2));
                if (four() != 0u) {
                    if (((~sv) & (~sx) & f2) != 0u) {
                        rset(f0, 0u);
                        rxset(f0, 0u);
                    } else if ((sx & f2) != 0u) {
                        rset(f0, 0u);
                        rxset(f0, 1u);
                    } else {
                        rxset(f0, 0u);
                    }
                }
            }
            case OP_REDXOR: {
                let sv = rget(f1);
                let sx = rxget(f1);
                rset(f0, parity(sv, 0xFFFFFFFFu));
                if (four() != 0u) {
                    if (sx != 0u) {
                        rset(f0, 0u);
                        rxset(f0, 1u);
                    } else {
                        rxset(f0, 0u);
                    }
                }
            }
            case OP_CONCAT2: {
                let hi = rget(f1) & mask_of(f2);
                let lo = rget(f3) & mask_of(f4);
                rset(f0, (hi << f4) | lo);
                if (four() != 0u) {
                    let hx = rxget(f1) & mask_of(f2);
                    let lx = rxget(f3) & mask_of(f4);
                    let dx = ((hx << f4) | lx) & mask_of(f2 + f4);
                    rxset(f0, dx);
                }
            }
            case OP_STORE: {
                let ax = rxget(f1);
                store_sig_pair(f0, rget(f1), ax, f2);
            }
            case OP_STORENBA: {
                let src = rget(f1);
                let ax = rxget(f1);
                let mask = f3;
                push_nba(f0, src & mask, mask);
                push_nba_xz_narrow(f0, ax & mask, mask);
            }
            case OP_CONSTNBA: {
                let nbm = mask_of(f2);
                push_nba(f0, f1, nbm);
                push_nba_xz_narrow(f0, 0u, nbm);
            }
            case OP_RANGESTORE: {
                let so = sig_off(f0);
                let cur = sigs[lidx(so)];
                let w = f1 - f2 + 1u;
                let wm = mask_of(w);
                let field = (rget(f3) & wm) << f2;
                let lowmask = wm << f2;
                var xcur = 0u;
                var xfield = 0u;
                if (four() != 0u) {
                    xcur = sigs_xz[lidx(so)];
                    xfield = (rxget(f3) & wm) << f2;
                }
                sset_pair_old(
                    so,
                    cur,
                    xcur,
                    (cur & ~lowmask) | field,
                    (xcur & ~lowmask) | xfield,
                );
            }
            case OP_RANGESTORENBA: {
                let w = f1 - f2 + 1u;
                let wm = mask_of(w);
                let field = (rget(f3) & wm) << f2;
                let lowmask = wm << f2;
                let ax = rxget(f3);
                let slot = find_nba(f0);
                var base = sget(sig_off(f0));
                if (slot != 0xFFFFFFFFu) {
                    let ew = entry_words();
                    let sbase = slot * ew;
                    base = nget(sbase + 1u);
                    nset(sbase + 1u, (base & ~lowmask) | field);
                    nset(nba_mask_base(sbase), nget(nba_mask_base(sbase)) | lowmask);
                    let xcur = nxget(sbase + 1u);
                    let xfield = (ax & wm) << f2;
                    nxset(sbase + 1u, (xcur & ~lowmask) | xfield);
                    nxset(nba_mask_base(sbase), nxget(nba_mask_base(sbase)) | lowmask);
                } else {
                    push_nba(f0, (base & ~lowmask) | field, lowmask);
                    let cur_xz = sxget(sig_off(f0));
                    push_nba_xz_narrow(f0, (cur_xz & ~lowmask) | ((ax & wm) << f2), lowmask);
                }
            }
            case OP_RANGEFILLW: {
                wide_range_fill(f0, f2, f1, f3, 0u);
            }
            case OP_RANGEFILLNBAW: {
                wide_range_fill(f0, f2, f1, f3, 1u);
            }
            case OP_RANGESTOREW: {
                narrow_range_store_w(f0, f2, f1, f3, f4, 0u);
            }
            case OP_RANGESTORENBAW: {
                narrow_range_store_w(f0, f2, f1, f3, f4, 1u);
            }

            // ---- wide bank -------------------------------------------------
            case OP_WLOADSIG: {
                let off = sig_off(f1);
                let sw = sig_w(f1);
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    let v = select(0u, sget(off + word), word < sw);
                    wset(f0, word, v);
                    let x = select(0u, sxget(off + word), word < sw);
                    wxset(f0, word, x);
                }
            }
            case OP_WCONST: {
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    var v = 0u;
                    if (word < f2) { v = const_pool[f1 + word]; }
                    wset(f0, word, v);
                    wxset(f0, word, 0u);
                }
            }
            case OP_WXOR: {
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    let q = xor_p(wget(f1, word), wxget(f1, word), wget(f2, word), wxget(f2, word));
                    wset(f0, word, q.x);
                    wxset(f0, word, q.y);
                }
            }
            case OP_WAND: {
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    let q = and_p(wget(f1, word), wxget(f1, word), wget(f2, word), wxget(f2, word));
                    wset(f0, word, q.x);
                    wxset(f0, word, q.y);
                }
            }
            case OP_WOR: {
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    let q = or_p(wget(f1, word), wxget(f1, word), wget(f2, word), wxget(f2, word));
                    wset(f0, word, q.x);
                    wxset(f0, word, q.y);
                }
            }
            case OP_WADD64: {
                wadd64(f0, f1, f2, f3);
            }
            case OP_WSUB64: {
                wsub64(f0, f1, f2, f3);
            }
            case OP_WNEG64: {
                wneg64(f0, f1, f2);
            }
            case OP_WCMP64: {
                rset(f0, wcmp64_result(f1, f2, f3, f4));
                rxset(f0, w64_unknown(f1, f2));
            }
            case OP_WNOT: {
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    wset(f0, word, ~wget(f1, word));
                    wxset(f0, word, wxget(f1, word));
                }
                wmask_top(f0, f2);
            }
            case OP_WSEL: {
                let cond = t3(rget(f1), rxget(f1));
                if (cond == 1u) {
                    wcopy(f0, f2);
                } else if (cond == 0u) {
                    wcopy(f0, f3);
                } else {
                    for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                        let av = wget(f2, word);
                        let ax = wxget(f2, word);
                        let bv = wget(f3, word);
                        let bx = wxget(f3, word);
                        let q = merge_p(av, ax, bv, bx, 0xFFFFFFFFu);
                        wset(f0, word, q.x);
                        wxset(f0, word, q.y);
                    }
                }
            }
            case OP_WCONCATPART: {
                if (f4 == 1u) {
                    if (f3 != 0u) {
                        wcopy(f0, f1);
                    } else {
                        wset(f0, 0u, rget(f1));
                        wxset(f0, 0u, rxget(f1));
                        for (var word: u32 = 1u; word < P.reg_words; word = word + 1u) {
                            wset(f0, word, 0u);
                            wxset(f0, word, 0u);
                        }
                    }
                } else {
                    wshl_wide(f0, f2);
                    wshl_wide_x(f0, f2);
                    if (f3 != 0u) {
                        for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                            wset(f0, word, wget(f0, word) | wget(f1, word));
                            wxset(f0, word, wxget(f0, word) | wxget(f1, word));
                        }
                    } else {
                        wset(f0, 0u, wget(f0, 0u) | rget(f1));
                        wxset(f0, 0u, wxget(f0, 0u) | rxget(f1));
                    }
                }
            }
            case OP_WMASK: {
                wmask_top(f0, f2);
            }
            case OP_WSIGRANGE: {
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    // reg_words is the lane-wide maximum; this target may be
                    // narrower, so words past its end must read as zero.
                    let live = select(0u, f3 - word * 32u, f3 > word * 32u);
                    var v = 0u;
                    var x = 0u;
                    if (live > 0u) {
                        let chunk = wget_s(f1, f2 + word * 32u);
                        v = chunk & mask_of(min(live, 32u));
                        let xchunk = wget_s_x(f1, f2 + word * 32u);
                        x = xchunk & mask_of(min(live, 32u));
                    }
                    wset(f0, word, v);
                    wxset(f0, word, x);
                }
            }
            case OP_WREPL: {
                let part = rget(f1) & mask_of(f2);
                let part_x = rxget(f1) & mask_of(f2);
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    wset(f0, word, 0u);
                    wxset(f0, word, 0u);
                }
                for (var copy: u32 = 0u; copy < f3; copy = copy + 1u) {
                    wput_w(f0, copy * f2, part, f2);
                    wput_w_x(f0, copy * f2, part_x, f2);
                }
            }
            case OP_WSTORE: {
                let off = sig_off(f0);
                let sw = sig_w(f0);
                for (var word: u32 = 0u; word < sw; word = word + 1u) {
                    sset_pair(off + word, wget(f1, word), wxget(f1, word));
                }
            }
            case OP_WSTORENBA: {
                push_nba_wide(f0, f1);
            }
            case OP_WRANGESTORE: {
                wide_range_store(f0, f1, f2, f3, 0u);
            }
            case OP_WRANGESTORENBA: {
                wide_range_store(f0, f1, f2, f3, 1u);
            }
            case OP_WREDOR: {
                var any: u32 = 0u;
                var unknown: u32 = 0u;
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    let v = wget(f1, word);
                    let x = wxget(f1, word);
                    if ((v & ~x) != 0u) {
                        any = 1u;
                    }
                    if (x != 0u) {
                        unknown = 1u;
                    }
                }
                rset(f0, any);
                if (four() != 0u) {
                    if (any == 0u && unknown != 0u) {
                        rset(f0, 0u);
                        rxset(f0, 1u);
                    } else {
                        rxset(f0, 0u);
                    }
                }
            }
            case OP_WMUL64: {
                let a0 = wget(f1, 0u);
                let a1 = wget(f1, 1u);
                let b0 = wget(f2, 0u);
                let b1 = wget(f2, 1u);
                var lo = a0 * b0;
                var hi = wmul_hi32(a0, b0) + a0 * b1 + a1 * b0;
                let w = f3;
                if (w < 64u) {
                    if (w <= 32u) {
                        let m = select((1u << w) - 1u, 0xFFFFFFFFu, w >= 32u);
                        lo = lo & m;
                        hi = 0u;
                    } else {
                        let m = (1u << (w - 32u)) - 1u;
                        hi = hi & m;
                    }
                }
                wset(f0, 0u, lo);
                wset(f0, 1u, hi);
            }
            case OP_SEXT: {
                var w0 = wget(f0, 0u);
                var w1 = wget(f0, 1u);
                let fw = f1;
                let tw = f2;
                if (fw > 32u) {
                    let sign = (w1 >> (fw - 33u)) & 1u;
                    let valid = min(fw - 32u, 32u);
                    let low_mask = select((1u << valid) - 1u, 0xFFFFFFFFu, valid >= 32u);
                    let tb = min(select(tw - 32u, 0u, tw > 32u), 32u);
                    let tmask = select((1u << tb) - 1u, 0xFFFFFFFFu, tb >= 32u);
                    if (sign != 0u) {
                        w1 = (w1 | ~low_mask) & tmask;
                    } else {
                        w1 = w1 & tmask;
                    }
                } else {
                    let raw = rget(f0);
                    let sign = (raw >> (fw - 1u)) & 1u;
                    let low_mask = select((1u << fw) - 1u, 0xFFFFFFFFu, fw >= 32u);
                    let tb0 = min(tw, 32u);
                    let tmask0 = select((1u << tb0) - 1u, 0xFFFFFFFFu, tb0 >= 32u);
                    if (sign != 0u) {
                        w0 = (raw | ~low_mask) & tmask0;
                    } else {
                        w0 = raw & tmask0;
                    }
                    if (tw > 32u) {
                        let tb = min(tw - 32u, 32u);
                        let tmask = select((1u << tb) - 1u, 0xFFFFFFFFu, tb >= 32u);
                        w1 = select(0u, tmask, sign != 0u);
                    } else {
                        w1 = 0u;
                    }
                }
                wset(f0, 0u, w0);
                wset(f0, 1u, w1);
            }
            case OP_WREDXOR: {
                var parity: u32 = 0u;
                var unknown: u32 = 0u;
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    let v = wget(f1, word);
                    let x = wxget(f1, word);
                    if (x != 0u) {
                        unknown = 1u;
                    }
                    var bits = v & ~x;
                    bits = bits ^ (bits >> 16u);
                    bits = bits ^ (bits >> 8u);
                    bits = bits ^ (bits >> 4u);
                    bits = bits ^ (bits >> 2u);
                    bits = bits ^ (bits >> 1u);
                    parity = parity ^ (bits & 1u);
                }
                rset(f0, parity);
                if (four() != 0u) {
                    if (unknown != 0u) {
                        rset(f0, 0u);
                        rxset(f0, 1u);
                    } else {
                        rxset(f0, 0u);
                    }
                }
            }
            case OP_WREDAND: {
                var all: u32 = 1u;
                var unknown: u32 = 0u;
                var known_zero: u32 = 0u;
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    let expect = top_mask(f2, word);
                    let v = wget(f1, word);
                    let x = wxget(f1, word) & expect;
                    if (v != expect) {
                        all = 0u;
                    }
                    if (x != 0u) {
                        unknown = 1u;
                    }
                    if (((~v) & ~x & expect) != 0u) {
                        known_zero = 1u;
                    }
                }
                rset(f0, all);
                if (four() != 0u) {
                    if (known_zero != 0u) {
                        rset(f0, 0u);
                        rxset(f0, 0u);
                    } else if (unknown != 0u) {
                        rset(f0, 0u);
                        rxset(f0, 1u);
                    } else {
                        rxset(f0, 0u);
                    }
                }
            }
            case OP_WRANGEFROMW: {
                rset(f0, wget_w(f1, f2) & f3);
                rxset(f0, wget_w_x(f1, f2) & f3);
            }
            case OP_WBITFROMW: {
                rset(f0, (wget(f1, f2 / 32u) >> (f2 % 32u)) & 1u);
                rxset(f0, (wxget(f1, f2 / 32u) >> (f2 % 32u)) & 1u);
            }
            case OP_WRANGE: {
                wcopy(f0, f1);
                wshr_wide(f0, f2);
                wshr_wide_x(f0, f2);
                wmask_top(f0, f3);
            }
            case OP_WASHR: {
                let w = f3;
                let n = rget(f2);
                let sign = (wget_w(f1, w - 1u) & 1u) != 0u;
                let amtx = four() != 0u && rxget(f2) != 0u;
                let signx = four() != 0u && n > 0u && w > 0u
                    && (wget_w_x(f1, w - 1u) & 1u) != 0u;
                let poison = amtx || signx;
                if (n >= w) {
                    for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                        wset(f0, word, select(0u, 0xFFFFFFFFu, sign));
                    }
                } else if (sign) {
                    wcopy(f0, f1);
                    wshr_wide(f0, n);
                    wput_w(f0, w - n, 0xFFFFFFFFu, n);
                } else {
                    wcopy(f0, f1);
                    wshr_wide(f0, n);
                }
                if (four() != 0u) {
                    if (poison) {
                        for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                            wset(f0, word, 0u);
                            wxset(f0, word, top_mask(w, word));
                        }
                    } else if (n < w) {
                        wshr_wide_x(f0, n);
                        wmask_top(f0, w);
                    } else {
                        for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                            wxset(f0, word, 0u);
                        }
                    }
                } else {
                    wmask_top(f0, w);
                }
            }
            case OP_WSHR: {
                let w = f3;
                let n = rget(f2);
                let amtx = four() != 0u && rxget(f2) != 0u;
                if (n >= w) {
                    for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                        wset(f0, word, 0u);
                        wxset(f0, word, 0u);
                    }
                } else {
                    wcopy(f0, f1);
                    wshr_wide(f0, n);
                }
                if (four() != 0u) {
                    if (amtx && n > 0u) {
                        for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                            wset(f0, word, 0u);
                            wxset(f0, word, top_mask(w, word));
                        }
                    } else if (n < w) {
                        wshr_wide_x(f0, n);
                        wmask_top(f0, w);
                    } else {
                        for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                            wxset(f0, word, 0u);
                        }
                    }
                } else {
                    wmask_top(f0, w);
                }
            }
            case OP_WSHL: {
                let w = f3;
                let n = rget(f2);
                let amtx = four() != 0u && rxget(f2) != 0u;
                if (n >= w) {
                    for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                        wset(f0, word, 0u);
                        wxset(f0, word, 0u);
                    }
                } else {
                    wcopy(f0, f1);
                    wshl_wide(f0, n);
                }
                if (four() != 0u) {
                    if (amtx && n > 0u) {
                        for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                            wset(f0, word, 0u);
                            wxset(f0, word, top_mask(w, word));
                        }
                    } else if (n < w) {
                        wshl_wide_x(f0, n);
                        wmask_top(f0, w);
                    } else {
                        for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                            wxset(f0, word, 0u);
                        }
                    }
                } else {
                    wmask_top(f0, w);
                }
            }
            case OP_WFROMN: {
                let raw = rget(f0);
                let width = f1;
                var lo = raw;
                var hi = 0u;
                if (width >= 1u && width <= 32u && (raw & (1u << (width - 1u))) != 0u) {
                    var low_mask = (1u << width) - 1u;
                    if (width == 32u) {
                        low_mask = 0xFFFFFFFFu;
                    }
                    lo = raw | ~low_mask;
                    hi = 0xFFFFFFFFu;
                }
                wset(f0, 0u, lo);
                wxset(f0, 0u, rxget(f0));
                for (var word: u32 = 1u; word < P.reg_words; word = word + 1u) {
                    var out_word = 0u;
                    if (word == 1u) {
                        out_word = hi;
                    }
                    wset(f0, word, out_word);
                    wxset(f0, word, 0u);
                }
            }
            case OP_NFROMW: {
                rset(f0, wget(f0, 0u) & f1);
                rxset(f0, wxget(f0, 0u) & f1);
            }
            case OP_WCOPY: {
                wcopy(f0, f1);
            }

            case OP_BRFALSE: {
                if (rget(f0) == 0u) {
                    np = f1;
                }
            }
            case OP_BRNZ: {
                if (rget(f0) != 0u) {
                    np = f1;
                }
            }
            case OP_BRSIGFALSE: {
                // f1 == 0xFFFFFFFF is a whole-value truthiness test.
                var v: u32;
                if (f1 == 0xFFFFFFFFu) {
                    let words = sig_w(f0);
                    let off = sig_off(f0);
                    v = 0u;
                    for (var word: u32 = 0u; word < words; word = word + 1u) {
                        v = v | sget(off + word);
                    }
                } else {
                    v = (sget(sig_off(f0) + f1 / 32u) >> (f1 % 32u)) & 1u;
                }
                if (v == 0u) {
                    np = f2;
                }
            }
            case OP_JMP: {
                np = f0;
            }
            case OP_CASEJMP: {
                let idx = rget(f0);
                var tgt = f3;
                if (idx < f2) {
                    tgt = jump_pool[f1 + idx];
                }
                np = tgt;
            }
            case OP_CASEMASKJMP: {
                let v = rget(f0) & f1;
                let idx = (v >> f2) & f3;
                np = jump_pool[f4 + idx];
            }
            case OP_BITDYN: {
                if (four() != 0u && rxget(f2) != 0u) {
                    rset(f0, 0u);
                    rxset(f0, 1u);
                } else {
                    let idx = rget(f2);
                    if (idx >= f3) {
                        fault_pc = p;
                        return ST_FAULT;
                    }
                    rset(f0, (rget(f1) >> idx) & 1u);
                    rxset(f0, (rxget(f1) >> idx) & 1u);
                }
            }
            case OP_RANGESELW: {
                let m = mask_of(f3);
                if (four() != 0u && rxget(f2) != 0u) {
                    rset(f0, 0u);
                    rxset(f0, m);
                } else {
                    var lo: i32;
                    if (f4 != 0u) {
                        lo = i32(rget(f2)) - i32(f3) + 1i;
                    } else {
                        lo = i32(rget(f2));
                    }
                    if (lo < 0i) {
                        lo = 0i;
                    }
                    if (lo < 32i) {
                        rset(f0, (rget(f1) >> u32(lo)) & m);
                        rxset(f0, (rxget(f1) >> u32(lo)) & m);
                    } else {
                        rset(f0, 0u);
                        rxset(f0, m);
                    }
                }
            }
            case OP_SIGRANGEDYN: {
                let lo = rget(f2);
                let m = mask_of(f3);
                if (four() != 0u && rxget(f2) != 0u) {
                    rset(f0, 0u);
                    rxset(f0, m);
                } else {
                    if (f3 > f4 || lo > f4 - f3) {
                        fault_pc = p;
                        return ST_FAULT;
                    }
                    rset(f0, wget_s(f1, lo) & m);
                    rxset(f0, wget_s_x(f1, lo) & m);
                }
            }
            case OP_BITSTOREDYN: {
                let idx_x = rxget(f1);
                if (!(four() != 0u && idx_x != 0u)) {
                    let idx = rget(f1);
                    if (idx < f3) {
                        let b = rget(f2) & 1u;
                        let bx = rxget(f2) & 1u;
                        wput_s(f0, idx, b, 1u);
                        wput_s_x(f0, idx, bx, 1u);
                        changed = 1u;
                    }
                }
            }
            case OP_RANGESTOREDYN: {
                let idx_x = rxget(f1);
                if (!(four() != 0u && idx_x != 0u)) {
                    let lo = rget(f1);
                    if (f3 > f4 || lo > f4 - f3) {
                        fault_pc = p;
                        return ST_FAULT;
                    }
                    let v = rget(f2) & mask_of(f3);
                    let x = rxget(f2) & mask_of(f3);
                    wput_s(f0, lo, v, f3);
                    wput_s_x(f0, lo, x, f3);
                    changed = 1u;
                }
            }
            case OP_RANGESTORENBADYN: {
                let idx_x = rxget(f1);
                if (!(four() != 0u && idx_x != 0u)) {
                    let lo = rget(f1);
                    if (f3 > f4 || lo > f4 - f3) {
                        fault_pc = p;
                        return ST_FAULT;
                    }
                    let v = rget(f2) & mask_of(f3);
                    let x = rxget(f2) & mask_of(f3);
                    dyn_range_store_nba(f0, lo, v, f3, x);
                }
            }
            case OP_ELEMLOAD: {
                let idx = rget(f1);
                let idx_x = rxget(f1);
                if (four() != 0u && idx_x != 0u) {
                    rset(f2, 0u);
                    rxset(f2, elem_mask(f0));
                } else {
                    let r = elem_ref(f0, idx);
                    // Out-of-range / internally-X index: read as zero on the
                    // two-state device instead of faulting the lane. (No
                    // `continue`: it targets the enclosing fetch loop.)
                    if (r.valid == 0u) {
                        rset(f2, 0u);
                        rxset(f2, elem_mask(f0));
                    } else {
                        let v = select(
                            sget(sig_off(r.sig)),
                            mem_get(r.seg, r.slot),
                            r.packed == 1u,
                        );
                        rset(f2, v);
                        rxset(f2, elem_xz(r));
                    }
                }
            }
            case OP_ELEMSTORE: {
                let idx = rget(f1);
                let idx_x = rxget(f1);
                if (idx_x == 0u) {
                    let r = elem_ref(f0, idx);
                    if (r.valid != 0u) {
                        let mask = elem_mask(f0);
                        if (r.packed == 1u) {
                            mem_set(r.seg, r.slot, rget(f2) & mask);
                            let live = mxget(r.seg, r.slot);
                            mxset(r.seg, r.slot, (live & ~mask) | (rxget(f2) & mask));
                        } else {
                            store_sig_pair(r.sig, rget(f2), rxget(f2), mask);
                        }
                    }
                }
            }
            case OP_WELEMLOAD: {
                let idx_x = rxget(f1);
                if (four() != 0u && idx_x != 0u) {
                    for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                        wset(f2, word, 0u);
                        wxset(f2, word, 0xFFFFFFFFu);
                    }
                } else {
                    let r = elem_ref(f0, rget(f1));
                    if (r.valid == 0u) {
                        fault_pc = p;
                        return ST_FAULT;
                    }
                    if (r.packed == 1u) {
                        let mw = mem_words(r.seg);
                        let base = mem_cell(r.seg, r.slot);
                        for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                            let v = select(0u, ram_read(base + word), word < mw);
                            let x = select(0u, mxget_word(r.seg, r.slot, word), word < mw);
                            wset(f2, word, v);
                            wxset(f2, word, x);
                        }
                    } else {
                        let off = sig_off(r.sig);
                        let sw = sig_w(r.sig);
                        for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                            let v = select(0u, sget(off + word), word < sw);
                            let x = select(0u, sxget(off + word), word < sw);
                            wset(f2, word, v);
                            wxset(f2, word, x);
                        }
                    }
                }
            }
            case OP_WELEMSTORE: {
                let idx_x = rxget(f1);
                if (idx_x == 0u) {
                    let r = elem_ref(f0, rget(f1));
                    if (r.valid != 0u) {
                        if (r.packed == 1u) {
                            let mw = mem_words(r.seg);
                            let base = mem_cell(r.seg, r.slot);
                            for (var word: u32 = 0u; word < mw; word = word + 1u) {
                                let idx = base + word;
                                let v = wget(f2, word);
                                if (ram_read(idx) != v) {
                                    if (ram_write(idx, v)) {
                                        changed = 1u;
                                    }
                                }
                                mxset_word(r.seg, r.slot, word, wxget(f2, word));
                            }
                        } else {
                            let off = sig_off(r.sig);
                            let sw = sig_w(r.sig);
                            for (var word: u32 = 0u; word < sw; word = word + 1u) {
                                sset_pair(off + word, wget(f2, word), wxget(f2, word));
                            }
                        }
                    }
                }
            }
            case OP_WELEMSTORENBA: {
                let idx_x = rxget(f1);
                if (idx_x == 0u) {
                    let r = elem_ref(f0, rget(f1));
                    if (r.valid != 0u) {
                        if (r.packed == 1u) {
                            push_nba_wide_packed(r.seg, r.slot, f2);
                        } else {
                            push_nba_wide(r.sig, f2);
                        }
                    }
                }
            }
            case OP_WNBAFROMELEM: {
                let idx = sget(sig_off(f2));
                let idx_x = sxget(sig_off(f2));
                if (idx_x != 0u) {
                    push_nba_wide_poison(f1, f4);
                } else {
                    let r = elem_ref(f0, idx);
                    if (r.valid == 0u) {
                        fault_pc = p;
                        return ST_FAULT;
                    }
                    if (r.packed == 1u) {
                        push_nba_wide_packed_src(f1, r);
                    } else {
                        push_nba_wide_sig(f1, r.sig);
                    }
                }
            }
            case OP_ELEMSTORENBA: {
                let idx = rget(f1);
                let idx_x = rxget(f1);
                if (idx_x == 0u) {
                    let r = elem_ref(f0, idx);
                    if (r.valid != 0u) {
                        let mask = elem_mask(f0);
                        let nba_target = select(
                            r.sig,
                            packed_target(r.seg, r.slot),
                            r.packed == 1u,
                        );
                        push_nba(nba_target, rget(f2) & mask, mask);
                        push_nba_xz_narrow(nba_target, rxget(f2) & mask, mask);
                    }
                }
            }
            case OP_ELEMSTORENBAFROMSIG: {
                let idx = rget(f1);
                let idx_x = rxget(f1);
                let v = sget(sig_off(f2));
                let xv = sxget(sig_off(f2));
                rset(f3, v);
                rxset(f3, xv);
                if (idx_x == 0u) {
                    let r = elem_ref(f0, idx);
                    if (r.valid != 0u) {
                        let mask = elem_mask(f0);
                        let nba_target = select(
                            r.sig,
                            packed_target(r.seg, r.slot),
                            r.packed == 1u,
                        );
                        push_nba(nba_target, v & mask, mask);
                        push_nba_xz_narrow(nba_target, xv & mask, mask);
                    }
                }
            }
            case OP_NBAFROMELEM: {
                let idx = sget(sig_off(f2));
                let idx_x = sxget(sig_off(f2));
                let mask = mask_of(f3);
                if (idx_x != 0u) {
                    let poison_x = select(0u, mask, f4 == 0u);
                    push_nba(f1, 0u, mask);
                    push_nba_xz_narrow(f1, poison_x, mask);
                } else {
                    let r = elem_ref(f0, idx);
                    if (r.valid == 0u) {
                        fault_pc = p;
                        return ST_FAULT;
                    }
                    let ev = select(
                        sget(sig_off(r.sig)),
                        mem_get(r.seg, r.slot),
                        r.packed == 1u,
                    );
                    let ex = elem_xz(r);
                    push_nba(f1, ev & mask, mask);
                    push_nba_xz_narrow(f1, ex & mask, mask);
                }
            }
            case OP_NOP: {
            }
            default: {
                fault_pc = p;
                return ST_FAULT;
            }
        }
        if (overflow != 0u) {
            fault_pc = p;
            return ST_NBA_OVERFLOW;
        }
        if (ram_over != 0u) {
            fault_pc = p;
            return ST_RAM_OVERFLOW;
        }
        // Only backward control flow can repeat an instruction; count those
        // instead of charging every sequential instruction a guard check.
        if (np <= p) {
            guard = guard + 1u;
            if (guard > 1048576u) {
                fault_pc = p;
                return ST_DIVERGED;
            }
        }
        p = np;
    }
    return ST_OK;
}

fn wmul_hi32(x: u32, y: u32) -> u32 {
    let xl = x & 0xFFFFu;
    let xh = x >> 16u;
    let yl = y & 0xFFFFu;
    let yh = y >> 16u;
    let p0 = xl * yl;
    let p1 = xl * yh;
    let p2 = xh * yl;
    let p3 = xh * yh;
    let mid = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    return p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
}


// ---- Wavefront sparse event dispatch -------------------------------------
// Split out of main to keep the entry function's local stack small (Metal
// rejects oversized compute kernels). Active blocks are collected into a
// per-layer compressed list driven by the sparse dirty-word list, so settle
// never scans all blocks or merges the full dirty bitmap per layer.
fn wf_push_block(b: u32) {
    let aw = b / 32u;
    let abit = 1u << (b % 32u);
    let seen = P.d_active_seen + aw;
    let prev = prune_dirty[lidx(seen)];
    if ((prev & abit) != 0u) { return; }
    prune_dirty[lidx(seen)] = prev | abit;
    let l = tables[P.t_block_layer + b];
    if (l < wf_layer) { wf_late = 1u; }
    let off = tables[P.t_layer_off + l];
    let hi = tables[P.t_layer_off + l + 1u];
    let ll = P.d_layer_len + l;
    let n = prune_dirty[lidx(ll)];
    if (off + n < hi) {
        prune_dirty[lidx(P.d_layer_blocks + off + n)] = b;
        prune_dirty[lidx(ll)] = n + 1u;
    }
}

fn wf_drain_events(cursor: u32) -> u32 {
    let len = prune_dirty[lidx(P.d_dirty_len)];
    var cur = cursor;
    loop {
        if (cur >= len) { break; }
        let pw = prune_dirty[lidx(P.d_dirty_list + cur)];
        cur = cur + 1u;
        let r0 = tables[P.t_word_readers_offs + pw];
        let r1 = tables[P.t_word_readers_offs + pw + 1u];
        for (var r: u32 = r0; r < r1; r = r + 1u) {
            wf_push_block(tables[P.t_word_readers + r]);
        }
    }
    return cur;
}

fn wf_run_layer(layer: u32) -> u32 {
    let off = tables[P.t_layer_off + layer];
    let n = prune_dirty[lidx(P.d_layer_len + layer)];
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        let rc = run_block(prune_dirty[lidx(P.d_layer_blocks + off + i)]);
        if (rc != ST_OK) { return rc; }
    }
    return ST_OK;
}

fn layer_is_cyclic(layer: u32) -> bool {
    return ((tables[P.t_layer_cyclic + layer / 32u] >> (layer % 32u)) & 1u) != 0u;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    lane = gid.x;
    if (lane >= P.n_lanes) {
        return;
    }
    if (lane_info[lidx(0)] != ST_OK) {
        return;
    }
    changed = 0u;
    round_changed = 0u;
    nba_len = 0u;
    overflow = 0u;
    ram_over = 0u;
    fault_pc = 0u;
    fail_n = failures[lidx(0)];

    for (var r: u32 = 0u; r < P.n_regs; r = r + 1u) {
        rset(r, 0u);
    }

    var status: u32 = lane_info[lidx(0)];
    var fault: u32 = lane_info[lidx(1)];
    var cycles: u32 = lane_info[lidx(2)];
    var fault_cycle: u32 = cycles;

    for (var c: u32 = 0u; c < P.n_cycles; c = c + 1u) {
        fault_cycle = cycles + c;
        nba_len = 0u;
        let global_cycle = P.base_cycle + c;
        apply_pokes(global_cycle);

        for (var k: u32 = 0u; k < P.n_clocked; k = k + 1u) {
            if (@XEZIM_EVENT_MODE@ != 0u && !block_event_fires(k, global_cycle)) {
                continue;
            }
            let rc = run_block(k);
            if (rc != ST_OK) {
                status = rc;
                fault = fault_pc;
                cycles = fault_cycle;
                break;
            }
        }
        if (status != ST_OK) {
            break;
        }

        commit_nba();
        if (ram_over != 0u) {
            status = ST_RAM_OVERFLOW;
            fault = fault_pc;
            cycles = fault_cycle;
            break;
        }

        var settled = 0u;
            if (@XEZIM_PRUNE_ON@ != 0u) {
            // Wavefront settle: layers in SCC-condensation order. Each layer
            // runs only blocks woken by dirty plane words via the reverse
            // (word -> readers) index. A layer holding a cyclic SCC component
            // iterates its active list to a local fixed point before the sweep
            // continues; the sweep repeats only if a late event wakes a block
            // in an already-passed layer.
            wf_in_settle = 1u;
            let first = (P.base_cycle + c) == 0u;
            var round = 0u;
            loop {
                round = round + 1u;
                if (round > P.max_settle) { break; }
                for (var w: u32 = 0u; w < P.active_seen_words; w = w + 1u) {
                    prune_dirty[lidx(P.d_active_seen + w)] = 0u;
                }
                for (var l: u32 = 0u; l < P.max_comb_layer; l = l + 1u) {
                    prune_dirty[lidx(P.d_layer_len + l)] = 0u;
                }
                wf_layer = 0xFFFFFFFFu;
                if (first) {
                    for (var li: u32 = tables[P.t_layer_off]; li < tables[P.t_layer_off + P.max_comb_layer]; li = li + 1u) {
                        wf_push_block(tables[P.t_layer_blocks + li]);
                    }
                }
                // Runtime-index read blocks are always active in their layer.
                for (var w: u32 = 0u; w < P.active_seen_words; w = w + 1u) {
                    var dbits = tables[P.t_dyn_bits + w];
                    loop {
                        if (dbits == 0u) { break; }
                        let b = w * 32u + countTrailingZeros(dbits);
                        wf_push_block(b);
                        dbits = dbits & (dbits - 1u);
                    }
                }
                wf_late = 0u;
                var cursor = 0u;
                var failed = 0u;
                for (var layer: u32 = 0u; layer < P.max_comb_layer; layer = layer + 1u) {
                    wf_layer = layer;
                    cursor = wf_drain_events(cursor);
                    let n0 = prune_dirty[lidx(P.d_layer_len + layer)];
                    if (n0 == 0u) { continue; }
                    if (layer_is_cyclic(layer)) {
                        wf_snap = 1u;
                        var inner = 0u;
                        loop {
                            inner = inner + 1u;
                            if (inner > P.max_settle) { failed = 1u; break; }
                            let before = prune_dirty[lidx(P.d_layer_len + layer)];
                            if (before == 0u) { break; }
                            wf_layer = layer;
                            let rc = wf_run_layer(layer);
                            if (rc != ST_OK) {
                                status = rc;
                                fault = fault_pc;
                                cycles = fault_cycle;
                                failed = 2u;
                                break;
                            }
                            // Delta pass: drop this layer's active entries,
                            // clear their seen bits, then re-wake only blocks
                            // reading words whose net value changed in the
                            // pass just executed.
                            let loff = tables[P.t_layer_off + layer];
                            for (var i: u32 = 0u; i < before; i = i + 1u) {
                                let b = prune_dirty[lidx(P.d_layer_blocks + loff + i)];
                                let aw = b / 32u;
                                prune_dirty[lidx(P.d_active_seen + aw)] =
                                    prune_dirty[lidx(P.d_active_seen + aw)] & ~(1u << (b % 32u));
                            }
                            prune_dirty[lidx(P.d_layer_len + layer)] = 0u;
                            wf_layer = layer;
                            wf_waking = 1u;
                            let wake_net = snap_net();
                            wf_waking = 0u;
                            if (prune_dirty[lidx(P.d_layer_len + layer)] == 0u) { break; }
                        }
                        if (failed != 0u) { break; }
                        // Writes from this layer were delivered by the
                        // per-pass net-change wakeups; consume their event
                        // entries so later layers do not re-wake same-layer
                        // readers (which would look like a late wakeup).
                        cursor = prune_dirty[lidx(P.d_dirty_len)];
                        wf_snap = 0u;
                    } else {
                        wf_layer = layer;
                        let rc = wf_run_layer(layer);
                        if (rc != ST_OK) {
                            status = rc;
                            fault = fault_pc;
                            cycles = fault_cycle;
                            failed = 2u;
                            break;
                        }
                        wf_layer = layer;
                        cursor = wf_drain_events(cursor);
                    }
                }
                if (failed != 0u) { break; }
                if (wf_late == 0u) {
                    settled = 1u;
                    break;
                }
            }
            // Only bitmaps and length counters need clearing: the sparse
            // dirty-word list and per-layer active block lists are bounded by
            // their lengths.
            for (var w: u32 = 0u; w < P.dirty_words; w = w + 1u) {
                prune_dirty[lidx(w)] = 0u;
            }
            prune_dirty[lidx(P.d_dirty_len)] = 0u;
            for (var w: u32 = 0u; w < P.active_seen_words; w = w + 1u) {
                prune_dirty[lidx(P.d_active_seen + w)] = 0u;
            }
            for (var l: u32 = 0u; l < P.max_comb_layer; l = l + 1u) {
                prune_dirty[lidx(P.d_layer_len + l)] = 0u;
            }
            wf_in_settle = 0u;
        } else {
        // Layered settle: n_comb > 0 runs comb blocks in topological order
        // (one pass converges for acyclic networks); n_comb == 0 keeps the
        // legacy block-id order. `select` evaluates both arms, but the
        // out-of-range `settle_order[idx]` read is dropped by the select and
        // WebGPU robustness defines out-of-bounds storage reads as 0.
        let n_comb_eff = select(P.n_blocks - P.n_clocked, P.n_comb, P.n_comb != 0u);
        for (var it: u32 = 0u; it < P.max_settle; it = it + 1u) {
            changed = 0u;
            // Snapshot the signal plane; convergence is the NET change over
            // the pass, so intermediate stores cannot fake progress.
            for (var i: u32 = 0u; i < P.sig_stride; i = i + 1u) {
                settle_shadow[lidx(i)] = sigs[lidx(i)];
                if (four() != 0u) {
                    settle_shadow[lidx(P.sig_stride + i)] = sigs_xz[lidx(i)];
                }
            }
            for (var idx: u32 = 0u; idx < n_comb_eff; idx = idx + 1u) {
                var k = P.n_clocked + idx;
                if (P.n_comb != 0u) { k = settle_order[idx]; }
                let rc = run_block(k);
                if (rc != ST_OK) {
                    status = rc;
                    fault = fault_pc;
                    cycles = fault_cycle;
                    break;
                }
            }
            if (status != ST_OK) {
                break;
            }
            // Recompute `changed` from the net delta: run_block's own
            // store marks must not leak into the convergence decision.
            changed = 0u;
            for (var i: u32 = 0u; i < P.sig_stride; i = i + 1u) {
                if (settle_shadow[lidx(i)] != sigs[lidx(i)]) {
                    changed = 1u;
                    break;
                }
                if (four() != 0u) {
                    if (settle_shadow[lidx(P.sig_stride + i)] != sigs_xz[lidx(i)]) {
                        changed = 1u;
                        break;
                    }
                }
            }
            if (changed == 0u) {
                settled = 1u;
                break;
            }
        }
        }
        if (status != ST_OK) {
            break;
        }
        if (settled == 0u) {
            status = ST_SETTLE;
            cycles = fault_cycle;
            break;
        }
        if (@XEZIM_EVENT_MODE@ != 0u) {
            for (var k: u32 = 0u; k < P.n_clocked; k = k + 1u) {
                update_block_edges(k);
            }
        }
        apply_checks(global_cycle);
    }
    if (status == ST_OK) {
        cycles = cycles + P.n_cycles;
    }

    failures[lidx(0)] = fail_n;
    lane_info[lidx(0)] = status;
    lane_info[lidx(1)] = fault;
    lane_info[lidx(2)] = cycles;
}
