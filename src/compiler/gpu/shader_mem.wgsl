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
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> insns: array<u32>;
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

const ST_OK: u32 = 0u;
const ST_FAULT: u32 = 1u;
const ST_SETTLE: u32 = 2u;
const ST_NBA_OVERFLOW: u32 = 3u;
const ST_DIVERGED: u32 = 4u;

const MAX_WREG_WORDS: u32 = 256u;

var<private> lane: u32;
var<private> changed: u32;
var<private> nba_len: u32;
var<private> overflow: u32;
var<private> fault_pc: u32;
var<private> oldw: array<u32, MAX_WREG_WORDS>;

fn entry_words() -> u32 {
    return select(3u, 1u + 2u * P.reg_words, P.reg_words > 0u);
}
fn nba_mask_base(base: u32) -> u32 {
    let value_words = select(1u, P.reg_words, P.reg_words > 0u);
    return base + 1u + value_words;
}
fn sig_off(sig: u32) -> u32 { return sig_meta[sig * 2u]; }
fn sig_w(sig: u32) -> u32 { return sig_meta[sig * 2u + 1u]; }
fn w_off(r: u32) -> u32 { return r * P.reg_words; }

fn sget(i: u32) -> u32 {
    return sigs[lane * P.sig_stride + i];
}
fn sset(i: u32, v: u32) {
    sigs[lane * P.sig_stride + i] = v;
}
fn rget(i: u32) -> u32 {
    return regs[lane * P.n_regs + i];
}
fn rset(i: u32, v: u32) {
    regs[lane * P.n_regs + i] = v;
}
fn wget(r: u32, word: u32) -> u32 {
    return wregs[lane * (P.n_regs * P.reg_words) + w_off(r) + word];
}
fn wset(r: u32, word: u32, v: u32) {
    wregs[lane * (P.n_regs * P.reg_words) + w_off(r) + word] = v;
}
fn nba_stride() -> u32 {
    return P.nba_cap * entry_words();
}
fn nget(i: u32) -> u32 {
    return nba[lane * nba_stride() + i];
}
fn nset(i: u32, v: u32) {
    nba[lane * nba_stride() + i] = v;
}

// Blocking write: participates in the settle loop's change detection.
fn store_sig(sig: u32, val: u32, mask: u32) {
    let idx = sig_off(sig);
    let nv = val & mask;
    if (sget(idx) != nv) {
        sset(idx, nv);
        changed = 1u;
    }
}

// Resolve an element descriptor to its signal id; 0xFFFFFFFF means out of range.
fn elem_eid(off: u32, idx: u32) -> u32 {
    let first = elem_pool[off];
    let lo = elem_pool[off + 1u];
    let hi = elem_pool[off + 2u];
    if (idx < lo || idx > hi) {
        return 0xFFFFFFFFu;
    }
    return first + (idx - lo);
}

fn elem_mask(off: u32) -> u32 {
    return elem_pool[off + 3u];
}

fn find_nba(sig: u32) -> u32 {
    let ew = entry_words();
    for (var i: u32 = 0u; i < nba_len; i = i + 1u) {
        if (nget(i * ew) == sig) {
            return i;
        }
    }
    return 0xFFFFFFFFu;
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
    nba_len = nba_len + 1u;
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
    for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
        nset(base + 1u + word, wget(src, word));
        nset(nba_mask_base(base) + word, select(0u, 0xFFFFFFFFu, word < sw));
    }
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
    for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
        let v = select(0u, sget(off + word), word < sw);
        nset(base + 1u + word, v);
        nset(nba_mask_base(base) + word, 0u);
    }
    nba_len = nba_len + 1u;
}

fn commit_nba() {
    let ew = entry_words();
    for (var i: u32 = 0u; i < nba_len; i = i + 1u) {
        let base = i * ew;
        let sig = nget(base);
        let off = sig_off(sig);
        if (P.reg_words > 0u) {
            let sw = sig_w(sig);
            for (var word: u32 = 0u; word < sw; word = word + 1u) {
                let live = sget(off + word);
                let pending = nget(base + 1u + word);
                let mask = nget(nba_mask_base(base) + word);
                sset(off + word, (live & ~mask) | (pending & mask));
            }
        } else {
            let live = sget(off);
            let pending = nget(base + 1u);
            let mask = nget(nba_mask_base(base));
            sset(off, (live & ~mask) | (pending & mask));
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
    let words = (max(w, 1u) + 31u) / 32u;
    if (word + 1u < words) {
        return 0xFFFFFFFFu;
    }
    let live = w - (words - 1u) * 32u;
    if (live >= 32u) {
        return 0xFFFFFFFFu;
    }
    return (1u << live) - 1u;
}

fn wmask_top(r: u32, w: u32) {
    for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
        wset(r, word, wget(r, word) & top_mask(w, word));
    }
}

fn wcopy(dst: u32, src: u32) {
    for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
        wset(dst, word, wget(src, word));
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

fn wput_s(sig: u32, bit: u32, val: u32, live: u32) {
    let off = sig_off(sig);
    let wi = bit / 32u;
    let bi = bit % 32u;
    let vmask = mask_of(live);
    let v = val & vmask;
    if (bi == 0u) {
        sset(off + wi, (sget(off + wi) & ~vmask) | v);
    } else {
        let rem = 32u - bi;
        sset(off + wi, (sget(off + wi) & ~(vmask << bi)) | (v << bi));
        if (wi + 1u < sig_w(sig)) {
            sset(off + wi + 1u, (sget(off + wi + 1u) & ~(vmask >> rem)) | (v >> rem));
        }
    }
}

fn wput_w(r: u32, bit: u32, val: u32, live: u32) {
    let wi = bit / 32u;
    let bi = bit % 32u;
    let vmask = mask_of(live);
    let v = val & vmask;
    if (bi == 0u) {
        wset(r, wi, (wget(r, wi) & ~vmask) | v);
    } else {
        let rem = 32u - bi;
        wset(r, wi, (wget(r, wi) & ~(vmask << bi)) | (v << bi));
        if (wi + 1u < P.reg_words) {
            wset(r, wi + 1u, (wget(r, wi + 1u) & ~(vmask >> rem)) | (v >> rem));
        }
    }
}

fn wshl_wide(r: u32, bits: u32) {
    if (bits == 0u) {
        return;
    }
    let wi = bits / 32u;
    let bi = bits % 32u;
    for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
        oldw[word] = wget(r, word);
    }
    for (var i: u32 = 0u; i < P.reg_words; i = i + 1u) {
        var v: u32 = 0u;
        if (i >= wi) {
            let src = oldw[i - wi];
            if (bi == 0u) {
                v = src;
            } else {
                v = src << bi;
                if (i > wi) {
                    v = v | (oldw[i - wi - 1u] >> (32u - bi));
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
    for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
        oldw[word] = wget(r, word);
    }
    for (var i: u32 = 0u; i < P.reg_words; i = i + 1u) {
        let src = i + wi;
        var v: u32 = 0u;
        if (src < P.reg_words) {
            v = oldw[src] >> bi;
            if (bi > 0u && src + 1u < P.reg_words) {
                v = v | (oldw[src + 1u] << (32u - bi));
            }
        }
        wset(r, i, v);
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
                nba_entry_put(base, lo + i * 32u, wget_w(src, i * 32u), live);
            }
        } else {
            push_nba_sig(sig);
            if (overflow == 0u) {
                let ew = entry_words();
                let base = (nba_len - 1u) * ew;
                for (var i: u32 = 0u; i < chunks; i = i + 1u) {
                    let live = min(w - i * 32u, 32u);
                    nba_entry_put(base, lo + i * 32u, wget_w(src, i * 32u), live);
                }
            }
        }
    } else {
        for (var i: u32 = 0u; i < chunks; i = i + 1u) {
            let live = min(w - i * 32u, 32u);
            wput_s(sig, lo + i * 32u, wget_w(src, i * 32u), live);
        }
        changed = 1u;
    }
}

fn narrow_range_store_w(sig: u32, lo: u32, hi: u32, src: u32, mask: u32, nba: u32) {
    let w = hi - lo + 1u;
    let live = min(w, 32u);
    let val = rget(src) & mask;
    if (nba != 0u) {
        let slot = find_nba(sig);
        if (slot != 0xFFFFFFFFu) {
            let ew = entry_words();
            nba_entry_put(slot * ew, lo, val, live);
        } else {
            push_nba_sig(sig);
            if (overflow == 0u) {
                let ew = entry_words();
                nba_entry_put((nba_len - 1u) * ew, lo, val, live);
            }
        }
    } else {
        wput_s(sig, lo, val, live);
        changed = 1u;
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
                nba_entry_put(base, lo + i * 32u, fill, live);
            }
        } else {
            push_nba_sig(sig);
            if (overflow == 0u) {
                let ew = entry_words();
                let base = (nba_len - 1u) * ew;
                for (var i: u32 = 0u; i < chunks; i = i + 1u) {
                    let live = min(w - i * 32u, 32u);
                    nba_entry_put(base, lo + i * 32u, fill, live);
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
            if (sget(off + wi) != old0) { dirty = 1u; }
            if (crosses && sget(off + wi + 1u) != old1) { dirty = 1u; }
        }
        changed = changed | dirty;
    }
}

// Queue a dynamic-offset slice store; wide programs snapshot the whole signal,
// narrow programs queue the merged single word without touching the live plane.
fn dyn_range_store_nba(sig: u32, lo: u32, val: u32, w: u32) {
    if (P.reg_words > 0u) {
        push_nba_sig(sig);
        if (overflow == 0u) {
            nba_entry_put((nba_len - 1u) * entry_words(), lo, val, w);
        }
    } else {
        let cur = sget(sig_off(sig));
        let lowmask = mask_of(w) << lo;
        let merged = (cur & ~lowmask) | ((val & mask_of(w)) << lo);
        push_nba(sig, merged, lowmask);
    }
}

// Runs one block for this lane. Returns ST_OK, or a fault status.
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
        guard = guard + 1u;
        if (guard > 1048576u) {
            fault_pc = p;
            return ST_DIVERGED;
        }
        let ip = (start + p) * 6u;
        let op = insns[ip];
        let f0 = insns[ip + 1u];
        let f1 = insns[ip + 2u];
        let f2 = insns[ip + 3u];
        let f3 = insns[ip + 4u];
        let f4 = insns[ip + 5u];
        var np = p + 1u;
        switch op {
            case OP_HALT: {
                return ST_OK;
            }
            case OP_CONST: {
                rset(f0, f1);
            }
            case OP_LOADSIG: {
                rset(f0, sget(sig_off(f1)));
            }
            case OP_SIGBIT: {
                rset(f0, (sget(sig_off(f1)) >> f2) & 1u);
            }
            case OP_SIGRANGE: {
                rset(f0, (sget(sig_off(f1)) >> f2) & f3);
            }
            case OP_BIT: {
                rset(f0, (rget(f1) >> f2) & 1u);
            }
            case OP_RANGE: {
                rset(f0, (rget(f1) >> f2) & f3);
            }
            case OP_XOR: {
                rset(f0, rget(f1) ^ rget(f2));
            }
            case OP_AND: {
                rset(f0, rget(f1) & rget(f2));
            }
            case OP_OR: {
                rset(f0, rget(f1) | rget(f2));
            }
            case OP_NOT: {
                rset(f0, (~rget(f1)) & f2);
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
                rset(f0, (rget(f1) + rget(f2)) & f3);
            }
            case OP_SUB: {
                rset(f0, (rget(f1) - rget(f2)) & f3);
            }
            case OP_MUL: {
                rset(f0, (rget(f1) * rget(f2)) & f3);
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
            case OP_NEGATE: {
                rset(f0, (0u - rget(f1)) & f2);
            }
            case OP_MASK: {
                rset(f0, rget(f0) & f1);
            }
            case OP_SHL: {
                rset(f0, shl_masked(rget(f1), rget(f2), f3, f4));
            }
            case OP_SHR: {
                rset(f0, shr_masked(rget(f1), rget(f2), f3));
            }
            case OP_ASHR: {
                rset(f0, ashr(rget(f1), rget(f2), f3));
            }
            case OP_EQ: {
                rset(f0, select(0u, 1u, rget(f1) == rget(f2)));
            }
            case OP_NEQ: {
                rset(f0, select(0u, 1u, rget(f1) != rget(f2)));
            }
            case OP_LT: {
                rset(f0, select(0u, 1u, rget(f1) < rget(f2)));
            }
            case OP_LEQ: {
                rset(f0, select(0u, 1u, rget(f1) <= rget(f2)));
            }
            case OP_GT: {
                rset(f0, select(0u, 1u, rget(f1) > rget(f2)));
            }
            case OP_GEQ: {
                rset(f0, select(0u, 1u, rget(f1) >= rget(f2)));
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
            }
            case OP_SEL: {
                var v = rget(f3);
                if (rget(f1) != 0u) {
                    v = rget(f2);
                }
                rset(f0, v & f4);
            }
            case OP_LOGNOT: {
                rset(f0, select(1u, 0u, rget(f1) != 0u));
            }
            case OP_LOGAND: {
                let x = select(0u, 1u, rget(f1) != 0u);
                let y = select(0u, 1u, rget(f2) != 0u);
                rset(f0, x & y);
            }
            case OP_LOGOR: {
                let x = select(0u, 1u, rget(f1) != 0u);
                let y = select(0u, 1u, rget(f2) != 0u);
                rset(f0, x | y);
            }
            case OP_REDOR: {
                rset(f0, select(0u, 1u, rget(f1) != 0u));
            }
            case OP_REDAND: {
                rset(f0, select(0u, 1u, rget(f1) == f2));
            }
            case OP_REDXOR: {
                rset(f0, parity(rget(f1), 0xFFFFFFFFu));
            }
            case OP_CONCAT2: {
                let hi = rget(f1) & (select(0xFFFFFFFFu, (1u << f2) - 1u, f2 < 32u));
                let lo = rget(f3) & (select(0xFFFFFFFFu, (1u << f4) - 1u, f4 < 32u));
                rset(f0, (hi << f4) | lo);
            }
            case OP_STORE: {
                store_sig(f0, rget(f1), f2);
            }
            case OP_STORENBA: {
                push_nba(f0, rget(f1) & f3, f3);
            }
            case OP_CONSTNBA: {
                push_nba(f0, f1, mask_of(f2));
            }
            case OP_RANGESTORE: {
                let cur = sget(sig_off(f0));
                let w = f1 - f2 + 1u;
                let wm = mask_of(w);
                let field = (rget(f3) & wm) << f2;
                let lowmask = wm << f2;
                store_sig(f0, (cur & ~lowmask) | field, 0xFFFFFFFFu);
            }
            case OP_RANGESTORENBA: {
                let w = f1 - f2 + 1u;
                let wm = mask_of(w);
                let field = (rget(f3) & wm) << f2;
                let lowmask = wm << f2;
                let slot = find_nba(f0);
                var base = sget(sig_off(f0));
                if (slot != 0xFFFFFFFFu) {
                    let ew = entry_words();
                    let sbase = slot * ew;
                    base = nget(sbase + 1u);
                    nset(sbase + 1u, (base & ~lowmask) | field);
                    nset(nba_mask_base(sbase), nget(nba_mask_base(sbase)) | lowmask);
                } else {
                    push_nba(f0, (base & ~lowmask) | field, lowmask);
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
                }
            }
            case OP_WCONST: {
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    let v = select(0u, const_pool[f1 + word], word < f2);
                    wset(f0, word, v);
                }
            }
            case OP_WXOR: {
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    wset(f0, word, wget(f1, word) ^ wget(f2, word));
                }
            }
            case OP_WAND: {
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    wset(f0, word, wget(f1, word) & wget(f2, word));
                }
            }
            case OP_WOR: {
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    wset(f0, word, wget(f1, word) | wget(f2, word));
                }
            }
            case OP_WNOT: {
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    wset(f0, word, ~wget(f1, word));
                }
                wmask_top(f0, f2);
            }
            case OP_WSEL: {
                var a = f2;
                if (rget(f1) == 0u) {
                    a = f3;
                }
                wcopy(f0, a);
            }
            case OP_WCONCATPART: {
                if (f4 == 1u) {
                    if (f3 != 0u) {
                        wcopy(f0, f1);
                    } else {
                        wset(f0, 0u, rget(f1));
                        for (var word: u32 = 1u; word < P.reg_words; word = word + 1u) {
                            wset(f0, word, 0u);
                        }
                    }
                } else {
                    wshl_wide(f0, f2);
                    if (f3 != 0u) {
                        for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                            wset(f0, word, wget(f0, word) | wget(f1, word));
                        }
                    } else {
                        wset(f0, 0u, wget(f0, 0u) | rget(f1));
                    }
                }
            }
            case OP_WMASK: {
                wmask_top(f0, f2);
            }
            case OP_WSIGRANGE: {
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    let live = f3 - word * 32u;
                    var v = 0u;
                    if (live > 0u) {
                        let chunk = wget_s(f1, f2 + word * 32u);
                        v = chunk & mask_of(min(live, 32u));
                    }
                    wset(f0, word, v);
                }
            }
            case OP_WREPL: {
                let part = rget(f1) & mask_of(f2);
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    wset(f0, word, 0u);
                }
                for (var copy: u32 = 0u; copy < f3; copy = copy + 1u) {
                    wput_w(f0, copy * f2, part, f2);
                }
            }
            case OP_WSTORE: {
                let off = sig_off(f0);
                let sw = sig_w(f0);
                for (var word: u32 = 0u; word < sw; word = word + 1u) {
                    let idx = off + word;
                    let v = wget(f1, word);
                    if (sget(idx) != v) {
                        sset(idx, v);
                        changed = 1u;
                    }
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
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    if (wget(f1, word) != 0u) {
                        any = 1u;
                    }
                }
                rset(f0, any);
            }
            case OP_WREDAND: {
                var all: u32 = 1u;
                for (var word: u32 = 0u; word < P.reg_words; word = word + 1u) {
                    if (wget(f1, word) != top_mask(f2, word)) {
                        all = 0u;
                    }
                }
                rset(f0, all);
            }
            case OP_WRANGEFROMW: {
                rset(f0, wget_w(f1, f2) & f3);
            }
            case OP_WBITFROMW: {
                rset(f0, (wget(f1, f2 / 32u) >> (f2 % 32u)) & 1u);
            }
            case OP_WRANGE: {
                wcopy(f0, f1);
                wshr_wide(f0, f2);
                wmask_top(f0, f3);
            }
            case OP_WASHR: {
                let w = f3;
                let n = rget(f2);
                let sign = (wget_w(f1, w - 1u) & 1u) != 0u;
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
                wmask_top(f0, w);
            }
            case OP_WFROMN: {
                wset(f0, 0u, rget(f0));
                for (var word: u32 = 1u; word < P.reg_words; word = word + 1u) {
                    wset(f0, word, 0u);
                }
            }
            case OP_NFROMW: {
                rset(f0, wget(f0, 0u) & f1);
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
                let v = (sget(sig_off(f0)) >> f1) & 1u;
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
                let idx = rget(f2);
                if (idx >= f3) {
                    fault_pc = p;
                    return ST_FAULT;
                }
                rset(f0, (rget(f1) >> idx) & 1u);
            }
            case OP_RANGESELW: {
                var lo: i32;
                if (f4 != 0u) {
                    lo = i32(rget(f2)) - i32(f3) + 1i;
                } else {
                    lo = i32(rget(f2));
                }
                if (lo < 0i) {
                    lo = 0i;
                }
                rset(f0, select(0u, (rget(f1) >> u32(lo)) & mask_of(f3), lo < 32i));
            }
            case OP_SIGRANGEDYN: {
                let lo = rget(f2);
                if (f3 > f4 || lo > f4 - f3) {
                    fault_pc = p;
                    return ST_FAULT;
                }
                rset(f0, wget_s(f1, lo) & mask_of(f3));
            }
            case OP_BITSTOREDYN: {
                let idx = rget(f1);
                if (idx < f3) {
                    let b = rget(f2) & 1u;
                    wput_s(f0, idx, b, 1u);
                    changed = 1u;
                }
            }
            case OP_RANGESTOREDYN: {
                let lo = rget(f1);
                if (f3 > f4 || lo > f4 - f3) {
                    fault_pc = p;
                    return ST_FAULT;
                }
                let v = rget(f2) & mask_of(f3);
                wput_s(f0, lo, v, f3);
                changed = 1u;
            }
            case OP_RANGESTORENBADYN: {
                let lo = rget(f1);
                if (f3 > f4 || lo > f4 - f3) {
                    fault_pc = p;
                    return ST_FAULT;
                }
                let v = rget(f2) & mask_of(f3);
                dyn_range_store_nba(f0, lo, v, f3);
            }
            case OP_ELEMLOAD: {
                let eid = elem_eid(f0, rget(f1));
                if (eid == 0xFFFFFFFFu) {
                    fault_pc = p;
                    return ST_FAULT;
                }
                rset(f2, sget(sig_off(eid)));
            }
            case OP_ELEMSTORE: {
                let eid = elem_eid(f0, rget(f1));
                if (eid != 0xFFFFFFFFu) {
                    store_sig(eid, rget(f2), elem_mask(f0));
                }
            }
            case OP_ELEMSTORENBA: {
                let eid = elem_eid(f0, rget(f1));
                if (eid != 0xFFFFFFFFu) {
                    let mask = elem_mask(f0);
                    push_nba(eid, rget(f2) & mask, mask);
                }
            }
            case OP_ELEMSTORENBAFROMSIG: {
                let eid = elem_eid(f0, rget(f1));
                if (eid != 0xFFFFFFFFu) {
                    let mask = elem_mask(f0);
                    push_nba(eid, sget(sig_off(f2)) & mask, mask);
                }
            }
            case OP_NBAFROMELEM: {
                let idx = sget(sig_off(f2));
                let eid = elem_eid(f0, idx);
                if (eid == 0xFFFFFFFFu) {
                    fault_pc = p;
                    return ST_FAULT;
                }
                let mask = mask_of(f3);
                push_nba(f1, sget(sig_off(eid)) & mask, mask);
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
        p = np;
    }
    return ST_OK;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    lane = gid.x;
    if (lane >= P.n_lanes) {
        return;
    }
    let li0 = lane * 3u;
    if (lane_info[li0] != ST_OK) {
        return;
    }
    changed = 0u;
    nba_len = 0u;
    overflow = 0u;
    fault_pc = 0u;

    for (var r: u32 = 0u; r < P.n_regs; r = r + 1u) {
        rset(r, 0u);
    }

    var status: u32 = lane_info[li0];
    var fault: u32 = lane_info[li0 + 1u];
    var cycles: u32 = lane_info[li0 + 2u];
    var fault_cycle: u32 = cycles;

    for (var c: u32 = 0u; c < P.n_cycles; c = c + 1u) {
        fault_cycle = cycles + c;
        nba_len = 0u;

        for (var k: u32 = 0u; k < P.n_clocked; k = k + 1u) {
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

        var settled = 0u;
        for (var it: u32 = 0u; it < P.max_settle; it = it + 1u) {
            changed = 0u;
            for (var k: u32 = P.n_clocked; k < P.n_blocks; k = k + 1u) {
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
            if (changed == 0u) {
                settled = 1u;
                break;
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
    }
    if (status == ST_OK) {
        cycles = cycles + P.n_cycles;
    }

    lane_info[li0] = status;
    lane_info[li0 + 1u] = fault;
    lane_info[li0 + 2u] = cycles;
}
