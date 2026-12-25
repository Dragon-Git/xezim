// Device-side interpreter for the optional wgpu regression backend.
//
// One invocation owns one independent regression lane: its own architectural
// state, register window, NBA queue and status. Lanes never share writable
// state, so no atomics, barriers or workgroup cooperation are involved and
// results cannot depend on scheduling order.
//
// The per-cycle schedule is the synthesizable subset's contract:
//   1. every clocked block, once (all of them are in one clock domain);
//   2. commit the NBA queue in program order;
//   3. re-evaluate combinational blocks until no signal changes.
// A lane that does not settle within `max_settle` passes is a fault, never an
// accepted intermediate value.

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
    reserved0: u32,
    reserved1: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
// INSN_WORDS words per record: op, f0..f4.
@group(0) @binding(1) var<storage, read> insns: array<u32>;
// Six words per block: start, len, kind, clock_sig, edge, pad.
// Clocked blocks come first, so [0, n_clocked) is the clocked range.
@group(0) @binding(2) var<storage, read> blocks: array<u32>;
// Architectural state, lane-major: sigs[lane * n_sigs + sig]. Staged into
// private memory `S` at entry and written back at exit.
@group(0) @binding(3) var<storage, read_write> sigs: array<u32>;
// Block-local registers, lane-major.
@group(0) @binding(4) var<storage, read_write> regs: array<u32>;
// Per-lane NBA queue, two words per entry (signal, masked value).
@group(0) @binding(5) var<storage, read_write> nba: array<u32>;
// Per-lane outcome: status, fault instruction index, elapsed cycles.
@group(0) @binding(6) var<storage, read_write> lane_info: array<u32>;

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

const ST_OK: u32 = 0u;
const ST_FAULT: u32 = 1u;
const ST_SETTLE: u32 = 2u;
const ST_NBA_OVERFLOW: u32 = 3u;
const ST_DIVERGED: u32 = 4u;

// Private state bounds. The driver refuses a program that needs more, so these
// are admission limits, not silent truncation points.
const MAX_SIGS: u32 = 512u;
const MAX_REGS: u32 = 512u;
const MAX_NBA_WORDS: u32 = 128u;

// Per-invocation execution state.
//
// The architectural state, register window and NBA queue live in *private*
// memory: a lane owns them exclusively, and every dependent read would
// otherwise pay a full device-memory round trip. They are staged in from the
// storage buffers once and written back once, so the only device memory
// traffic per lane is the initial image and the final image.
var<private> S: array<u32, MAX_SIGS>;
var<private> R: array<u32, MAX_REGS>;
var<private> NBA: array<u32, MAX_NBA_WORDS>;
var<private> lane: u32;
var<private> changed: u32;
var<private> nba_len: u32;
var<private> overflow: u32;
var<private> fault_pc: u32;

// Blocking write: participates in the settle loop's change detection.
fn store_sig(sig: u32, val: u32, mask: u32) {
    let nv = val & mask;
    if (S[sig] != nv) {
        S[sig] = nv;
        changed = 1u;
    }
}

fn find_nba(sig: u32) -> u32 {
    for (var i: u32 = 0u; i < nba_len; i = i + 1u) {
        if (NBA[i * 2u] == sig) {
            return i;
        }
    }
    return 0xFFFFFFFFu;
}

fn push_nba(sig: u32, val: u32) {
    if (nba_len >= P.nba_cap) {
        overflow = 1u;
        return;
    }
    NBA[nba_len * 2u] = sig;
    NBA[nba_len * 2u + 1u] = val;
    nba_len = nba_len + 1u;
}

fn commit_nba() {
    for (var i: u32 = 0u; i < nba_len; i = i + 1u) {
        S[NBA[i * 2u]] = NBA[i * 2u + 1u];
    }
    nba_len = 0u;
}

fn mask_of(w: u32) -> u32 {
    if (w >= 32u) {
        return 0xFFFFFFFFu;
    }
    return (1u << w) - 1u;
}

// `a << b` where `b >= w` is zero: the operand's width, not the register
// width, bounds the shift (SV 11.4.10).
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

// SV `>>>` on a signed operand of width `w`: fill with the operand's own sign
// bit, not bit 31, and saturate to the operand mask.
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
    // Fill the top b bits of the w-bit field.
    let vac = w - b;
    return (shifted | ((mask_of(b)) << vac)) & m;
}

fn cmp_signed(a: u32, b: u32, sa: u32, sb: u32) -> i32 {
    // Sign-extend each operand from its declared width by shifting left, then
    // arithmetic-shifting back. WGSL has no i64 and the 32-bit domain makes
    // this exact.
    let x = bitcast<i32>(a << sa) >> sa;
    let y = bitcast<i32>(b << sb) >> sb;
    return x - y;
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
        // A straight-line block is bounded by its length; a loop back-edge
        // could spin forever on a malformed program.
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
                R[f0] = f1;
            }
            case OP_LOADSIG: {
                R[f0] = S[f1];
            }
            case OP_SIGBIT: {
                R[f0] = (S[f1] >> f2) & 1u;
            }
            case OP_SIGRANGE: {
                R[f0] = (S[f1] >> f2) & f3;
            }
            case OP_BIT: {
                R[f0] = (R[f1] >> f2) & 1u;
            }
            case OP_RANGE: {
                R[f0] = (R[f1] >> f2) & f3;
            }
            case OP_XOR: {
                R[f0] = R[f1] ^ R[f2];
            }
            case OP_AND: {
                R[f0] = R[f1] & R[f2];
            }
            case OP_OR: {
                R[f0] = R[f1] | R[f2];
            }
            case OP_NOT: {
                R[f0] = (~R[f1]) & f2;
            }
            case OP_XORC: {
                R[f0] = R[f1] ^ f2;
            }
            case OP_EQC: {
                if (R[f1] == f2) {
                    R[f0] = 1u;
                } else {
                    R[f0] = 0u;
                }
            }
            case OP_ADD: {
                R[f0] = (R[f1] + R[f2]) & f3;
            }
            case OP_SUB: {
                R[f0] = (R[f1] - R[f2]) & f3;
            }
            case OP_MUL: {
                R[f0] = (R[f1] * R[f2]) & f3;
            }
            case OP_MOD: {
                let b = R[f2];
                if (b == 0u) {
                    fault_pc = p;
                    return ST_FAULT;
                }
                R[f0] = (R[f1] % b) & f3;
            }
            case OP_DIV: {
                let b = R[f2];
                if (b == 0u) {
                    fault_pc = p;
                    return ST_FAULT;
                }
                R[f0] = (R[f1] / b) & f3;
            }
            case OP_NEGATE: {
                R[f0] = (0u - R[f1]) & f2;
            }
            case OP_MASK: {
                R[f0] = R[f0] & f1;
            }
            case OP_SHL: {
                R[f0] = shl_masked(
                    R[f1], R[f2], f3, f4,
                );
            }
            case OP_SHR: {
                R[f0] = shr_masked(R[f1], R[f2], f3);
            }
            case OP_ASHR: {
                R[f0] = ashr(R[f1], R[f2], f3);
            }
            case OP_EQ: {
                R[f0] = select(0u, 1u, R[f1] == R[f2]);
            }
            case OP_NEQ: {
                R[f0] = select(0u, 1u, R[f1] != R[f2]);
            }
            case OP_LT: {
                R[f0] = select(0u, 1u, R[f1] < R[f2]);
            }
            case OP_LEQ: {
                R[f0] = select(0u, 1u, R[f1] <= R[f2]);
            }
            case OP_GT: {
                R[f0] = select(0u, 1u, R[f1] > R[f2]);
            }
            case OP_GEQ: {
                R[f0] = select(0u, 1u, R[f1] >= R[f2]);
            }
            case OP_CMPS: {
                let sa = f4 & 0xFFu;
                let sb = (f4 >> 8u) & 0xFFu;
                let d = cmp_signed(R[f1], R[f2], sa, sb);
                var r = 0u;
                if (f3 == 0u) {
                    r = select(0u, 1u, d < 0);
                } else if (f3 == 1u) {
                    r = select(0u, 1u, d <= 0);
                } else if (f3 == 2u) {
                    r = select(0u, 1u, d > 0);
                } else {
                    r = select(0u, 1u, d >= 0);
                }
                R[f0] = r;
            }
            case OP_SEL: {
                var v = R[f3];
                if (R[f1] != 0u) {
                    v = R[f2];
                }
                R[f0] = v & f4;
            }
            case OP_LOGNOT: {
                R[f0] = select(1u, 0u, R[f1] != 0u);
            }
            case OP_LOGAND: {
                let x = select(0u, 1u, R[f1] != 0u);
                let y = select(0u, 1u, R[f2] != 0u);
                R[f0] = x & y;
            }
            case OP_LOGOR: {
                let x = select(0u, 1u, R[f1] != 0u);
                let y = select(0u, 1u, R[f2] != 0u);
                R[f0] = x | y;
            }
            case OP_REDOR: {
                R[f0] = select(0u, 1u, R[f1] != 0u);
            }
            case OP_REDAND: {
                R[f0] = select(0u, 1u, R[f1] == f2);
            }
            case OP_REDXOR: {
                R[f0] = parity(R[f1], 0xFFFFFFFFu);
            }
            case OP_CONCAT2: {
                let hi = R[f1] & (select(0xFFFFFFFFu, (1u << f2) - 1u, f2 < 32u));
                let lo = R[f3] & (select(0xFFFFFFFFu, (1u << f4) - 1u, f4 < 32u));
                R[f0] = (hi << f4) | lo;
            }
            case OP_STORE: {
                store_sig(f0, R[f1], f2);
            }
            case OP_STORENBA: {
                push_nba(f0, R[f1] & f3);
            }
            case OP_CONSTNBA: {
                push_nba(f0, f1);
            }
            case OP_RANGESTORE: {
                let cur = S[f0];
                let w = f1 - f2 + 1u;
                let wm = mask_of(w);
                let field = (R[f3] & wm) << f2;
                let lowmask = (wm << f2);
                store_sig(f0, (cur & ~lowmask) | field, 0xFFFFFFFFu);
            }
            case OP_RANGESTORENBA: {
                let w = f1 - f2 + 1u;
                let wm = mask_of(w);
                let field = (R[f3] & wm) << f2;
                let lowmask = wm << f2;
                // Seed from the pending entry when one exists, so two field
                // writes to one signal in the same cycle both survive.
                let slot = find_nba(f0);
                var base = S[f0];
                if (slot != 0xFFFFFFFFu) {
                    base = NBA[slot * 2u + 1u];
                    NBA[slot * 2u + 1u] = (base & ~lowmask) | field;
                } else {
                    push_nba(f0, (base & ~lowmask) | field);
                }
            }
            case OP_BRFALSE: {
                if (R[f0] == 0u) {
                    np = f1;
                }
            }
            case OP_BRNZ: {
                if (R[f0] != 0u) {
                    np = f1;
                }
            }
            case OP_BRSIGFALSE: {
                let v = (S[f0] >> f1) & 1u;
                if (v == 0u) {
                    np = f2;
                }
            }
            case OP_JMP: {
                np = f0;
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
    changed = 0u;
    nba_len = 0u;
    overflow = 0u;
    fault_pc = 0u;

    // Stage the lane's initial image in; from here on every read is private.
    let img = lane * P.n_sigs;
    for (var i: u32 = 0u; i < P.n_sigs; i = i + 1u) {
        S[i] = sigs[img + i];
    }
    // A block's registers are written before they are read, but a stale value
    // from a previous dispatch would make a divergent lane non-deterministic.
    for (var r: u32 = 0u; r < P.n_regs; r = r + 1u) {
        R[r] = 0u;
    }

    var status: u32 = ST_OK;
    var fault: u32 = 0xFFFFFFFFu;

    for (var c: u32 = 0u; c < P.n_cycles; c = c + 1u) {
        nba_len = 0u;

        // 1. Clocked blocks. One clock domain: the edge is implied by the
        //    cycle advance, not by a value in the signal table.
        for (var k: u32 = 0u; k < P.n_clocked; k = k + 1u) {
            let rc = run_block(k);
            if (rc != ST_OK) {
                status = rc;
                fault = fault_pc;
                break;
            }
        }
        if (status != ST_OK) {
            break;
        }

        // 2. NBA region, in program order (last write wins).
        commit_nba();

        // 3. Combinational settle.
        var settled = 0u;
        for (var it: u32 = 0u; it < P.max_settle; it = it + 1u) {
            changed = 0u;
            for (var k: u32 = P.n_clocked; k < P.n_blocks; k = k + 1u) {
                let rc = run_block(k);
                if (rc != ST_OK) {
                    status = rc;
                    fault = fault_pc;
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
            break;
        }
    }

    for (var i: u32 = 0u; i < P.n_sigs; i = i + 1u) {
        sigs[img + i] = S[i];
    }

    let li = lane * 3u;
    lane_info[li] = status;
    lane_info[li + 1u] = fault;
    lane_info[li + 2u] = P.base_cycle + P.n_cycles;
}
