//! Device-backend tests: admission, kernel/`refcpu` equivalence, and the
//! differential check against the CPU simulator.
//!
//! Nothing here is a performance claim; `tests/gpu_perf.rs` carries the
//! measurements and `docs/wgpu-backend-test-report.md` the analysis.

#![cfg(feature = "gpu")]

use std::collections::HashMap;
use std::fmt::Write;

use xezim::compiler::gpu::{Design, driver, ir, refcpu};

/// Shared device: created on first use, reused by every test in the process.
fn device() -> driver::AdapterInfo {
    driver::adapter_info().expect("a GPU adapter is required for these tests")
}

/// Run one lane of `design` for `cycles` cycles starting from `init`.
fn run_one(design: &Design, init: &[u32], cycles: u32) -> (Vec<u32>, driver::LaneOutcome) {
    run_one_with(design, init, cycles, driver::Placement::Private)
}

fn run_one_with(
    design: &Design,
    init: &[u32],
    cycles: u32,
    placement: driver::Placement,
) -> (Vec<u32>, driver::LaneOutcome) {
    let (batch, _info) = design
        .run_batch_with(&[init.to_vec()], 1, cycles, cycles.max(1), placement)
        .expect("gpu batch");
    (batch.lane_signals(0).to_vec(), batch.lanes[0])
}

/// A name → value view of a lane image.
fn by_name(design: &Design, values: &[u32]) -> HashMap<String, u32> {
    design
        .names
        .iter()
        .enumerate()
        .filter(|(_, n)| !n.is_empty())
        .map(|(i, n)| (n.clone(), values[i]))
        .collect()
}

/// Read `design`'s signals out of a CPU simulator instance, by name.
fn cpu_by_name(sim: &xezim::compiler::Simulator, design: &Design) -> HashMap<String, u32> {
    let mut out = HashMap::new();
    for name in design.names.iter().filter(|n| !n.is_empty()) {
        if let Some(v) = sim.get_signal_value(name)
            && let Some(bits) = v.to_u64()
        {
            out.insert(name.clone(), bits as u32);
        }
    }
    out
}

/// The differential harness: same source, same start state, `cycles` posedges.
///
/// The GPU lane starts from the CPU model's time-zero image, so the two runs
/// differ only in *who* executes the cycle loop.
fn diff_against_cpu(
    src: &str,
    cycles: u32,
) -> (HashMap<String, u32>, HashMap<String, u32>, Design) {
    diff_against_cpu_with(src, cycles, driver::Placement::Private)
}

fn diff_against_cpu_with(
    src: &str,
    cycles: u32,
    placement: driver::Placement,
) -> (HashMap<String, u32>, HashMap<String, u32>, Design) {
    let sim0 = xezim::simulate(src, 0).expect("elaboration");
    let design = sim0.gpu_design();
    assert!(
        design.rejected.is_empty(),
        "design was refused, not run:\n{}",
        design.capability_report()
    );
    let start = cpu_by_name(&sim0, &design);
    let init: Vec<u32> = design
        .names
        .iter()
        .map(|n| start.get(n).copied().unwrap_or(0))
        .collect();
    let (gpu_vals, outcome) = run_one_with(&design, &init, cycles, placement);
    assert!(outcome.is_ok(), "lane faulted: {}", outcome.describe());
    assert_eq!(outcome.cycles, cycles, "lane stopped early");

    let sim1 = xezim::simulate(src, max_time(cycles)).expect("cpu simulation");
    let cpu = cpu_by_name(&sim1, &design);
    let gpu = by_name(&design, &gpu_vals);

    // The clock is driven by the testbench on the CPU side and implied by the
    // cycle counter on the device side; everything else must agree.
    let mut a = HashMap::new();
    let mut b = HashMap::new();
    for (name, g) in gpu {
        if name == "clk" {
            continue;
        }
        if let Some(c) = cpu.get(&name) {
            a.insert(name.clone(), g);
            b.insert(name.clone(), *c);
        }
    }
    (a, b, design)
}

fn assert_agree(gpu: &HashMap<String, u32>, cpu: &HashMap<String, u32>) {
    assert!(!gpu.is_empty(), "no comparable signals");
    let mut diffs: Vec<String> = gpu
        .iter()
        .filter(|(name, g)| cpu[*name] != **g)
        .map(|(name, g)| format!("{name}: gpu={g:#x} cpu={:#x}", cpu[name]))
        .collect();
    diffs.sort();
    assert!(diffs.is_empty(), "gpu/CPU disagreement: {diffs:#?}");
}

fn mask_of(w: u32) -> u32 {
    if w >= 32 { u32::MAX } else { (1u32 << w) - 1 }
}

// ---------------------------------------------------------------------------
// Admission
// ---------------------------------------------------------------------------

#[test]
fn probe_design_extraction() {
    let src = r#"
module top;
  reg clk = 0;
  reg [7:0] a = 0;
  wire [7:0] b;
  reg [7:0] y;
  reg [7:0] q;
  wire [7:0] w = a + b;

  always @(posedge clk) begin
    a <= a + 1;
    q <= w;
  end

  always @* begin
    y = a ^ b;
  end

  assign b = a + 8'd3;

  initial begin
    #1 clk = 1;
    #1 clk = 0;
  end
endmodule
"#;
    let sim = xezim::simulate(src, 10).expect("elaboration");
    let design = sim.gpu_design();
    println!("{}", design.capability_report());
    assert_eq!(design.program.clocked_blocks().count(), 1);
    assert!(design.rejected.is_empty());
}

#[test]
fn rejects_a_signal_wider_than_the_domain() {
    let src = r#"
module top;
  reg clk = 0;
  reg [63:0] wide = 0;
  reg [63:0] out = 0;
  always @(posedge clk) begin
    wide <= wide + 1;
    out <= wide;
  end
endmodule
"#;
    let sim = xezim::simulate(src, 1).expect("elaboration");
    let design = sim.gpu_design();
    assert!(
        !design.rejected.is_empty(),
        "a 64-bit design must not be admitted:\n{}",
        design.capability_report()
    );
}

#[test]
fn rejects_two_clock_domains() {
    let src = r#"
module top;
  reg clk_a = 0;
  reg clk_b = 0;
  reg [7:0] x = 0;
  reg [7:0] y = 0;
  always @(posedge clk_a) x <= x + 1;
  always @(posedge clk_b) y <= y + 1;
endmodule
"#;
    let sim = xezim::simulate(src, 1).expect("elaboration");
    let design = sim.gpu_design();
    assert!(
        design
            .rejected
            .iter()
            .any(|(what, _)| what.contains("clock domain")),
        "two clocks must be refused:\n{}",
        design.capability_report()
    );
}

#[test]
fn rejects_four_state_reads() {
    // `x` is never driven: the two-state pass cannot prove it X-free.
    let src = r#"
module top;
  reg clk = 0;
  wire [7:0] x;
  reg [7:0] y = 0;
  always @(posedge clk) y <= x;
endmodule
"#;
    let sim = xezim::simulate(src, 1).expect("elaboration");
    let design = sim.gpu_design();
    assert!(
        !design.rejected.is_empty(),
        "an undriven read must be refused:\n{}",
        design.capability_report()
    );
}

// ---------------------------------------------------------------------------
// Kernel vs reference implementation
// ---------------------------------------------------------------------------

/// Straight-line programs over the whole opcode set, checked against
/// `refcpu`. Deterministic so a failure is replayable.
#[test]
fn kernel_matches_reference_on_random_programs() {
    let info = device();
    println!("adapter: {info:?}");

    let mut seed = 0x5DEE_CE66_1234_5678u64;
    let next = |seed: &mut u64| {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    };
    for case in 0..48 {
        let n_regs = 8u32;
        let n_sigs = 4usize;
        let widths = [8u32, 16, 32, 5];
        let mut insns = Vec::new();
        for _ in 0..24 {
            let r = |n: u64| (n % n_regs as u64) as u32;
            let op = next(&mut seed) % 26;
            let a = next(&mut seed);
            let b = next(&mut seed);
            let c = next(&mut seed);
            let insn = match op {
                0 => ir::Insn::new(ir::Op::Const, [r(a), c as u32, 0, 0, 0]),
                1 => ir::Insn::new(ir::Op::LoadSig, [r(a), (c % 4) as u32, 0, 0, 0]),
                2 => ir::Insn::new(ir::Op::Xor, [r(a), r(b), r(c), 0, 0]),
                3 => ir::Insn::new(ir::Op::And, [r(a), r(b), r(c), 0, 0]),
                4 => ir::Insn::new(ir::Op::Or, [r(a), r(b), r(c), 0, 0]),
                5 => ir::Insn::new(ir::Op::Not, [r(a), r(b), (c % 0x1_0000) as u32, 0, 0]),
                6 => ir::Insn::new(ir::Op::Add, [r(a), r(b), r(c), u32::MAX, 0]),
                7 => ir::Insn::new(ir::Op::Sub, [r(a), r(b), r(c), u32::MAX, 0]),
                8 => ir::Insn::new(ir::Op::Mul, [r(a), r(b), r(c), u32::MAX, 0]),
                9 => ir::Insn::new(ir::Op::Negate, [r(a), r(b), u32::MAX, 0, 0]),
                10 => {
                    let w = 1 + (c % 31) as u32;
                    ir::Insn::new(ir::Op::Shl, [r(a), r(b), r(c), w, mask_of(w)])
                }
                11 => {
                    let w = 1 + (c % 32) as u32;
                    ir::Insn::new(ir::Op::Shr, [r(a), r(b), r(c), w, 0])
                }
                12 => {
                    let w = 1 + (c % 32) as u32;
                    ir::Insn::new(ir::Op::AShr, [r(a), r(b), r(c), w, 0])
                }
                13 => ir::Insn::new(ir::Op::Eq, [r(a), r(b), r(c), 0, 0]),
                14 => ir::Insn::new(ir::Op::Lt, [r(a), r(b), r(c), 0, 0]),
                15 => ir::Insn::new(ir::Op::Geq, [r(a), r(b), r(c), 0, 0]),
                16 => {
                    let kind = (c % 4) as u32;
                    let sa = (c % 32) as u32;
                    let sb = (b % 32) as u32;
                    ir::Insn::new(ir::Op::CmpS, [r(a), r(b), r(c), kind, sa | (sb << 8)])
                }
                17 => ir::Insn::new(ir::Op::Sel, [r(a), r(b), r(c), r(a + 1), u32::MAX]),
                18 => ir::Insn::new(ir::Op::LogNot, [r(a), r(b), 0, 0, 0]),
                19 => ir::Insn::new(ir::Op::RedXor, [r(a), r(b), 0, 0, 0]),
                20 => ir::Insn::new(ir::Op::RedAnd, [r(a), r(b), mask_of((c % 32) as u32), 0, 0]),
                21 => {
                    let wa = (a % 16) as u32;
                    let wb = (b % 16) as u32;
                    ir::Insn::new(ir::Op::Concat2, [r(a), r(b), wa, r(c), wb])
                }
                22 => ir::Insn::new(ir::Op::Mask, [r(a), mask_of((c % 32) as u32), 0, 0, 0]),
                23 => ir::Insn::new(ir::Op::Range, [r(a), r(b), (c % 24) as u32, 0xFF, 0]),
                24 => ir::Insn::new(ir::Op::Store, [(c % 4) as u32, r(a), u32::MAX, 0, 0]),
                _ => ir::Insn::new(
                    ir::Op::SigRange,
                    [r(a), (b % 4) as u32, (c % 20) as u32, 0xFF, 0],
                ),
            };
            insns.push(insn);
        }
        insns.push(ir::Insn::new(ir::Op::Halt, [0; 5]));
        let len = insns.len() as u32;
        let mut program = ir::Program {
            insns,
            blocks: vec![ir::Block {
                start: 0,
                len,
                kind: ir::BlockKind::Comb,
                clock_sig: u32::MAX,
                edge: 0,
            }],
            num_regs: n_regs,
            signals: (0..n_sigs)
                .map(|i| ir::Signal::new(widths[i], false))
                .collect(),
            nba_cap: 1,
            max_settle: ir::MAX_SETTLE,
            reg_words: 0,
            sig_stride: 0,
            const_words: Vec::new(),
            jump_words: Vec::new(),
            elem_words: Vec::new(),
        };
        program.finalize();
        let init: Vec<u32> = (0..n_sigs)
            .map(|i| (0x1234_5678u32 >> (i * 3)) ^ 0x9E37)
            .collect();
        let design = Design {
            program: program.clone(),
            names: vec![],
            rejected: vec![],
            notes: vec![],
        };
        let (gpu_vals, outcome) = run_one(&design, &init, 3);
        let reference = refcpu::run_lane(&program, &init, 3);
        assert_eq!(
            outcome.status,
            reference.outcome.unwrap().status,
            "status differs on generated program #{case}"
        );
        assert_eq!(
            gpu_vals, reference.signals,
            "signal image differs on generated program #{case}"
        );
    }
}

// ---------------------------------------------------------------------------
// Wide (65..=1024-bit) two-state bank: reference vs both kernels
// ---------------------------------------------------------------------------

#[test]
fn fault_status_and_cycles_persist_across_chunks() {
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [0, 1, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [1, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Div, [2, 0, 1, u32::MAX, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 5]),
    ];
    let mut program = ir::Program {
        insns,
        blocks: vec![ir::Block {
            start: 0,
            len: 4,
            kind: ir::BlockKind::Comb,
            clock_sig: u32::MAX,
            edge: 0,
        }],
        num_regs: 3,
        signals: vec![ir::Signal::new(32, false)],
        nba_cap: 1,
        max_settle: ir::MAX_SETTLE,
        reg_words: 0,
        sig_stride: 0,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        elem_words: Vec::new(),
    };
    program.finalize();
    let init = vec![0u32];
    let reference = refcpu::run_lane(&program, &init, 4);
    let reference = reference.outcome.expect("reference lane must report its fault");

    for placement in [
        driver::Placement::Private,
        driver::Placement::Memory,
    ] {
        let (batch, _info) = driver::run_batch_with(
            &program,
            &[init.clone()],
            1,
            4,
            1,
            placement,
        )
        .expect("chunked fault batch");
        let outcome = batch.lanes[0];
        assert_eq!(
            outcome.status, reference.status,
            "status differs on {placement:?}"
        );
        assert_eq!(
            outcome.fault_pc, reference.fault_pc,
            "fault PC differs on {placement:?}"
        );
        assert_eq!(
            outcome.cycles, reference.cycles,
            "fault cycle differs on {placement:?}"
        );
    }
}

/// Build a deterministic wide feature program for `width` bits: loads two wide
/// signals, exercises the admitted wide bitwise/concat-free bank ops, a whole
/// wide store, a wide NBA snapshot, reductions and narrow<->wide bank moves.
fn wide_feature_program(width: u32) -> (ir::Program, Vec<u32>) {
    let rw = ir::words_for(width);
    let mut insns: Vec<ir::Insn> = Vec::new();
    // Narrow seed register for the replication op.
    insns.push(ir::Insn::new(ir::Op::Const, [0, 0xA5, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WLoadSig, [0, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WLoadSig, [1, 1, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WConst, [2, 0, rw, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WXor, [3, 0, 2, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WAnd, [4, 0, 1, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WOr, [5, 4, 3, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WNot, [0, 5, width, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WCopy, [1, 3, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WSigRange, [2, 0, 0, width, 0]));
    insns.push(ir::Insn::new(ir::Op::WRepl, [5, 0, 1, width, 0]));
    insns.push(ir::Insn::new(ir::Op::WStore, [2, 5, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WStoreNba, [3, 1, 0, width, 0]));
    insns.push(ir::Insn::new(ir::Op::WRedOr, [0, 3, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WRedAnd, [1, 4, width, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WRangeFromW, [2, 3, 0, u32::MAX, 0]));
    insns.push(ir::Insn::new(ir::Op::WBitFromW, [3, 3, width - 1, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WFromN, [4, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::NFromW, [4, u32::MAX, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WRangeStore, [2, 0, 2, width, 0]));
    // Wide concat chain: wide part, narrow part, wide part, then store to sig 3.
    let cw0 = width / 3;
    let cw1: u32 = 8;
    let cw2 = width - cw0 - cw1;
    insns.push(ir::Insn::new(ir::Op::WConcatPart, [5, 0, cw0, 1, 1]));
    insns.push(ir::Insn::new(ir::Op::WConcatPart, [5, 1, cw1, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WConcatPart, [5, 3, cw2, 1, 0]));
    insns.push(ir::Insn::new(ir::Op::WCopy, [4, 5, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WMask, [5, 0, width, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WSel, [4, 1, 3, 5, 0]));
    insns.push(ir::Insn::new(ir::Op::WRangeStoreNba, [3, 0, 5, width, 0]));
    insns.push(ir::Insn::new(ir::Op::WStore, [3, 5, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::Halt, [0; 5]));

    let signals = vec![
        ir::Signal::new(width, false),
        ir::Signal::new(width, false),
        ir::Signal::new(width, false),
        ir::Signal::new(width, false),
    ];
    let const_words: Vec<u32> = (0..rw)
        .map(|i| 0x9E37_79B9u32.wrapping_mul(i + 1) ^ 0x1234_5678)
        .collect();
    let mut program = ir::Program {
        insns,
        blocks: vec![ir::Block {
            start: 0,
            len: signals.len() as u32, // replaced below; len set after push
            kind: ir::BlockKind::Comb,
            clock_sig: u32::MAX,
            edge: 0,
        }],
        num_regs: 6,
        signals,
        nba_cap: 2,
        max_settle: ir::MAX_SETTLE,
        reg_words: rw,
        sig_stride: 0,
        const_words,
        jump_words: Vec::new(),
        elem_words: Vec::new(),
    };
    program.blocks[0].len = program.insns.len() as u32;
    program.finalize();

    // Deterministic lane image: a per-signal, per-word hash so every wide word
    // of every signal carries a non-trivial pattern.
    let mut init = vec![0u32; program.sig_stride as usize];
    for sig in 0..program.signals.len() {
        let meta = &program.signals[sig];
        for word in 0..meta.words {
            let h = ((sig as u64) * 1_000_003 + (word as u64) * 7919).wrapping_mul(0x2545_F491_4F6C_DD1D);
            init[(meta.offset + word) as usize] = h as u32;
        }
    }
    (program, init)
}

/// Run a direct device program on both placements and against the `refcpu`
/// oracle; assert status and full signal image agree everywhere.
fn assert_wide_program_matches(program: &ir::Program, init: &[u32], label: &str) {
    let reference = refcpu::run_lane(program, init, 2);

    for placement in [
        driver::Placement::Private,
        driver::Placement::Memory,
    ] {
        let (batch, _info) = driver::run_batch_with(
            program,
            &[init.to_vec()],
            1,
            2,
            2,
            placement,
        )
        .expect("gpu wide batch");
        let gpu = batch.lane_signals(0).to_vec();
        let outcome = batch.lanes[0];
        assert_eq!(
            outcome.status, reference.outcome.unwrap().status,
            "{label}: placement {placement:?} status differs"
        );
        assert_eq!(
            gpu, reference.signals,
            "{label}: placement {placement:?} signal image differs"
        );
    }
}

#[test]
fn wide_signals_match_kernel_across_widths() {
    let info = device();
    println!("adapter: {info:?}");
    for &width in &[65u32, 128, 256, 512, 1024] {
        let (program, init) = wide_feature_program(width);
        assert_wide_program_matches(&program, &init, &format!("width {width}"));
    }
}

#[test]
fn wide_random_programs_match_reference_on_both_kernels() {
    device();
    let mut seed = 0xA53C_711E_B004_D00Du64;
    let next = |seed: &mut u64| {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    };
    for &width in &[128u32, 256] {
        let rw = ir::words_for(width);
        for case in 0..12 {
            let mut insns: Vec<ir::Insn> = Vec::new();
            insns.push(ir::Insn::new(ir::Op::Const, [0, 0xA5, 0, 0, 0]));
            // Narrow amount register for the wide arithmetic shift; the range
            // crosses `width` so both the sign-fill and saturated cases run.
            let amt = (next(&mut seed) % (width as u64 + 8)) as u32;
            insns.push(ir::Insn::new(ir::Op::Const, [1, amt, 0, 0, 0]));
            let n_insns = 18u32;
            let mut nba = 0u32;
            for _ in 0..n_insns {
                let r = |n: u64| (n % 6) as u32;
                let op = next(&mut seed) % 19;
                let a = next(&mut seed);
                let b = next(&mut seed);
                let c = next(&mut seed);
                let insn = match op {
                    0 => ir::Insn::new(ir::Op::WLoadSig, [r(a), (c % 2) as u32, 0, 0, 0]),
                    1 => ir::Insn::new(ir::Op::WConst, [r(a), 0, rw, 0, 0]),
                    2 => ir::Insn::new(ir::Op::WXor, [r(a), r(b), r(c), 0, 0]),
                    3 => ir::Insn::new(ir::Op::WAnd, [r(a), r(b), r(c), 0, 0]),
                    4 => ir::Insn::new(ir::Op::WOr, [r(a), r(b), r(c), 0, 0]),
                    5 => ir::Insn::new(ir::Op::WNot, [r(a), r(b), width, 0, 0]),
                    6 => ir::Insn::new(ir::Op::WCopy, [r(a), r(b), 0, 0, 0]),
                    7 => ir::Insn::new(ir::Op::WRepl, [r(a), 0, 1, width, 0]),
                    8 => ir::Insn::new(ir::Op::WSigRange, [r(a), (b % 2) as u32, 0, width, 0]),
                    9 => ir::Insn::new(ir::Op::WStore, [2, r(a), 0, 0, 0]),
                    10 => {
                        nba += 1;
                        ir::Insn::new(ir::Op::WStoreNba, [2, r(a), 0, width, 0])
                    }
                    11 => ir::Insn::new(ir::Op::WRedOr, [r(a), r(b), 0, 0, 0]),
                    12 => ir::Insn::new(ir::Op::WRedAnd, [r(a), r(b), width, 0, 0]),
                    13 => ir::Insn::new(ir::Op::WRangeFromW, [r(a), r(b), 0, u32::MAX, 0]),
                    14 => ir::Insn::new(ir::Op::WRange, [r(a), r(b), (b % width as u64) as u32, width, 0]),
                    15 => ir::Insn::new(ir::Op::WAShr, [r(a), r(b), 1, width, 0]),
                    16 => {
                        let lo = (b % width as u64) as u32;
                        let hi = (lo + 1 + (c % 32) as u32).min(width - 1);
                        ir::Insn::new(ir::Op::RangeFillW, [(c % 2) as u32, hi, lo, (c & 1) as u32, 0])
                    }
                    17 => {
                        nba += 1;
                        let lo = (b % width as u64) as u32;
                        let hi = (lo + 1 + (c % 32) as u32).min(width - 1);
                        ir::Insn::new(ir::Op::RangeFillNbaW, [(c % 2) as u32, hi, lo, (c & 1) as u32, 0])
                    }
                    _ => ir::Insn::new(ir::Op::WBitFromW, [r(a), r(b), (c % width as u64) as u32, 0, 0]),
                };
                insns.push(insn);
            }
            // Guarantee the output signal is written at least once.
            insns.push(ir::Insn::new(ir::Op::WLoadSig, [5, 0, 0, 0, 0]));
            insns.push(ir::Insn::new(ir::Op::WStore, [2, 5, 0, 0, 0]));
            insns.push(ir::Insn::new(ir::Op::Halt, [0; 5]));

            let signals = vec![
                ir::Signal::new(width, false),
                ir::Signal::new(width, false),
                ir::Signal::new(width, false),
            ];
            let const_words: Vec<u32> = (0..rw).map(|i| i.wrapping_mul(0x85EBCA6B)).collect();
            let mut program = ir::Program {
                insns,
                blocks: vec![ir::Block {
                    start: 0,
                    len: 0,
                    kind: ir::BlockKind::Comb,
                    clock_sig: u32::MAX,
                    edge: 0,
                }],
                num_regs: 6,
                signals,
                nba_cap: nba.max(1),
                max_settle: ir::MAX_SETTLE,
                reg_words: rw,
                sig_stride: 0,
                const_words,
                jump_words: Vec::new(),
            elem_words: Vec::new(),
            };
            program.blocks[0].len = program.insns.len() as u32;
            program.finalize();

            let mut init = vec![0u32; program.sig_stride as usize];
            for sig in 0..program.signals.len() {
                let meta = &program.signals[sig];
                for word in 0..meta.words {
                    let h = ((sig as u64) * 31 + (word as u64))
                        .wrapping_mul(0x100000001B3)
                        ^ seed;
                    init[(meta.offset + word) as usize] = h as u32;
                }
            }
            assert_wide_program_matches(
                &program,
                &init,
                &format!("width {width} random program #{case}"),
            );
        }
    }
}

/// Direct wide fill programs: constant 0/1 fill over a signal window, blocking
/// and NBA, checked against `refcpu` on both kernels.
#[test]
fn wide_range_fill_matches_reference_on_both_kernels() {
    device();
    let width = 128u32;
    let rw = ir::words_for(width);

    let make = |insns: Vec<ir::Insn>, nba: u32| {
        let signals = vec![
            ir::Signal::new(width, false),
            ir::Signal::new(width, false),
        ];
        let mut program = ir::Program {
            insns,
            blocks: vec![ir::Block {
                start: 0,
                len: 0,
                kind: ir::BlockKind::Comb,
                clock_sig: u32::MAX,
                edge: 0,
            }],
            num_regs: 2,
            signals,
            nba_cap: nba.max(1),
            max_settle: ir::MAX_SETTLE,
            reg_words: rw,
            sig_stride: 0,
            const_words: Vec::new(),
            jump_words: Vec::new(),
            elem_words: Vec::new(),
        };
        program.blocks[0].len = program.insns.len() as u32;
        program.finalize();
        program
    };

    // Blocking fills: bit=1 over [20, 90] on signal 0; zero fill of signal 1.
    let insns = vec![
        ir::Insn::new(ir::Op::RangeFillW, [0, 90, 20, 1, 0]),
        ir::Insn::new(ir::Op::RangeFillW, [1, 127, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 5]),
    ];
    let program = make(insns, 0);
    let init = direct_init(&program, 0x5A5A);
    assert_direct_matches(&program, &init, "blocking wide range fill");

    // NBA fills: two entries merged onto signal 0, one onto signal 1.
    let insns = vec![
        ir::Insn::new(ir::Op::RangeFillNbaW, [0, 127, 100, 1, 0]),
        ir::Insn::new(ir::Op::RangeFillNbaW, [0, 60, 40, 0, 0]),
        ir::Insn::new(ir::Op::RangeFillNbaW, [1, 70, 8, 1, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 5]),
    ];
    let program = make(insns, 3);
    let init = direct_init(&program, 0xA55A);
    assert_direct_matches(&program, &init, "NBA wide range fill");
}

// ---------------------------------------------------------------------------
// Differential against the CPU simulator
// ---------------------------------------------------------------------------

fn max_time(cycles: u32) -> u64 {
    cycles as u64 * 2 + 2
}

/// Wrap `body` in a module with a clock and a testbench that yields exactly
/// `cycles` posedges.
/// Moving lane state from private memory into the per-lane slices of the
/// storage buffers is a performance experiment, not a semantic change: the two
/// kernels must agree bit for bit on the same initial image, and the
/// device-memory kernel must agree with the CPU reference that the
/// private-memory kernel was already checked against.
#[test]
fn state_placement_does_not_change_results() {
    // Three shapes that stress the state planes differently: combinational
    // settle plus a clocked accumulator, NBA ordering with a blocking read of
    // the old value, and a conditional FSM writing a concatenation.
    let bodies = [
        r#"
  reg [15:0] a = 16'd1;
  wire [15:0] b = a + 16'd3;
  wire [15:0] c = (b * 16'd2) - 16'd1;
  reg [7:0] y = 0;
  reg [31:0] acc = 0;
  always @* begin
    y = c[7:0] ^ c[15:8];
  end
  always @(posedge clk) begin
    a <= b;
    acc <= acc + {24'd0, y};
  end
"#,
        r#"
  reg [7:0] x = 0;
  reg [7:0] y = 0;
  always @(posedge clk) begin
    x <= 8'h11;
    x <= x + 8'h01;
    y = x;
  end
"#,
        r#"
  reg [3:0] st = 4'd0;
  reg signed [7:0] s = -8'sd3;
  reg [15:0] w = 16'd0;
  always @(posedge clk) begin
    if (st == 4'd5) begin
      st <= 4'd0;
    end else begin
      st <= st + 4'd1;
    end
    if (s < 8'sd0) begin
      s <= s + 8'sd1;
    end
    w <= {st, s[3:0], 8'hA5};
  end
"#,
    ];
    for (case, body) in bodies.iter().enumerate() {
        let cycles = 24u32;
        let src = with_clock(body, cycles);
        let sim0 = xezim::simulate(&src, 0).expect("elaboration");
        let design = sim0.gpu_design();
        assert!(
            design.rejected.is_empty(),
            "case {case} was refused, not run:\n{}",
            design.capability_report()
        );
        let start = cpu_by_name(&sim0, &design);
        let init: Vec<u32> = design
            .names
            .iter()
            .map(|n| start.get(n).copied().unwrap_or(0))
            .collect();

        let (private_vals, private_out) =
            run_one_with(&design, &init, cycles, driver::Placement::Private);
        let (mem_vals, mem_out) = run_one_with(&design, &init, cycles, driver::Placement::Memory);

        assert_eq!(
            (private_out.status, private_out.cycles),
            (mem_out.status, mem_out.cycles),
            "case {case}: lane outcomes differ: {} vs {}",
            private_out.describe(),
            mem_out.describe()
        );
        assert_eq!(
            private_vals, mem_vals,
            "case {case}: final images differ between the two placements"
        );

        // The private kernel is the reviewed baseline; check the device-memory
        // one against the CPU directly rather than only against its sibling.
        let (gpu, cpu, _design) = diff_against_cpu_with(&src, cycles, driver::Placement::Memory);
        assert_agree(&gpu, &cpu);
    }
}

fn with_clock(body: &str, cycles: u32) -> String {
    format!(
        r#"
module top;
  reg clk;
{body}
  initial begin
    clk = 0;
    repeat ({cycles}) begin
      #1 clk = 1;
      #1 clk = 0;
    end
    #1 $finish;
  end
endmodule
"#
    )
}

#[test]
fn counter_matches_the_cpu_simulator() {
    let body = r#"
  reg [31:0] cnt = 0;
  reg [7:0] sat = 0;
  reg [3:0] nib = 0;
  always @(posedge clk) begin
    cnt <= cnt + 32'd1;
    nib <= nib + 4'd1;
    if (nib == 4'd15) sat <= 8'd0; else sat <= sat + 8'd1;
  end
"#;
    let src = with_clock(body, 40);
    let (gpu, cpu, _design) = diff_against_cpu(&src, 40);
    assert_agree(&gpu, &cpu);
    assert_eq!(gpu["cnt"], 40, "counter must advance once per cycle");
    assert_eq!(gpu["nib"], 8, "4-bit counter wraps");
}

#[test]
fn comb_chain_and_assign_settle_like_the_cpu() {
    let body = r#"
  reg [15:0] a = 16'd1;
  wire [15:0] b = a + 16'd3;
  wire [15:0] c = (b * 16'd2) - 16'd1;
  wire [7:0] lo = c[7:0];
  wire [7:0] hi = c[15:8];
  reg [7:0] y = 0;
  reg [31:0] acc = 0;
  always @* begin
    y = lo ^ hi;
  end
  always @(posedge clk) begin
    a <= b;
    acc <= acc + {24'd0, y};
  end
"#;
    let src = with_clock(body, 20);
    let (gpu, cpu, _design) = diff_against_cpu(&src, 20);
    assert_agree(&gpu, &cpu);
}

#[test]
fn nba_last_write_wins_and_blocking_order() {
    let body = r#"
  reg [7:0] x = 0;
  reg [7:0] y = 0;
  reg [7:0] z = 0;
  always @(posedge clk) begin
    x <= 8'h11;
    x <= 8'h22;
    y = x;
    x <= y + 8'h01;
    z <= y;
  end
"#;
    let src = with_clock(body, 8);
    let (gpu, cpu, _design) = diff_against_cpu(&src, 8);
    assert_agree(&gpu, &cpu);
}

#[test]
fn nba_slice_does_not_overwrite_same_cycle_blocking_bits() {
    let body = r#"
  reg [7:0] x = 0;
  always @(posedge clk) begin
    x[3:0] <= 8'h5;
    x = 8'hF0;
  end
"#;
    let src = with_clock(body, 4);
    let (gpu, cpu, _design) = diff_against_cpu(&src, 4);
    assert_agree(&gpu, &cpu);
    assert_eq!(gpu["x"], 0xF5, "blocking upper nibble must survive the slice NBA");
}

#[test]
fn memory_kernel_runs_program_exceeding_private_nba_queue() {
    let n = 80u32;
    let mut body = String::new();
    for i in 0..n {
        writeln!(body, "  reg [7:0] q{i} = 0;").unwrap();
    }
    body.push_str("  always @(posedge clk) begin\n");
    for i in 0..n {
        writeln!(body, "    q{i} <= q{i} + 8'd1;").unwrap();
    }
    body.push_str("  end\n");

    let cycles = 8u32;
    let src = with_clock(&body, cycles);
    let sim0 = xezim::simulate(&src, 0).expect("elaboration");
    let design = sim0.gpu_design();
    assert!(
        design.rejected.is_empty(),
        "design was refused, not run:\n{}",
        design.capability_report()
    );
    assert!(design.program.nba_cap > ir::NBA_CAP);

    let start = cpu_by_name(&sim0, &design);
    let init: Vec<u32> = design
        .names
        .iter()
        .map(|name| start.get(name).copied().unwrap_or(0))
        .collect();

    let private = driver::run_batch_with(
        &design.program,
        &[init.clone()],
        1,
        cycles,
        cycles,
        driver::Placement::Private,
    );
    match private {
        Err(e) => assert!(e.to_string().contains("NBA")),
        Ok(_) => panic!("explicit private placement must report its queue limit"),
    }

    let auto = design.run_batch(&[init.clone()], 1, cycles, cycles);
    assert!(auto.is_ok(), "the default entry must place a large queue in device memory");

    let (gpu, cpu, _design) = diff_against_cpu_with(&src, cycles, driver::Placement::Memory);
    assert_agree(&gpu, &cpu);
}

#[test]
fn memory_kernel_runs_program_exceeding_private_signal_image() {
    let n = 513u32;
    let mut body = String::new();
    for i in 0..n {
        writeln!(body, "  reg [7:0] q{i} = 0;").unwrap();
    }
    body.push_str("  always @(posedge clk) begin\n");
    for i in 0..n {
        writeln!(body, "    q{i} <= q{i} + 8'd1;").unwrap();
    }
    body.push_str("  end\n");

    let cycles = 4u32;
    let src = with_clock(&body, cycles);
    let sim0 = xezim::simulate(&src, 0).expect("elaboration");
    let design = sim0.gpu_design();
    assert!(
        design.rejected.is_empty(),
        "design was refused, not run:\n{}",
        design.capability_report()
    );
    assert!(design.program.signals.len() as u32 > ir::MAX_SIGS);
    assert!(design.program.nba_cap > ir::NBA_CAP);

    let start = cpu_by_name(&sim0, &design);
    let init: Vec<u32> = design
        .names
        .iter()
        .map(|name| start.get(name).copied().unwrap_or(0))
        .collect();

    let private = driver::run_batch_with(
        &design.program,
        &[init.clone()],
        1,
        cycles,
        cycles,
        driver::Placement::Private,
    );
    match private {
        Err(e) => assert!(e.to_string().contains("signals")),
        Ok(_) => panic!("explicit private placement must report its signal limit"),
    }

    let auto = design.run_batch(&[init.clone()], 1, cycles, cycles);
    assert!(auto.is_ok(), "the default entry must place a large signal image in device memory");

    let (gpu, cpu, _design) = diff_against_cpu_with(&src, cycles, driver::Placement::Memory);
    assert_agree(&gpu, &cpu);
}

#[test]
fn signed_shift_and_compare_match() {
    let body = r#"
  reg signed [15:0] s = -16'sd1000;
  reg [15:0] u = 16'd60000;
  reg signed [7:0] q = -8'sd3;
  reg [15:0] ashr = 0;
  reg lt = 0;
  reg [15:0] shl = 0;
  reg [15:0] shr = 0;
  reg [3:0] amt = 4'd1;
  always @(posedge clk) begin
    s <= s - 16'sd7;
    u <= u - 16'd1;
    q <= q + 8'sd1;
    ashr <= s >>> amt;
    shl  <= u << amt;
    shr  <= u >> amt;
    lt   <= (s < q) ? 1'b1 : 1'b0;
  end
"#;
    let src = with_clock(body, 16);
    let (gpu, cpu, _design) = diff_against_cpu(&src, 16);
    assert_agree(&gpu, &cpu);
}

#[test]
fn concat_replicate_and_slices_match() {
    let body = r#"
  reg [7:0] a = 8'hA5;
  reg [3:0] b = 4'h3;
  reg [15:0] packed_cat = 0;
  reg [7:0] repl = 0;
  reg [11:0] mix = 0;
  reg [3:0] sel = 0;
  always @(posedge clk) begin
    a <= a + 8'h01;
    b <= b - 4'd1;
    packed_cat <= {a, b};
    repl <= {4{a[1:0]}};
    mix <= {a[3:0], b, b[1:0], 2'b01};
    sel <= a[5:2];
  end
"#;
    let src = with_clock(body, 16);
    let (gpu, cpu, _design) = diff_against_cpu(&src, 16);
    assert_agree(&gpu, &cpu);
}

#[test]
fn nested_if_else_state_machine_matches() {
    let body = r#"
  localparam [1:0] IDLE = 2'd0, RUN = 2'd1, DONE = 2'd2;
  reg [1:0] state = IDLE;
  reg [7:0] count = 0;
  reg [7:0] limit = 8'd5;
  reg [15:0] total = 0;
  always @(posedge clk) begin
    if (state == IDLE) begin
      count <= 8'd1;
      total <= 16'd0;
      state <= RUN;
    end else if (state == RUN) begin
      total <= total + {8'd0, count};
      if (count == limit) state <= DONE;
      else count <= count + 8'd1;
    end else begin
      state <= DONE;
    end
  end
"#;
    let src = with_clock(body, 24);
    let (gpu, cpu, _design) = diff_against_cpu(&src, 24);
    assert_agree(&gpu, &cpu);
    assert_eq!(gpu["total"], 15, "1+2+3+4+5");
}

// ---------------------------------------------------------------------------
// A synthesizable processor as the realistic workload
// ---------------------------------------------------------------------------

/// `MiniRISC`: a two-state, single-clock, synthesizable 32-bit processor.
///
/// The instruction set is small on purpose (`LDI`, `ADD`, `SUB`, `AND`, `SLT`,
/// `SHL`, `ADDI`, `BNE`, `HALT`) but the structure is the real thing: a
/// two-state fetch/execute FSM, a decode unit, a register file read through a
/// mux tree instead of an array index, and two ALU results committed by
/// nonblocking assignment. Arrays are avoided so the design stays inside the
/// admitted subset; the program comes from a decode mux for the same reason.
const MINIRISC: &str = include_str!("fixtures/minirisc.sv");

#[test]
fn synthesizable_processor_matches_the_cpu_simulator() {
    let src = with_clock(MINIRISC, 80);
    let (gpu, cpu, design) = diff_against_cpu(&src, 80);
    println!("{}", design.capability_report());
    assert_agree(&gpu, &cpu);
    assert_eq!(gpu["cycles"], 80, "one cycle per state advance");
    assert!(gpu["pc"] > 0, "pc never advanced: the CPU did not execute");
}

// ---------------------------------------------------------------------------
// Existing suites
// ---------------------------------------------------------------------------

/// Lower every existing `.sv` fixture and report what is admitted.
///
/// This is the corpus guard: extraction runs over the fixtures the repository
/// already has, so a new unsupported shape shows up as a rejection reason
/// rather than a crash, and an admission regression shows up as a shrinking
/// count.
#[test]
fn corpus_admission_scan() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut files = Vec::new();
    collect_sv(&root, &mut files);
    files.sort();
    assert!(
        files.len() > 50,
        "expected the test corpus, found {}",
        files.len()
    );

    let mut elaborated = 0usize;
    let mut admitted_full = 0usize;
    let mut admitted_partial = 0usize;
    let mut reasons: HashMap<String, usize> = HashMap::new();
    let mut blocks_admitted = 0usize;
    let mut blocks_rejected = 0usize;

    for path in files.iter().take(400) {
        let Ok(src) = std::fs::read_to_string(path) else {
            continue;
        };
        let Ok(sim) = xezim::simulate(&src, 1) else {
            continue;
        };
        elaborated += 1;
        let design = sim.gpu_design();
        blocks_admitted += design.program.blocks.len();
        blocks_rejected += design.rejected.len();
        if design.rejected.is_empty() {
            if !design.program.blocks.is_empty() {
                admitted_full += 1;
            }
        } else {
            admitted_partial += 1;
            for (_, why) in &design.rejected {
                *reasons.entry(why.clone()).or_default() += 1;
            }
        }
    }
    println!(
        "corpus: {} files ({} scanned), {} elaborated, {} fully admitted, {} with rejections",
        files.len(),
        files.len().min(400),
        elaborated,
        admitted_full,
        admitted_partial
    );
    println!(
        "corpus blocks: {} admitted of {} ({} rejected, {:.1}% admitted)",
        blocks_admitted,
        blocks_admitted + blocks_rejected,
        blocks_rejected,
        100.0 * blocks_admitted as f64 / (blocks_admitted + blocks_rejected).max(1) as f64
    );
    let mut top: Vec<_> = reasons.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1));
    for (why, n) in top.iter().take(12) {
        println!("  {n:4}  {why}");
    }
    assert!(elaborated > 20, "corpus scan did not elaborate anything");
    assert!(admitted_full > 0, "no fixture was admissible at all");
}

fn collect_sv(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_sv(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("sv") {
            out.push(path);
        }
    }
}

// ---------------------------------------------------------------------------
// Oracle sensitivity: a wrong candidate has to be rejected
//
// Every test above proves the device agrees with the interpreter. None of them
// proves the comparison could ever *disagree*: a differential that is vacuous
// (compares nothing, or compares two copies of the same value) passes all of
// them. These mutants are deliberately broken programs run through the real
// kernel; each one must be caught by the same comparison, otherwise that
// mechanism's test has no discriminating power.
// ---------------------------------------------------------------------------

/// Run `src` with `mutate` applied to the extracted program, and return the
/// device image, the interpreter image and the lane outcome. Unlike
/// `diff_against_cpu` a faulting lane is a valid result here.
fn run_mutant(
    src: &str,
    cycles: u32,
    mutate: impl Fn(&mut ir::Program),
) -> (
    HashMap<String, u32>,
    HashMap<String, u32>,
    driver::LaneOutcome,
) {
    let sim0 = xezim::simulate(src, 0).expect("elaboration");
    let mut design = sim0.gpu_design();
    assert!(
        design.rejected.is_empty(),
        "mutant workload was refused, not run:\n{}",
        design.capability_report()
    );
    let clean: Vec<u32> = design
        .names
        .iter()
        .map(|n| cpu_by_name(&sim0, &design).get(n).copied().unwrap_or(0))
        .collect();
    mutate(&mut design.program);
    let (gpu_vals, outcome) = run_one(&design, &clean, cycles);

    let sim1 = xezim::simulate(src, max_time(cycles)).expect("cpu simulation");
    let cpu = cpu_by_name(&sim1, &design);
    let mut gpu = by_name(&design, &gpu_vals);
    gpu.remove("clk");

    let mut a = HashMap::new();
    let mut b = HashMap::new();
    for (name, g) in gpu {
        if let Some(c) = cpu.get(&name) {
            a.insert(name.clone(), g);
            b.insert(name.clone(), *c);
        }
    }
    (a, b, outcome)
}

/// `Ok(why it was caught)` when the mutant faults or any observable signal
/// disagrees with the interpreter.
fn mutant_verdict(
    src: &str,
    cycles: u32,
    mutate: impl Fn(&mut ir::Program),
) -> Result<String, String> {
    let (gpu, cpu, outcome) = run_mutant(src, cycles, mutate);
    if !outcome.is_ok() {
        return Ok(format!("lane faulted: {}", outcome.describe()));
    }
    let mut diff: Vec<&str> = Vec::new();
    for (name, g) in &gpu {
        if cpu.get(name).is_some_and(|c| c != g) {
            diff.push(name.as_str());
        }
    }
    if diff.is_empty() {
        Err(format!("survived with {} compared signals", gpu.len()))
    } else {
        diff.sort_unstable();
        Ok(format!(
            "{} signals disagree: {}",
            diff.len(),
            diff.join(", ")
        ))
    }
}

#[test]
fn algebra_mutant_is_caught() {
    // `+` lowered as `-`: a counter that counts down instead of up. This is the
    // opcode the arithmetic tests depend on, so if it survived those tests
    // cannot see a wrong adder.
    let src = with_clock(
        r#"
  reg [7:0] c = 0;
  always @(posedge clk) c <= c + 8'h01;
"#,
        32,
    );
    let verdict = mutant_verdict(&src, 32, |p| {
        for i in &mut p.insns {
            if i.op == ir::Op::Add.code() {
                i.op = ir::Op::Sub.code();
            }
        }
    });
    assert!(verdict.is_ok(), "add→sub mutant survived: {:?}", verdict);
    println!("mutant add→sub: {}", verdict.unwrap());
}

#[test]
fn nba_mutant_is_caught() {
    // A nonblocking store executed as a blocking one: `y = x` must observe the
    // pre-edge `x`, not the value this edge just queued. If this survived, the
    // NBA-ordering test above would not be testing NBA semantics at all.
    let src = with_clock(
        r#"
  reg [7:0] x = 0;
  reg [7:0] y = 0;
  always @(posedge clk) begin
    x <= 8'h11;
    y = x;
    x <= y + 8'h01;
  end
"#,
        8,
    );
    let verdict = mutant_verdict(&src, 8, |p| {
        for i in &mut p.insns {
            if i.op == ir::Op::StoreNba.code() {
                i.op = ir::Op::Store.code();
            }
        }
    });
    assert!(
        verdict.is_ok(),
        "NBA→blocking mutant survived: {:?}",
        verdict
    );
    println!("mutant NBA→blocking: {}", verdict.unwrap());
}

#[test]
fn settle_mutant_is_caught() {
    // The settle phase removed entirely: combinational outputs never follow
    // their inputs, which the lane must report as a fault rather than as a
    // stale-but-plausible image.
    let src = with_clock(
        r#"
  reg [7:0] a = 0;
  wire [7:0] b = a + 8'h01;
  wire [7:0] c = b ^ 8'h5a;
  always @(posedge clk) a <= a + 8'h03;
"#,
        8,
    );
    let verdict = mutant_verdict(&src, 8, |p| p.max_settle = 0);
    assert!(verdict.is_ok(), "no-settle mutant survived: {:?}", verdict);
    println!("mutant no-settle: {}", verdict.unwrap());
}

// ---------------------------------------------------------------------------
// Case jump tables and runtime dynamic select / dynamic store
// ---------------------------------------------------------------------------

/// Assemble a one-block narrow direct-IR program for the differential harness.
fn direct_program(
    signals: Vec<ir::Signal>,
    num_regs: u32,
    insns: Vec<ir::Insn>,
    jump_words: Vec<u32>,
) -> ir::Program {
    let len = insns.len() as u32;
    let mut program = ir::Program {
        insns,
        blocks: vec![ir::Block {
            start: 0,
            len,
            kind: ir::BlockKind::Comb,
            clock_sig: u32::MAX,
            edge: 0,
        }],
        num_regs,
        signals,
        nba_cap: 4,
        max_settle: ir::MAX_SETTLE,
        reg_words: 0,
        sig_stride: 0,
        const_words: Vec::new(),
        jump_words,
        elem_words: Vec::new(),
    };
    program.finalize();
    program
}

/// Deterministic lane image: one hash word per signal word.
fn direct_init(program: &ir::Program, seed: u32) -> Vec<u32> {
    let mut init = vec![0u32; program.sig_stride as usize];
    for sig in 0..program.signals.len() {
        let meta = &program.signals[sig];
        for word in 0..meta.words {
            let h = seed
                .wrapping_mul(0x9E37_79B9u32.wrapping_add((sig as u32) * 31 + word))
                ^ 0x1234_5678;
            init[(meta.offset + word) as usize] = h;
        }
    }
    init
}

/// Run `program` against `refcpu` and both placements; status and the full
/// signal image must agree everywhere.
fn assert_direct_matches(program: &ir::Program, init: &[u32], label: &str) {
    let reference = refcpu::run_lane(program, init, 2);
    for placement in [
        driver::Placement::Private,
        driver::Placement::Memory,
    ] {
        let (batch, _info) = driver::run_batch_with(
            program,
            &[init.to_vec()],
            1,
            2,
            2,
            placement,
        )
        .expect("gpu direct batch");
        let gpu = batch.lane_signals(0).to_vec();
        let outcome = batch.lanes[0];
        assert_eq!(
            outcome.status,
            reference.outcome.unwrap().status,
            "{label}: placement {placement:?} status differs"
        );
        assert_eq!(
            gpu, reference.signals,
            "{label}: placement {placement:?} signal image differs"
        );
    }
}

#[test]
fn case_jmp_table_matches_reference_on_both_kernels() {
    device();
    // Pool entries: pc2 (case 0), pc5 (case 1), pc8 (case 2 / default).
    let make = |idx: u32| {
        let insns = vec![
            ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0]),
            ir::Insn::new(ir::Op::CaseJmp, [0, 0, 3, 8, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x11, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0]),
            ir::Insn::new(ir::Op::Jmp, [7, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x22, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0]),
            ir::Insn::new(ir::Op::Jmp, [10, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x33, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0]),
            ir::Insn::new(ir::Op::Jmp, [11, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 5]),
        ];
        direct_program(vec![ir::Signal::new(16, false)], 2, insns, vec![2, 5, 8])
    };
    for (idx, label) in [(0u32, "case 0"), (1, "case 1"), (3, "out-of-range default")] {
        let program = make(idx);
        let init = direct_init(&program, 0xA55A);
        assert_direct_matches(&program, &init, &format!("CaseJmp {label}"));
    }
}

#[test]
fn case_mask_jmp_table_matches_reference_on_both_kernels() {
    device();
    // width 2, lo 0, mask 0xFF; pool: pc2, pc5, pc8, pc11.
    let make = |value: u32| {
        let insns = vec![
            ir::Insn::new(ir::Op::Const, [0, value, 0, 0, 0]),
            ir::Insn::new(ir::Op::CaseMaskJmp, [0, 0xFF, 0, 3, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x11, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0]),
            ir::Insn::new(ir::Op::Jmp, [8, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x22, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0]),
            ir::Insn::new(ir::Op::Jmp, [11, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x33, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0]),
            ir::Insn::new(ir::Op::Jmp, [14, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x44, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0]),
            ir::Insn::new(ir::Op::Jmp, [15, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 5]),
        ];
        direct_program(vec![ir::Signal::new(16, false)], 2, insns, vec![2, 5, 8, 11])
    };
    for (value, label) in [(0u32, "masked 0"), (3, "masked 3")] {
        let program = make(value);
        let init = direct_init(&program, 0x0F0F);
        assert_direct_matches(&program, &init, &format!("CaseMaskJmp {label}"));
    }
}

#[test]
fn dynamic_select_and_store_match_reference_on_both_kernels() {
    device();
    let signals = vec![
        ir::Signal::new(16, false),
        ir::Signal::new(16, false),
    ];

    // BitDyn: valid dynamic bit extract.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 5, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::BitDyn, [2, 1, 3, 16, 0]),
        ir::Insn::new(ir::Op::Store, [1, 2, u32::MAX, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 5]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0xA55A);
    assert_direct_matches(&program, &init, "BitDyn valid");

    // BitDyn: index >= width faults.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 16, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::BitDyn, [2, 1, 3, 16, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 5]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0xA55A);
    assert_direct_matches(&program, &init, "BitDyn out of range");

    // RangeSelW: upward +: select.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 4, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeSelW, [2, 1, 3, 4, 0]),
        ir::Insn::new(ir::Op::Store, [1, 2, u32::MAX, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 5]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0xA55A);
    assert_direct_matches(&program, &init, "RangeSelW upward");

    // RangeSelW: downward -: select.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 5, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeSelW, [2, 1, 3, 4, 1]),
        ir::Insn::new(ir::Op::Store, [1, 2, u32::MAX, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 5]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0xA55A);
    assert_direct_matches(&program, &init, "RangeSelW downward");

    // SigRangeDyn: valid dynamic signal slice.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 4, 0, 0, 0]),
        ir::Insn::new(ir::Op::SigRangeDyn, [2, 1, 3, 4, 16]),
        ir::Insn::new(ir::Op::Store, [0, 2, u32::MAX, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 5]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0x0F0F);
    assert_direct_matches(&program, &init, "SigRangeDyn valid");

    // SigRangeDyn: slice past the signal width faults.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 14, 0, 0, 0]),
        ir::Insn::new(ir::Op::SigRangeDyn, [2, 1, 3, 4, 16]),
        ir::Insn::new(ir::Op::Halt, [0; 5]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0x0F0F);
    assert_direct_matches(&program, &init, "SigRangeDyn out of range");

    // BitStoreDyn: valid dynamic bit write; out-of-range index is dropped.
    for (idx, label) in [(7u32, "BitStoreDyn valid"), (16, "BitStoreDyn dropped")] {
        let insns = vec![
            ir::Insn::new(ir::Op::Const, [3, idx, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [2, 1, 0, 0, 0]),
            ir::Insn::new(ir::Op::BitStoreDyn, [0, 3, 2, 16, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 5]),
        ];
        let program = direct_program(signals.clone(), 4, insns, Vec::new());
        let init = direct_init(&program, 0xA55A);
        assert_direct_matches(&program, &init, label);
    }

    // RangeStoreDyn: valid blocking slice store.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 4, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [2, 0xB, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeStoreDyn, [0, 3, 2, 4, 16]),
        ir::Insn::new(ir::Op::Halt, [0; 5]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0xA55A);
    assert_direct_matches(&program, &init, "RangeStoreDyn valid");

    // RangeStoreDyn: slice past the signal width faults.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 14, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [2, 0xB, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeStoreDyn, [0, 3, 2, 4, 16]),
        ir::Insn::new(ir::Op::Halt, [0; 5]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0xA55A);
    assert_direct_matches(&program, &init, "RangeStoreDyn out of range");

    // RangeStoreNbaDyn: nonblocking twin, valid and OOB.
    for (lo, label) in [(4u32, "RangeStoreNbaDyn valid"), (14, "RangeStoreNbaDyn out of range")] {
        let insns = vec![
            ir::Insn::new(ir::Op::Const, [3, lo, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [2, 0xB, 0, 0, 0]),
            ir::Insn::new(ir::Op::RangeStoreNbaDyn, [0, 3, 2, 4, 16]),
            ir::Insn::new(ir::Op::Halt, [0; 5]),
        ];
        let program = direct_program(signals.clone(), 4, insns, Vec::new());
        let init = direct_init(&program, 0xA55A);
        assert_direct_matches(&program, &init, label);
    }
}

#[test]
fn dynamic_slice_crosses_words_on_wide_signal() {
    device();
    // 64-bit signal: a slice starting at bit 30 crosses the low/high word.
    let signals = vec![ir::Signal::new(64, false)];
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 30, 0, 0, 0]),
        ir::Insn::new(ir::Op::SigRangeDyn, [2, 0, 3, 16, 64]),
        ir::Insn::new(ir::Op::Store, [0, 2, u32::MAX, 0, 0]),
        ir::Insn::new(ir::Op::Const, [3, 30, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [2, 0x5A, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeStoreDyn, [0, 3, 2, 16, 64]),
        ir::Insn::new(ir::Op::Halt, [0; 5]),
    ];
    let program = direct_program(signals, 4, insns, Vec::new());
    let init = direct_init(&program, 0x0F0F);
    assert_direct_matches(&program, &init, "wide signal dynamic slice");
}

// ---------------------------------------------------------------------------
// Dynamic array elements (signal-table arrays, ≤32-bit elements)
// ---------------------------------------------------------------------------

/// Program builder for element-op tests: a combinational block plus an element
/// descriptor pool record `[first, lo, hi, mask]`.
fn elem_program(
    signals: Vec<ir::Signal>,
    num_regs: u32,
    insns: Vec<ir::Insn>,
    elem_words: Vec<u32>,
) -> ir::Program {
    let len = insns.len() as u32;
    let mut program = ir::Program {
        insns,
        blocks: vec![ir::Block {
            start: 0,
            len,
            kind: ir::BlockKind::Comb,
            clock_sig: u32::MAX,
            edge: 0,
        }],
        num_regs,
        signals,
        nba_cap: 4,
        max_settle: ir::MAX_SETTLE,
        reg_words: 0,
        sig_stride: 0,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        elem_words,
    };
    program.finalize();
    program
}

/// Four 8-bit array cells (ids 0..3) plus one extra signal.
fn elem_signals(extra: usize) -> Vec<ir::Signal> {
    let mut v: Vec<ir::Signal> = (0..4).map(|_| ir::Signal::new(8, false)).collect();
    v.extend((0..extra).map(|_| ir::Signal::new(8, false)));
    v
}

#[test]
fn element_load_matches_reference_on_both_kernels() {
    device();
    // cells 0..3, output signal 4; descriptor: first 0, range [0, 3], mask 0xFF.
    for idx in 0u32..4 {
        let insns = vec![
            ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0]),
            ir::Insn::new(ir::Op::ElemLoad, [0, 0, 1, 8, 0]),
            ir::Insn::new(ir::Op::Store, [4, 1, u32::MAX, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 5]),
        ];
        let program = elem_program(elem_signals(1), 2, insns, vec![0, 0, 3, 0xFF]);
        let init = direct_init(&program, 0xA55A);
        assert_direct_matches(&program, &init, &format!("ElemLoad idx {idx}"));
    }
}

#[test]
fn element_store_blocking_matches_reference_on_both_kernels() {
    device();
    for idx in 0u32..4 {
        let insns = vec![
            ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0]),
            ir::Insn::new(ir::Op::ElemStore, [0, 0, 1, 8, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 5]),
        ];
        let program = elem_program(elem_signals(0), 2, insns, vec![0, 0, 3, 0xFF]);
        let init = direct_init(&program, 0x0F0F);
        assert_direct_matches(&program, &init, &format!("ElemStore idx {idx}"));
    }
}

#[test]
fn element_store_nba_matches_reference_on_both_kernels() {
    device();
    for idx in 0u32..4 {
        let insns = vec![
            ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0]),
            ir::Insn::new(ir::Op::ElemStoreNba, [0, 0, 1, 8, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 5]),
        ];
        let program = elem_program(elem_signals(0), 2, insns, vec![0, 0, 3, 0xFF]);
        let init = direct_init(&program, 0x0F0F);
        assert_direct_matches(&program, &init, &format!("ElemStoreNba idx {idx}"));
    }
}

#[test]
fn element_store_nba_from_signal_matches_reference_on_both_kernels() {
    device();
    // cells 0..3, source signal 4; NBA element snapshot sourced from signal 4.
    for idx in 0u32..4 {
        let insns = vec![
            ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0]),
            ir::Insn::new(ir::Op::ElemStoreNbaFromSig, [0, 0, 4, 2, 8]),
            ir::Insn::new(ir::Op::Halt, [0; 5]),
        ];
        let program = elem_program(elem_signals(1), 3, insns, vec![0, 0, 3, 0xFF]);
        let init = direct_init(&program, 0x5A5A);
        assert_direct_matches(&program, &init, &format!("ElemStoreNbaFromSig idx {idx}"));
    }
}

#[test]
fn nba_from_element_matches_reference_on_both_kernels() {
    device();
    // cells 0..3, index signal 4, destination signal 5.
    for idx in 0u32..4 {
        let insns = vec![
            ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [4, 0, u32::MAX, 0, 0]),
            ir::Insn::new(ir::Op::NbaFromElem, [0, 5, 4, 8, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 5]),
        ];
        let program = elem_program(elem_signals(2), 1, insns, vec![0, 0, 3, 0xFF]);
        let init = direct_init(&program, 0xA55A);
        assert_direct_matches(&program, &init, &format!("NbaFromElem idx {idx}"));
    }
}

#[test]
fn element_load_oob_faults_while_oob_store_is_dropped() {
    device();
    // Load past hi=3 faults; a store at the same index is silently dropped.
    let load = vec![
        ir::Insn::new(ir::Op::Const, [0, 4, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemLoad, [0, 0, 1, 8, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 5]),
    ];
    let program = elem_program(elem_signals(1), 2, load, vec![0, 0, 3, 0xFF]);
    let init = direct_init(&program, 0xA55A);
    assert_direct_matches(&program, &init, "ElemLoad OOB faults");

    let store = vec![
        ir::Insn::new(ir::Op::Const, [0, 4, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemStore, [0, 0, 1, 8, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 5]),
    ];
    let program = elem_program(elem_signals(0), 2, store, vec![0, 0, 3, 0xFF]);
    let init = direct_init(&program, 0x0F0F);
    assert_direct_matches(&program, &init, "ElemStore OOB dropped");
}

#[test]
fn rtl_register_file_array_matches_cpu_on_both_placements() {
    device();
    let src = r#"
module top;
  reg clk = 0;
  reg [1:0] idx = 0;
  reg [7:0] data = 0;
  reg [7:0] mem [0:3] = '{8'h00, 8'h00, 8'h00, 8'h00};
  wire [7:0] out = mem[idx];

  always @(posedge clk) begin
    mem[idx] <= data;
  end
  always #5 clk = ~clk;
endmodule
"#;
    for placement in [
        driver::Placement::Private,
        driver::Placement::Memory,
    ] {
        let (gpu, cpu, _design) = diff_against_cpu_with(src, 4, placement);
        assert_agree(&gpu, &cpu);
    }
}

/// Two distinct arrays split across a combinational load block and a clocked
/// NBA store block. Each block owns its own element descriptor; the assembly
/// step must shift the second block's pool base, otherwise the clocked store
/// would resolve to the combinational block's descriptor and write the wrong
/// array.
#[test]
fn rtl_two_arrays_pool_offset_matches_cpu_on_both_placements() {
    device();
    let src = r#"
module top;
  reg clk = 0;
  reg [1:0] idx = 0;
  reg [7:0] data = 8'h5A;
  reg [7:0] mem_a [0:3] = '{8'h11, 8'h22, 8'h33, 8'h44};
  reg [7:0] mem_b [0:3] = '{8'h00, 8'h00, 8'h00, 8'h00};
  wire [7:0] out_a = mem_a[idx];
  wire [7:0] out_b = mem_b[idx];

  always @(posedge clk) begin
    mem_b[idx] <= data;
  end
  always #5 clk = ~clk;
endmodule
"#;
    for placement in [
        driver::Placement::Private,
        driver::Placement::Memory,
    ] {
        let (gpu, cpu, _design) = diff_against_cpu_with(src, 4, placement);
        assert_agree(&gpu, &cpu);
    }
}
