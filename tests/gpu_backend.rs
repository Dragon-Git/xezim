//! Device-backend tests: admission, kernel/`refcpu` equivalence, and the
//! differential check against the CPU simulator.
//!
//! Nothing here is a performance claim; `tests/gpu_perf.rs` carries the
//! measurements and `docs/wgpu-backend-test-report.md` the analysis.

#![cfg(feature = "gpu")]

use std::collections::HashMap;
use std::fmt::Write;

use xezim::compiler::gpu::{Design, commands, driver, ir, manifest, refcpu};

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

/// A name → value view of a lane image (low word of each signal).
fn by_name(design: &Design, values: &[u32]) -> HashMap<String, u32> {
    design
        .names
        .iter()
        .enumerate()
        .filter(|(_, n)| !n.is_empty())
        .map(|(i, n)| {
            let off = design.program.signals[i].offset as usize;
            (n.clone(), values[off])
        })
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
    let mut sim0 = xezim::simulate(src, 0).expect("elaboration");
    sim0.prepare_gpu_time_zero();
    let design = sim0.gpu_design();
    assert!(
        design.rejected.is_empty(),
        "design was refused, not run:\n{}",
        design.capability_report()
    );
    let start = cpu_by_name(&sim0, &design);
    // Pack each signal's time-zero value into its image slot: multi-word
    // signals occupy `words` chunks at `signals[i].offset`, so a names-1:1
    // list would misplace every word after the first wide signal.
    let mut init = vec![0u32; design.program.sig_stride as usize];
    for (i, n) in design.names.iter().enumerate() {
        let meta = &design.program.signals[i];
        let v = start.get(n).copied().unwrap_or(0) as u64;
        for w in 0..meta.words as usize {
            let shift = 32 * w;
            init[meta.offset as usize + w] =
                if shift < 64 { (v >> shift) as u32 } else { 0 };
        }
    }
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
fn prepares_time_zero_initial_assignments_before_admission() {
    let src = r#"
module top;
  reg clk;
  reg rst_n;
  reg [7:0] data;
  reg [7:0] q;
  wire [7:0] out;

  assign out = data;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n)
      q <= 8'h00;
    else
      q <= data;
  end

  initial begin
    clk = 1'b0;
    rst_n = 1'b0;
    data = 8'hA5;
  end
endmodule
"#;
    let mut sim = xezim::simulate(src, 0).expect("elaboration");
    sim.prepare_gpu_time_zero();
    assert_eq!(
        sim.get_signal_value("data")
            .and_then(|v| v.to_u64())
            .expect("time-zero data"),
        0xA5
    );

    let design = sim.gpu_design();
    assert!(
        design.rejected.is_empty(),
        "immediate initial assignments must seed admission:\n{}",
        design.capability_report()
    );
    assert_eq!(design.program.clocked_blocks().count(), 1);
}

#[test]
fn rejects_scalar_arithmetic_wider_than_two_words() {
    let src = r#"
module top;
  reg clk = 0;
  reg [64:0] wide = 0;
  reg [64:0] out = 0;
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
        "65-bit scalar arithmetic must not be admitted:\n{}",
        design.capability_report()
    );
}

#[test]
fn admits_two_clock_domains_for_event_scheduling() {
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
        design.rejected.is_empty(),
        "two clock domains should use per-block events:\n{}",
        design.capability_report()
    );
    assert_eq!(design.program.clocked_blocks().count(), 2);
    assert!(design.program.event_mode());
    assert!(
        design
            .notes
            .iter()
            .any(|note| note.contains("clock domains detected")),
        "capability report should describe multi-domain scheduling:\n{}",
        design.capability_report()
    );
}

#[test]
fn encodes_async_active_low_reset_regardless_of_sensitivity_order() {
    for sensitivity in [
        "@(posedge clk or negedge rst_n)",
        "@(negedge rst_n or posedge clk)",
    ] {
        let src = format!(
            r#"
module top;
  reg clk = 0;
  reg rst_n = 0;
  reg [7:0] q = 0;
  always {sensitivity} begin
    if (!rst_n) q <= 8'd0;
    else q <= q + 8'd1;
  end
endmodule
"#
        );
        let sim = xezim::simulate(&src, 1).expect("elaboration");
        let design = sim.gpu_design();
        assert!(
            design.rejected.is_empty(),
            "async reset should be admitted for {sensitivity}:\n{}",
            design.capability_report()
        );
        let clk = design
            .names
            .iter()
            .position(|name| name == "clk")
            .expect("clk signal");
        let rst_n = design
            .names
            .iter()
            .position(|name| name == "rst_n")
            .expect("rst_n signal");
        let block = &design.program.blocks[0];
        assert_eq!(block.clock_sig, clk as u32, "{sensitivity} clock");
        assert_eq!(block.edge, 1, "{sensitivity} posedge clock");
        assert_eq!(
            block.event,
            (rst_n as u32 & 0xFFFF) | (2u32 << 16),
            "{sensitivity} active-low reset event"
        );
    }
}

#[test]
fn admits_four_state_undriven_read_and_runs_memory_mirror() {
    // `x` is never driven: it carries X at time zero. The narrow X-plane subset
    // admits the block on the four-state path; the Memory kernel mirrors the
    // oracle mask plane. Private still rejects four-state dispatch.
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
        design.rejected.is_empty(),
        "undriven X read must admit the narrow X-plane subset:\n{}",
        design.capability_report()
    );
    assert!(
        design.program.four_state,
        "program must be flagged four-state"
    );
    let init = vec![0u32; design.program.signals.len()];

    // The CPU oracle mirrors the undriven net onto its mask plane; the value
    // plane stays zero on the unknown bits.
    let oracle = refcpu::run_lane(&design.program, &init, 1);
    let oracle_xz = oracle
        .signals_xz
        .expect("four-state program must expose the mask plane");
    let x_idx = design
        .names
        .iter()
        .position(|n| n == "x")
        .expect("undriven signal x present");
    assert_ne!(oracle_xz[x_idx], 0, "undriven net x must carry its X mask");
    assert_eq!(oracle.signals[x_idx], 0);

    let (batch, _) = design
        .run_batch(&[init], 1, 1, 1)
        .expect("four-state Memory dispatch runs");
    let gpu_xz = batch
        .signals_xz
        .expect("mask plane read back from Memory kernel");
    assert_eq!(
        gpu_xz[x_idx], oracle_xz[x_idx],
        "kernel mask must match oracle"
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
                0 => ir::Insn::new(ir::Op::Const, [r(a), c as u32, 0, 0, 0, 0, 0]),
                1 => ir::Insn::new(ir::Op::LoadSig, [r(a), (c % 4) as u32, 0, 0, 0, 0, 0]),
                2 => ir::Insn::new(ir::Op::Xor, [r(a), r(b), r(c), 0, 0, 0, 0]),
                3 => ir::Insn::new(ir::Op::And, [r(a), r(b), r(c), 0, 0, 0, 0]),
                4 => ir::Insn::new(ir::Op::Or, [r(a), r(b), r(c), 0, 0, 0, 0]),
                5 => ir::Insn::new(ir::Op::Not, [r(a), r(b), (c % 0x1_0000) as u32, 0, 0, 0, 0]),
                6 => ir::Insn::new(ir::Op::Add, [r(a), r(b), r(c), u32::MAX, 0, 0, 0]),
                7 => ir::Insn::new(ir::Op::Sub, [r(a), r(b), r(c), u32::MAX, 0, 0, 0]),
                8 => ir::Insn::new(ir::Op::Mul, [r(a), r(b), r(c), u32::MAX, 0, 0, 0]),
                9 => ir::Insn::new(ir::Op::Negate, [r(a), r(b), u32::MAX, 0, 0, 0, 0]),
                10 => {
                    let w = 1 + (c % 31) as u32;
                    ir::Insn::new(ir::Op::Shl, [r(a), r(b), r(c), w, mask_of(w), 0, 0])
                }
                11 => {
                    let w = 1 + (c % 32) as u32;
                    ir::Insn::new(ir::Op::Shr, [r(a), r(b), r(c), w, 0, 0, 0])
                }
                12 => {
                    let w = 1 + (c % 32) as u32;
                    ir::Insn::new(ir::Op::AShr, [r(a), r(b), r(c), w, 0, 0, 0])
                }
                13 => ir::Insn::new(ir::Op::Eq, [r(a), r(b), r(c), 0, 0, 0, 0]),
                14 => ir::Insn::new(ir::Op::Lt, [r(a), r(b), r(c), 0, 0, 0, 0]),
                15 => ir::Insn::new(ir::Op::Geq, [r(a), r(b), r(c), 0, 0, 0, 0]),
                16 => {
                    let kind = (c % 4) as u32;
                    let sa = (c % 32) as u32;
                    let sb = (b % 32) as u32;
                    ir::Insn::new(ir::Op::CmpS, [r(a), r(b), r(c), kind, sa | (sb << 8), 0, 0])
                }
                17 => ir::Insn::new(ir::Op::Sel, [r(a), r(b), r(c), r(a + 1), u32::MAX, 0, 0]),
                18 => ir::Insn::new(ir::Op::LogNot, [r(a), r(b), 0, 0, 0, 0, 0]),
                19 => ir::Insn::new(ir::Op::RedXor, [r(a), r(b), 0, 0, 0, 0, 0]),
                20 => ir::Insn::new(ir::Op::RedAnd, [r(a), r(b), mask_of((c % 32) as u32), 0, 0, 0, 0]),
                21 => {
                    let wa = (a % 16) as u32;
                    let wb = (b % 16) as u32;
                    ir::Insn::new(ir::Op::Concat2, [r(a), r(b), wa, r(c), wb, 0, 0])
                }
                22 => ir::Insn::new(ir::Op::Mask, [r(a), mask_of((c % 32) as u32), 0, 0, 0, 0, 0]),
                23 => ir::Insn::new(ir::Op::Range, [r(a), r(b), (c % 24) as u32, 0xFF, 0, 0, 0]),
                24 => ir::Insn::new(ir::Op::Store, [(c % 4) as u32, r(a), u32::MAX, 0, 0, 0, 0]),
                _ => ir::Insn::new(
                    ir::Op::SigRange,
                    [r(a), (b % 4) as u32, (c % 20) as u32, 0xFF, 0, 0, 0],
                ),
            };
            insns.push(insn);
        }
        insns.push(ir::Insn::new(ir::Op::Halt, [0; 7]));
        let len = insns.len() as u32;
        let mut program = ir::Program {
            insns,
            blocks: vec![ir::Block {
                start: 0,
                len,
                kind: ir::BlockKind::Comb,
                clock_sig: u32::MAX,
                edge: 0,
                event: 0,
            }],
            num_regs: n_regs,
            signals: (0..n_sigs)
                .map(|i| ir::Signal::new(widths[i], false))
                .collect(),
            nba_cap: 1,
            nba_words: 0,
            max_settle: ir::MAX_SETTLE,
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
        ir::Insn::new(ir::Op::Const, [0, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [1, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Div, [2, 0, 1, u32::MAX, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let mut program = ir::Program {
        insns,
        blocks: vec![ir::Block {
            start: 0,
            len: 4,
            kind: ir::BlockKind::Comb,
            clock_sig: u32::MAX,
            edge: 0,
            event: 0,
        }],
        num_regs: 3,
        signals: vec![ir::Signal::new(32, false)],
        nba_cap: 1,
        nba_words: 0,
        max_settle: ir::MAX_SETTLE,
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
    let init = vec![0u32];
    let reference = refcpu::run_lane(&program, &init, 4);
    let reference = reference
        .outcome
        .expect("reference lane must report its fault");

    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let (batch, _info) = driver::run_batch_with(&program, &[init.clone()], 1, 4, 1, placement)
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

#[test]
fn multi_lane_signals_are_compared_individually_against_cpu_oracle() {
    let program = direct_program(
        vec![ir::Signal::new(8, false)],
        0,
        vec![ir::Insn::new(ir::Op::Halt, [0; 7])],
        Vec::new(),
    );
    let inits = vec![vec![0x11u32], vec![0x22u32], vec![0x33u32]];
    let references: Vec<_> = inits
        .iter()
        .map(|init| refcpu::run_lane(&program, init, 2))
        .collect();

    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let (batch, _info) =
            driver::run_batch_with(&program, &inits, inits.len() as u32, 2, 2, placement)
                .expect("multi-lane batch");

        for (lane, reference) in references.iter().enumerate() {
            let outcome = batch.lanes[lane];
            let reference_outcome = reference.outcome.unwrap();
            assert_eq!(
                outcome.status, reference_outcome.status,
                "lane {lane} status differs on {placement:?}"
            );
            if reference_outcome.status != refcpu::ST_OK {
                assert_eq!(
                    outcome.fault_pc, reference_outcome.fault_pc,
                    "lane {lane} fault PC differs on {placement:?}"
                );
                assert_eq!(
                    outcome.cycles, reference_outcome.cycles,
                    "lane {lane} cycle count differs on {placement:?}"
                );
            }
            assert_eq!(
                batch.lane_signals(lane),
                reference.signals,
                "lane {lane} signal image differs on {placement:?}"
            );
        }
    }
}

/// Build a deterministic wide feature program for `width` bits: loads two wide
/// signals, exercises the admitted wide bitwise/concat-free bank ops, a whole
/// wide store, a wide NBA snapshot, reductions and narrow<->wide bank moves.
fn wide_feature_program(width: u32) -> (ir::Program, Vec<u32>) {
    let rw = ir::words_for(width);
    let mut insns: Vec<ir::Insn> = Vec::new();
    // Narrow seed register for the replication op.
    insns.push(ir::Insn::new(ir::Op::Const, [0, 0xA5, 0, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WLoadSig, [0, 0, 0, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WLoadSig, [1, 1, 0, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WConst, [2, 0, rw, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WXor, [3, 0, 2, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WAnd, [4, 0, 1, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WOr, [5, 4, 3, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WNot, [0, 5, width, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WCopy, [1, 3, 0, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WSigRange, [2, 0, 0, width, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WRepl, [5, 0, 1, width, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WStore, [2, 5, 0, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WStoreNba, [3, 1, 0, width, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WRedOr, [0, 3, 0, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WRedAnd, [1, 4, width, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WRangeFromW, [2, 3, 0, u32::MAX, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WBitFromW, [3, 3, width - 1, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WFromN, [4, 0, 0, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::NFromW, [4, u32::MAX, 0, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WRangeStore, [2, 0, 2, width, 0, 0, 0]));
    // Wide concat chain: wide part, narrow part, wide part, then store to sig 3.
    let cw0 = width / 3;
    let cw1: u32 = 8;
    let cw2 = width - cw0 - cw1;
    insns.push(ir::Insn::new(ir::Op::WConcatPart, [5, 0, cw0, 1, 1, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WConcatPart, [5, 1, cw1, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WConcatPart, [5, 3, cw2, 1, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WCopy, [4, 5, 0, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WMask, [5, 0, width, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WSel, [4, 1, 3, 5, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WRangeStoreNba, [3, 0, 5, width, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::WStore, [3, 5, 0, 0, 0, 0, 0]));
    insns.push(ir::Insn::new(ir::Op::Halt, [0; 7]));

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
            event: 0,
        }],
        num_regs: 6,
        signals,
        nba_cap: 2,
        nba_words: 0,
        max_settle: ir::MAX_SETTLE,
        reg_words: rw,
        sig_stride: 0,
        const_words,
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
    program.blocks[0].len = program.insns.len() as u32;
    program.finalize();

    // Deterministic lane image: a per-signal, per-word hash so every wide word
    // of every signal carries a non-trivial pattern.
    let mut init = vec![0u32; program.sig_stride as usize];
    for sig in 0..program.signals.len() {
        let meta = &program.signals[sig];
        for word in 0..meta.words {
            let h = ((sig as u64) * 1_000_003 + (word as u64) * 7919)
                .wrapping_mul(0x2545_F491_4F6C_DD1D);
            init[(meta.offset + word) as usize] = h as u32;
        }
    }
    (program, init)
}

/// Run a direct device program on both placements and against the `refcpu`
/// oracle; assert status and full signal image agree everywhere.
fn assert_wide_program_matches(program: &ir::Program, init: &[u32], label: &str) {
    let reference = refcpu::run_lane(program, init, 2);

    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let (batch, _info) = driver::run_batch_with(program, &[init.to_vec()], 1, 2, 2, placement)
            .expect("gpu wide batch");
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
fn wide_signals_match_kernel_across_widths() {
    let info = device();
    println!("adapter: {info:?}");
    for &width in &[65u32, 128, 256, 512, 1024] {
        let (program, init) = wide_feature_program(width);
        assert_wide_program_matches(&program, &init, &format!("width {width}"));
    }
}

fn wide64_store_program(op: ir::Op, a: u64, b: u64) -> (ir::Program, Vec<u32>) {
    let insns = vec![
        ir::Insn::new(ir::Op::WLoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WLoadSig, [1, 1, 0, 0, 0, 0, 0]),
        match op {
            ir::Op::WSub64 => ir::Insn::new(ir::Op::WSub64, [2, 0, 1, 64, 0, 0, 0]),
            ir::Op::WNeg64 => ir::Insn::new(ir::Op::WNeg64, [2, 0, 64, 0, 0, 0, 0]),
            _ => ir::Insn::new(ir::Op::WAdd64, [2, 0, 1, 64, 0, 0, 0]),
        },
        ir::Insn::new(ir::Op::WStore, [2, 2, 64, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let mut program = direct_program(
        vec![
            ir::Signal::new(64, false),
            ir::Signal::new(64, false),
            ir::Signal::new(64, false),
        ],
        3,
        insns,
        Vec::new(),
    );
    program.reg_words = 2;
    program.finalize();
    let init = vec![a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32, 0, 0];
    (program, init)
}

#[test]
fn wide64_arithmetic_matches_oracle_on_both_kernels() {
    device();
    let cases = [
        (ir::Op::WAdd64, u64::MAX, 1u64, 0u64),
        (
            ir::Op::WAdd64,
            0x1234_5678_9abc_def0,
            0x0fed_cba9_8765_4321,
            0x2222_2222_2222_2211,
        ),
        (ir::Op::WSub64, 0u64, 1u64, u64::MAX),
        (
            ir::Op::WNeg64,
            0x0123_4567_89ab_cdef,
            0,
            0xfedc_ba98_7654_3211,
        ),
    ];
    for (op, a, b, expected) in cases {
        let (program, init) = wide64_store_program(op, a, b);
        let reference = refcpu::run_lane(&program, &init, 2);
        assert_eq!(
            reference.signals[4..6],
            [expected as u32, (expected >> 32) as u32]
        );
        assert_wide_program_matches(&program, &init, &format!("{op:?} {a:#x} {b:#x}"));
    }
}

fn wide64_compare_program(
    a_width: u32,
    a: u64,
    b_width: u32,
    b: u64,
    kind: u32,
    signed: bool,
) -> (ir::Program, Vec<u32>) {
    let flags = if signed {
        let sa = if a_width <= 32 { 0 } else { 64 - a_width };
        let sb = if b_width <= 32 { 0 } else { 64 - b_width };
        u32::from(sa) | (u32::from(sb) << 8)
    } else {
        u32::MAX
    };
    let insns = vec![
        ir::Insn::new(ir::Op::WLoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WLoadSig, [1, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WCmp64, [2, 0, 1, kind, flags, 0, 0]),
        ir::Insn::new(ir::Op::Store, [2, 2, 1, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let mut program = direct_program(
        vec![
            ir::Signal::new(a_width, signed),
            ir::Signal::new(b_width, signed),
            ir::Signal::new(1, false),
        ],
        3,
        insns,
        Vec::new(),
    );
    program.reg_words = 2;
    program.finalize();
    let mut init = vec![0u32; program.sig_stride as usize];
    let a_words = ir::words_for(a_width) as usize;
    let b_offset = ir::words_for(a_width) as usize;
    for word in 0..a_words {
        init[word] = (a >> (32 * word)) as u32;
    }
    let b_words = ir::words_for(b_width) as usize;
    for word in 0..b_words {
        init[b_offset + word] = (b >> (32 * word)) as u32;
    }
    (program, init)
}

#[test]
fn wide64_compare_and_sign_extension_match_oracle() {
    device();
    let cases = [
        // Unsigned high-word ordering.
        (64, u64::MAX, 64, 1u64, 4u32, false, 1u32),
        // Same bit pattern is negative in signed 64-bit comparison.
        (64, u64::MAX, 64, 1u64, 2u32, true, 1u32),
        // Native 33-bit negative value must sign-extend before comparison.
        (33, (1u64 << 33) - 1, 64, 1u64, 2u32, true, 1u32),
        // A positive 33-bit value is greater than a negative 33-bit value.
        (33, 1u64, 33, (1u64 << 33) - 1, 4u32, true, 1u32),
    ];
    for (aw, a, bw, b, kind, signed, expected) in cases {
        let (program, init) = wide64_compare_program(aw, a, bw, b, kind, signed);
        let reference = refcpu::run_lane(&program, &init, 2);
        assert_eq!(reference.signals[4], expected);
        assert_wide_program_matches(
            &program,
            &init,
            &format!("cmp {aw}-bit {a:#x} vs {bw}-bit {b:#x} kind {kind} signed {signed}"),
        );
    }

    let insns = vec![
        ir::Insn::new(ir::Op::Const, [0, 0x8000_0000, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WFromN, [0, 32, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WStore, [0, 0, 64, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let mut program = direct_program(vec![ir::Signal::new(64, true)], 1, insns, Vec::new());
    program.reg_words = 2;
    program.finalize();
    let init = vec![0u32, 0];
    let reference = refcpu::run_lane(&program, &init, 2);
    assert_eq!(reference.signals, [0x8000_0000, 0xffff_ffff]);
    assert_wide_program_matches(&program, &init, "narrow sign extension");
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
            insns.push(ir::Insn::new(ir::Op::Const, [0, 0xA5, 0, 0, 0, 0, 0]));
            // Narrow amount register for the wide arithmetic shift; the range
            // crosses `width` so both the sign-fill and saturated cases run.
            let amt = (next(&mut seed) % (width as u64 + 8)) as u32;
            insns.push(ir::Insn::new(ir::Op::Const, [1, amt, 0, 0, 0, 0, 0]));
            let n_insns = 18u32;
            let mut nba = 0u32;
            for _ in 0..n_insns {
                let r = |n: u64| (n % 6) as u32;
                let op = next(&mut seed) % 19;
                let a = next(&mut seed);
                let b = next(&mut seed);
                let c = next(&mut seed);
                let insn = match op {
                    0 => ir::Insn::new(ir::Op::WLoadSig, [r(a), (c % 2) as u32, 0, 0, 0, 0, 0]),
                    1 => ir::Insn::new(ir::Op::WConst, [r(a), 0, rw, 0, 0, 0, 0]),
                    2 => ir::Insn::new(ir::Op::WXor, [r(a), r(b), r(c), 0, 0, 0, 0]),
                    3 => ir::Insn::new(ir::Op::WAnd, [r(a), r(b), r(c), 0, 0, 0, 0]),
                    4 => ir::Insn::new(ir::Op::WOr, [r(a), r(b), r(c), 0, 0, 0, 0]),
                    5 => ir::Insn::new(ir::Op::WNot, [r(a), r(b), width, 0, 0, 0, 0]),
                    6 => ir::Insn::new(ir::Op::WCopy, [r(a), r(b), 0, 0, 0, 0, 0]),
                    7 => ir::Insn::new(ir::Op::WRepl, [r(a), 0, 1, width, 0, 0, 0]),
                    8 => ir::Insn::new(ir::Op::WSigRange, [r(a), (b % 2) as u32, 0, width, 0, 0, 0]),
                    9 => ir::Insn::new(ir::Op::WStore, [2, r(a), 0, 0, 0, 0, 0]),
                    10 => {
                        nba += 1;
                        ir::Insn::new(ir::Op::WStoreNba, [2, r(a), 0, width, 0, 0, 0])
                    }
                    11 => ir::Insn::new(ir::Op::WRedOr, [r(a), r(b), 0, 0, 0, 0, 0]),
                    12 => ir::Insn::new(ir::Op::WRedAnd, [r(a), r(b), width, 0, 0, 0, 0]),
                    13 => ir::Insn::new(ir::Op::WRangeFromW, [r(a), r(b), 0, u32::MAX, 0, 0, 0]),
                    14 => ir::Insn::new(
                        ir::Op::WRange,
                        [r(a), r(b), (b % width as u64) as u32, width, 0, 0, 0],
                    ),
                    15 => ir::Insn::new(ir::Op::WAShr, [r(a), r(b), 1, width, 0, 0, 0]),
                    16 => {
                        let lo = (b % width as u64) as u32;
                        let hi = (lo + 1 + (c % 32) as u32).min(width - 1);
                        ir::Insn::new(
                            ir::Op::RangeFillW,
                            [(c % 2) as u32, hi, lo, (c & 1) as u32, 0, 0, 0],
                        )
                    }
                    17 => {
                        nba += 1;
                        let lo = (b % width as u64) as u32;
                        let hi = (lo + 1 + (c % 32) as u32).min(width - 1);
                        ir::Insn::new(
                            ir::Op::RangeFillNbaW,
                            [(c % 2) as u32, hi, lo, (c & 1) as u32, 0, 0, 0],
                        )
                    }
                    _ => ir::Insn::new(
                        ir::Op::WBitFromW,
                        [r(a), r(b), (c % width as u64) as u32, 0, 0, 0, 0],
                    ),
                };
                insns.push(insn);
            }
            // Guarantee the output signal is written at least once.
            insns.push(ir::Insn::new(ir::Op::WLoadSig, [5, 0, 0, 0, 0, 0, 0]));
            insns.push(ir::Insn::new(ir::Op::WStore, [2, 5, 0, 0, 0, 0, 0]));
            insns.push(ir::Insn::new(ir::Op::Halt, [0; 7]));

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
                    event: 0,
                }],
                num_regs: 6,
                signals,
                nba_cap: nba.max(1),
                nba_words: 0,
                max_settle: ir::MAX_SETTLE,
                reg_words: rw,
                sig_stride: 0,
                const_words,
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
            program.blocks[0].len = program.insns.len() as u32;
            program.finalize();

            let mut init = vec![0u32; program.sig_stride as usize];
            for sig in 0..program.signals.len() {
                let meta = &program.signals[sig];
                for word in 0..meta.words {
                    let h = ((sig as u64) * 31 + (word as u64)).wrapping_mul(0x100000001B3) ^ seed;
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
        let signals = vec![ir::Signal::new(width, false), ir::Signal::new(width, false)];
        let mut program = ir::Program {
            insns,
            blocks: vec![ir::Block {
                start: 0,
                len: 0,
                kind: ir::BlockKind::Comb,
                clock_sig: u32::MAX,
                edge: 0,
                event: 0,
            }],
            num_regs: 2,
            signals,
            nba_cap: nba.max(1),
            nba_words: 0,
            max_settle: ir::MAX_SETTLE,
            reg_words: rw,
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
        program.blocks[0].len = program.insns.len() as u32;
        program.finalize();
        program
    };

    // Blocking fills: bit=1 over [20, 90] on signal 0; zero fill of signal 1.
    let insns = vec![
        ir::Insn::new(ir::Op::RangeFillW, [0, 90, 20, 1, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeFillW, [1, 127, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = make(insns, 0);
    let init = direct_init(&program, 0x5A5A);
    assert_direct_matches(&program, &init, "blocking wide range fill");

    // NBA fills: two entries merged onto signal 0, one onto signal 1.
    let insns = vec![
        ir::Insn::new(ir::Op::RangeFillNbaW, [0, 127, 100, 1, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeFillNbaW, [0, 60, 40, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeFillNbaW, [1, 70, 8, 1, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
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
fn unique_case_qualifier_check_is_diagnostic_only() {
    let body = r#"
  reg [1:0] sel = 2'd2;
  reg [3:0] decoded;
  always_comb begin
    unique case (sel)
      2'd0: decoded = 4'd1;
      2'd1: decoded = 4'd2;
      2'd2: decoded = 4'd4;
      default: decoded = 4'd8;
    endcase
  end
"#;
    let src = with_clock(body, 1);
    let (gpu, cpu, design) = diff_against_cpu(&src, 1);
    assert!(
        design.rejected.is_empty(),
        "qualifier-only block was refused:\n{}",
        design.capability_report()
    );
    assert_agree(&gpu, &cpu);
    assert_eq!(gpu["decoded"], 4);
}

#[test]
fn constant_if_dead_arm_is_folded_out_of_admission() {
    // Generated RTL keeps a constant generate-index guard (`if (i == 0) ...
    // else ...`). The dead arm can hold a shape the compiled path cannot
    // lower; folding the constant condition must drop it rather than refuse
    // the whole block.
    let body = r#"
  reg [31:0] cnt = 0;
  always @(posedge clk) begin
    if (32'd1 == 32'd0) begin
      $finish;
    end else begin
      cnt <= cnt + 32'd1;
    end
  end
"#;
    let src = with_clock(body, 3);
    let (gpu, cpu, design) = diff_against_cpu(&src, 3);
    assert!(
        design.rejected.is_empty(),
        "dead constant-if arm was refused:\n{}",
        design.capability_report()
    );
    assert_agree(&gpu, &cpu);
    assert_eq!(gpu["cnt"], 3);
}

#[test]
fn display_only_statement_is_diagnostic_on_gpu_path() {
    // A `$display` that cannot affect RTL state must not keep its block out
    // of the device program. The CPU simulator still executes the statement.
    let body = r#"
  reg [31:0] cnt = 0;
  always @(posedge clk) begin
    cnt <= cnt + 32'd1;
    if (cnt == 32'hFFFF_FFFF) $display("unreachable %0d", cnt);
  end
"#;
    let src = with_clock(body, 5);
    let (gpu, cpu, design) = diff_against_cpu(&src, 5);
    assert!(
        design.rejected.is_empty(),
        "display-only block was refused:\n{}",
        design.capability_report()
    );
    assert_agree(&gpu, &cpu);
    assert_eq!(gpu["cnt"], 5);
}

#[test]
fn finish_task_stops_device_run() {
    // `$finish` lowers to a device stop request: the lane's status turns
    // ST_FINISH and the batch stops that lane at the finishing cycle, before
    // NBA commit — the same abort point the four-state interpreter uses, so
    // the final `cnt` matches the CPU model bit for bit.
    let body = r#"
  reg [31:0] cnt = 0;
  always @(posedge clk) begin
    cnt <= cnt + 32'd1;
    if (cnt == 32'd3) $finish;
  end
"#;
    let src = with_clock(body, 10);
    let mut sim0 = xezim::simulate(&src, 0).expect("elaboration");
    sim0.prepare_gpu_time_zero();
    let design = sim0.gpu_design();
    assert!(
        design.rejected.is_empty(),
        "finish block should admit:\n{}",
        design.capability_report()
    );
    assert_eq!(design.program.clocked_blocks().count(), 1);
    let start = cpu_by_name(&sim0, &design);
    let init: Vec<u32> = design
        .names
        .iter()
        .map(|n| start.get(n).copied().unwrap_or(0))
        .collect();
    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let (vals, outcome) = run_one_with(&design, &init, 10, placement);
        assert!(
            outcome.is_finished(),
            "lane should stop on $finish: {}",
            outcome.describe()
        );
        assert_eq!(outcome.cycles, 3, "finish fires on the cnt==3 edge");
        let gpu = by_name(&design, &vals);
        assert_eq!(gpu["cnt"], 3, "the finishing cycle's NBA is discarded");
    }
    // The CPU interpreter stops at the same point with the same state.
    let sim1 = xezim::simulate(&src, max_time(10)).expect("cpu simulation");
    let cpu = cpu_by_name(&sim1, &design);
    assert_eq!(cpu["cnt"], 3, "CPU also stops before the NBA region");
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
    assert_eq!(
        gpu["x"], 0xF5,
        "blocking upper nibble must survive the slice NBA"
    );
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
    assert!(
        auto.is_ok(),
        "the default entry must place a large queue in device memory"
    );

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
    assert!(
        auto.is_ok(),
        "the default entry must place a large signal image in device memory"
    );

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
fn signed_div_and_remainder_private_match() {
    let body = r#"
  reg signed [15:0] a = -16'sd17;
  reg signed [15:0] b = 16'sd4;
  reg signed [15:0] c = -16'sd23;
  reg signed [15:0] d = -16'sd5;
  reg signed [15:0] q = 0;
  reg signed [15:0] r = 0;
  reg signed [15:0] q2 = 0;
  reg signed [15:0] r2 = 0;
  always @(posedge clk) begin
    q  <= a / b;
    r  <= a % b;
    q2 <= c / d;
    r2 <= c % d;
    a  <= a - 16'sd3;
    c  <= c + 16'sd5;
  end
"#;
    let src = with_clock(body, 16);
    let (gpu, cpu, _design) = diff_against_cpu(&src, 16);
    assert_agree(&gpu, &cpu);
}

#[test]
fn signed_div_minus_one_private_match() {
    let body = r#"
  reg signed [31:0] a = 32'sh80000000;
  reg signed [31:0] b = 32'shffffffff;
  reg signed [31:0] q = 0;
  reg signed [31:0] r = 0;
  always @(posedge clk) begin
    q <= a / b;
    r <= a % b;
  end
"#;
    let src = with_clock(body, 8);
    let (gpu, cpu, _design) = diff_against_cpu(&src, 8);
    assert_agree(&gpu, &cpu);
}

#[test]
fn signed_div_and_remainder_memory_match() {
    let body = r#"
  reg signed [15:0] a = -16'sd17;
  reg signed [15:0] b = 16'sd4;
  reg signed [15:0] c = -16'sd23;
  reg signed [15:0] d = -16'sd5;
  reg signed [15:0] q = 0;
  reg signed [15:0] r = 0;
  reg signed [15:0] q2 = 0;
  reg signed [15:0] r2 = 0;
  always @(posedge clk) begin
    q  <= a / b;
    r  <= a % b;
    q2 <= c / d;
    r2 <= c % d;
    a  <= a - 16'sd3;
    c  <= c + 16'sd5;
  end
"#;
    let src = with_clock(body, 16);
    let (gpu, cpu, _design) = diff_against_cpu_with(&src, 16, driver::Placement::Memory);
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
            event: 0,
        }],
        num_regs,
        signals,
        nba_cap: 4,
        nba_words: 0,
        max_settle: ir::MAX_SETTLE,
        reg_words: 0,
        sig_stride: 0,
        const_words: Vec::new(),
        jump_words,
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
    program
}

/// Assemble a one-block narrow four-state direct-IR program with a seeded
/// unknown-mask signal plane. The mask plane exists only on this path; the
/// two-state helper [`direct_program`] leaves it empty.
fn direct_four_state_program(
    signals: Vec<ir::Signal>,
    num_regs: u32,
    insns: Vec<ir::Insn>,
    sig_xz_init: Vec<u32>,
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
            event: 0,
        }],
        num_regs,
        signals,
        nba_cap: 4,
        nba_words: 0,
        max_settle: ir::MAX_SETTLE,
        reg_words: 0,
        sig_stride: 0,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        elem_words: Vec::new(),
        mem_segs: Vec::new(),
        mem_init: Vec::new(),
        mem_stride: 0,
        sig_xz_init,
        mem_xz_init: Vec::new(),
        four_state: true,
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
    program
}

/// Four-state direct-IR variant with element descriptors and a seeded packed-RAM
/// value/mask image. Used to keep narrow array element propagation under the
/// same refcpu-vs-Memory-kernel differential harness.
fn direct_four_state_packed_program(
    signals: Vec<ir::Signal>,
    num_regs: u32,
    insns: Vec<ir::Insn>,
    elem_words: Vec<u32>,
    mem_segs: Vec<ir::MemSeg>,
    mem_init: Vec<u32>,
    sig_xz_init: Vec<u32>,
    mem_xz_init: Vec<u32>,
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
            event: 0,
        }],
        num_regs,
        signals,
        nba_cap: 8,
        nba_words: 0,
        max_settle: ir::MAX_SETTLE,
        reg_words: 0,
        sig_stride: 0,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        elem_words,
        mem_segs,
        mem_init,
        mem_stride: 0,
        sig_xz_init,
        mem_xz_init,
        four_state: true,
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
    program
        .validate()
        .expect("four-state packed program metadata");
    program
}

#[test]
fn two_state_program_flag_stride_and_hash_unchanged() {
    let signals = vec![ir::Signal::new(8, false), ir::Signal::new(8, false)];
    let insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [1, 0, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let p1 = direct_program(signals.clone(), 2, insns.clone(), Vec::new());
    let p2 = direct_program(signals, 2, insns, Vec::new());

    assert!(!p1.four_state, "two-state program must stay two-state");
    assert!(p1.sig_xz_init.is_empty());
    assert!(p1.mem_xz_init.is_empty());
    assert_eq!(p1.sig_stride, p2.sig_stride);
    assert_eq!(p1.mem_stride, p2.mem_stride);
    assert_eq!(p1.insns.len(), p2.insns.len());
    assert_eq!(p1.blocks.len(), p2.blocks.len());
    // The unknown flag must not perturb the two-state baseline hash.
    assert_eq!(manifest::program_hash(&p1), manifest::program_hash(&p2));
}

#[test]
fn four_state_private_runs_without_packed_ram() {
    device();
    let signals = vec![ir::Signal::new(8, false), ir::Signal::new(8, false)];
    let insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [1, 0, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_four_state_program(signals, 2, insns, vec![0xFF, 0]);
    let init = direct_init(&program, 1);

    assert_four_state_memory_matches(&program, &init, "four-state Private without packed RAM");
}

/// Four-state direct-IR variant for the wide register bank: three equal-width
/// signals, `reg_words` populated from `width`, and a seeded signal mask plane.
/// The wide register mask plane lives device-side and is exercised through the
/// resulting signal masks by [`assert_four_state_memory_matches`].
fn direct_four_state_wide_program(
    width: u32,
    num_regs: u32,
    insns: Vec<ir::Insn>,
    sig_xz_init: Vec<u32>,
) -> ir::Program {
    let rw = ir::words_for(width);
    let len = insns.len() as u32;
    let signals = vec![ir::Signal::new(width, false); 3];
    let mut program = ir::Program {
        insns,
        blocks: vec![ir::Block {
            start: 0,
            len,
            kind: ir::BlockKind::Comb,
            clock_sig: u32::MAX,
            edge: 0,
            event: 0,
        }],
        num_regs,
        signals,
        nba_cap: 4,
        nba_words: 0,
        max_settle: ir::MAX_SETTLE,
        reg_words: rw,
        sig_stride: 0,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        elem_words: Vec::new(),
        mem_segs: Vec::new(),
        mem_init: Vec::new(),
        mem_stride: 0,
        sig_xz_init,
        mem_xz_init: Vec::new(),
        four_state: true,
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
    program
        .validate()
        .expect("four-state wide program metadata");
    program
}

/// Build a narrow three-signal oracle program: `a` (sig 0), `b` (sig 1),
/// result `r` (sig 2); returns the program and its value-plane init image.
fn oracle_binary_program(
    op: ir::Op,
    a_val: u32,
    a_xz: u32,
    b_val: u32,
    b_xz: u32,
) -> (ir::Program, Vec<u32>) {
    let signals = vec![
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
    ];
    let mask_f = if matches!(op, ir::Op::Add | ir::Op::Sub | ir::Op::Mul) {
        0xFF
    } else {
        0
    };
    let insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(op, [2, 0, 1, mask_f, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [2, 2, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_four_state_program(signals, 3, insns, vec![a_xz, b_xz, 0]);
    (program, vec![a_val, b_val, 0])
}

/// Build a narrow shift program for the refcpu-vs-Memory-kernel four-state check.
fn oracle_shift_program(
    op: ir::Op,
    a_val: u32,
    a_x: u32,
    b_val: u32,
    b_x: u32,
    width: u32,
    mask: u32,
) -> (ir::Program, Vec<u32>) {
    let signals = vec![
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
    ];
    let insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(op, [2, 0, 1, width, mask, 0, 0]),
        ir::Insn::new(ir::Op::Store, [2, 2, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_four_state_program(signals, 3, insns, vec![a_x, b_x, 0]);
    (program, vec![a_val, b_val, 0])
}

/// Build a narrow reduction program for the refcpu-vs-Memory-kernel check.
fn oracle_reduction_program(
    op: ir::Op,
    val: u32,
    xz: u32,
    and_mask: u32,
) -> (ir::Program, Vec<u32>) {
    let signals = vec![ir::Signal::new(8, false), ir::Signal::new(8, false)];
    let insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(op, [1, 0, and_mask, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [1, 1, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_four_state_program(signals, 2, insns, vec![xz, 0]);
    (program, vec![val, 0])
}

/// Build a narrow two-source concat program for the refcpu-vs-Memory-kernel check.
fn oracle_concat_program(
    hi_val: u32,
    lo_val: u32,
    hi_xz: u32,
    lo_xz: u32,
) -> (ir::Program, Vec<u32>) {
    let signals = vec![
        ir::Signal::new(4, false),
        ir::Signal::new(4, false),
        ir::Signal::new(8, false),
    ];
    let insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Concat2, [2, 0, 4, 1, 4, 0, 0]),
        ir::Insn::new(ir::Op::Store, [2, 2, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_four_state_program(signals, 3, insns, vec![hi_xz, lo_xz, 0]);
    (program, vec![hi_val, lo_val, 0])
}

#[test]
fn oracle_mirrors_kleene_propagation() {
    // Unknown source rides the mask plane; value plane stays zero.
    let (p, init) = oracle_binary_program(ir::Op::Or, 0, 0xFF, 0, 0);
    let run = refcpu::run_lane(&p, &init, 1);
    let xz = run.signals_xz.expect("four-state mask plane present");
    assert_eq!(run.signals[2], 0);
    assert_eq!(xz[2], 0xFF);

    // AND with a known-zero operand: result known zero, mask cleared.
    let (p, init) = oracle_binary_program(ir::Op::And, 0, 0, 0, 0xFF);
    let run = refcpu::run_lane(&p, &init, 1);
    let xz = run.signals_xz.expect("four-state mask plane present");
    assert_eq!(run.signals[2], 0);
    assert_eq!(xz[2], 0);

    // OR with a known-zero operand: unknown bits stay unknown on the mask plane.
    let (p, init) = oracle_binary_program(ir::Op::Or, 0, 0, 0, 0xFF);
    let run = refcpu::run_lane(&p, &init, 1);
    let xz = run.signals_xz.expect("four-state mask plane present");
    assert_eq!(run.signals[2], 0);
    assert_eq!(xz[2], 0xFF);

    // Equality of two unknown-but-compatible operands is itself unknown.
    let (p, init) = oracle_binary_program(ir::Op::Eq, 0, 0xFF, 0, 0xFF);
    let run = refcpu::run_lane(&p, &init, 1);
    let xz = run.signals_xz.expect("four-state mask plane present");
    assert_eq!(run.signals[2], 0);
    assert_eq!(xz[2], 1);

    // Arithmetic on an unknown operand poisons the whole result word.
    let (p, init) = oracle_binary_program(ir::Op::Add, 0, 0xFF, 7, 0);
    let run = refcpu::run_lane(&p, &init, 1);
    let xz = run.signals_xz.expect("four-state mask plane present");
    assert_eq!(run.signals[2], 0);
    assert_eq!(xz[2], 0xFF);
}

#[test]
fn oracle_not_preserves_source_mask() {
    let signals = vec![
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
    ];
    let insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Not, [2, 0, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [2, 2, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_four_state_program(signals, 3, insns, vec![0xFF, 0, 0]);
    let run = refcpu::run_lane(&program, &[0, 0, 0], 1);
    let xz = run.signals_xz.expect("four-state mask plane present");
    assert_eq!(xz[2], 0xFF);
}

#[test]
fn four_state_memory_kernel_matches_oracle_narrow_subset() {
    device();
    // Binary Kleene/arithmetic ops: kernel mask plane must follow the oracle.
    for op in [
        ir::Op::Or,
        ir::Op::And,
        ir::Op::Xor,
        ir::Op::Eq,
        ir::Op::Neq,
        ir::Op::Lt,
        ir::Op::Leq,
        ir::Op::Gt,
        ir::Op::Geq,
        ir::Op::CmpS,
        ir::Op::Add,
        ir::Op::Sub,
        ir::Op::Mul,
    ] {
        let (p, init) = oracle_binary_program(op, 0, 0xFF, 0, 0);
        assert_four_state_memory_matches(&p, &init, &format!("{op:?} binary"));
    }

    for op in [ir::Op::Shl, ir::Op::Shr, ir::Op::AShr] {
        let (p, init) = oracle_shift_program(op, 4, 0xFF, 1, 0, 8, 0xFF);
        assert_four_state_memory_matches(&p, &init, &format!("{op:?} unknown source"));
        let (p, init) = oracle_shift_program(op, 4, 0, 1, 0xFF, 8, 0xFF);
        assert_four_state_memory_matches(&p, &init, &format!("{op:?} unknown amount"));
    }

    for op in [
        ir::Op::Lt,
        ir::Op::Leq,
        ir::Op::Gt,
        ir::Op::Geq,
        ir::Op::CmpS,
    ] {
        let (p, init) = oracle_binary_program(op, 0, 0, 0, 0xFF);
        assert_four_state_memory_matches(&p, &init, &format!("{op:?} unknown right operand"));
    }

    for op in [ir::Op::RedOr, ir::Op::RedAnd, ir::Op::RedXor] {
        let (p, init) = oracle_reduction_program(op, 0b1010, 0xFF, 0b1010);
        assert_four_state_memory_matches(&p, &init, &format!("{op:?} unknown source"));
    }

    let (p, init) = oracle_reduction_program(ir::Op::RedOr, 0b10, 0b01, 0);
    assert_four_state_memory_matches(&p, &init, "RedOr known one survives unknown bits");
    let (p, init) = oracle_reduction_program(ir::Op::RedAnd, 0, 0, 0xFF);
    assert_four_state_memory_matches(&p, &init, "RedAnd known zero survives");
    let (p, init) = oracle_reduction_program(ir::Op::RedAnd, 0, 1, 3);
    assert_four_state_memory_matches(&p, &init, "RedAnd known zero overrides an unknown bit");
    let (p, init) = oracle_reduction_program(ir::Op::RedAnd, 1, 1, 1);
    assert_four_state_memory_matches(&p, &init, "RedAnd unknown masked bit");

    for (hi_xz, lo_xz) in [(0xFu32, 0u32), (0u32, 0xFu32)] {
        let (p, init) = oracle_concat_program(0b1010, 0b0011, hi_xz, lo_xz);
        assert_four_state_memory_matches(
            &p,
            &init,
            &format!("concat unknown {hi_xz:#x}/{lo_xz:#x}"),
        );
    }

    // NOT preserves the source unknown mask on the destination register.
    let not_signals = vec![
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
    ];
    let not_insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Not, [2, 0, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [2, 2, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let not_program = direct_four_state_program(not_signals, 3, not_insns, vec![0xFF, 0, 0]);
    assert_four_state_memory_matches(&not_program, &[0, 0, 0], "Not mask preservation");

    // Unknown condition select merges both arms on the mask plane.
    let sel_signals = vec![
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
    ];
    let sel_insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [2, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Sel, [3, 0, 2, 1, 0xFF, 0, 0]),
        ir::Insn::new(ir::Op::Store, [3, 3, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let sel_program = direct_four_state_program(sel_signals, 4, sel_insns, vec![1, 0, 0, 0]);
    assert_four_state_memory_matches(&sel_program, &[0, 0, 0, 0], "unknown-condition Sel");

    // Blocking NBA unknown-mask twin commits alongside the value NBA entry.
    let nba_signals = vec![
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
    ];
    let nba_insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Or, [2, 0, 1, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::StoreNba, [2, 2, 0, 0xFF, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let mut nba_program =
        direct_four_state_program(nba_signals.clone(), 3, nba_insns, vec![0xFF, 0, 0]);
    nba_program.blocks[0].kind = ir::BlockKind::Clocked;
    nba_program.blocks[0].clock_sig = 0;
    nba_program.blocks[0].edge = 1;
    assert_four_state_memory_matches(&nba_program, &[0, 0, 0], "StoreNba mask twin");

    // Sliced NBA range store merges the field mask into the queued entry.
    let range_nba_signals = vec![
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
    ];
    let range_nba_insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Or, [2, 0, 1, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [2, 2, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeStoreNba, [3, 7, 0, 2, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let mut range_nba_program =
        direct_four_state_program(range_nba_signals, 3, range_nba_insns, vec![0xFF, 0, 0, 0]);
    range_nba_program.blocks[0].kind = ir::BlockKind::Clocked;
    range_nba_program.blocks[0].clock_sig = 0;
    range_nba_program.blocks[0].edge = 1;
    assert_four_state_memory_matches(&range_nba_program, &[0, 0, 0, 0], "RangeStoreNba mask twin");
}

#[test]
fn four_state_element_masks_match_memory_kernel() {
    device();
    let seg = ir::MemSeg {
        base: 0,
        count: 2,
        width: 8,
        mask: 0xFF,
    };
    let signals = vec![ir::Signal::new(8, false); 6];
    let elem_words = vec![0u32, 0, 3, 0xFF, ir::ELEM_PACKED_FLAG, 0, 1, 0xFF];
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemLoad, [0, 0, 3, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [5, 3, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemLoad, [4, 0, 2, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemStore, [4, 0, 2, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemStoreNba, [4, 0, 1, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemStoreNbaFromSig, [4, 0, 1, 3, 8, 0, 0]),
        ir::Insn::new(ir::Op::NbaFromElem, [4, 5, 4, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_four_state_packed_program(
        signals,
        4,
        insns,
        elem_words,
        vec![seg],
        vec![0x11, 0x22],
        vec![0xFF, 0, 0, 0, 0, 0],
        vec![0xFF, 0],
    );
    assert_four_state_memory_matches(&program, &[0; 6], "element unknown masks");
}

/// Packed-RAM element program with signal 0 seeded as the unknown index.
fn four_state_packed_elem_index_program(insns: Vec<ir::Insn>, num_regs: u32) -> ir::Program {
    let seg = ir::MemSeg {
        base: 0,
        count: 2,
        width: 8,
        mask: 0xFF,
    };
    let signals = vec![ir::Signal::new(8, false); 3];
    direct_four_state_packed_program(
        signals,
        num_regs,
        insns,
        vec![ir::ELEM_PACKED_FLAG, 0, 1, 0xFF],
        vec![seg],
        vec![0x11, 0x22],
        vec![0xFF, 0, 0],
        vec![0, 0],
    )
}

#[test]
fn four_state_dynamic_element_index_masks_match_memory_kernel() {
    device();

    let load = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemLoad, [0, 0, 3, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [2, 3, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let load_program = four_state_packed_elem_index_program(load, 4);
    let load_reference = refcpu::run_lane(&load_program, &[0; 3], 2);
    assert_eq!(load_reference.signals[2], 0);
    assert_eq!(load_reference.signals_xz.expect("load mask plane")[2], 0xFF);
    assert_four_state_memory_matches(&load_program, &[0; 3], "unknown index ElemLoad");

    let store = vec![
        ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemStore, [0, 0, 1, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let store_program = four_state_packed_elem_index_program(store, 2);
    assert_four_state_memory_matches(&store_program, &[0; 3], "unknown index ElemStore");

    let store_nba = vec![
        ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemStoreNba, [0, 0, 1, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let store_nba_program = four_state_packed_elem_index_program(store_nba, 2);
    assert_four_state_memory_matches(&store_nba_program, &[0; 3], "unknown index ElemStoreNba");

    let store_from_sig = vec![
        ir::Insn::new(ir::Op::ElemStoreNbaFromSig, [0, 0, 1, 2, 8, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let store_from_sig_program = four_state_packed_elem_index_program(store_from_sig, 3);
    assert_four_state_memory_matches(
        &store_from_sig_program,
        &[0; 3],
        "unknown index ElemStoreNbaFromSig",
    );

    let nba_from_elem = vec![
        ir::Insn::new(ir::Op::NbaFromElem, [0, 2, 0, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let nba_program = four_state_packed_elem_index_program(nba_from_elem, 1);
    assert_four_state_memory_matches(&nba_program, &[0; 3], "unknown index NbaFromElem");
}

#[test]
fn four_state_dynamic_select_masks_match_memory_kernel() {
    device();

    let signals = vec![
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
    ];

    let bitdyn_insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::BitDyn, [2, 1, 0, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [2, 2, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let bitdyn_program =
        direct_four_state_program(signals.clone(), 3, bitdyn_insns, vec![0, 0xFF, 0]);
    assert_four_state_memory_matches(&bitdyn_program, &[0; 3], "unknown index BitDyn");

    let range_insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeSelW, [2, 1, 0, 4, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [2, 2, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let range_program =
        direct_four_state_program(signals.clone(), 3, range_insns, vec![0, 0xFF, 0]);
    assert_four_state_memory_matches(&range_program, &[0; 3], "unknown index RangeSelW");

    let sig_range_insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::SigRangeDyn, [2, 0, 0, 4, 8, 0, 0]),
        ir::Insn::new(ir::Op::Store, [2, 2, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let sig_range_program =
        direct_four_state_program(signals.clone(), 3, sig_range_insns, vec![0, 0xFF, 0]);
    assert_four_state_memory_matches(&sig_range_program, &[0; 3], "unknown index SigRangeDyn");

    // A known index only propagates the selected source unknown bits, rather
    // than poisoning the whole destination field.
    let known_insns = vec![
        ir::Insn::new(ir::Op::Const, [0, 3, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::BitDyn, [2, 1, 0, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [2, 2, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let known_program =
        direct_four_state_program(signals.clone(), 3, known_insns, vec![0x08, 0, 0]);
    let known_reference = refcpu::run_lane(&known_program, &[0; 3], 2);
    assert_eq!(known_reference.signals[2], 0);
    assert_eq!(known_reference.signals_xz.expect("known mask plane")[2], 1);
    assert_four_state_memory_matches(&known_program, &[0; 3], "known index BitDyn source mask");

    let range_known_insns = vec![
        ir::Insn::new(ir::Op::Const, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeSelW, [2, 1, 0, 4, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [2, 2, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let range_known_program =
        direct_four_state_program(signals.clone(), 3, range_known_insns, vec![0x0C, 0, 0]);
    let range_known_reference = refcpu::run_lane(&range_known_program, &[0; 3], 2);
    assert_eq!(range_known_reference.signals[2], 0);
    assert_eq!(
        range_known_reference.signals_xz.expect("range mask plane")[2],
        0x03
    );
    assert_four_state_memory_matches(
        &range_known_program,
        &[0; 3],
        "known index RangeSelW source mask",
    );

    let sig_range_known_insns = vec![
        ir::Insn::new(ir::Op::Const, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::SigRangeDyn, [2, 0, 0, 4, 8, 0, 0]),
        ir::Insn::new(ir::Op::Store, [2, 2, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let sig_range_known_program =
        direct_four_state_program(signals, 3, sig_range_known_insns, vec![0x0C, 0, 0]);
    let sig_range_known_reference = refcpu::run_lane(&sig_range_known_program, &[0; 3], 2);
    assert_eq!(sig_range_known_reference.signals[2], 0);
    assert_eq!(
        sig_range_known_reference
            .signals_xz
            .expect("signal range mask plane")[2],
        0x03
    );
    assert_four_state_memory_matches(
        &sig_range_known_program,
        &[0; 3],
        "known index SigRangeDyn source mask",
    );
}

#[test]
fn four_state_dynamic_store_masks_match_memory_kernel() {
    device();

    let signals = vec![
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
    ];

    // An unknown index skips the whole store, leaving the target signal's
    // value and unknown-mask plane untouched (it must not poison the target).
    let unknown_bit_insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::BitStoreDyn, [0, 1, 0, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let unknown_bit_program =
        direct_four_state_program(signals.clone(), 2, unknown_bit_insns, vec![0x10, 0xFF, 0]);
    let unknown_bit_reference = refcpu::run_lane(&unknown_bit_program, &[0; 3], 2);
    assert_eq!(unknown_bit_reference.signals[0], 0);
    assert_eq!(
        unknown_bit_reference.signals_xz.expect("bit mask plane")[0],
        0x10
    );
    assert_four_state_memory_matches(&unknown_bit_program, &[0; 3], "unknown index BitStoreDyn");

    let unknown_range_insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeStoreDyn, [0, 1, 0, 4, 8, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let unknown_range_program =
        direct_four_state_program(signals.clone(), 2, unknown_range_insns, vec![0x10, 0xFF, 0]);
    let unknown_range_reference = refcpu::run_lane(&unknown_range_program, &[0; 3], 2);
    assert_eq!(unknown_range_reference.signals[0], 0);
    assert_eq!(
        unknown_range_reference
            .signals_xz
            .expect("range mask plane")[0],
        0x10
    );
    assert_four_state_memory_matches(
        &unknown_range_program,
        &[0; 3],
        "unknown index RangeStoreDyn",
    );

    let unknown_nba_insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeStoreNbaDyn, [0, 1, 0, 4, 8, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let mut unknown_nba_program =
        direct_four_state_program(signals.clone(), 2, unknown_nba_insns, vec![0x10, 0xFF, 0]);
    unknown_nba_program.blocks[0].kind = ir::BlockKind::Clocked;
    unknown_nba_program.blocks[0].clock_sig = 0;
    unknown_nba_program.blocks[0].edge = 1;
    let unknown_nba_reference = refcpu::run_lane(&unknown_nba_program, &[0; 3], 2);
    assert_eq!(unknown_nba_reference.signals[0], 0);
    assert_eq!(
        unknown_nba_reference
            .signals_xz
            .expect("NBA range mask plane")[0],
        0x10
    );
    assert_four_state_memory_matches(
        &unknown_nba_program,
        &[0; 3],
        "unknown index RangeStoreNbaDyn",
    );

    // A known index copies only the selected source unknown bits into the
    // target field; the source register's other bits stay outside the slice.
    let known_bit_insns = vec![
        ir::Insn::new(ir::Op::Const, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::BitStoreDyn, [0, 0, 1, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let known_bit_program =
        direct_four_state_program(signals.clone(), 2, known_bit_insns, vec![0, 0, 0x01]);
    let known_bit_reference = refcpu::run_lane(&known_bit_program, &[0; 3], 2);
    assert_eq!(known_bit_reference.signals[0], 0);
    assert_eq!(
        known_bit_reference.signals_xz.expect("known bit mask")[0],
        0x04
    );
    assert_four_state_memory_matches(
        &known_bit_program,
        &[0; 3],
        "known index BitStoreDyn source mask",
    );

    let known_range_insns = vec![
        ir::Insn::new(ir::Op::Const, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeStoreDyn, [0, 0, 1, 4, 8, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let known_range_program =
        direct_four_state_program(signals.clone(), 2, known_range_insns, vec![0, 0, 0x0F]);
    let known_range_reference = refcpu::run_lane(&known_range_program, &[0; 3], 2);
    assert_eq!(known_range_reference.signals[0], 0);
    assert_eq!(
        known_range_reference.signals_xz.expect("known range mask")[0],
        0x3C
    );
    assert_four_state_memory_matches(
        &known_range_program,
        &[0; 3],
        "known index RangeStoreDyn source mask",
    );

    let known_nba_insns = vec![
        ir::Insn::new(ir::Op::Const, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeStoreNbaDyn, [0, 0, 1, 4, 8, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let mut known_nba_program =
        direct_four_state_program(signals, 2, known_nba_insns, vec![0, 0, 0x0F]);
    known_nba_program.blocks[0].kind = ir::BlockKind::Clocked;
    known_nba_program.blocks[0].clock_sig = 0;
    known_nba_program.blocks[0].edge = 1;
    let known_nba_reference = refcpu::run_lane(&known_nba_program, &[0; 3], 2);
    assert_eq!(known_nba_reference.signals[0], 0);
    assert_eq!(
        known_nba_reference
            .signals_xz
            .expect("known NBA range mask")[0],
        0x3C
    );
    assert_four_state_memory_matches(
        &known_nba_program,
        &[0; 3],
        "known index RangeStoreNbaDyn source mask",
    );
}

/// Build a narrow three-state Boolean program for the refcpu-vs-Memory-kernel check.
fn oracle_logical_program(
    op: ir::Op,
    a_val: u32,
    a_xz: u32,
    b_val: u32,
    b_xz: u32,
) -> (ir::Program, Vec<u32>) {
    let signals = vec![
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
    ];
    let (insns, num_regs) = if op == ir::Op::LogNot {
        (
            vec![
                ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::LogNot, [1, 0, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::Store, [2, 1, 0xFF, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::Halt, [0; 7]),
            ],
            2,
        )
    } else {
        (
            vec![
                ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::LoadSig, [1, 1, 0, 0, 0, 0, 0]),
                ir::Insn::new(op, [2, 0, 1, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::Store, [2, 2, 0xFF, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::Halt, [0; 7]),
            ],
            3,
        )
    };
    let program = direct_four_state_program(signals, num_regs, insns, vec![a_xz, b_xz, 0]);
    (program, vec![a_val, b_val, 0])
}

#[test]
fn four_state_logical_masks_match_memory_kernel() {
    device();

    let cases = [
        (ir::Op::LogNot, 0, 1, 0, 0, 0, 1, "LogNot unknown"),
        (ir::Op::LogNot, 1, 0, 0, 0, 0, 0, "LogNot known true"),
        (ir::Op::LogNot, 0, 0, 0, 0, 1, 0, "LogNot known false"),
        (ir::Op::LogAnd, 0, 1, 1, 0, 0, 1, "LogAnd unknown and true"),
        (ir::Op::LogAnd, 0, 1, 0, 0, 0, 0, "LogAnd unknown and false"),
        (ir::Op::LogAnd, 1, 0, 1, 0, 1, 0, "LogAnd true and true"),
        (ir::Op::LogOr, 0, 1, 0, 0, 0, 1, "LogOr unknown or false"),
        (ir::Op::LogOr, 0, 1, 1, 0, 1, 0, "LogOr unknown or true"),
        (ir::Op::LogOr, 0, 0, 0, 0, 0, 0, "LogOr false or false"),
    ];

    for (op, a_val, a_xz, b_val, b_xz, expected_value, expected_mask, label) in cases {
        let (program, init) = oracle_logical_program(op, a_val, a_xz, b_val, b_xz);
        let reference = refcpu::run_lane(&program, &init, 2);
        assert_eq!(reference.signals[2], expected_value, "{label}: value plane");
        assert_eq!(
            reference.signals_xz.expect("logical mask plane")[2],
            expected_mask,
            "{label}: unknown-mask plane"
        );
        assert_four_state_memory_matches(&program, &init, label);
    }
}

/// Build a 64-bit static bit/range slice program whose source crosses words.
fn oracle_wide_signal_field_program(
    op: ir::Op,
    source_xz_high: u32,
    index: u32,
    mask: u32,
) -> (ir::Program, Vec<u32>) {
    let signals = vec![ir::Signal::new(64, false); 3];
    let insns = match op {
        ir::Op::SigBitWide => vec![
            ir::Insn::new(ir::Op::SigBitWide, [1, 0, index, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [2, 1, 0xFF, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
        ],
        ir::Op::SigRangeWide => vec![
            ir::Insn::new(ir::Op::SigRangeWide, [1, 0, index, mask, 64, 0, 0]),
            ir::Insn::new(ir::Op::Store, [2, 1, 0xFF, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
        ],
        other => panic!("unsupported wide field opcode {other:?}"),
    };
    // Signal 0 occupies words 0-1; only its high word carries an X/Z mask.
    let program = direct_four_state_program(signals, 2, insns, vec![0, source_xz_high, 0, 0, 0, 0]);
    let init = vec![0u32; program.sig_stride as usize];
    (program, init)
}

/// Build a 64-bit dynamic-offset NBA slice program: a narrow source register
/// carries an unknown bit into the high word of a wide target signal; bits
/// outside the assigned slice retain the target's initial unknown mask.
fn oracle_wide_dynamic_nba_program() -> (ir::Program, Vec<u32>) {
    let insns = vec![
        ir::Insn::new(ir::Op::SigRangeWide, [0, 0, 32, 1, 64, 0, 0]),
        ir::Insn::new(ir::Op::Const, [1, 32, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeStoreNbaDyn, [2, 1, 0, 16, 64, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    // Signal 0 high word carries one unknown bit; signal 2 high word starts
    // with unknown bits only outside the assigned 16-bit slice.
    let mut program =
        direct_four_state_wide_program(64, 2, insns, vec![0, 1, 0, 0, 0, 0xFFFF_0000]);
    // NBA stores are clocked-block operations: the refcpu commits the queued
    // entry after the clocked block, while a combinational block settles only.
    program.blocks[0].kind = ir::BlockKind::Clocked;
    program.blocks[0].clock_sig = 0;
    program.blocks[0].edge = 1;
    let init = vec![0u32; program.sig_stride as usize];
    (program, init)
}

/// Build a narrow static bit/range slice program for the refcpu-vs-Memory-kernel check.
fn oracle_field_program(
    op: ir::Op,
    source_xz: u32,
    index: u32,
    mask: u32,
) -> (ir::Program, Vec<u32>) {
    let signals = vec![
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
    ];
    let insns = match op {
        ir::Op::Bit => vec![
            ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Bit, [1, 0, index, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [2, 1, 0xFF, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
        ],
        ir::Op::Range => vec![
            ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Range, [1, 0, index, mask, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [2, 1, 0xFF, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
        ],
        ir::Op::SigBit => vec![
            ir::Insn::new(ir::Op::SigBit, [1, 0, index, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [2, 1, 0xFF, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
        ],
        ir::Op::SigRange => vec![
            ir::Insn::new(ir::Op::SigRange, [1, 0, index, mask, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [2, 1, 0xFF, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
        ],
        other => panic!("unsupported field opcode {other:?}"),
    };
    let program = direct_four_state_program(signals, 2, insns, vec![source_xz, 0, 0]);
    (program, vec![0, 0, 0])
}

#[test]
fn four_state_static_field_masks_match_memory_kernel() {
    device();

    let cases = [
        (
            ir::Op::Bit,
            0x0C,
            2,
            0,
            1,
            "Bit selected unknown source bit",
        ),
        (
            ir::Op::Range,
            0x0C,
            1,
            0x0F,
            0x06,
            "Range selected unknown source slice",
        ),
        (
            ir::Op::SigBit,
            0x0C,
            2,
            0,
            1,
            "SigBit selected unknown signal bit",
        ),
        (
            ir::Op::SigRange,
            0x0C,
            1,
            0x0F,
            0x06,
            "SigRange selected unknown signal slice",
        ),
    ];

    for (op, source_xz, index, mask, expected_mask, label) in cases {
        let (program, init) = oracle_field_program(op, source_xz, index, mask);
        let reference = refcpu::run_lane(&program, &init, 2);
        assert_eq!(reference.signals[2], 0, "{label}: value plane");
        assert_eq!(
            reference.signals_xz.expect("field mask plane")[2],
            expected_mask,
            "{label}: unknown-mask plane"
        );
        assert_four_state_memory_matches(&program, &init, label);
    }
}

#[test]
fn four_state_wide_signal_field_masks_match_memory_kernel() {
    device();

    let cases = [
        (
            ir::Op::SigBitWide,
            0x01,
            32,
            0,
            1,
            "SigBitWide high-word selected unknown bit",
        ),
        (
            ir::Op::SigRangeWide,
            0x01,
            31,
            0x03,
            2,
            "SigRangeWide word-boundary unknown slice",
        ),
        (
            ir::Op::SigRangeWide,
            0x0C,
            32,
            0x0F,
            0x0C,
            "SigRangeWide high-word selected unknown slice",
        ),
    ];

    for (op, source_xz_high, index, mask, expected_mask, label) in cases {
        let (program, init) = oracle_wide_signal_field_program(op, source_xz_high, index, mask);
        let reference = refcpu::run_lane(&program, &init, 2);
        let out_off = program.signals[2].offset as usize;
        assert_eq!(reference.signals[out_off], 0, "{label}: value plane");
        assert_eq!(
            reference.signals_xz.expect("wide field mask plane")[out_off],
            expected_mask,
            "{label}: unknown-mask plane"
        );
        assert_four_state_memory_matches(&program, &init, label);
    }
}

#[test]
fn four_state_wide_dynamic_nba_mask_matches_memory_kernel() {
    device();
    let (program, init) = oracle_wide_dynamic_nba_program();
    let reference = refcpu::run_lane(&program, &init, 2);
    let out_off = program.signals[2].offset as usize;
    let reference_xz = reference.signals_xz.expect("wide dynamic NBA mask plane");
    assert_eq!(
        reference_xz[out_off], 0,
        "target low word retains its initial mask"
    );
    assert_eq!(
        reference_xz[out_off + 1],
        0xFFFF_0001,
        "target high word keeps outside unknown bits and adopts the source slice mask"
    );
    assert_four_state_memory_matches(
        &program,
        &init,
        "wide dynamic NBA slice unknown-mask snapshot",
    );
}

#[derive(Debug, Clone, Copy)]
enum WideStaticStoreCase {
    WideSource,
    NarrowSource,
    ConstantFill,
}

fn oracle_wide_static_store_mask_case(
    case: WideStaticStoreCase,
    nba: bool,
) -> (ir::Program, Vec<u32>) {
    let width = 65u32;
    let mut insns = Vec::new();
    let store_op = match (case, nba) {
        (WideStaticStoreCase::WideSource, false) => ir::Op::WRangeStore,
        (WideStaticStoreCase::WideSource, true) => ir::Op::WRangeStoreNba,
        (WideStaticStoreCase::NarrowSource, false) => ir::Op::RangeStoreW,
        (WideStaticStoreCase::NarrowSource, true) => ir::Op::RangeStoreNbaW,
        (WideStaticStoreCase::ConstantFill, false) => ir::Op::RangeFillW,
        (WideStaticStoreCase::ConstantFill, true) => ir::Op::RangeFillNbaW,
    };
    let store_fields = match case {
        WideStaticStoreCase::WideSource => {
            insns.push(ir::Insn::new(ir::Op::WLoadSig, [0, 0, 0, 0, 0, 0, 0]));
            [1, 0, 0, 64, 0, 0, 0]
        }
        WideStaticStoreCase::NarrowSource => {
            insns.push(ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]));
            [1, 15, 0, 0, 0xFFFF, 0, 0]
        }
        WideStaticStoreCase::ConstantFill => [1, 47, 16, 1, 0, 0, 0],
    };
    insns.push(ir::Insn::new(store_op, store_fields));
    insns.push(ir::Insn::new(ir::Op::Halt, [0; 7]));

    let mut sig_xz = vec![0u32; 3 * ir::words_for(width) as usize];
    let expected = match case {
        WideStaticStoreCase::WideSource => {
            sig_xz[0] = 0xAAAA_AAAA;
            sig_xz[1] = 0x5555_5555;
            sig_xz[3..6].copy_from_slice(&[u32::MAX, u32::MAX, 1]);
            vec![0xAAAA_AAAA, 0x5555_5555, 1]
        }
        WideStaticStoreCase::NarrowSource => {
            sig_xz[0] = 0xAAAA_AAAA;
            sig_xz[3..6].fill(u32::MAX);
            vec![0xFFFF_AAAA, u32::MAX, u32::MAX]
        }
        WideStaticStoreCase::ConstantFill => {
            sig_xz[3..6].fill(u32::MAX);
            vec![0x0000_FFFF, 0xFFFF_0000, u32::MAX]
        }
    };

    let mut program = direct_four_state_wide_program(width, 2, insns, sig_xz);
    if nba {
        program.blocks[0].kind = ir::BlockKind::Clocked;
        program.blocks[0].clock_sig = 0;
        program.blocks[0].edge = 1;
    }
    (program, expected)
}

#[test]
fn four_state_wide_static_stores_and_fill_match_memory_kernel() {
    device();
    for case in [
        WideStaticStoreCase::WideSource,
        WideStaticStoreCase::NarrowSource,
        WideStaticStoreCase::ConstantFill,
    ] {
        for nba in [false, true] {
            let label = format!("wide static store case {case:?} nba={nba}");
            let (program, expected_xz) = oracle_wide_static_store_mask_case(case, nba);
            let init = direct_init(&program, 0x51);
            let reference = refcpu::run_lane(&program, &init, 2);
            let off = program.signals[1].offset as usize;
            let reference_xz = reference.signals_xz.expect("wide static store mask plane");
            assert_eq!(
                &reference_xz[off..off + expected_xz.len()],
                expected_xz.as_slice(),
                "{label}: refcpu mask"
            );
            assert_four_state_memory_matches(&program, &init, &label);
        }
    }
}

fn oracle_static_narrow_range_store_mask_case(nba: bool) -> (ir::Program, u32) {
    let signals = vec![
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
    ];
    let op = if nba {
        ir::Op::RangeStoreNba
    } else {
        ir::Op::RangeStore
    };
    let insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(op, [1, 3, 0, 0, 0x0F, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let mut program = direct_four_state_program(signals, 2, insns, vec![0x0C, 0xFF, 0]);
    if nba {
        program.blocks[0].kind = ir::BlockKind::Clocked;
        program.blocks[0].clock_sig = 0;
        program.blocks[0].edge = 1;
    }
    (program, 0xFC)
}

#[test]
fn four_state_static_narrow_range_store_masks_match_memory_kernel() {
    device();
    for nba in [false, true] {
        let label = format!("static narrow range store nba={nba}");
        let (program, expected_xz) = oracle_static_narrow_range_store_mask_case(nba);
        let init = direct_init(&program, 0x52);
        let reference = refcpu::run_lane(&program, &init, 2);
        let off = program.signals[1].offset as usize;
        assert_eq!(
            reference.signals_xz.expect("narrow range store mask")[off],
            expected_xz,
            "{label}: refcpu mask"
        );
        assert_four_state_memory_matches(&program, &init, &label);
    }
}

#[test]
fn four_state_mask_mutation_is_caught_by_differential() {
    device();
    // Clean run: unknown source OR known zero puts a 0xFF mask on the result.
    let (clean, init) = oracle_binary_program(ir::Op::Or, 0, 0xFF, 0, 0);
    let clean_reference = refcpu::run_lane(&clean, &init, 2);
    let (clean_batch, _) =
        driver::run_batch_with(&clean, &[init.clone()], 1, 2, 2, driver::Placement::Memory)
            .expect("clean four-state batch");
    assert_eq!(
        clean_batch.signals_xz, clean_reference.signals_xz,
        "clean kernel must match oracle mask"
    );

    // Mutate the source unknown mask: the resulting oracle mask differs from
    // the clean oracle, and the clean kernel mask therefore disagrees with the
    // mutated oracle — the equality comparison that guards the differential
    // harness would fail on this corruption.
    let mut mutated = clean.clone();
    mutated.sig_xz_init[0] = 0;
    let mutated_reference = refcpu::run_lane(&mutated, &init, 2);
    assert_ne!(
        clean_batch.signals_xz.unwrap(),
        mutated_reference.signals_xz.unwrap(),
        "clearing the source mask must change the oracle result mask"
    );
}

/// Deterministic lane image: one hash word per signal word.
fn direct_init(program: &ir::Program, seed: u32) -> Vec<u32> {
    let mut init = vec![0u32; program.sig_stride as usize];
    for sig in 0..program.signals.len() {
        let meta = &program.signals[sig];
        for word in 0..meta.words {
            let h = seed.wrapping_mul(0x9E37_79B9u32.wrapping_add((sig as u32) * 31 + word))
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
    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let (batch, _info) = driver::run_batch_with(program, &[init.to_vec()], 1, 2, 2, placement)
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

/// Four-state differential: compare the refcpu oracle against both mirrored
/// kernels on the value image, signal mask plane, outcome and check failures.
/// Packed-RAM programs remain Memory-only; Private is exercised only when the
/// program has no RAM and fits the per-thread arrays.
fn assert_four_state_memory_matches(program: &ir::Program, init: &[u32], label: &str) {
    let reference = refcpu::run_lane(program, init, 2);
    let ref_status = reference.outcome.unwrap().status;
    let ref_signals = reference.signals.clone();
    let ref_mem = reference.mem.clone();
    let ref_xz = reference.signals_xz.expect("oracle signal mask plane");
    let ref_mem_xz = reference.mem_xz.expect("oracle RAM mask plane");
    let ref_failures = reference.check_failures.clone();
    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        if placement == driver::Placement::Private && program.mem_stride > 0 {
            continue;
        }
        let (batch, _info) = driver::run_batch_with(program, &[init.to_vec()], 1, 2, 2, placement)
            .expect("four-state batch");
        let gpu = batch.lane_signals(0).to_vec();
        let outcome = batch.lanes[0];
        assert_eq!(
            outcome.status, ref_status,
            "{label}: placement {placement:?} status differs"
        );
        assert_eq!(
            gpu, ref_signals,
            "{label}: placement {placement:?} signal image differs"
        );
        let gpu_xz = batch
            .signals_xz
            .clone()
            .expect("signal mask plane read back");
        assert_eq!(
            gpu_xz, ref_xz,
            "{label}: placement {placement:?} signal mask plane differs"
        );
        assert_eq!(
            batch.lane_mem(0),
            ref_mem,
            "{label}: placement {placement:?} RAM image differs"
        );
        let gpu_mem_xz = batch
            .lane_mem_xz(0)
            .expect("RAM mask plane read back");
        assert_eq!(
            gpu_mem_xz, ref_mem_xz,
            "{label}: placement {placement:?} RAM mask plane differs"
        );
        assert_eq!(
            batch.check_failures[0], ref_failures,
            "{label}: placement {placement:?} check failures differ"
        );
    }
}

#[test]
fn four_state_wide_register_masks_match_memory_kernel() {
    device();
    let width = 65u32;
    // r0 is the narrow replication seed; r1..r8 hold the wide-bank chain.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [0, 0xA5, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WLoadSig, [1, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WLoadSig, [2, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WXor, [3, 1, 2, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WAnd, [4, 1, 3, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WOr, [5, 4, 2, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WNot, [6, 5, width, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WCopy, [7, 6, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WSigRange, [8, 0, 0, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::WRepl, [4, 0, 8, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::WStore, [2, 7, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WRangeStore, [2, 0, 8, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    // Two-word-per-signal seed masks: sig 0 and sig 1 carry distinct unknown
    // bands; the result signal starts known.
    let sig_xz_init = vec![0x0000_FFFF, 0x0000_00FF, 0, 0x0000_00FF, 0, 0, 0, 0, 0];
    let program = direct_four_state_wide_program(width, 9, insns, sig_xz_init);
    let init = direct_init(&program, 7);
    assert_four_state_memory_matches(&program, &init, "wide four-state register bank");
}

#[test]
fn four_state_wide_select_unknown_condition_matches_reference() {
    device();
    let width = 33u32;
    let words = ir::words_for(width);
    let insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [2, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WLoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WLoadSig, [1, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WSel, [3, 2, 0, 1, 0, 0, 0]),
        ir::Insn::new(ir::Op::WStore, [2, 3, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let sig_xz: Vec<u32> = (0..3 * words as usize)
        .map(|i| if i == 2 * words as usize { 1 } else { 0 })
        .collect();
    let program = direct_four_state_wide_program(width, 4, insns, sig_xz);

    let mut init = vec![0u32; program.sig_stride as usize];
    init[0] = 0xAAAAAAAA;
    init[1] = 0x1234_5678;
    init[words as usize] = 0x5555_5555;
    init[words as usize + 1] = 0x1234_5678;

    assert_four_state_memory_matches(
        &program,
        &init,
        "wide four-state select with unknown condition",
    );
}

#[test]
fn four_state_wide_reduction_masks_match_memory_kernel() {
    device();
    let width = 65u32;
    let words = ir::words_for(width);

    let make = |op: ir::Op, value: &[u32], xz: &[u32], label: &str| {
        let insns = vec![
            ir::Insn::new(ir::Op::WLoadSig, [1, 0, 0, 0, 0, 0, 0]),
            ir::Insn::new(op, [2, 1, width, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [2, 2, u32::MAX, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
        ];
        let sig_xz: Vec<u32> = (0..3 * words as usize)
            .map(|i| if i < words as usize { xz[i] } else { 0 })
            .collect();
        let program = direct_four_state_wide_program(width, 3, insns, sig_xz);
        let mut init = vec![0u32; program.sig_stride as usize];
        for (word, v) in value.iter().enumerate() {
            init[word] = *v;
        }
        assert_four_state_memory_matches(&program, &init, label);
    };

    let all_ones = vec![0xFFFFFFFFu32; words as usize];
    let unknown = vec![0xFFFFFFFFu32; words as usize];

    make(
        ir::Op::WRedOr,
        &[0xAAAAAAAA, 0xAAAAAAAA, 0],
        &[0x5555_5555, 0x5555_5555, 0],
        "wide RedOr known one survives unknown bits",
    );
    make(
        ir::Op::WRedOr,
        &vec![0u32; words as usize],
        &unknown,
        "wide RedOr unknown-only source poisons result",
    );
    make(
        ir::Op::WRedAnd,
        &[0, 0xFFFFFFFF, 1],
        &[0xFFFFFFFF, 0, 0],
        "wide RedAnd known zero overrides an unknown bit",
    );
    make(
        ir::Op::WRedAnd,
        &all_ones,
        &[0xFFFFFFFF, 0, 0],
        "wide RedAnd unknown-only source poisons result",
    );
}

#[test]
fn four_state_wide_ashr_masks_match_memory_kernel() {
    device();
    let width = 65u32;
    let words = ir::words_for(width);

    let make = |amount: u32, amount_xz: u32, source: &[u32], source_xz: &[u32], label: &str| {
        let insns = vec![
            ir::Insn::new(ir::Op::LoadSig, [1, 1, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::WLoadSig, [2, 0, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::WAShr, [3, 2, 1, width, 0, 0, 0]),
            ir::Insn::new(ir::Op::WStore, [2, 3, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
        ];
        let mut sig_xz = vec![0u32; 3 * words as usize];
        for word in 0..words as usize {
            sig_xz[word] = source_xz[word];
            sig_xz[words as usize + word] = amount_xz;
        }
        let program = direct_four_state_wide_program(width, 4, insns, sig_xz);
        let mut init = vec![0u32; program.sig_stride as usize];
        for (word, v) in source.iter().enumerate() {
            init[word] = *v;
        }
        init[words as usize] = amount;
        assert_four_state_memory_matches(&program, &init, label);
    };

    make(
        2,
        0,
        &[0xAAAAAAAA, 0, 1],
        &[0x5555_5555, 0, 0],
        "wide AShr shifts source unknown mask right",
    );
    make(
        2,
        0xFFFFFFFF,
        &[0, 0, 1],
        &[0, 0, 0],
        "wide AShr unknown amount poisons destination",
    );
    make(
        2,
        0,
        &[0, 0, 1],
        &[0, 0, 1],
        "wide AShr unknown sign bit poisons sign-filled destination",
    );
    make(
        width,
        0,
        &[0, 0, 1],
        &[0, 0, 0],
        "wide AShr over-width shift leaves no source mask",
    );
}

#[test]
fn case_jmp_table_matches_reference_on_both_kernels() {
    device();
    // Pool entries: pc2 (case 0), pc5 (case 1), pc8 (case 2 / default).
    let make = |idx: u32| {
        let insns = vec![
            ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::CaseJmp, [0, 0, 3, 8, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x11, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Jmp, [7, 0, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x22, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Jmp, [10, 0, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x33, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Jmp, [11, 0, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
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
            ir::Insn::new(ir::Op::Const, [0, value, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::CaseMaskJmp, [0, 0xFF, 0, 3, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x11, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Jmp, [8, 0, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x22, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Jmp, [11, 0, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x33, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Jmp, [14, 0, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x44, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Jmp, [15, 0, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
        ];
        direct_program(
            vec![ir::Signal::new(16, false)],
            2,
            insns,
            vec![2, 5, 8, 11],
        )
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
    let signals = vec![ir::Signal::new(16, false), ir::Signal::new(16, false)];

    // BitDyn: valid dynamic bit extract.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 5, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::BitDyn, [2, 1, 3, 16, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [1, 2, u32::MAX, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0xA55A);
    assert_direct_matches(&program, &init, "BitDyn valid");

    // BitDyn: index >= width faults.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 16, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::BitDyn, [2, 1, 3, 16, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0xA55A);
    assert_direct_matches(&program, &init, "BitDyn out of range");

    // RangeSelW: upward +: select.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 4, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeSelW, [2, 1, 3, 4, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [1, 2, u32::MAX, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0xA55A);
    assert_direct_matches(&program, &init, "RangeSelW upward");

    // RangeSelW: downward -: select.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 5, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::LoadSig, [1, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeSelW, [2, 1, 3, 4, 1, 0, 0]),
        ir::Insn::new(ir::Op::Store, [1, 2, u32::MAX, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0xA55A);
    assert_direct_matches(&program, &init, "RangeSelW downward");

    // SigRangeDyn: valid dynamic signal slice.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 4, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::SigRangeDyn, [2, 1, 3, 4, 16, 0, 0]),
        ir::Insn::new(ir::Op::Store, [0, 2, u32::MAX, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0x0F0F);
    assert_direct_matches(&program, &init, "SigRangeDyn valid");

    // SigRangeDyn: slice past the signal width faults.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 14, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::SigRangeDyn, [2, 1, 3, 4, 16, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0x0F0F);
    assert_direct_matches(&program, &init, "SigRangeDyn out of range");

    // BitStoreDyn: valid dynamic bit write; out-of-range index is dropped.
    for (idx, label) in [(7u32, "BitStoreDyn valid"), (16, "BitStoreDyn dropped")] {
        let insns = vec![
            ir::Insn::new(ir::Op::Const, [3, idx, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [2, 1, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::BitStoreDyn, [0, 3, 2, 16, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
        ];
        let program = direct_program(signals.clone(), 4, insns, Vec::new());
        let init = direct_init(&program, 0xA55A);
        assert_direct_matches(&program, &init, label);
    }

    // RangeStoreDyn: valid blocking slice store.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 4, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [2, 0xB, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeStoreDyn, [0, 3, 2, 4, 16, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0xA55A);
    assert_direct_matches(&program, &init, "RangeStoreDyn valid");

    // RangeStoreDyn: slice past the signal width faults.
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [3, 14, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [2, 0xB, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeStoreDyn, [0, 3, 2, 4, 16, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_program(signals.clone(), 4, insns, Vec::new());
    let init = direct_init(&program, 0xA55A);
    assert_direct_matches(&program, &init, "RangeStoreDyn out of range");

    // RangeStoreNbaDyn: nonblocking twin, valid and OOB.
    for (lo, label) in [
        (4u32, "RangeStoreNbaDyn valid"),
        (14, "RangeStoreNbaDyn out of range"),
    ] {
        let insns = vec![
            ir::Insn::new(ir::Op::Const, [3, lo, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [2, 0xB, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::RangeStoreNbaDyn, [0, 3, 2, 4, 16, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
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
        ir::Insn::new(ir::Op::Const, [3, 30, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::SigRangeDyn, [2, 0, 3, 16, 64, 0, 0]),
        ir::Insn::new(ir::Op::Store, [0, 2, u32::MAX, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [3, 30, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [2, 0x5A, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::RangeStoreDyn, [0, 3, 2, 16, 64, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_program(signals, 4, insns, Vec::new());
    let init = direct_init(&program, 0x0F0F);
    assert_direct_matches(&program, &init, "wide signal dynamic slice");
}

#[test]
fn wide_signal_bit_and_range_read_match_reference() {
    device();
    // Bit 33 and the 32-bit slice [63:32] of a 96-bit source; the slice
    // crosses the first/second source words.
    let signals = vec![ir::Signal::new(96, false), ir::Signal::new(8, false)];
    let insns = vec![
        ir::Insn::new(ir::Op::SigBitWide, [0, 0, 33, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::SigRangeWide, [1, 0, 32, u32::MAX, 32, 0, 0]),
        ir::Insn::new(ir::Op::Store, [1, 0, 1, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [1, 1, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = direct_program(signals, 2, insns, Vec::new());
    let init = direct_init(&program, 0x5151);
    assert_direct_matches(&program, &init, "wide signal bit and range read");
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
            event: 0,
        }],
        num_regs,
        signals,
        nba_cap: 4,
        nba_words: 0,
        max_settle: ir::MAX_SETTLE,
        reg_words: 0,
        sig_stride: 0,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        elem_words,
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
    program
}

/// Wide element-op builder: ordinary signal-table array, descriptor record
/// `[first, lo, hi, width]`, with the wide register bank sized for `width`.
fn wide_elem_program(
    signals: Vec<ir::Signal>,
    num_regs: u32,
    insns: Vec<ir::Insn>,
    elem_words: Vec<u32>,
    width: u32,
) -> ir::Program {
    let rw = ir::words_for(width);
    let len = insns.len() as u32;
    let mut program = ir::Program {
        insns,
        blocks: vec![ir::Block {
            start: 0,
            len,
            kind: ir::BlockKind::Comb,
            clock_sig: u32::MAX,
            edge: 0,
            event: 0,
        }],
        num_regs,
        signals,
        nba_cap: 4,
        nba_words: 0,
        max_settle: ir::MAX_SETTLE,
        reg_words: rw,
        sig_stride: 0,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        elem_words,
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
    program
}

/// Four 8-bit array cells (ids 0..3) plus one extra signal.
fn elem_signals(extra: usize) -> Vec<ir::Signal> {
    let mut v: Vec<ir::Signal> = (0..4).map(|_| ir::Signal::new(8, false)).collect();
    v.extend((0..extra).map(|_| ir::Signal::new(8, false)));
    v
}

/// One narrow segment whose descriptor uses [`ir::ELEM_PACKED_FLAG`]. The
/// device-memory kernel carries the same RAM image through its readback buffer.
fn packed_program(
    signals: Vec<ir::Signal>,
    num_regs: u32,
    insns: Vec<ir::Insn>,
    mem_init: Vec<u32>,
) -> ir::Program {
    let count = mem_init.len() as u32;
    let seg = ir::MemSeg {
        base: 0,
        count,
        width: 8,
        mask: 0xFF,
    };
    let len = insns.len() as u32;
    let mut program = ir::Program {
        insns,
        blocks: vec![ir::Block {
            start: 0,
            len,
            kind: ir::BlockKind::Clocked,
            clock_sig: 0,
            edge: 1,
            event: 0,
        }],
        num_regs,
        signals,
        nba_cap: 4,
        nba_words: 0,
        max_settle: ir::MAX_SETTLE,
        reg_words: 0,
        sig_stride: 0,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        elem_words: vec![ir::ELEM_PACKED_FLAG, 0, count - 1, 0xFF],
        mem_segs: vec![seg],
        mem_init,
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
    program.validate().expect("packed program metadata");
    program
}

/// Wide packed-RAM builder: one segment with multi-word little-endian cells,
/// descriptor record `[ELEM_PACKED_FLAG, 0, count - 1, width]`.
fn wide_packed_program(
    signals: Vec<ir::Signal>,
    width: u32,
    count: u32,
    num_regs: u32,
    insns: Vec<ir::Insn>,
    mem_init: Vec<u32>,
) -> ir::Program {
    let seg = ir::MemSeg {
        base: 0,
        count,
        width,
        mask: 0,
    };
    let len = insns.len() as u32;
    let mut program = ir::Program {
        insns,
        blocks: vec![ir::Block {
            start: 0,
            len,
            kind: ir::BlockKind::Clocked,
            clock_sig: 0,
            edge: 1,
            event: 0,
        }],
        num_regs,
        signals,
        nba_cap: 4,
        nba_words: 0,
        max_settle: ir::MAX_SETTLE,
        reg_words: ir::words_for(width),
        sig_stride: 0,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        elem_words: vec![ir::ELEM_PACKED_FLAG, 0, count - 1, width],
        mem_segs: vec![seg],
        mem_init,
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
    program.validate().expect("wide packed program metadata");
    program
}

/// Four-state wide-bank element program: multi-word RAM cells and wide signals,
/// with seeded signal and RAM mask planes for the refcpu/Memory-kernel diff.
fn wide_four_state_packed_program(
    signals: Vec<ir::Signal>,
    width: u32,
    count: u32,
    num_regs: u32,
    insns: Vec<ir::Insn>,
    elem_words: Vec<u32>,
    mem_init: Vec<u32>,
    sig_xz_init: Vec<u32>,
    mem_xz_init: Vec<u32>,
) -> ir::Program {
    let seg = ir::MemSeg {
        base: 0,
        count,
        width,
        mask: 0,
    };
    let len = insns.len() as u32;
    let mut program = ir::Program {
        insns,
        blocks: vec![ir::Block {
            start: 0,
            len,
            kind: ir::BlockKind::Clocked,
            clock_sig: 0,
            edge: 1,
            event: 0,
        }],
        num_regs,
        signals,
        nba_cap: 4,
        nba_words: 0,
        max_settle: ir::MAX_SETTLE,
        reg_words: ir::words_for(width),
        sig_stride: 0,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        elem_words,
        mem_segs: vec![seg],
        mem_init,
        mem_stride: 0,
        sig_xz_init,
        mem_xz_init,
        four_state: true,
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
    program
        .validate()
        .expect("wide four-state packed program metadata");
    program
}

#[test]
fn element_load_matches_reference_on_both_kernels() {
    device();
    // cells 0..3, output signal 4; descriptor: first 0, range [0, 3], mask 0xFF.
    for idx in 0u32..4 {
        let insns = vec![
            ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::ElemLoad, [0, 0, 1, 8, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [4, 1, u32::MAX, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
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
            ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::ElemStore, [0, 0, 1, 8, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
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
            ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::ElemStoreNba, [0, 0, 1, 8, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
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
            ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::ElemStoreNbaFromSig, [0, 0, 4, 2, 8, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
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
            ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [4, 0, u32::MAX, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::NbaFromElem, [0, 5, 4, 8, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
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
        ir::Insn::new(ir::Op::Const, [0, 4, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemLoad, [0, 0, 1, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = elem_program(elem_signals(1), 2, load, vec![0, 0, 3, 0xFF]);
    let init = direct_init(&program, 0xA55A);
    assert_direct_matches(&program, &init, "ElemLoad OOB faults");

    let store = vec![
        ir::Insn::new(ir::Op::Const, [0, 4, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemStore, [0, 0, 1, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = elem_program(elem_signals(0), 2, store, vec![0, 0, 3, 0xFF]);
    let init = direct_init(&program, 0x0F0F);
    assert_direct_matches(&program, &init, "ElemStore OOB dropped");
}

#[test]
fn wide_element_load_matches_reference_on_both_kernels() {
    device();
    for width in [64u32, 96, 100, 128] {
        for idx in 0u32..2 {
            let signals = vec![
                ir::Signal::new(width, false),
                ir::Signal::new(width, false),
                ir::Signal::new(width, false),
            ];
            let insns = vec![
                ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::WElemLoad, [0, 0, 0, width, 0, 0, 0]),
                ir::Insn::new(ir::Op::WStore, [2, 0, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::Halt, [0; 7]),
            ];
            let program = wide_elem_program(signals, 1, insns, vec![0, 0, 1, width], width);
            let init = direct_init(&program, 0xA55A);
            assert_direct_matches(
                &program,
                &init,
                &format!("wide ElemLoad width {width} idx {idx}"),
            );
        }
    }
}

#[test]
fn wide_element_blocking_store_matches_reference_on_both_kernels() {
    device();
    for width in [96u32, 100, 128] {
        for idx in 0u32..2 {
            let signals = vec![
                ir::Signal::new(width, false),
                ir::Signal::new(width, false),
                ir::Signal::new(width, false),
            ];
            let insns = vec![
                ir::Insn::new(ir::Op::WLoadSig, [0, 2, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::WElemStore, [0, 0, 0, width, 0, 0, 0]),
                ir::Insn::new(ir::Op::Halt, [0; 7]),
            ];
            let program = wide_elem_program(signals, 1, insns, vec![0, 0, 1, width], width);
            let init = direct_init(&program, 0x0F0F);
            assert_direct_matches(
                &program,
                &init,
                &format!("wide ElemStore width {width} idx {idx}"),
            );
        }
    }
}

#[test]
fn wide_element_nba_matches_reference_on_both_kernels() {
    device();
    for width in [96u32, 100, 128] {
        for idx in 0u32..2 {
            let signals = vec![
                ir::Signal::new(width, false),
                ir::Signal::new(width, false),
                ir::Signal::new(width, false),
            ];
            let insns = vec![
                ir::Insn::new(ir::Op::WLoadSig, [0, 2, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::WElemStoreNba, [0, 0, 0, width, 0, 0, 0]),
                ir::Insn::new(ir::Op::Halt, [0; 7]),
            ];
            let program = wide_elem_program(signals, 1, insns, vec![0, 0, 1, width], width);
            let init = direct_init(&program, 0x0F0F);
            assert_direct_matches(
                &program,
                &init,
                &format!("wide ElemStoreNba width {width} idx {idx}"),
            );
        }
    }
}

#[test]
fn wide_nba_from_element_matches_reference_on_both_kernels() {
    device();
    for width in [96u32, 100, 128] {
        for idx in [0u32, 1, 2] {
            let signals = vec![
                ir::Signal::new(width, false),
                ir::Signal::new(width, false),
                ir::Signal::new(width, false),
                ir::Signal::new(32, false),
            ];
            let insns = vec![
                ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::WNbaFromElem, [0, 2, 3, width, 1, 0, 0]),
                ir::Insn::new(ir::Op::Halt, [0; 7]),
            ];
            let program = wide_elem_program(signals, 1, insns, vec![0, 0, 1, width], width);
            let mut init = direct_init(&program, 0x0F0F);
            init[program.signals[3].offset as usize] = idx;
            assert_direct_matches(
                &program,
                &init,
                &format!("wide NbaFromElem width {width} idx {idx}"),
            );
        }
    }
}

#[test]
fn wide_element_oob_load_faults_while_oob_store_is_dropped() {
    device();
    let width = 96u32;
    let load_signals = vec![
        ir::Signal::new(width, false),
        ir::Signal::new(width, false),
        ir::Signal::new(width, false),
    ];
    let load_insns = vec![
        ir::Insn::new(ir::Op::Const, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WElemLoad, [0, 0, 0, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::WStore, [2, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let load_program = wide_elem_program(load_signals, 1, load_insns, vec![0, 0, 1, width], width);
    let load_init = direct_init(&load_program, 0xA55A);
    assert_direct_matches(&load_program, &load_init, "wide ElemLoad OOB faults");

    let store_signals = vec![
        ir::Signal::new(width, false),
        ir::Signal::new(width, false),
        ir::Signal::new(width, false),
    ];
    let store_insns = vec![
        ir::Insn::new(ir::Op::WLoadSig, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WElemStore, [0, 0, 0, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let store_program =
        wide_elem_program(store_signals, 1, store_insns, vec![0, 0, 1, width], width);
    let store_init = direct_init(&store_program, 0x0F0F);
    assert_direct_matches(&store_program, &store_init, "wide ElemStore OOB dropped");

    let nba_signals = vec![
        ir::Signal::new(width, false),
        ir::Signal::new(width, false),
        ir::Signal::new(width, false),
    ];
    let nba_insns = vec![
        ir::Insn::new(ir::Op::WLoadSig, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WElemStoreNba, [0, 0, 0, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let nba_program = wide_elem_program(nba_signals, 1, nba_insns, vec![0, 0, 1, width], width);
    let nba_init = direct_init(&nba_program, 0x0F0F);
    assert_direct_matches(&nba_program, &nba_init, "wide ElemStoreNba OOB dropped");
}

#[test]
fn packed_ram_oracle_covers_load_blocking_store_nba_and_from_signal() {
    let mem = vec![0x11u32, 0x22, 0x33, 0x44];
    let check = |program: &ir::Program, reference: &refcpu::RefRun| {
        let (batch, _info) =
            driver::run_batch_with(program, &[Vec::new()], 1, 1, 1, driver::Placement::Memory)
                .expect("packed RAM GPU batch");
        assert!(
            driver::run_batch_with(program, &[Vec::new()], 1, 1, 1, driver::Placement::Private,)
                .is_err(),
            "packed RAM must refuse Private placement"
        );
        assert_eq!(
            batch.lanes[0].status,
            reference.outcome.expect("reference outcome").status,
            "packed RAM status differs"
        );
        assert_eq!(
            batch.lane_signals(0),
            reference.signals,
            "packed signal differs"
        );
        assert_eq!(batch.lane_mem(0), reference.mem, "packed RAM image differs");
    };

    let load = vec![
        ir::Insn::new(ir::Op::Const, [0, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemLoad, [0, 0, 1, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let load_program = packed_program(vec![ir::Signal::new(8, false)], 2, load, mem.clone());
    let loaded = refcpu::run_lane(&load_program, &[], 1);
    assert_eq!(loaded.signals[0], 0x22);
    assert_eq!(loaded.mem[1], 0x22);
    check(&load_program, &loaded);

    let store = vec![
        ir::Insn::new(ir::Op::Const, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemStore, [0, 0, 1, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let store_program = packed_program(Vec::new(), 2, store, mem.clone());
    let stored = refcpu::run_lane(&store_program, &[], 1);
    assert_eq!(stored.mem[2], 0x5A);
    assert_eq!(stored.mem[1], 0x22);
    check(&store_program, &stored);

    let nba = vec![
        ir::Insn::new(ir::Op::Const, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemStoreNba, [0, 0, 1, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let nba_program = packed_program(Vec::new(), 2, nba, mem.clone());
    let nba_run = refcpu::run_lane(&nba_program, &[], 1);
    assert_eq!(nba_run.mem[2], 0x5A);
    check(&nba_program, &nba_run);

    let from_sig = vec![
        ir::Insn::new(ir::Op::Const, [0, 2, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemStoreNbaFromSig, [0, 0, 0, 2, 8, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let from_sig_program =
        packed_program(vec![ir::Signal::new(8, false)], 3, from_sig, mem.clone());
    let from_sig_run = refcpu::run_lane(&from_sig_program, &[], 1);
    assert_eq!(from_sig_run.mem[2], 0x5A);
    check(&from_sig_program, &from_sig_run);

    let source = vec![ir::Signal::new(8, false), ir::Signal::new(8, false)];
    let nba_from_elem = vec![
        ir::Insn::new(ir::Op::Const, [0, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [1, 0, u32::MAX, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::NbaFromElem, [0, 0, 1, 0xFF, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let source_program = packed_program(source, 1, nba_from_elem, mem);
    let source_run = refcpu::run_lane(&source_program, &[], 1);
    assert_eq!(source_run.signals[0], 0x22);
    check(&source_program, &source_run);
}

#[test]
fn wide_packed_ram_load_blocking_store_matches_reference() {
    device();
    for width in [96u32, 100, 128] {
        let words = ir::words_for(width);
        let count = 2u32;
        let mut mem_init = Vec::new();
        for cell in 0..count {
            for word in 0..words {
                mem_init.push(((cell * words + word + 1) as u32).wrapping_mul(0x0101_0101));
            }
        }

        let check = |program: &ir::Program, init: &[u32], reference: &refcpu::RefRun| {
            let (batch, _info) = driver::run_batch_with(
                program,
                &[init.to_vec()],
                1,
                2,
                2,
                driver::Placement::Memory,
            )
            .expect("wide packed RAM GPU batch");
            assert!(
                driver::run_batch_with(
                    program,
                    &[Vec::new()],
                    1,
                    2,
                    2,
                    driver::Placement::Private,
                )
                .is_err(),
                "wide packed RAM must refuse Private placement"
            );
            assert_eq!(
                batch.lanes[0].status,
                reference.outcome.expect("reference outcome").status,
                "wide packed RAM status differs"
            );
            assert_eq!(
                batch.lane_signals(0),
                reference.signals,
                "wide packed signals differ"
            );
            assert_eq!(
                batch.lane_mem(0),
                reference.mem,
                "wide packed RAM image differs"
            );
        };

        for idx in 0..count {
            let signals = vec![ir::Signal::new(width, false); 3];
            let load = vec![
                ir::Insn::new(ir::Op::Const, [1, idx, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::WElemLoad, [0, 1, 0, width, 0, 0, 0]),
                ir::Insn::new(ir::Op::WStore, [0, 0, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::Halt, [0; 7]),
            ];
            let load_program =
                wide_packed_program(signals, width, count, 2, load, mem_init.clone());
            let load_init = direct_init(&load_program, 0xA55A);
            let load_reference = refcpu::run_lane(&load_program, &load_init, 2);
            check(&load_program, &load_init, &load_reference);

            let store_signals = vec![ir::Signal::new(width, false); 3];
            let store = vec![
                ir::Insn::new(ir::Op::WLoadSig, [0, 2, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::Const, [1, idx, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::WElemStore, [0, 1, 0, width, 0, 0, 0]),
                ir::Insn::new(ir::Op::Halt, [0; 7]),
            ];
            let store_program =
                wide_packed_program(store_signals, width, count, 2, store, mem_init.clone());
            let store_init = direct_init(&store_program, 0xA55A);
            let store_reference = refcpu::run_lane(&store_program, &store_init, 2);
            check(&store_program, &store_init, &store_reference);

            let nba_signals = vec![ir::Signal::new(width, false); 3];
            let nba = vec![
                ir::Insn::new(ir::Op::WLoadSig, [0, 2, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::WElemStoreNba, [0, 1, 0, width, 0, 0, 0]),
                ir::Insn::new(ir::Op::Halt, [0; 7]),
            ];
            let nba_program =
                wide_packed_program(nba_signals, width, count, 2, nba, mem_init.clone());
            let nba_init = direct_init(&nba_program, 0xA55A);
            let nba_reference = refcpu::run_lane(&nba_program, &nba_init, 2);
            check(&nba_program, &nba_init, &nba_reference);

            let from_signals = vec![
                ir::Signal::new(width, false),
                ir::Signal::new(width, false),
                ir::Signal::new(width, false),
                ir::Signal::new(32, false),
            ];
            let from = vec![
                ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0, 0, 0]),
                ir::Insn::new(ir::Op::WNbaFromElem, [0, 2, 3, width, 1, 0, 0]),
                ir::Insn::new(ir::Op::Halt, [0; 7]),
            ];
            let from_program =
                wide_packed_program(from_signals, width, count, 1, from, mem_init.clone());
            let mut from_init = direct_init(&from_program, 0xA55A);
            from_init[from_program.signals[3].offset as usize] = idx;
            let from_reference = refcpu::run_lane(&from_program, &from_init, 2);
            check(&from_program, &from_init, &from_reference);
        }
    }
}

#[test]
fn four_state_wide_element_masks_match_memory_kernel() {
    device();
    let width = 65u32;
    let count = 2u32;
    let words = ir::words_for(width);
    let mem_init = vec![0x1111_1111u32, 0x2222_2222, 0x3333_3333, 0, 0, 0];
    let mem_xz_init = vec![0x0000_FFFFu32, 0x0000_00FF, 0x0000_0012, 0, 0, 0];
    let sig_xz_init = vec![0u32; 2 * words as usize];
    let packed_desc = vec![ir::ELEM_PACKED_FLAG, 0, count - 1, width];
    let signal_desc = vec![0u32, 0, 0, width];

    let ram_insns = vec![
        ir::Insn::new(ir::Op::Const, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WElemLoad, [0, 0, 1, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::WElemStore, [0, 0, 1, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let ram_program = wide_four_state_packed_program(
        vec![ir::Signal::new(width, false); 2],
        width,
        count,
        2,
        ram_insns,
        packed_desc.clone(),
        mem_init.clone(),
        sig_xz_init.clone(),
        mem_xz_init.clone(),
    );
    let ram_init = direct_init(&ram_program, 7);
    assert_four_state_memory_matches(&ram_program, &ram_init, "wide element RAM mask copy");

    let signal_insns = vec![
        ir::Insn::new(ir::Op::Const, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WElemLoad, [0, 0, 1, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::WElemStore, [0, 0, 1, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let signal_program = wide_four_state_packed_program(
        vec![ir::Signal::new(width, false); 2],
        width,
        count,
        2,
        signal_insns,
        signal_desc,
        mem_init.clone(),
        sig_xz_init.clone(),
        mem_xz_init.clone(),
    );
    let signal_init = direct_init(&signal_program, 7);
    assert_four_state_memory_matches(
        &signal_program,
        &signal_init,
        "wide element signal mask copy",
    );

    let unknown_index_insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WElemLoad, [0, 0, 1, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::WStore, [0, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let mut unknown_sig_xz = sig_xz_init.clone();
    unknown_sig_xz[words as usize..].fill(0xFF);
    let unknown_index_program = wide_four_state_packed_program(
        vec![ir::Signal::new(width, false); 2],
        width,
        1,
        2,
        unknown_index_insns,
        packed_desc.clone(),
        vec![0; words as usize],
        unknown_sig_xz,
        vec![0; words as usize],
    );
    let unknown_index_init = direct_init(&unknown_index_program, 7);
    assert_four_state_memory_matches(
        &unknown_index_program,
        &unknown_index_init,
        "wide element unknown index poisons destination",
    );
}

#[test]
fn four_state_wide_nba_masks_match_memory_kernel() {
    device();
    let width = 65u32;
    let count = 2u32;
    let words = ir::words_for(width);
    let mem_init = vec![0x1111_1111u32, 0x2222_2222, 0x3333_3333, 0, 0, 0];
    let mem_xz_init = vec![0x0000_FFFFu32, 0x0000_00FF, 0x0000_0012, 0, 0, 0];
    let packed_desc = vec![ir::ELEM_PACKED_FLAG, 0, count - 1, width];
    let signal_desc = vec![0u32, 0, 0, width];

    let mut source_sig_xz = vec![0u32; 2 * words as usize];
    source_sig_xz[words as usize..].fill(0xFF);
    let ram_nba_insns = vec![
        ir::Insn::new(ir::Op::WLoadSig, [0, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WElemStoreNba, [0, 0, 0, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let ram_nba_program = wide_four_state_packed_program(
        vec![ir::Signal::new(width, false); 2],
        width,
        count,
        2,
        ram_nba_insns,
        packed_desc.clone(),
        mem_init.clone(),
        source_sig_xz.clone(),
        mem_xz_init.clone(),
    );
    let ram_nba_init = direct_init(&ram_nba_program, 7);
    assert_four_state_memory_matches(
        &ram_nba_program,
        &ram_nba_init,
        "wide NBA packed register mask snapshot",
    );

    let mut signal_sig_xz = vec![0u32; 3 * words as usize];
    signal_sig_xz[words as usize..2 * words as usize].fill(0xFF);
    let signal_nba_insns = vec![
        ir::Insn::new(ir::Op::WLoadSig, [0, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WElemStoreNba, [0, 0, 0, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let signal_nba_program = wide_four_state_packed_program(
        vec![ir::Signal::new(width, false); 3],
        width,
        count,
        2,
        signal_nba_insns,
        signal_desc,
        mem_init.clone(),
        signal_sig_xz,
        mem_xz_init.clone(),
    );
    let signal_nba_init = direct_init(&signal_nba_program, 7);
    assert_four_state_memory_matches(
        &signal_nba_program,
        &signal_nba_init,
        "wide NBA signal register mask snapshot",
    );

    let from_packed_insns = vec![
        ir::Insn::new(ir::Op::Const, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [3, 0, u32::MAX, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WNbaFromElem, [0, 2, 3, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let from_packed_program = wide_four_state_packed_program(
        vec![ir::Signal::new(width, false); 4],
        width,
        count,
        2,
        from_packed_insns,
        packed_desc.clone(),
        mem_init.clone(),
        vec![0; 4 * words as usize],
        mem_xz_init.clone(),
    );
    let from_packed_init = direct_init(&from_packed_program, 7);
    assert_four_state_memory_matches(
        &from_packed_program,
        &from_packed_init,
        "wide NBA packed source mask snapshot",
    );

    let mut unknown_index_sig_xz = vec![0u32; 4 * words as usize];
    unknown_index_sig_xz[3 * words as usize..].fill(0xFF);
    let unknown_from_insns = vec![
        ir::Insn::new(ir::Op::WNbaFromElem, [0, 2, 3, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let unknown_from_program = wide_four_state_packed_program(
        vec![ir::Signal::new(width, false); 4],
        width,
        count,
        2,
        unknown_from_insns,
        packed_desc,
        vec![0; 2 * words as usize],
        unknown_index_sig_xz,
        vec![0; 2 * words as usize],
    );
    let unknown_from_init = direct_init(&unknown_from_program, 7);
    assert_four_state_memory_matches(
        &unknown_from_program,
        &unknown_from_init,
        "wide NBA unknown index poisons destination",
    );

    let unknown_store_insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::WElemStoreNba, [0, 0, 0, width, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let unknown_store_program = wide_four_state_packed_program(
        vec![ir::Signal::new(width, false); 2],
        width,
        1,
        2,
        unknown_store_insns,
        vec![0u32, 0, 0, width],
        vec![0; words as usize],
        source_sig_xz,
        vec![0; words as usize],
    );
    let unknown_store_init = direct_init(&unknown_store_program, 7);
    assert_four_state_memory_matches(
        &unknown_store_program,
        &unknown_store_init,
        "wide NBA unknown index drops pending store",
    );
}

/// A packed-RAM slot above the old 16-bit NBA target field must decode to the
/// same segment and cell in `refcpu` and the Memory kernel.
#[test]
fn packed_ram_slot_beyond_sixteen_bits_matches_memory() {
    device();
    let count = 65_537u32;
    let mem_init: Vec<u32> = (0..count).map(|cell| cell & 0xFF).collect();
    let slot = count - 1;
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [0, slot, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemStoreNba, [0, 0, 1, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let program = packed_program(Vec::new(), 2, insns, mem_init);
    let reference = refcpu::run_lane(&program, &[], 1);
    assert_eq!(reference.mem[slot as usize], 0x5A);

    let (batch, _info) =
        driver::run_batch_with(&program, &[Vec::new()], 1, 1, 1, driver::Placement::Memory)
            .expect("large packed RAM GPU batch");
    assert_eq!(
        batch.lanes[0].status,
        reference.outcome.expect("reference outcome").status,
        "large packed RAM status differs"
    );
    assert_eq!(
        batch.lane_mem(0),
        reference.mem,
        "large packed RAM image differs"
    );
}

/// Two packed-RAM segments must keep their segment-local slots separate through
/// the CPU oracle and the Memory kernel's segment-major RAM image.
#[test]
fn packed_ram_multiple_segments_remain_isolated_on_memory() {
    device();
    let signals = vec![ir::Signal::new(8, false), ir::Signal::new(8, false)];
    let insns = vec![
        ir::Insn::new(ir::Op::Const, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemLoad, [0, 0, 1, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [0, 1, u32::MAX, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [0, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemStore, [4, 0, 1, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [0, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemLoad, [4, 0, 1, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [1, 1, u32::MAX, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let seg = |count: u32| ir::MemSeg {
        base: 0,
        count,
        width: 8,
        mask: 0xFF,
    };
    let mut program = ir::Program {
        insns,
        blocks: vec![ir::Block {
            start: 0,
            len: 10,
            kind: ir::BlockKind::Clocked,
            clock_sig: 0,
            edge: 1,
            event: 0,
        }],
        num_regs: 2,
        signals,
        nba_cap: 4,
        nba_words: 0,
        max_settle: ir::MAX_SETTLE,
        reg_words: 0,
        sig_stride: 0,
        const_words: Vec::new(),
        jump_words: Vec::new(),
        elem_words: vec![
            ir::ELEM_PACKED_FLAG | 0,
            0,
            1,
            0xFF,
            ir::ELEM_PACKED_FLAG | 1,
            0,
            1,
            0xFF,
        ],
        mem_segs: vec![seg(2), seg(2)],
        mem_init: vec![0x11, 0x22, 0x33, 0x44],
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
    program
        .validate()
        .expect("two-segment packed program metadata");

    let init = direct_init(&program, 0xA55A);
    let reference = refcpu::run_lane(&program, &init, 2);
    let (batch, _info) =
        driver::run_batch_with(&program, &[init], 1, 2, 2, driver::Placement::Memory)
            .expect("two-segment packed RAM GPU batch");

    assert_eq!(
        batch.lanes[0].status,
        reference.outcome.expect("reference outcome").status,
        "two-segment packed RAM status differs"
    );
    assert_eq!(
        batch.lane_signals(0),
        reference.signals,
        "two-segment packed RAM signal image differs"
    );
    assert_eq!(
        batch.lane_mem(0),
        reference.mem,
        "two-segment packed RAM image differs"
    );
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
    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let (gpu, cpu, _design) = diff_against_cpu_with(src, 4, placement);
        assert_agree(&gpu, &cpu);
    }
}

/// Two distinct arrays split across a clocked load/store block. Each block
/// owns its element descriptor; the assembly step must shift the second
/// block's pool base, otherwise the store would resolve to the first block's
/// descriptor and write the wrong array. Registered reads keep this test on
/// the supported clocked packed-RAM path; combinational packed-RAM reads are
/// intentionally rejected by admission.
#[test]
fn rtl_two_arrays_pool_offset_matches_cpu_on_both_placements() {
    device();
    let src = r#"
module top;
  reg clk = 0;
  reg [1:0] idx = 0;
  reg [7:0] data = 8'h5A;
  reg [7:0] out_a = 8'h00;
  reg [7:0] out_b = 8'h00;
  reg [7:0] mem_a [0:3] = '{8'h11, 8'h22, 8'h33, 8'h44};
  reg [7:0] mem_b [0:3] = '{8'h00, 8'h00, 8'h00, 8'h00};

  always @(posedge clk) begin
    out_a <= mem_a[idx];
    out_b <= mem_b[idx];
    mem_b[idx] <= data;
  end
  always #1 clk = ~clk;
endmodule
"#;
    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let (gpu, cpu, _design) = diff_against_cpu_with(src, 4, placement);
        assert_agree(&gpu, &cpu);
    }
}

/// Scalar fused gates retain bit-level source/destination references. The
/// extraction path must preserve neighboring destination bits and support bit
/// selects above word 0 through the wide-signal extraction/window-store ops.
#[test]
fn rtl_fused_scalar_gates_and_wide_bit_refs_match_cpu() {
    device();
    let src = with_clock(
        r#"
  reg [3:0] a = 4'b0101;
  reg [3:0] b = 4'b1010;
  reg sel = 1'b1;
  reg [63:0] wide = 64'h0123_4567_89ab_cdef;
  wire and_bit = a[0] & b[0];
  wire or_bit = a[1] | b[1];
  wire xor_bit = a[2] ^ b[2];
  wire not_bit = ~a[3];
  wire mux_bit = sel ? a[0] : b[1];
  wire wide_and = wide[60] & a[0];
  wire wide_or = wide[33] | b[1];
  wire [63:0] wide_out;
  assign wide_out[40] = wide[33] | b[1];
  wire [3:0] gated;
  assign gated[0] = and_bit;
  assign gated[1] = or_bit;
  assign gated[2] = xor_bit;
  assign gated[3] = not_bit;
  reg [3:0] cnt = 0;
  always @(posedge clk) cnt <= cnt + 4'd1;
"#,
        4,
    );

    let sim0 = xezim::simulate(&src, 0).expect("elaboration");
    let design = sim0.gpu_design();
    assert!(
        design.rejected.is_empty(),
        "fused gate design was refused:\n{}",
        design.capability_report()
    );

    let start = cpu_by_name(&sim0, &design);
    let mut init: Vec<u32> = design
        .names
        .iter()
        .map(|name| start.get(name).copied().unwrap_or(0))
        .collect();
    // `cpu_by_name` keeps only the low u32 of a wide Value. The test needs bit
    // 33 of a 64-bit constant, so seed the high word through its signal offset.
    let wide_id = design
        .names
        .iter()
        .position(|name| name == "wide")
        .expect("wide signal missing");
    let wide_offset = design.program.signals[wide_id].offset as usize;
    init[wide_offset + 1] = 0x0123_4567;

    let sim1 = xezim::simulate(&src, max_time(4)).expect("cpu simulation");
    let cpu = cpu_by_name(&sim1, &design);

    let gpu_scalar = |values: &[u32], name: &str| {
        let id = design
            .names
            .iter()
            .position(|candidate| candidate == name)
            .unwrap_or_else(|| panic!("missing GPU signal {name}"));
        let offset = design.program.signals[id].offset as usize;
        values[offset]
    };
    let gpu_bit = |values: &[u32], name: &str, bit: u32| {
        let id = design
            .names
            .iter()
            .position(|candidate| candidate == name)
            .unwrap_or_else(|| panic!("missing GPU signal {name}"));
        let offset = design.program.signals[id].offset as usize + (bit / 32) as usize;
        (values[offset] >> (bit % 32)) & 1
    };

    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let (gpu_vals, outcome) = run_one_with(&design, &init, 4, placement);
        assert!(
            outcome.is_ok(),
            "{placement:?} lane faulted: {}",
            outcome.describe()
        );
        assert_eq!(outcome.cycles, 4, "{placement:?} stopped early");
        for name in [
            "and_bit", "or_bit", "xor_bit", "not_bit", "mux_bit", "gated", "wide_and", "wide_or",
        ] {
            assert_eq!(
                gpu_scalar(&gpu_vals, name),
                cpu[name],
                "{placement:?} {name} mismatch"
            );
        }
        assert_eq!(gpu_scalar(&gpu_vals, "and_bit"), 0);
        assert_eq!(gpu_scalar(&gpu_vals, "or_bit"), 1);
        assert_eq!(gpu_scalar(&gpu_vals, "xor_bit"), 1);
        assert_eq!(gpu_scalar(&gpu_vals, "not_bit"), 1);
        assert_eq!(gpu_scalar(&gpu_vals, "mux_bit"), 1);
        assert_eq!(gpu_scalar(&gpu_vals, "gated"), 0b1110);
        assert_eq!(gpu_scalar(&gpu_vals, "wide_and"), 0);
        assert_eq!(gpu_scalar(&gpu_vals, "wide_or"), 1);
        assert_eq!(
            gpu_bit(&gpu_vals, "wide_out", 40),
            1,
            "{placement:?} high wide destination bit mismatch"
        );
    }

    let has_op = |op: ir::Op| design.program.insns.iter().any(|insn| insn.op == op.code());
    assert!(has_op(ir::Op::And), "fused AND was not re-encoded");
    assert!(has_op(ir::Op::Or), "fused OR was not re-encoded");
    assert!(has_op(ir::Op::Xor), "fused XOR was not re-encoded");
    assert!(has_op(ir::Op::Sel), "fused MUX was not re-encoded");
    assert!(
        has_op(ir::Op::SigBitWide),
        "wide source bit was not extracted through SigBitWide"
    );
    assert!(
        has_op(ir::Op::RangeStoreW),
        "wide destination bit was not stored through RangeStoreW"
    );
}

/// An uninitialized fixed array is two-state storage in this backend: its time-zero
/// image is zero-filled; a signal with no blocking or NBA driver still remains refused.
#[test]
fn rtl_uninitialized_array_storage_admitted_on_both_placements() {
    device();
    let src = r#"
module top;
  reg clk = 0;
  logic [2:0] idx = 0;
  logic [7:0] data = 8'h5A;
  logic [7:0] mem [0:7];
  logic [7:0] out = 0;

  always_ff @(posedge clk) begin
    mem[idx] <= data;
    out <= mem[idx ^ 3'd1];
    idx <= idx + 3'd1;
  end
  always #5 clk = ~clk;
endmodule
"#;
    let cycles = 6u32;
    let sim = xezim::simulate(src, 0).expect("elaboration");
    let design = sim.gpu_design();
    assert!(
        design.rejected.is_empty(),
        "uninitialized array design was refused:\n{}",
        design.capability_report()
    );
    let start = cpu_by_name(&sim, &design);
    let init: Vec<u32> = design
        .names
        .iter()
        .map(|name| start.get(name).copied().unwrap_or(0))
        .collect();
    let reference = refcpu::run_lane(&design.program, &init, cycles);

    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let (values, outcome) = run_one_with(&design, &init, cycles, placement);
        assert_eq!(
            outcome.status,
            reference.outcome.as_ref().unwrap().status,
            "{placement:?}: status differs"
        );
        assert_eq!(
            values, reference.signals,
            "{placement:?}: lane image differs from reference"
        );
    }
}

/// An uninitialized packed-arena RAM uses the same two-state zero-fill policy as
/// ordinary array cells: initial X/Z cells start at zero, and combinational RAM
/// accesses remain outside this backend. Packed programs are Memory-only.
#[test]
fn rtl_uninitialized_packed_ram_storage_admitted_on_memory() {
    device();
    let old_threshold = std::env::var("XEZIM_PACKED_MEM_MIN_CELLS").ok();
    unsafe { std::env::set_var("XEZIM_PACKED_MEM_MIN_CELLS", "1") };
    let src = r#"
module top;
  reg clk = 0;
  logic [3:0] idx = 0;
  logic [7:0] data = 8'h5A;
  logic [7:0] mem [0:15];
  logic [7:0] out = 0;

  always_ff @(posedge clk) begin
    mem[idx] <= data;
    out <= mem[idx ^ 4'd1];
    idx <= idx + 4'd1;
  end
  always #5 clk = ~clk;
endmodule
"#;
    let sim = xezim::simulate(src, 0).expect("elaboration");
    match old_threshold {
        Some(value) => unsafe { std::env::set_var("XEZIM_PACKED_MEM_MIN_CELLS", value) },
        None => unsafe { std::env::remove_var("XEZIM_PACKED_MEM_MIN_CELLS") },
    }

    let design = sim.gpu_design();
    assert!(
        design.rejected.is_empty(),
        "uninitialized packed RAM design was refused:\n{}",
        design.capability_report()
    );
    assert!(
        !design.program.mem_segs.is_empty(),
        "test array was not placed in the packed arena"
    );

    let cycles = 6u32;
    let start = cpu_by_name(&sim, &design);
    let init: Vec<u32> = design
        .names
        .iter()
        .map(|name| start.get(name).copied().unwrap_or(0))
        .collect();
    let reference = refcpu::run_lane(&design.program, &init, cycles);

    let (values, outcome) = run_one_with(&design, &init, cycles, driver::Placement::Memory);
    assert_eq!(
        outcome.status,
        reference.outcome.as_ref().unwrap().status,
        "status differs"
    );
    assert_eq!(
        values, reference.signals,
        "lane image differs from reference"
    );
}

/// NBA-written scalar flops are two-state storage too: the device image starts
/// them at zero, while a truly undriven signal remains rejected.
#[test]
fn rtl_uninitialized_nba_flop_storage_admitted_on_both_placements() {
    device();
    let src = r#"
module top;
  reg clk = 0;
  logic [7:0] din = 8'hA5;
  logic [7:0] r0;
  logic [7:0] r1;
  logic [7:0] dout;

  always_ff @(posedge clk) begin
    r0 <= din;
    r1 <= r0 ^ din;
    dout <= r1;
  end
  always #5 clk = ~clk;
endmodule
"#;
    let cycles = 6u32;
    let sim = xezim::simulate(src, 0).expect("elaboration");
    let design = sim.gpu_design();
    assert!(
        design.rejected.is_empty(),
        "uninitialized NBA flop design was refused:\n{}",
        design.capability_report()
    );

    let start = cpu_by_name(&sim, &design);
    let init: Vec<u32> = design
        .names
        .iter()
        .map(|name| start.get(name).copied().unwrap_or(0))
        .collect();
    let reference = refcpu::run_lane(&design.program, &init, cycles);

    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let (values, outcome) = run_one_with(&design, &init, cycles, placement);
        assert_eq!(
            outcome.status,
            reference.outcome.as_ref().unwrap().status,
            "{placement:?}: status differs"
        );
        assert_eq!(
            values, reference.signals,
            "{placement:?}: lane image differs from reference"
        );
    }
}

/// The raw driver entry must not bypass program-local kernel bounds. A
/// `Design` carries block-level rejections; this regression covers the RAM
/// descriptor/initial-image ABI that `Program::validate` owns.
#[test]
fn raw_driver_refuses_invalid_program_metadata_before_dispatch() {
    let mut program = packed_program(vec![ir::Signal::new(8, false)], 0, Vec::new(), vec![0]);
    program.mem_init = Vec::new();

    let err = match driver::run_batch_with(&program, &[], 1, 1, 1, driver::Placement::Memory) {
        Ok(_) => panic!("invalid program was dispatched"),
        Err(err) => err,
    };
    match err {
        driver::GpuError::Rejected(_) => {}
        other => panic!("expected a rejected program, got {other:?}"),
    }
}

#[test]
fn raw_driver_refuses_batch_above_default_lane_capacity() {
    let program = packed_program(vec![ir::Signal::new(8, false)], 0, Vec::new(), vec![0]);
    let err = match driver::run_batch_with(
        &program,
        &[],
        ir::DEFAULT_MAX_LANES + 1,
        1,
        1,
        driver::Placement::Memory,
    ) {
        Ok(_) => panic!("an oversized lane batch was dispatched"),
        Err(err) => err,
    };
    assert!(matches!(err, driver::GpuError::Limits(_)), "{err:?}");
}

#[test]
fn raw_driver_refuses_batch_above_cycle_budget() {
    let program = packed_program(vec![ir::Signal::new(8, false)], 0, Vec::new(), vec![0]);
    let err = match driver::run_batch_with(
        &program,
        &[],
        1,
        ir::MAX_BATCH_CYCLES + 1,
        1,
        driver::Placement::Memory,
    ) {
        Ok(_) => panic!("an oversized cycle batch was dispatched"),
        Err(err) => err,
    };
    assert!(matches!(err, driver::GpuError::Limits(_)), "{err:?}");
}

#[test]
fn raw_driver_refuses_zero_chunk_cycles_and_extra_init_images() {
    let program = packed_program(vec![ir::Signal::new(8, false)], 0, Vec::new(), vec![0]);
    let zero_chunk = match driver::run_batch_with(&program, &[], 1, 1, 0, driver::Placement::Memory)
    {
        Ok(_) => panic!("a zero-chunk batch was dispatched"),
        Err(err) => err,
    };
    assert!(
        matches!(zero_chunk, driver::GpuError::Empty(_)),
        "{zero_chunk:?}"
    );

    let extra_init = match driver::run_batch_with(
        &program,
        &[Vec::new(), Vec::new()],
        1,
        1,
        1,
        driver::Placement::Memory,
    ) {
        Ok(_) => panic!("a batch with extra initial images was dispatched"),
        Err(err) => err,
    };
    assert!(
        matches!(extra_init, driver::GpuError::Empty(_)),
        "{extra_init:?}"
    );
}

#[test]
fn cpu_baseline_manifest_is_deterministic_and_roundtrips() {
    let program = packed_program(vec![ir::Signal::new(8, false)], 0, Vec::new(), vec![0x34]);
    let inits = vec![vec![0x11u32], vec![0x22u32]];
    let first = manifest::cpu_baseline(&program, &inits, 3, 3, 0).expect("CPU baseline manifest");
    let again =
        manifest::cpu_baseline(&program, &inits, 3, 3, 0).expect("repeat CPU baseline manifest");
    assert_eq!(first, again);
    assert_eq!(first.program_hash, manifest::program_hash(&program));
    assert!(first.lanes.iter().all(|lane| lane.state_hash != 0));

    let json = serde_json::to_string(&first).expect("manifest JSON");
    let restored: manifest::BatchManifest =
        serde_json::from_str(&json).expect("manifest JSON roundtrip");
    assert_eq!(first, restored);

    let manifest_path = std::env::temp_dir().join(format!(
        "xezim-baseline-{}-{}.json",
        std::process::id(),
        line!()
    ));
    first.save(&manifest_path).expect("save baseline manifest");
    let restored_from_file =
        manifest::BatchManifest::load(&manifest_path).expect("reload baseline manifest from file");
    assert_eq!(first, restored_from_file);
    restored_from_file
        .verify()
        .expect("reloaded manifest is internally consistent");

    let mut corrupted_state = restored_from_file.clone();
    corrupted_state.lanes[0].status ^= 1;
    assert!(corrupted_state.verify().is_err());

    let mut corrupted_result = restored_from_file.clone();
    corrupted_result.result_hash ^= 1;
    assert!(corrupted_result.verify().is_err());

    let mut corrupted_abi = restored_from_file.clone();
    corrupted_abi.abi = 0;
    assert!(corrupted_abi.verify().is_err());

    let _ = std::fs::remove_file(&manifest_path);

    let other_cycles =
        manifest::cpu_baseline(&program, &inits, 4, 4, 0).expect("different-cycle baseline");
    assert_ne!(first.result_hash, other_cycles.result_hash);

    let other_seed = manifest::cpu_baseline(&program, &inits, 3, 3, 7).expect("seeded baseline");
    assert_eq!(
        first
            .lanes
            .iter()
            .map(|lane| lane.state_hash)
            .collect::<Vec<_>>(),
        other_seed
            .lanes
            .iter()
            .map(|lane| lane.state_hash)
            .collect::<Vec<_>>()
    );
    assert_ne!(first.input_hash, other_seed.input_hash);
}

#[test]
fn preloaded_pokes_and_checks_run_in_cycle_order_in_cpu_oracle() {
    let program = packed_program(vec![ir::Signal::new(8, false)], 0, Vec::new(), vec![0x34]);
    let commands = vec![
        commands::Command::Poke {
            cycle: 0,
            signal: 0,
            word: 0,
            value: 0x22,
            mask: 0xFF,
        },
        commands::Command::Check {
            cycle: 1,
            signal: 0,
            word: 0,
            expected: 0x22,
            mask: 0xFF,
        },
    ];
    commands::validate(&program, &commands, 2).expect("valid command stream");

    let run = refcpu::run_lane_with_commands(&program, &[0x11], 2, &commands);
    assert!(run.check_failures.is_empty());
    assert_eq!(run.signals, vec![0x22]);

    let bad_cycle = [commands::Command::Check {
        cycle: 2,
        signal: 0,
        word: 0,
        expected: 0x22,
        mask: 0xFF,
    }];
    assert!(commands::validate(&program, &bad_cycle, 2).is_err());

    let empty_mask = [commands::Command::Poke {
        cycle: 0,
        signal: 0,
        word: 0,
        value: 0x22,
        mask: 0,
    }];
    assert!(commands::validate(&program, &empty_mask, 2).is_err());
}

#[test]
fn device_pokes_and_checks_match_cpu_oracle_in_both_placements() {
    device();
    let program = direct_program(
        vec![ir::Signal::new(8, false)],
        0,
        vec![ir::Insn::new(ir::Op::Halt, [0; 7])],
        Vec::new(),
    );
    let init = vec![0x11u32];
    let ok_commands = vec![
        commands::Command::Poke {
            cycle: 0,
            signal: 0,
            word: 0,
            value: 0x22,
            mask: 0xFF,
        },
        commands::Command::Check {
            cycle: 1,
            signal: 0,
            word: 0,
            expected: 0x22,
            mask: 0xFF,
        },
    ];
    let ok_reference = refcpu::run_lane_with_commands(&program, &init, 2, &ok_commands);
    let bad_commands = vec![
        commands::Command::Poke {
            cycle: 0,
            signal: 0,
            word: 0,
            value: 0x22,
            mask: 0xFF,
        },
        commands::Command::Check {
            cycle: 1,
            signal: 0,
            word: 0,
            expected: 0x33,
            mask: 0xFF,
        },
    ];
    let bad_reference = refcpu::run_lane_with_commands(&program, &init, 2, &bad_commands);
    let chunk_commands = vec![
        commands::Command::Poke {
            cycle: 0,
            signal: 0,
            word: 0,
            value: 0x22,
            mask: 0xFF,
        },
        commands::Command::Check {
            cycle: 1,
            signal: 0,
            word: 0,
            expected: 0x33,
            mask: 0xFF,
        },
        commands::Command::Check {
            cycle: 3,
            signal: 0,
            word: 0,
            expected: 0x44,
            mask: 0xFF,
        },
    ];
    let chunk_reference = refcpu::run_lane_with_commands(&program, &init, 4, &chunk_commands);

    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let design = Design {
            program: program.clone(),
            names: Vec::new(),
            rejected: Vec::new(),
            notes: Vec::new(),
        };
        let (ok_batch, _info) = design
            .run_batch_with_commands(&[init.clone()], 1, 2, 2, placement, &ok_commands)
            .expect("GPU command batch");
        assert_eq!(ok_batch.lane_signals(0), ok_reference.signals);
        assert_eq!(
            ok_batch.check_failures,
            vec![ok_reference.check_failures.clone()]
        );

        let (bad_batch, _info) = design
            .run_batch_with_commands(&[init.clone()], 1, 2, 2, placement, &bad_commands)
            .expect("GPU failing-check batch");
        assert_eq!(bad_batch.lane_signals(0), bad_reference.signals);
        assert_eq!(
            bad_batch.check_failures,
            vec![bad_reference.check_failures.clone()]
        );

        let (chunk_batch, _info) = design
            .run_batch_with_commands(&[init.clone()], 1, 4, 2, placement, &chunk_commands)
            .expect("GPU chunked failing-check batch");
        assert_eq!(chunk_batch.lane_signals(0), chunk_reference.signals);
        assert_eq!(
            chunk_batch.check_failures,
            vec![chunk_reference.check_failures.clone()]
        );
    }
}

fn event_counter_insns(count_sig: u32) -> Vec<ir::Insn> {
    vec![
        ir::Insn::new(ir::Op::LoadSig, [0, count_sig, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [1, 1, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Add, [0, 0, 1, 0xFF, 0, 0, 0]),
        ir::Insn::new(ir::Op::StoreNba, [count_sig, 0, 0, 0xFF, 0, 0, 0]),
    ]
}

fn event_scheduler_program() -> ir::Program {
    let signals = vec![
        ir::Signal::new(1, false), // 0: clk_a
        ir::Signal::new(1, false), // 1: clk_b
        ir::Signal::new(1, false), // 2: async reset
        ir::Signal::new(8, false), // 3: count_a
        ir::Signal::new(8, false), // 4: count_b
        ir::Signal::new(8, false), // 5: reset-event count
    ];
    let mut insns = Vec::new();
    let mut blocks = Vec::new();
    for (idx, (clock_sig, count_sig, event)) in [
        (0u32, 3u32, 0u32),
        (1u32, 4u32, 0u32),
        (u32::MAX, 5u32, (2u32 & 0xFFFF) | (1u32 << 16)),
    ]
    .into_iter()
    .enumerate()
    {
        let start = insns.len() as u32;
        insns.extend(event_counter_insns(count_sig));
        blocks.push(ir::Block {
            start,
            len: 4,
            kind: ir::BlockKind::Clocked,
            clock_sig,
            edge: if clock_sig == u32::MAX { 0 } else { 1 },
            event,
        });
        let _ = idx;
    }

    let mut program = direct_program(signals, 2, insns, Vec::new());
    program.blocks = blocks;
    program
}

#[test]
fn event_scheduler_triggers_each_clock_and_reset_edge_in_both_kernels() {
    let program = event_scheduler_program();
    assert!(program.event_mode());
    assert_eq!(program.edge_state_words(), 2);

    let commands = vec![
        commands::Command::Poke {
            cycle: 1,
            signal: 0,
            word: 0,
            value: 1,
            mask: 1,
        },
        commands::Command::Poke {
            cycle: 2,
            signal: 1,
            word: 0,
            value: 1,
            mask: 1,
        },
        commands::Command::Poke {
            cycle: 3,
            signal: 0,
            word: 0,
            value: 0,
            mask: 1,
        },
        commands::Command::Poke {
            cycle: 3,
            signal: 1,
            word: 0,
            value: 0,
            mask: 1,
        },
        commands::Command::Poke {
            cycle: 4,
            signal: 0,
            word: 0,
            value: 1,
            mask: 1,
        },
        commands::Command::Poke {
            cycle: 5,
            signal: 2,
            word: 0,
            value: 1,
            mask: 1,
        },
        commands::Command::Poke {
            cycle: 6,
            signal: 1,
            word: 0,
            value: 1,
            mask: 1,
        },
    ];
    commands::validate(&program, &commands, 7).expect("event waveform valid");

    let init = vec![0u32; 6];
    let reference = refcpu::run_lane_with_commands(&program, &init, 7, &commands);
    assert!(reference.check_failures.is_empty());
    assert_eq!(reference.signals, vec![1, 1, 1, 2, 2, 1]);

    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let (batch, _) = driver::run_batch_with_commands(
            &program,
            &[init.clone()],
            1,
            7,
            2,
            placement,
            &commands,
        )
        .expect("event scheduler GPU batch");
        assert_eq!(batch.lane_signals(0), reference.signals, "{placement:?}");
        assert_eq!(batch.check_failures, vec![reference.check_failures.clone()]);
    }
}

#[test]
fn event_scheduler_runs_active_reset_at_cycle_zero_without_edge() {
    let signals = vec![
        ir::Signal::new(1, false), // reset
        ir::Signal::new(8, false), // reset-event count
    ];
    let mut program = direct_program(signals, 2, event_counter_insns(1), Vec::new());
    program.blocks[0].kind = ir::BlockKind::Clocked;
    program.blocks[0].clock_sig = u32::MAX;
    program.blocks[0].edge = 0;
    program.blocks[0].event = ir::RESET_EDGE_POSEDGE << ir::EVENT_RESET_EDGE_SHIFT;
    assert!(program.event_mode());

    let init = vec![1u32, 0];
    let reference = refcpu::run_lane_with_commands(&program, &init, 2, &[]);
    assert_eq!(reference.signals, vec![1, 1]);

    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let (batch, _) =
            driver::run_batch_with_commands(&program, &[init.clone()], 1, 2, 1, placement, &[])
                .expect("initial reset GPU batch");
        assert_eq!(batch.lane_signals(0), reference.signals, "{placement:?}");
    }
}

#[test]
fn event_scheduler_handles_active_low_reset_release_and_reassertion() {
    let signals = vec![
        ir::Signal::new(1, false), // reset_n
        ir::Signal::new(8, false), // reset-event count
    ];
    let mut program = direct_program(signals, 2, event_counter_insns(1), Vec::new());
    program.blocks[0].kind = ir::BlockKind::Clocked;
    program.blocks[0].clock_sig = u32::MAX;
    program.blocks[0].edge = 0;
    program.blocks[0].event = ir::RESET_EDGE_NEGEDGE << ir::EVENT_RESET_EDGE_SHIFT;
    assert!(program.event_mode());

    let commands = vec![
        commands::Command::Poke {
            cycle: 2,
            signal: 0,
            word: 0,
            value: 1,
            mask: 1,
        },
        commands::Command::Poke {
            cycle: 3,
            signal: 0,
            word: 0,
            value: 0,
            mask: 1,
        },
    ];
    let init = vec![0u32, 0];
    let reference = refcpu::run_lane_with_commands(&program, &init, 4, &commands);
    assert_eq!(reference.signals, vec![0, 2]);

    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let (batch, _) = driver::run_batch_with_commands(
            &program,
            &[init.clone()],
            1,
            4,
            2,
            placement,
            &commands,
        )
        .expect("active-low reset GPU batch");
        assert_eq!(batch.lane_signals(0), reference.signals, "{placement:?}");
    }
}

#[test]
fn event_scheduler_treats_initial_unknown_reset_as_edge_history() {
    let mut program = event_scheduler_program();
    program.four_state = true;
    program.sig_xz_init = vec![1u32, 0, 0, 0, 0, 0];
    program.finalize();
    program.blocks[2].event =
        (2u32 & 0xFFFF) | (ir::RESET_EDGE_NEGEDGE << ir::EVENT_RESET_EDGE_SHIFT);

    let commands = vec![commands::Command::Poke {
        cycle: 1,
        signal: 2,
        word: 0,
        value: 0,
        mask: 1,
    }];
    commands::validate(&program, &commands, 2).expect("unknown-reset waveform valid");

    let init = vec![0u32; 6];
    let reference = refcpu::run_lane_with_commands(&program, &init, 2, &commands);
    assert_eq!(reference.signals, vec![0, 0, 0, 0, 0, 1]);

    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let (batch, _) = driver::run_batch_with_commands(
            &program,
            &[init.clone()],
            1,
            2,
            1,
            placement,
            &commands,
        )
        .expect("unknown reset edge GPU batch");
        assert_eq!(batch.lane_signals(0), reference.signals, "{placement:?}");
    }
}

#[test]
fn batch_timing_records_host_phases_without_mutating_results() {
    let program = direct_program(
        vec![ir::Signal::new(8, false)],
        0,
        vec![ir::Insn::new(ir::Op::Halt, [0; 7])],
        Vec::new(),
    );
    let design = Design {
        program,
        names: Vec::new(),
        rejected: Vec::new(),
        notes: Vec::new(),
    };

    let (batch, _info) = design
        .run_batch(&[vec![0x11u32]], 1, 2, 2)
        .expect("GPU timing batch");
    let timing = batch.timing;
    assert!(timing.total >= timing.init);
    assert!(timing.total >= timing.pipeline);
    assert!(timing.total >= timing.upload);
    assert!(timing.total >= timing.dispatch);
    assert!(timing.total >= timing.readback);
    assert!(timing.total >= timing.pipeline + timing.upload + timing.dispatch + timing.readback);
    assert_eq!(batch.lanes[0].cycles, 2);
}

/// The shader module, bind-group layout, pipeline layout and compute pipeline
/// are cached per placement and workgroup size: a second batch with the same
/// key reuses the cached pipeline instead of rebuilding it, while both batches
/// still produce identical lane results. No program descriptor or ABI hash
/// enters the key, and per-batch buffers/bind groups are still created fresh.
#[test]
fn cached_pipeline_objects_reused_per_placement() {
    let program = direct_program(
        vec![ir::Signal::new(8, false)],
        0,
        vec![ir::Insn::new(ir::Op::Halt, [0; 7])],
        Vec::new(),
    );
    let design = Design {
        program,
        names: Vec::new(),
        rejected: Vec::new(),
        notes: Vec::new(),
    };

    // Two batches on the Private placement: the first populates the cache,
    // the second must hit it. The Halt program has no register or NBA state,
    // so it fits the private bounds. Both batches use the same init vector;
    // the Halt kernel preserves the initialized signal, so equal inputs are
    // required before comparing lane outputs.
    let init = vec![vec![0x11u32]];
    let (first, _) = design
        .run_batch_with(&init, 1, 2, 2, driver::Placement::Private)
        .expect("first private batch");
    let (second, _) = design
        .run_batch_with(&init, 1, 2, 2, driver::Placement::Private)
        .expect("second private batch");
    assert_eq!(first.lanes[0].cycles, 2);
    assert_eq!(second.lanes[0].cycles, 2);
    assert_eq!(first.lane_signals(0), second.lane_signals(0));
    // The cache lives on the process-wide device, so an earlier test may
    // already have populated the Private slot; the second batch must reuse
    // whatever entry the first batch resolved. The explicit miss/hit flag
    // replaces wall-clock phase comparison, which is subject to scheduling
    // jitter.
    assert!(second.timing.pipeline_hit);

    // The Memory placement has its own cache entry; the kernel source differs,
    // so the Memory kernel is built separately from Private's. Only cycles are
    // asserted here: this batch uses a different init vector, so its preserved
    // signal must not be compared to the Private batches, and whether its slot
    // was already warm before this test depends on earlier binary-wide tests.
    let (memory, _) = design
        .run_batch_with(&[vec![0x33u32]], 1, 2, 2, driver::Placement::Memory)
        .expect("memory batch");
    assert_eq!(memory.lanes[0].cycles, 2);
}

/// A second batch with the same placement and workgroup size reuses the cached
/// pipeline; changing the workgroup size selects a separate pipeline entry.
#[test]
fn cached_pipeline_objects_reuse_workgroup_size_key() {
    let program = direct_program(
        vec![ir::Signal::new(8, false)],
        0,
        vec![ir::Insn::new(ir::Op::Halt, [0; 7])],
        Vec::new(),
    );
    let design = Design {
        program,
        names: Vec::new(),
        rejected: Vec::new(),
        notes: Vec::new(),
    };
    let init = vec![vec![0x11u32]];

    let (first, _) = driver::run_batch_with_workgroup(&design.program, &init, 1, 2, 2, 32)
        .expect("first 32-lane workgroup batch");
    let (second, _) = driver::run_batch_with_workgroup(&design.program, &init, 1, 2, 2, 32)
        .expect("second 32-lane workgroup batch");
    assert_eq!(first.lanes[0].cycles, 2);
    assert_eq!(second.lanes[0].cycles, 2);
    assert_eq!(first.lane_signals(0), second.lane_signals(0));
    assert!(second.timing.pipeline_hit);

    let (other, _) = driver::run_batch_with_workgroup(&design.program, &init, 1, 2, 2, 128)
        .expect("128-lane workgroup batch");
    assert_eq!(other.lanes[0].cycles, 2);
}

#[test]
fn manifest_records_preloaded_check_failures_and_command_input() {
    let program = packed_program(vec![ir::Signal::new(8, false)], 0, Vec::new(), vec![0x34]);
    let ok = vec![
        commands::Command::Poke {
            cycle: 0,
            signal: 0,
            word: 0,
            value: 0x22,
            mask: 0xFF,
        },
        commands::Command::Check {
            cycle: 1,
            signal: 0,
            word: 0,
            expected: 0x22,
            mask: 0xFF,
        },
    ];
    let mismatch = vec![
        commands::Command::Poke {
            cycle: 0,
            signal: 0,
            word: 0,
            value: 0x22,
            mask: 0xFF,
        },
        commands::Command::Check {
            cycle: 1,
            signal: 0,
            word: 0,
            expected: 0x33,
            mask: 0xFF,
        },
    ];

    let baseline = manifest::cpu_baseline_with_commands(&program, &[vec![0x11]], 2, 2, 0, &ok)
        .expect("valid command baseline");
    let failed = manifest::cpu_baseline_with_commands(&program, &[vec![0x11]], 2, 2, 0, &mismatch)
        .expect("mismatched command baseline");

    assert!(baseline.lanes[0].check_failures.is_empty());
    assert_eq!(failed.lanes[0].check_failures.len(), 1);
    assert_ne!(baseline.result_hash, failed.result_hash);
    assert_ne!(baseline.input_hash, failed.input_hash);

    let json = serde_json::to_string(&failed).expect("failed manifest JSON");
    let restored: manifest::BatchManifest =
        serde_json::from_str(&json).expect("failed manifest roundtrip");
    assert_eq!(restored, failed);
}

#[test]
fn cpu_baseline_rejects_mismatched_or_empty_batch_inputs() {
    let program = packed_program(vec![ir::Signal::new(8, false)], 0, Vec::new(), vec![0x34]);
    assert!(manifest::cpu_baseline(&program, &[], 3, 3, 0).is_err());
    assert!(manifest::cpu_baseline(&program, &[Vec::new()], 3, 3, 0).is_err());
    assert!(manifest::cpu_baseline(&program, &[vec![0x11]], 0, 3, 0).is_err());
}

#[test]
fn wide_reduction_xor_matches_cpu() {
    let body = r#"
  reg [79:0] x = 0;
  wire px;
  assign px = ^x;
  always @(posedge clk) x <= {x[78:0], 1'b1};
"#;
    let src = with_clock(body, 9);
    let (gpu, cpu, design) = diff_against_cpu(&src, 9);
    assert!(
        design.rejected.is_empty(),
        "wide reduction xor was refused:\n{}",
        design.capability_report()
    );
    assert_agree(&gpu, &cpu);
    assert_eq!(gpu["px"], 1, "nine set bits have odd parity");
}

#[test]
fn signed_multiply_width_35_and_extension_match_cpu() {
    let body = r#"
  reg [15:0] op_a = 16'hF123;
  reg [15:0] op_b = 16'h8001;
  reg sign_a = 1'b1;
  reg sign_b = 1'b0;
  reg [31:0] acc = 32'h23456789;
  reg [31:0] low = 0;
  reg [2:0] high = 0;
  always_comb begin
    logic signed [34:0] mac;
    mac = $signed({sign_a, op_a}) * $signed({sign_b, op_b}) + $signed({3'b000, acc});
    low = mac[31:0];
    high = mac[34:32];
  end
"#;
    let src = with_clock(body, 2);
    let (gpu, cpu, design) = diff_against_cpu(&src, 2);
    assert!(
        design.rejected.is_empty(),
        "signed 35-bit multiply was refused:\n{}",
        design.capability_report()
    );
    assert_agree(&gpu, &cpu);
}

#[test]
fn dynamic_array_element_bit_store_matches_cpu() {
    let body = r#"
  reg [1:0] sel = 2'b10;
  reg [31:0] m [0:1] = '{32'h5555, 32'haaaa};
  always_comb begin
    m[0][sel[0]] = 1'b1;
    m[1][sel[1]] = 1'b1;
  end
"#;
    let src = with_clock(body, 2);
    let (gpu, cpu, design) = diff_against_cpu(&src, 2);
    assert!(
        design.rejected.is_empty(),
        "dynamic array bit store was refused:\n{}",
        design.capability_report()
    );
    assert_agree(&gpu, &cpu);
}

#[test]
fn wide_direct_copy_updates_upper_word() {
    // A 33..64-bit continuous assign must use the two-word wide bank; the
    // narrow FastDirectCopy lowering left the upper word stale (review
    // Critical).
    let body = r#"
  reg [15:0] sel = 16'd1;
  reg [47:0] src = 48'h0000_badc_0ffe;
  wire [47:0] dst = src;
  always @(posedge clk) begin
    if (sel == 16'd1) src <= 48'h1234_5678_9abc;
  end
"#;
    let src = with_clock(body, 6);
    let (gpu, cpu, design) = diff_against_cpu(&src, 6);
    assert!(
        design.rejected.is_empty(),
        "wide direct copy was refused:\n{}",
        design.capability_report()
    );
    assert_agree(&gpu, &cpu);
}

#[test]
fn mixed_width_top_mask_and_reduction_match_cpu() {
    // reg_words is the lane-wide maximum: a 40-bit value's reduction, top
    // mask and wide logical shift must ignore stale words above its own
    // width. `shf` exercises WShr; the GPU/refcpu images are compared whole,
    // and the CPU subset (every signal except `shf`) is checked against the
    // four-state interpreter — whose `>>` on >32-bit operands is broken
    // (tracked separately) and cannot serve as a reference.
    let body = r#"
  reg [63:0] wide_holder = 64'h7f7f_7f7f_7f7f_7f7f;
  reg [39:0] val = 40'hf_ffff_ffff;
  wire all_ones = &val;
  wire [23:0] snip = wide_holder[63:40];
  wire [39:0] shf = val >> 1;
  always @(posedge clk) begin
    wide_holder <= wide_holder + 1;
  end
"#;
    let src = with_clock(body, 5);
    let mut sim0 = xezim::simulate(&src, 0).expect("elaboration");
    sim0.prepare_gpu_time_zero();
    let design = sim0.gpu_design();
    assert!(
        design.rejected.is_empty(),
        "mixed-width design was refused:\n{}",
        design.capability_report()
    );
    // Pack from the raw time-zero values: `cpu_by_name` truncates to u32 and
    // would zero the upper words of multi-word signals.
    let mut init = vec![0u32; design.program.sig_stride as usize];
    for (i, n) in design.names.iter().enumerate() {
        let meta = &design.program.signals[i];
        let v = sim0
            .get_signal_value(n)
            .and_then(|v| v.to_u64())
            .unwrap_or(0);
        for w in 0..meta.words as usize {
            let shift = 32 * w;
            init[meta.offset as usize + w] = if shift < 64 { (v >> shift) as u32 } else { 0 };
        }
    }
    let reference = refcpu::run_lane(&design.program, &init, 5);
    assert_eq!(
        reference.outcome.unwrap().status,
        refcpu::ST_OK,
        "refcpu lane faulted"
    );
    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        let (vals, outcome) = run_one_with(&design, &init, 5, placement);
        assert!(
            outcome.is_ok(),
            "lane faulted on {placement:?}: {}",
            outcome.describe()
        );
        assert_eq!(
            vals, reference.signals,
            "GPU image must match the refcpu oracle on {placement:?}"
        );
    }
    // CPU agreement for the subset the interpreter computes correctly.
    let sim1 = xezim::simulate(&src, max_time(5)).expect("cpu simulation");
    let (vals, _outcome) = run_one_with(&design, &init, 5, driver::Placement::Private);
    let gpu = by_name(&design, &vals);
    let cpu = cpu_by_name(&sim1, &design);
    for name in ["all_ones", "snip", "val", "wide_holder"] {
        assert_eq!(
            gpu[name], cpu[name],
            "{name}: gpu={:#x} cpu={:#x}",
            gpu[name], cpu[name]
        );
    }
}

#[test]
fn arithmetic_shr_by_zero_matches_cpu() {
    let body = r#"
  reg signed [7:0] v = -8'd5;
  reg [3:0] amt = 4'd0;
  reg signed [7:0] out = 0;
  always @(posedge clk) begin
    out <= v >>> amt;
    amt <= amt + 4'd1;
  end
"#;
    let src = with_clock(body, 5);
    let (gpu, cpu, design) = diff_against_cpu(&src, 5);
    assert!(
        design.rejected.is_empty(),
        "ashr-by-0 was refused:\n{}",
        design.capability_report()
    );
    assert_agree(&gpu, &cpu);
}

/// One-pass topological settle must be indistinguishable from the legacy
/// multi-pass block-order settle. The fixture declares `fwd_hi` before its
/// feed `fwd_lo`, so the dependency order runs against block order and the
/// legacy loop needs several passes per cycle while the layered order
/// converges in one — both must land on the same image, and the four-state
/// interpreter must agree on every signal.
#[test]
fn topo_settle_order_matches_legacy_and_cpu() {
    let body = r#"
  reg [7:0] stage = 8'd3;
  wire [7:0] fwd_hi;
  wire [7:0] fwd_lo;
  wire [7:0] chain;
  assign fwd_hi = fwd_lo + 8'd1;
  assign fwd_lo = stage + 8'd1;
  assign chain = fwd_hi + 8'd1;
  always @(posedge clk) stage <= fwd_lo;
"#;
    let cycles = 5;
    let src = with_clock(body, cycles);
    let mut sim0 = xezim::simulate(&src, 0).expect("elaboration");
    sim0.prepare_gpu_time_zero();
    let design = sim0.gpu_design();
    assert!(
        design.rejected.is_empty(),
        "layering fixture was refused:\n{}",
        design.capability_report()
    );
    assert!(
        !design.program.has_comb_cycle,
        "fixture must be acyclic"
    );
    let order = &design.program.settle_order;
    assert!(!order.is_empty(), "layering must have run");
    let n_clocked = design.program.clocked_blocks().count() as u32;
    let block_order: Vec<u32> = (n_clocked..design.program.blocks.len() as u32).collect();
    // The CPU model already topologically reorders comb entries before
    // extraction, so the layered order usually agrees with block order; what
    // must hold is full coverage of the comb blocks in dependency-valid order.
    let sorted = |v: &[u32]| -> Vec<u32> {
        let mut s = v.to_vec();
        s.sort_unstable();
        s
    };
    assert_eq!(
        sorted(order),
        sorted(&block_order),
        "layered order must cover exactly the comb blocks"
    );

    let mut init = vec![0u32; design.program.sig_stride as usize];
    for (i, n) in design.names.iter().enumerate() {
        let meta = &design.program.signals[i];
        let v = sim0
            .get_signal_value(n)
            .and_then(|v| v.to_u64())
            .unwrap_or(0);
        for w in 0..meta.words as usize {
            let shift = 32 * w;
            init[meta.offset as usize + w] = if shift < 64 { (v >> shift) as u32 } else { 0 };
        }
    }

    let reference = refcpu::run_lane(&design.program, &init, cycles);
    assert_eq!(
        reference.outcome.unwrap().status,
        refcpu::ST_OK,
        "layered refcpu lane faulted"
    );

    // Same program with the legacy block-order settle: bit-identical image.
    let mut legacy = design.program.clone();
    legacy.settle_order = block_order;
    let legacy_run = refcpu::run_lane(&legacy, &init, cycles);
    assert_eq!(
        reference.signals, legacy_run.signals,
        "one-pass layered settle must equal the legacy multi-pass settle"
    );

    // And the four-state interpreter agrees on every signal.
    let sim1 = xezim::simulate(&src, max_time(cycles)).expect("cpu simulation");
    let gpu = by_name(&design, &reference.signals);
    let cpu = cpu_by_name(&sim1, &design);
    for name in ["stage", "fwd_lo", "fwd_hi", "chain"] {
        assert_eq!(
            gpu[name], cpu[name],
            "{name}: gpu={:#x} cpu={:#x}",
            gpu[name], cpu[name]
        );
    }
}

/// Executor-level layering check with a hand-built program whose **block-id
/// order runs against dependencies** (the consumer is declared first): the
/// layered order must execute producer→consumer while the legacy block-order
/// settle needs extra passes — both must land on the same final image. This
/// exercises the reordering itself end to end, which the elaborated-design
/// test above cannot (the CPU model pre-sorts its comb entries).
#[test]
fn topo_reversed_block_order_settle_matches_legacy() {
    use xezim::compiler::gpu::ir::Op;
    use xezim::compiler::gpu::layer;

    fn push_block(
        body: &[ir::Insn],
        kind: ir::BlockKind,
        blocks: &mut Vec<ir::Block>,
        insns: &mut Vec<ir::Insn>,
    ) {
        let start = insns.len() as u32;
        insns.extend_from_slice(body);
        insns.push(ir::Insn::new(Op::Halt, [0; 7]));
        blocks.push(ir::Block {
            start,
            len: (insns.len() as u32) - start,
            kind,
            clock_sig: u32::MAX,
            edge: 0,
            event: 0,
        });
    }

    let mut insns: Vec<ir::Insn> = Vec::new();
    let mut blocks: Vec<ir::Block> = Vec::new();
    // b0 clocked feed: s1 <= s1 + 1 so every cycle moves the chain.
    push_block(
        &[
            ir::Insn::new(Op::LoadSig, [1, 1, 0, 0, 0, 0, 0]),
            ir::Insn::new(Op::Const, [2, 1, 0, 0, 0, 0, 0]),
            ir::Insn::new(Op::Add, [0, 1, 2, 255, 0, 0, 0]),
            ir::Insn::new(Op::StoreNba, [1, 0, 0, 255, 0, 0, 0]),
        ],
        ir::BlockKind::Clocked,
        &mut blocks,
        &mut insns,
    );
    // b1 (consumer, low block id): s2 = s3 — reads what b2 produces
    push_block(
        &[
            ir::Insn::new(Op::LoadSig, [0, 3, 0, 0, 0, 0, 0]),
            ir::Insn::new(Op::Store, [2, 0, u32::MAX, 0, 0, 0, 0]),
        ],
        ir::BlockKind::Comb,
        &mut blocks,
        &mut insns,
    );
    // b2 (producer): s3 = s1 + 1
    push_block(
        &[
            ir::Insn::new(Op::LoadSig, [1, 1, 0, 0, 0, 0, 0]),
            ir::Insn::new(Op::Add, [0, 1, 2, 255, 0, 0, 0]),
            ir::Insn::new(Op::Store, [3, 0, 255, 0, 0, 0, 0]),
        ],
        ir::BlockKind::Comb,
        &mut blocks,
        &mut insns,
    );
    // b3 (chain tail): s0 = s2 + 1 — reads what b1 produces
    push_block(
        &[
            ir::Insn::new(Op::LoadSig, [1, 2, 0, 0, 0, 0, 0]),
            ir::Insn::new(Op::Add, [0, 1, 2, 255, 0, 0, 0]),
            ir::Insn::new(Op::Store, [0, 0, 255, 0, 0, 0, 0]),
        ],
        ir::BlockKind::Comb,
        &mut blocks,
        &mut insns,
    );
    let mut p = ir::Program {
        insns,
        blocks,
        num_regs: 4,
        signals: vec![ir::Signal::new(8, false); 4],
        nba_cap: ir::NBA_CAP,
        nba_words: 0,
        max_settle: ir::MAX_SETTLE,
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
    p.finalize();
    let layering = layer::build(&p);
    assert!(!layering.has_cycle);
    p.settle_order = layering.order;
    // Layered order: producer b2 before its consumer b1, chain tail last.
    assert_eq!(p.settle_order, vec![2, 1, 3], "unexpected layered order");

    let init = vec![0u32; p.sig_stride as usize];
    let cycles = 4;
    let reference = refcpu::run_lane(&p, &init, cycles);
    assert_eq!(reference.outcome.unwrap().status, refcpu::ST_OK);

    let mut legacy = p.clone();
    legacy.settle_order = vec![1, 2, 3];
    let legacy_run = refcpu::run_lane(&legacy, &init, cycles);
    assert_eq!(
        reference.signals, legacy_run.signals,
        "layered settle must match the legacy multi-pass settle bit for bit"
    );
    // The chain actually advanced: s1 counts clock edges.
    let s1 = reference.signals[p.signals[1].offset as usize];
    assert_eq!(s1, 4, "clocked feed must tick once per cycle");
}

#[test]
fn load_sig2_fused_pair_matches_reference() {
    for placement in [driver::Placement::Private, driver::Placement::Memory] {
        // Unfused: two LoadSig records.
        let insns_pair = vec![
            ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::LoadSig, [1, 1, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Xor, [2, 0, 1, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [2, 2, u32::MAX, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
        ];
        // Fused: one LoadSig2 record with the same semantics.
        let insns_fused = vec![
            ir::Insn::new(ir::Op::LoadSig2, [0, 0, 1, 1, 0, 0, 0]),
            ir::Insn::new(ir::Op::Xor, [2, 0, 1, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Store, [2, 2, u32::MAX, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Halt, [0; 7]),
        ];
        let mut runs = Vec::new();
        for (tag, insns) in [("pair", insns_pair), ("fused", insns_fused)] {
            let len = insns.len() as u32;
            let program = ir::Program {
                insns,
                blocks: vec![ir::Block {
                    start: 0,
                    len,
                    kind: ir::BlockKind::Comb,
                    clock_sig: u32::MAX,
                    edge: 0,
                    event: 0,
                }],
                num_regs: 3,
                signals: vec![ir::Signal::new(32, false), ir::Signal::new(32, false), ir::Signal::new(32, false)],
                nba_cap: 1,
                nba_words: 0,
                max_settle: ir::MAX_SETTLE,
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
            let mut program = program;
            program.finalize();
            let init = vec![0x5A_5A_A5A5, 0x0F_0F_1234, 0];
            let reference = refcpu::run_lane(&program, &init, 1);
            let design = Design {
                program: program.clone(),
                names: vec![],
                rejected: vec![],
                notes: vec![],
            };
            let (gpu_vals, outcome) = run_one_with(&design, &init, 1, placement);
            assert_eq!(
                outcome.status,
                reference.outcome.unwrap().status,
                "{tag} {placement:?}: status differs"
            );
            assert_eq!(
                gpu_vals, reference.signals,
                "{tag} {placement:?}: signal image differs"
            );
            runs.push((tag.to_string(), gpu_vals));
        }
        assert_eq!(runs[0].1, runs[1].1, "{placement:?}: fused stream changed the result");
    }
}




/// Sparse packed-RAM paging: writes allocate pool pages seeded from the
/// shared init image, untouched pages read straight from it, and lanes own
/// independent page tables.
#[test]
fn sparse_ram_pages_copy_init_and_isolate_lanes() {
    // 3 pages of 8-bit cells; init pattern is non-zero across all pages.
    let count = 3 * ir::RAM_PAGE_WORDS as usize;
    let mem_init: Vec<u32> = (0..count).map(|i| ((i * 7 + 3) & 0xFF) as u32).collect();
    let write_at = |idx: u32, val: u32| {
        vec![
            ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, val, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::ElemStore, [0, 0, 1, 8, 0, 0, 0]),
        ]
    };
    let mut insns = Vec::new();
    insns.extend(write_at(0x42, 0x5A)); // page 0
    insns.extend(write_at(0x450, 0xA5)); // page 1 offset 0x50
    // Read the written word back, a same-page neighbour (init-seeded copy),
    // and an untouched page (shared init).
    insns.extend([
        ir::Insn::new(ir::Op::Const, [2, 0x42, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemLoad, [0, 2, 3, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [0, 3, u32::MAX, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [4, 0x43, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemLoad, [0, 4, 5, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [1, 5, u32::MAX, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [6, 0x850, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemLoad, [0, 6, 7, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [2, 7, u32::MAX, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ]);
    let signals = vec![
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
        ir::Signal::new(8, false),
    ];
    let program = packed_program(signals, 8, insns, mem_init.clone());
    assert_eq!(program.mem_stride as usize, count);
    assert_eq!(program.ram_pages(), 3);
    assert_eq!(program.ram_quota(), 3);

    let reference = refcpu::run_lane(&program, &[], 1);
    assert_eq!(reference.outcome.unwrap().status, refcpu::ST_OK);
    assert_eq!(reference.signals[0], 0x5A);
    assert_eq!(reference.signals[1], mem_init[0x43]);
    assert_eq!(reference.signals[2], mem_init[0x850]);

    let (batch, _info) =
        driver::run_batch_with(&program, &[Vec::new()], 1, 1, 1, driver::Placement::Memory)
            .expect("sparse RAM GPU batch");
    assert_eq!(batch.lanes[0].status, refcpu::ST_OK);
    assert_eq!(batch.lane_signals(0), reference.signals);
    assert_eq!(batch.lane_mem(0), reference.mem, "dense lane image differs");
    // Two pages have been written (0 and 1); page 2 stayed on the shared init.
    let tbase = 0;
    assert_eq!(batch.ram_tables[tbase + program.ram_pages() as usize], 2);
    assert_eq!(batch.ram_pages, 3);
}

/// Dirtying more distinct pages than the per-lane quota faults with
/// `ST_RAM_OVERFLOW`, identically in the kernel and the reference lane.
#[test]
fn sparse_ram_quota_overflow_faults_like_reference() {
    let pages = 17usize;
    let count = pages * ir::RAM_PAGE_WORDS as usize;
    let mut insns = Vec::new();
    for page in 0..pages {
        let idx = (page * ir::RAM_PAGE_WORDS as usize) as u32;
        insns.extend([
            ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, page as u32 + 1, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::ElemStore, [0, 0, 1, 8, 0, 0, 0]),
        ]);
    }
    insns.push(ir::Insn::new(ir::Op::Halt, [0; 7]));
    let program = packed_program(Vec::new(), 2, insns, vec![0u32; count]);
    assert_eq!(program.ram_pages(), 17);
    assert_eq!(program.ram_quota(), ir::RAM_QUOTA_PAGES);

    let reference = refcpu::run_lane(&program, &[], 1);
    let ref_status = reference.outcome.unwrap().status;
    assert_eq!(ref_status, refcpu::ST_RAM_OVERFLOW);
    let (batch, _info) =
        driver::run_batch_with(&program, &[Vec::new()], 1, 1, 1, driver::Placement::Memory)
            .expect("quota overflow GPU batch");
    assert_eq!(
        batch.lanes[0].status,
        ref_status,
        "kernel and reference must overflow at the same page"
    );
    assert_eq!(batch.lane_signals(0), reference.signals);
}

/// A program that stays within the quota on the same 17-page RAM succeeds.
#[test]
fn sparse_ram_within_quota_succeeds_on_large_ram() {
    let pages = 17usize;
    let count = pages * ir::RAM_PAGE_WORDS as usize;
    let mem_init: Vec<u32> = (0..count).map(|i| (i & 0x7F) as u32).collect();
    let mut insns = Vec::new();
    // Dirty exactly the quota (16) pages, touching the last page read-only.
    for page in 0..ir::RAM_QUOTA_PAGES {
        let idx = page * ir::RAM_PAGE_WORDS;
        insns.extend([
            ir::Insn::new(ir::Op::Const, [0, idx, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::Const, [1, 0x11, 0, 0, 0, 0, 0]),
            ir::Insn::new(ir::Op::ElemStore, [0, 0, 1, 8, 0, 0, 0]),
        ]);
    }
    // Read the untouched 17th page from the shared init image.
    insns.extend([
        ir::Insn::new(ir::Op::Const, [2, (16 * ir::RAM_PAGE_WORDS) as u32, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::ElemLoad, [0, 2, 3, 8, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [0, 3, u32::MAX, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ]);
    let program = packed_program(vec![ir::Signal::new(8, false)], 4, insns, mem_init.clone());
    let reference = refcpu::run_lane(&program, &[], 1);
    assert_eq!(reference.outcome.unwrap().status, refcpu::ST_OK);
    assert_eq!(reference.signals[0], mem_init[16 * ir::RAM_PAGE_WORDS as usize]);
    let (batch, _info) =
        driver::run_batch_with(&program, &[Vec::new()], 1, 1, 1, driver::Placement::Memory)
            .expect("within-quota GPU batch");
    assert_eq!(batch.lanes[0].status, refcpu::ST_OK);
    assert_eq!(batch.lane_signals(0), reference.signals);
    assert_eq!(batch.lane_mem(0), reference.mem);
}

/// A batch well past the old 4096-lane default keeps every lane independent
/// and maps each lane's image through the transposed device layout correctly.
#[test]
fn high_lane_batch_keeps_lanes_independent_past_old_cap() {
    // sig1 <- sig0 ^ 0x5A in a comb block (acyclic: reads sig0, writes sig1).
    let insns = vec![
        ir::Insn::new(ir::Op::LoadSig, [0, 0, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Const, [1, 0x5A, 0, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Xor, [2, 0, 1, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Store, [1, 2, 0xFF, 0, 0, 0, 0]),
        ir::Insn::new(ir::Op::Halt, [0; 7]),
    ];
    let signals = vec![ir::Signal::new(8, false), ir::Signal::new(8, false)];
    let program = direct_program(signals, 3, insns, Vec::new());
    // 100 covers a partial final 32-lane block; 8192 crosses the old cap.
    for lanes in [100u32, 8192] {
        let inits: Vec<Vec<u32>> = (0..lanes).map(|l| vec![l & 0xFF, 0]).collect();
        for placement in [driver::Placement::Private, driver::Placement::Memory] {
            let (batch, _info) =
                driver::run_batch_with(&program, &inits, lanes, 2, 2, placement)
                    .expect("high-lane batch");
            assert_eq!(batch.lanes.len(), lanes as usize);
            for l in 0..lanes as usize {
                assert_eq!(
                    batch.lanes[l].status,
                    refcpu::ST_OK,
                    "lane {l} status on {placement:?}"
                );
                let s = batch.lane_signals(l);
                assert_eq!(s[0], l as u32 & 0xFF, "lane {l} input copy on {placement:?}");
                assert_eq!(
                    s[1],
                    (l as u32 & 0xFF) ^ 0x5A,
                    "lane {l} output on {placement:?}"
                );
            }
        }
    }
}
