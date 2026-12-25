//! Device-backend tests: admission, kernel/`refcpu` equivalence, and the
//! differential check against the CPU simulator.
//!
//! Nothing here is a performance claim; `tests/gpu_perf.rs` carries the
//! measurements and `docs/wgpu-backend-test-report.md` the analysis.

#![cfg(feature = "gpu")]

use std::collections::HashMap;

use xezim::compiler::gpu::{Design, driver, ir, refcpu};

/// Shared device: created on first use, reused by every test in the process.
fn device() -> driver::AdapterInfo {
    driver::adapter_info().expect("a GPU adapter is required for these tests")
}

/// Run one lane of `design` for `cycles` cycles starting from `init`.
fn run_one(design: &Design, init: &[u32], cycles: u32) -> (Vec<u32>, driver::LaneOutcome) {
    let (batch, _info) =
        driver::run_batch(&design.program, &[init.to_vec()], 1, cycles, cycles.max(1))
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
    let (gpu_vals, outcome) = run_one(&design, &init, cycles);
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
        let program = ir::Program {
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
                .map(|i| ir::Signal {
                    width: widths[i],
                    signed: false,
                })
                .collect(),
            nba_cap: ir::NBA_CAP,
            max_settle: ir::MAX_SETTLE,
        };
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
// Differential against the CPU simulator
// ---------------------------------------------------------------------------

fn max_time(cycles: u32) -> u64 {
    cycles as u64 * 2 + 2
}

/// Wrap `body` in a module with a clock and a testbench that yields exactly
/// `cycles` posedges.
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
