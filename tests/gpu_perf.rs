//! Performance measurements for the optional wgpu backend.
//!
//! This file produces *numbers*, not a promise: every measurement here is a
//! wall-clock sample of one frozen workload on one frozen revision, and the
//! report (`docs/wgpu-backend-test-report.md`) quotes what was observed. The
//! contract the numbers are only meaningful under:
//!
//! * workloads: MiniRISC (`tests/fixtures/minirisc.sv`, a synthesizable
//!   two-state RISC core) and a generated large signal-plane design;
//! * same source for every side — the CPU baselines elaborate *the same file*
//!   the device program was extracted from, so the cycle budgets, signal set
//!   and edge schedule are identical;
//! * fixed cycle budget per workload, fixed lane and chunk sweeps, `samples`
//!   repetitions with one discarded warm-up run, median reported next to min/max;
//! * CPU baselines are the stock interpreter through `xezim::simulate`, both
//!   end-to-end (elaborate + run, which is what a regression actually costs)
//!   and run-only (elaboration measured separately and subtracted);
//! * the GPU side is timed around `driver::run_batch`, which blocks until the
//!   readback is mapped, so the sample includes kernel execution and transfer.
//!
//! Numbers are written to `target/gpu-perf/results.txt` (and echoed) so the
//! report can quote them without a second, differently-shaped run.
//!
//! Knobs: `XEZIM_GPU_PERF_SAMPLES` (default 5), `XEZIM_GPU_PERF_SCALE`
//! (default 1.0) multiplies every cycle budget.

#![cfg(feature = "gpu")]

use std::fmt::Write;
use std::time::{Duration, Instant};

use xezim::compiler::gpu::{ir, Design, driver};

const MINIRISC: &str = include_str!("fixtures/minirisc.sv");

/// A large clocked signal image: enough signals to place the lane in device
/// memory. Only the first `updated` registers change each cycle, keeping the
/// NBA queue small while the signal plane remains the benchmark's focus.
fn large_signal_body(signals: u32, updated: u32) -> String {
    let mut body = String::new();
    for i in 0..signals {
        writeln!(body, "  reg [7:0] q{i} = 0;").unwrap();
    }
    body.push_str("  always @(posedge clk) begin\n");
    for i in 0..updated {
        writeln!(body, "    q{i} <= q{i} + 8'd1;").unwrap();
    }
    body.push_str("  end\n");
    body
}

fn scale() -> f64 {
    std::env::var("XEZIM_GPU_PERF_SCALE")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(1.0)
}

fn samples() -> usize {
    std::env::var("XEZIM_GPU_PERF_SAMPLES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(5)
        .max(1)
}

fn processor_cycles() -> u32 {
    (scale() * 2_000.0) as u32
}

/// Wrap `body` in a clocked module whose testbench yields exactly `cycles`
/// posedges — the CPU side of every comparison below.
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

fn max_time(cycles: u32) -> u64 {
    cycles as u64 * 2 + 2
}

struct Stats {
    median: Duration,
    min: Duration,
    max: Duration,
}

impl Stats {
    fn of(mut samples: Vec<Duration>) -> Stats {
        samples.sort();
        let median = samples[samples.len() / 2];
        Stats {
            median,
            min: samples[0],
            max: samples[samples.len() - 1],
        }
    }

    /// Lane-cycles per second for a run that covered `lane_cycles`.
    fn throughput(&self, lane_cycles: f64) -> f64 {
        lane_cycles / self.median.as_secs_f64()
    }
}

fn time_it<T>(f: impl FnOnce() -> T) -> (T, Duration) {
    let t0 = Instant::now();
    let out = f();
    (out, t0.elapsed())
}

/// Time `f` once as the cold sample, then `n` warm samples. The cold sample
/// keeps one-off adapter/device and pipeline creation visible instead of hiding
/// it inside the warm steady-state median.
fn measure<T>(n: usize, mut f: impl FnMut() -> T) -> (Duration, Stats, T) {
    let (first, cold) = time_it(&mut f);
    let mut out = Vec::with_capacity(n);
    let mut last = Some(first);
    for _ in 0..n {
        let (v, d) = time_it(&mut f);
        out.push(d);
        last = Some(v);
    }
    (cold, Stats::of(out), last.expect("at least one sample"))
}

struct Prepared {
    design: Design,
    init: Vec<u32>,
    src: String,
    cycles: u32,
}

/// Elaborate `src`, extract the device program and the time-zero image.
fn prepare(body: &str, cycles: u32) -> Prepared {
    let src = with_clock(body, cycles);
    let sim0 = xezim::simulate(&src, 0).expect("elaboration");
    let design = sim0.gpu_design();
    assert!(
        design.rejected.is_empty(),
        "workload was refused by the device backend:\n{}",
        design.capability_report()
    );
    let init: Vec<u32> = design
        .names
        .iter()
        .map(|n| {
            sim0.get_signal_value(n)
                .and_then(|v| v.to_u64())
                .unwrap_or(0) as u32
        })
        .collect();
    Prepared {
        design,
        init,
        src,
        cycles,
    }
}

fn gpu_batch(p: &Prepared, lanes: u32, chunk_cycles: u32) -> (Stats, f64, Duration) {
    gpu_batch_at(p, lanes, chunk_cycles, driver::DEFAULT_WORKGROUP)
}

fn gpu_batch_at(
    p: &Prepared,
    lanes: u32,
    chunk_cycles: u32,
    workgroup: u32,
) -> (Stats, f64, Duration) {
    let init = vec![p.init.clone(); lanes as usize];
    let cycles = p.cycles;
    let (cold, stats, _out) = measure(samples(), || {
        driver::run_batch_with_workgroup(
            &p.design.program,
            &init,
            lanes,
            cycles,
            chunk_cycles,
            workgroup,
        )
        .expect("gpu batch")
    });
    (stats, f64::from(lanes) * f64::from(cycles), cold)
}

/// Elaborate-and-run, one instance per call: what a regression per test costs.
fn cpu_end_to_end(p: &Prepared) -> Stats {
    let src = p.src.clone();
    let t = max_time(p.cycles);
    let (_cold, stats, _) = measure(samples(), || {
        let sim = xezim::simulate(&src, t).expect("cpu run");
        // Keep the result observable so the run cannot be optimised away.
        sim.get_signal_value("clk").and_then(|v| v.to_u64())
    });
    stats
}

/// Elaboration alone, for separating compile cost from run cost.
fn cpu_elaboration(p: &Prepared) -> Stats {
    let src = p.src.clone();
    let (_cold, stats, _) = measure(samples(), || {
        let sim = xezim::simulate(&src, 0).expect("cpu elaboration");
        sim.get_signal_value("clk").and_then(|v| v.to_u64())
    });
    stats
}

/// `threads` threads, one instance each, run concurrently: the honest CPU
/// parallel baseline a regression farm can reach today.
fn cpu_threads(p: &Prepared, threads: u32) -> Stats {
    let src = p.src.clone();
    let t = max_time(p.cycles);
    let (_cold, stats, _) = measure(samples(), || {
        let mut handles = Vec::new();
        for _ in 0..threads {
            let src = src.clone();
            handles.push(std::thread::spawn(move || {
                let sim = xezim::simulate(&src, t).expect("cpu run");
                sim.get_signal_value("clk").and_then(|v| v.to_u64())
            }));
        }
        for h in handles {
            h.join().expect("worker");
        }
    });
    stats
}

fn report_workload(name: &str, p: &Prepared, out: &mut String) {
    let cycles = p.cycles;
    let lane_cycles_one = f64::from(cycles);

    let elab = cpu_elaboration(p);
    let e2e = cpu_end_to_end(p);
    let run_only = e2e.median.saturating_sub(elab.median);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4);
    let par = cpu_threads(p, threads);

    out.push_str(&format!(
        "\n== {name} (cycles={cycles}, samples={}) ==\n",
        samples()
    ));
    let clocked = p
        .design
        .program
        .blocks
        .iter()
        .filter(|block| block.kind == ir::BlockKind::Clocked)
        .count();
    let comb = p
        .design
        .program
        .blocks
        .len()
        .saturating_sub(clocked);
    out.push_str(&format!(
        "program: {} instructions, {} blocks ({} clocked, {} comb, max_settle={}), {} signals, {} regs/lane, {} NBA slots/lane\n",
        p.design.program.insns.len(),
        p.design.program.blocks.len(),
        clocked,
        comb,
        p.design.program.max_settle,
        p.design.program.signals.len(),
        p.design.program.num_regs,
        p.design.program.nba_cap
    ));
    out.push_str(&format!(
        "cpu elaborate          median {:>9.2?}  min {:>9.2?}  max {:>9.2?}\n",
        elab.median, elab.min, elab.max
    ));
    out.push_str(&format!(
        "cpu elaborate+run x1   median {:>9.2?}  min {:>9.2?}  max {:>9.2?}  => {:>10.0} lane-cycles/s (run-only {:.2?})\n",
        e2e.median,
        e2e.min,
        e2e.max,
        lane_cycles_one / run_only.as_secs_f64().max(1e-9),
        run_only
    ));
    out.push_str(&format!(
        "cpu {threads} threads x{threads:<4} median {:>9.2?}  min {:>9.2?}  max {:>9.2?}  => {:>10.0} lane-cycles/s\n",
        par.median,
        par.min,
        par.max,
        f64::from(threads) * lane_cycles_one / par.median.as_secs_f64()
    ));

    let serial_tp = lane_cycles_one / run_only.as_secs_f64().max(1e-9);
    let par_tp = f64::from(threads) * lane_cycles_one / par.median.as_secs_f64();

    // Lane sweep with the driver's default state placement. The kernel is one
    // invocation per lane, so a batch below the occupancy the device needs
    // measures latency, not throughput. The 16384 point is held back until the
    // driver enforces a lane and host-memory budget; the sweep stays at 4096.
    for lanes in [64u32, 256, 1024, 4096] {
        let (stats, lane_cycles, cold) = gpu_batch(p, lanes, cycles);
        let tp = stats.throughput(lane_cycles);
        out.push_str(&format!(
            "gpu {lanes:<5} lanes cold {:>9.2?}\n",
            cold
        ));
        out.push_str(&format!(
            "gpu {lanes:<5} lanes warm median {:>9.2?}  min {:>9.2?}  max {:>9.2?}  => {:>10.0} lane-cycles/s  ({:.1}x serial, {:.1}x {threads}-thread)\n",
            stats.median,
            stats.min,
            stats.max,
            tp,
            tp / serial_tp,
            tp / par_tp
        ));
        println!(
            "perf {name} gpu lanes={lanes} cold_ms={:.3} warm_median_ms={:.3} lane_cycles_per_s={tp:.0}",
            cold.as_secs_f64() * 1e3,
            stats.median.as_secs_f64() * 1e3
        );
    }

    const CHUNK_LANE: u32 = 1024;
    let mut chunk_candidates = Vec::new();
    for chunk in [cycles, cycles / 2, cycles / 4, cycles / 8] {
        if chunk > 0 && !chunk_candidates.contains(&chunk) {
            chunk_candidates.push(chunk);
        }
    }
    for chunk in chunk_candidates {
        let (stats, lane_cycles, cold) = gpu_batch(p, CHUNK_LANE, chunk);
        let tp = stats.throughput(lane_cycles);
        out.push_str(&format!(
            "gpu {chunk:<5} chunk cold {:>9.2?}\n",
            cold
        ));
        out.push_str(&format!(
            "gpu {chunk:<5} chunk warm median {:>9.2?}  min {:>9.2?}  max {:>9.2?}  => {:>10.0} lane-cycles/s  ({:.1}x serial, {:.1}x {threads}-thread)\n",
            stats.median,
            stats.min,
            stats.max,
            tp,
            tp / serial_tp,
            tp / par_tp
        ));
        println!(
            "perf {name} gpu chunk={chunk} lanes={CHUNK_LANE} cold_ms={:.3} warm_median_ms={:.3} lane_cycles_per_s={tp:.0}",
            cold.as_secs_f64() * 1e3,
            stats.median.as_secs_f64() * 1e3
        );
    }

    let max_invocations = driver::adapter_info()
        .map(|info| info.max_compute_invocations)
        .unwrap_or(driver::DEFAULT_WORKGROUP);
    for workgroup in [32u32, 64, 128] {
        if workgroup > max_invocations {
            continue;
        }
        let (stats, lane_cycles, cold) = gpu_batch_at(p, CHUNK_LANE, cycles, workgroup);
        let tp = stats.throughput(lane_cycles);
        out.push_str(&format!(
            "gpu {workgroup:<5} workgroup cold {:>9.2?}\n",
            cold
        ));
        out.push_str(&format!(
            "gpu {workgroup:<5} workgroup warm median {:>9.2?}  min {:>9.2?}  max {:>9.2?}  => {:>10.0} lane-cycles/s  ({:.1}x serial, {:.1}x {threads}-thread)\n",
            stats.median,
            stats.min,
            stats.max,
            tp,
            tp / serial_tp,
            tp / par_tp
        ));
        println!(
            "perf {name} gpu workgroup={workgroup} lanes={CHUNK_LANE} cold_ms={:.3} warm_median_ms={:.3} lane_cycles_per_s={tp:.0}",
            cold.as_secs_f64() * 1e3,
            stats.median.as_secs_f64() * 1e3
        );
    }
    println!(
        "perf {name} cpu run_only_ms={:.3} serial_lane_cycles_per_s={serial_tp:.0} threads={threads} par_lane_cycles_per_s={par_tp:.0}",
        run_only.as_secs_f64() * 1e3
    );
}

/// Does the device lane still agree with the interpreter at this cycle count?
/// A performance run that silently diverges would be measuring nothing.
fn assert_matches_cpu(p: &Prepared) {
    let (batch, _info) = driver::run_batch(
        &p.design.program,
        &[p.init.clone()],
        1,
        p.cycles,
        p.cycles,
    )
    .expect("gpu batch");
    assert!(batch.lanes[0].is_ok(), "lane faulted");
    let gpu = batch.lane_signals(0).to_vec();
    let sim = xezim::simulate(&p.src, max_time(p.cycles)).expect("cpu run");
    for (i, name) in p.design.names.iter().enumerate() {
        if name.is_empty() || name == "clk" {
            continue;
        }
        let cpu = sim.get_signal_value(name).and_then(|v| v.to_u64());
        assert_eq!(
            Some(u64::from(gpu[i])),
            cpu,
            "{name} disagrees at {} cycles",
            p.cycles
        );
    }
}

#[test]
fn perf_processor_and_large_design() {
    let info = driver::adapter_info().expect("a GPU adapter is required");
    let mut out = String::new();
    out.push_str(&format!(
        "adapter: {} backend={} type={} max_storage_buffer={} max_invocations={}\n",
        info.name,
        info.backend,
        info.device_type,
        info.max_storage_buffer,
        info.max_compute_invocations
    ));

    let proc = prepare(MINIRISC, processor_cycles());
    assert_matches_cpu(&proc);
    report_workload("minirisc", &proc, &mut out);

    let large = prepare(&large_signal_body(1024, 64), processor_cycles());
    assert_matches_cpu(&large);
    report_workload("large_signal_array", &large, &mut out);

    println!("{out}");
    let dir = std::path::Path::new("target/gpu-perf");
    std::fs::create_dir_all(dir).ok();
    std::fs::write(dir.join("results.txt"), &out).ok();
}
