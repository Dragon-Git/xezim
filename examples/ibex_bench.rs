//! Ibex hello GPU performance probe: admission, device run to `$finish`,
//! CPU/GPU final-state agreement, and batch throughput timings.
//!
//! Usage: cargo run --release --features gpu --example ibex_bench -- \
//!   <ibex-xezim-files.f> <hello.vmem> [cpu_time_ns]
#![cfg(feature = "gpu")]

use std::path::Path;
use std::time::Instant;

use xezim::compiler::gpu::{commands::Command, driver, refcpu, Design};

fn load_sources(
    args_file: &Path,
) -> (
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<(String, Option<String>)>,
    Option<String>,
) {
    let root = Path::new(args_file)
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| Path::new(".").to_path_buf());
    let text = std::fs::read_to_string(args_file).expect("read args file");
    let mut paths = Vec::new();
    let mut sources = Vec::new();
    let mut include_dirs = Vec::new();
    let mut defines = Vec::new();
    let mut lib_dirs = Vec::new();
    let mut top = None;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let flag = parts.next().unwrap_or("");
        let value = parts.next();
        match flag {
            "-s" => top = value.map(str::to_string),
            "-I" | "-y" => {
                let v = value.expect("option value");
                let path = root.join(v).to_string_lossy().into_owned();
                include_dirs.push(path.clone());
                if flag == "-y" {
                    lib_dirs.push(path);
                }
            }
            "-D" => {
                let v = value.expect("define value");
                let (n, val) = match v.split_once('=') {
                    Some((n, x)) => (n.to_string(), Some(x.to_string())),
                    None => (v.to_string(), None),
                };
                defines.push((n, val));
            }
            _ if flag.starts_with("-D") && flag.len() > 2 => {
                let v = &flag[2..];
                let (n, val) = match v.split_once('=') {
                    Some((n, x)) => (n.to_string(), Some(x.to_string())),
                    None => (v.to_string(), None),
                };
                defines.push((n, val));
            }
            _ if !flag.starts_with('-') => {
                let p = root.join(flag);
                paths.push(p.to_string_lossy().into_owned());
                sources.push(std::fs::read_to_string(&p).expect("read RTL source"));
            }
            other => panic!("unsupported args-file token: {other}"),
        }
    }
    (paths, sources, include_dirs, lib_dirs, defines, top)
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn main() {
    // Resolve the CLI paths against the original working directory first: the
    // CPU baseline below chdirs into its scratch dir, and `load_sources` joins
    // the args-file parent onto every `-I`/source path it parses, so a
    // relative args path would silently break the include search after chdir.
    let cwd = std::env::current_dir().expect("cwd");
    let abs = |p: String| {
        let path = std::path::PathBuf::from(&p);
        if path.is_absolute() {
            path.to_string_lossy().into_owned()
        } else {
            cwd.join(path).to_string_lossy().into_owned()
        }
    };
    let args_file = abs(std::env::args().nth(1).expect("args file"));
    let vmem = abs(std::env::args().nth(2).expect("hello.vmem path"));
    let cpu_time_ns: u64 = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(40000);

    let (paths, sources, include_dirs, lib_dirs, defines, top) = load_sources(Path::new(&args_file));
    xezim::set_library_cli(xezim::LibraryCli {
        lib_files: Vec::new(),
        lib_dirs, 
        lib_exts: None,
        primitive_verbose: false,
        macro_carry: xezim::LibraryMacroCarry::None,
    });
    // -G force: SRAMInitFile is a Verilog string parameter, so keep literal quotes.
    xezim_core::set_param_overrides(vec![xezim_core::ParamOverride {
        module: None,
        name: "SRAMInitFile".into(),
        value: format!("\"{vmem}\""),
        force: true,
    }]);
    let plusargs = ["+ibex_tracer_enable=0".to_string()];

    // ---- admission ---------------------------------------------------------
    let t0 = Instant::now();
    let mut sim = xezim::simulate_multi(
        &sources, 0, top.as_deref(), &include_dirs, &paths, None, false, None, None, &defines,
        &plusargs, None, &[], 0, u64::MAX, None, &[], None, None, None, None, false,
    )
    .expect("time-0 elaboration");
    let elab_time = t0.elapsed();
    sim.prepare_gpu_time_zero();
    let design = sim.gpu_design();
    println!(
        "admission: signals={} rejected={} admission_error={:?} (elaborate {} ms)",
        design.names.len(),
        design.rejected.len(),
        design.admission_error(),
        elab_time.as_millis()
    );
    assert!(
        design.rejected.is_empty(),
        "{}",
        design.capability_report()
    );
    let program = &design.program;
    println!(
        "program: {} blocks ({} clocked), {} insns, sig_stride={}, mem_stride={}, n_regs={}, reg_words={}, nba_cap={}, four_state={}",
        program.blocks.len(),
        program.clocked_blocks().count(),
        program.insns.len(),
        program.sig_stride,
        program.mem_stride,
        program.num_regs,
        program.reg_words,
        program.nba_cap,
        program.four_state
    );
    {
        let total_bits: u64 = program.signals.iter().map(|m| m.width as u64).sum();
        let total_words: u64 = program.signals.iter().map(|m| m.words as u64).sum();
        let multi_word = program.signals.iter().filter(|m| m.words > 1).count();
        println!(
            "state-size: signals={} total_bits={} tight_words={} word_slots={} multi_word={}",
            program.signals.len(),
            total_bits,
            (total_bits + 31) / 32,
            total_words,
            multi_word
        );
    }
    if let Ok(ai) = driver::adapter_info() {
        println!("adapter: {:?}", ai);
    }
    println!(
        "prune-tables: has_cycle={} layer_blocks={} max_layer={} reads={}",
        program.has_comb_cycle,
        program.layer_blocks.len(),
        program.max_comb_layer,
        program.block_reads.len()
    );
    println!(
        "prune-tables: cycle_members={} dynamic_reads={}",
        program
            .cycle_member_bits
            .iter()
            .map(|w| w.count_ones())
            .sum::<u32>(),
        program
            .dynamic_read_bits
            .iter()
            .map(|w| w.count_ones())
            .sum::<u32>()
    );

    // init image: pack each signal's time-zero value into its image slot at
    // `signals[i].offset`, filling `words` little-endian u32 chunks. The
    // names-1:1 layout the test harness uses is only valid for all-narrow
    // designs; Ibex has multi-word signals (sig_stride 8197 > 7042 names).
    let mut init = vec![0u32; program.sig_stride as usize];
    for (i, name) in design.names.iter().enumerate() {
        let meta = &program.signals[i];
        let v = sim
            .get_signal_value(name)
            .and_then(|v| v.to_u64())
            .unwrap_or(0);
        for w in 0..meta.words as usize {
            let shift = 32 * w;
            let word = if shift < 64 { (v >> shift) as u32 } else { 0 };
            init[meta.offset as usize + w] = word;
        }
    }

    // The testbench releases the asynchronous reset at #8 on the CPU side;
    // the GPU kernel models one clock period per cycle, so release it with a
    // single scheduled poke (cycle index selected by XEZIM_RST_CYCLE, default 4).
    let rst_cycle: u32 = std::env::var("XEZIM_RST_CYCLE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let all_commands: Vec<Command> = design
        .names
        .iter()
        .position(|n| n == "rst_sys_n" || n.ends_with(".rst_sys_n"))
        .map(|sig| {
            vec![Command::Poke {
                cycle: rst_cycle,
                signal: sig as u32,
                word: 0,
                value: 1,
                mask: 1u32,
            }]
        })
        .unwrap_or_default();
    let commands_for = |cycles: u32| -> Vec<Command> {
        all_commands
            .iter()
            .copied()
            .filter(|c| c.cycle() < cycles)
            .collect()
    };

    if let Ok(target) = std::env::var("XEZIM_SIG_DIAG") {
        if let Some(sig) = design.names.iter().position(|n| n == &target || n.ends_with(&target)) {
            let sig = sig as u32;
            println!("sig-diag: {} id={} offset={} width={} tsx/4state={}", design.names[sig as usize], sig, program.signals[sig as usize].offset, program.signals[sig as usize].width, program.four_state);
            for (bi, b) in program.blocks.iter().enumerate() {
                for i in 0..b.len {
                    let insn = &program.insns[(b.start + i) as usize];
                    use xezim::compiler::gpu::ir::Op;
                    let f = insn.f;
                    let writes = match Op::from_code(insn.op) {
                        Some(Op::Store) | Some(Op::RangeStore) | Some(Op::WStore) | Some(Op::WRangeStore)
                        | Some(Op::RangeFillW) | Some(Op::RangeStoreW) | Some(Op::BitStoreDyn)
                        | Some(Op::RangeStoreDyn) | Some(Op::StoreNba) | Some(Op::ConstStoreNba)
                        | Some(Op::RangeStoreNba) | Some(Op::WStoreNba) | Some(Op::WRangeStoreNba)
                        | Some(Op::RangeStoreNbaDyn) | Some(Op::RangeFillNbaW) | Some(Op::RangeStoreNbaW) => f[0] == sig,
                        Some(Op::ConstStore) => f[2] == sig,
                        Some(Op::SigStore) => f[2] == sig,
                        Some(Op::ElemStore) | Some(Op::WElemStore) => {
                            let e = f[0] as usize;
                            let first = program.elem_words.get(e).copied().unwrap_or(u32::MAX);
                            let lo = program.elem_words.get(e + 1).copied().unwrap_or(0);
                            let hi = program.elem_words.get(e + 2).copied().unwrap_or(0);
                            first <= sig && sig <= first + (hi.saturating_sub(lo))
                        }
                        _ => false,
                    };
                    if writes {
                        println!("  block {bi} kind={:?} insn+{i} op={:?} f={:?}", b.kind, insn.op, f);
                    }
                }
            }
        }
    }
    if std::env::var_os("XEZIM_CLK_DIAG").is_some() {
        let mut sigs = std::collections::BTreeMap::new();
        let mut edges = std::collections::BTreeMap::new();
        let mut events = std::collections::BTreeMap::new();
        for b in program.clocked_blocks().map(|(_, b)| b) {
            *sigs.entry(b.clock_sig).or_insert(0usize) += 1;
            *edges.entry(b.edge).or_insert(0usize) += 1;
            *events.entry(b.event).or_insert(0usize) += 1;
        }
        println!(
            "clk-diag: event_mode={} clock_sigs={:?} edges={:?} events={:?}",
            program.event_mode(),
            sigs,
            edges,
            events
        );
        for (sig, _) in sigs {
            if let Some(name) = design.names.get(sig as usize) {
                println!("  clock_sig {sig}: {name}");
            }
        }
        for n in &design.notes {
            println!("  note: {n}");
        }
    }

    // ---- device run to $finish --------------------------------------------
    // XEZIM_BENCH_CYCLES overrides the run length for quick experiments.
    // XEZIM_TP_ONLY skips the long device runs so throughput probes can be
    // configured independently with XEZIM_TP_LANES / XEZIM_TP_CYCLES.
    let tp_only = std::env::var_os("XEZIM_TP_ONLY").is_some();
    let run_cycles: u32 = if tp_only {
        1
    } else {
        std::env::var("XEZIM_BENCH_CYCLES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(20000)
    };
    let mut run_stats: Vec<f64> = Vec::new();
    let mut stop_cycles = 0u32;
    let mut stop_status = 0u32;
    if std::env::var_os("XEZIM_REF_ONLY").is_some() {
        let n: u32 = std::env::var("XEZIM_REF_CYCLES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(run_cycles);
        let ref_cmds = commands_for(n);
        let ref_run = refcpu::run_lane_with_commands(program, &init, n, &ref_cmds);
        if std::env::var_os("XEZIM_XZ_DIAG").is_some() {
            if let Some(xz) = &ref_run.signals_xz {
                let nz = xz.iter().filter(|&&w| w != 0).count();
                println!("refcpu xz diag: nonzero_words={nz} of {}", xz.len());
            }
        }
        let o = ref_run.outcome.expect("outcome");
        println!("refcpu {n} cycles: status={} fault_pc={}", o.status, o.fault_pc);
        if o.status != refcpu::ST_OK {
            for i in 6540..6560 {
                println!("sig {i}: {}", design.names[i]);
            }
            let b = &program.blocks[684];
            println!("block 684 start={} len={}", b.start, b.len);
            for q in b.start..b.start + b.len.min(24) {
                let ins = &program.insns[q as usize];
                println!(
                    "  {q}: op={:?} f={:?}",
                    xezim::compiler::gpu::ir::Op::from_code(ins.op),
                    ins.f
                );
            }
            let base = 60 * 4;
            println!("elem desc @60: {:?}", &program.elem_words[base..base + 4]);
        }
        return;
    }
    let wg: u32 = std::env::var("XEZIM_WORKGROUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    design.ensure_admitted().expect("admitted");
    let placement = if std::env::var_os("XEZIM_PLACEMENT").is_some() {
        driver::Placement::Private
    } else {
        driver::Placement::Memory
    };
    for rep in 0..3 {
        let t = Instant::now();
        let (batch, _info) = driver::run_batch_with_commands_and_workgroup(
            &design.program,
            &[init.clone()],
            1,
            run_cycles,
            500,
            placement,
            &commands_for(run_cycles),
            wg,
        )
        .expect("gpu batch");
        let dt = t.elapsed();
        let o = &batch.lanes[0];
        stop_cycles = o.cycles;
        stop_status = o.status;
        run_stats.push(dt.as_secs_f64());
        println!(
            "gpu run #{rep}: status={} ({}) stop_cycle={} wall={:.3} s ({:.1} us/cycle)",
            o.status,
            o.describe(),
            o.cycles,
            dt.as_secs_f64(),
            dt.as_secs_f64() * 1e6 / o.cycles.max(1) as f64
        );
    }

    // ---- refcpu baseline ---------------------------------------------------
    let t = Instant::now();
    let ref_cmds = commands_for(run_cycles);
    let ref_run = refcpu::run_lane_with_commands(program, &init, run_cycles, &ref_cmds);
    let ref_time = t.elapsed();
    if std::env::var_os("XEZIM_XZ_DIAG").is_some() {
        if let Some(xz) = &ref_run.signals_xz {
            let nz = xz.iter().filter(|&&w| w != 0).count();
            println!("refcpu xz diag: nonzero_words={nz} of {}", xz.len());
        }
    }
    let ref_out = ref_run.outcome.expect("refcpu outcome");
    println!(
        "refcpu: status={} stop_cycle={} wall={:.3} s ({:.1} us/cycle)",
        ref_out.status,
        ref_out.cycles,
        ref_time.as_secs_f64(),
        ref_time.as_secs_f64() * 1e6 / ref_out.cycles.max(1) as f64
    );
    assert_eq!(stop_status, ref_out.status, "gpu/refcpu status disagree");
    assert_eq!(stop_cycles, ref_out.cycles, "gpu/refcpu stop cycle disagree");

    // ---- multi-lane throughput --------------------------------------------
    let tp_cycles: u32 = std::env::var("XEZIM_TP_CYCLES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| run_cycles.min(1000));
    let tp_lanes: Vec<u32> = std::env::var("XEZIM_TP_LANES")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse().ok())
                .collect()
        })
        .filter(|v: &Vec<u32>| !v.is_empty())
        .unwrap_or_else(|| vec![8, 64]);
    // XEZIM_TP_FULL_INIT seeds every lane with the same real Ibex init image
    // (instead of only lane 0); it measures genuinely identical per-lane work.
    let tp_full_init = std::env::var_os("XEZIM_TP_FULL_INIT").is_some();
    for lanes in tp_lanes {
        let inits: Vec<Vec<u32>> = if tp_full_init {
            vec![init.clone(); lanes as usize]
        } else {
            vec![init.clone()]
        };
        let t = Instant::now();
        let (batch, _info) = driver::run_batch_with_commands_and_workgroup(
            &design.program,
            &inits,
            lanes,
            tp_cycles,
            500,
            placement,
            &commands_for(tp_cycles),
            wg,
        )
        .expect("gpu batch");
        let dt = t.elapsed();
        let lane_cycles = lanes as f64 * tp_cycles as f64;
        let tm = &batch.timing;
        let bad_lanes = batch.lanes.iter().filter(|l| l.status != 0).count();
        let max_used_pages = if batch.ram_pages > 0 {
            let entries = batch.ram_pages as usize + 1;
            (0..lanes as usize)
                .map(|l| batch.ram_tables[l * entries + batch.ram_pages as usize])
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        println!(
            "gpu throughput lanes={lanes} cycles={tp_cycles}: wall={:.3} s -> {:.2} M lane-cycles/s (status lane0={}, bad_lanes={bad_lanes}, used_ram_pages={max_used_pages}) [init {:.3} pipeline {:.3} hit={} upload {:.3} dispatch {:.3} readback {:.3} total {:.3}]",
            dt.as_secs_f64(),
            lane_cycles / dt.as_secs_f64() / 1e6,
            batch.lanes[0].status,
            tm.init.as_secs_f64(),
            tm.pipeline.as_secs_f64(),
            tm.pipeline_hit,
            tm.upload.as_secs_f64(),
            tm.dispatch.as_secs_f64(),
            tm.readback.as_secs_f64(),
            tm.total.as_secs_f64(),
        );
    }

    if tp_only {
        return;
    }

    // ---- CPU baseline ------------------------------------------------------
    let cpu_dir = std::env::temp_dir().join("ibex-bench-cpu");
    let _ = std::fs::create_dir_all(&cpu_dir);
    std::env::set_current_dir(&cpu_dir).expect("chdir cpu scratch dir");
    let t1 = Instant::now();
    let sim_run = xezim::simulate_multi(
        &sources, cpu_time_ns, top.as_deref(), &include_dirs, &paths, None, false, None, None,
        &defines, &plusargs, None, &[], 0, u64::MAX, None, &[], None, None, None, None, false,
    )
    .expect("cpu simulation");
    let cpu_total = t1.elapsed();
    let cpu_run = cpu_total
        .checked_sub(elab_time)
        .unwrap_or(cpu_total);
    println!(
        "cpu: wall={:.3} s (total {:.3} s minus elaborate {:.3} s) sim_time={} ns",
        cpu_run.as_secs_f64(),
        cpu_total.as_secs_f64(),
        elab_time.as_secs_f64(),
        cpu_time_ns
    );

    // ---- final-state agreement ---------------------------------------------
    let (batch, _info) = driver::run_batch_with_commands_and_workgroup(
        &design.program,
        &[init],
        1,
        run_cycles,
        500,
        placement,
        &commands_for(run_cycles),
        wg,
    )
    .expect("gpu batch");
    let gpu_words = batch.lane_signals(0).to_vec();
    {
        let mut ref_diff = 0usize;
        for (i, &rv) in ref_run.signals.iter().enumerate() {
            if gpu_words.get(i).copied().unwrap_or(0) != rv {
                ref_diff += 1;
            }
        }
        let mut xz_diff = 0usize;
        if let Some(rx) = &ref_run.signals_xz {
            let n = batch.sig_stride as usize;
            if let Some(gx) = batch.signals_xz.as_ref().map(|all| &all[..n]) {
                for (i, &rv) in rx.iter().enumerate() {
                    let gv = gx.get(i).copied().unwrap_or(0);
                    if gv != rv {
                        xz_diff += 1;
                        if xz_diff <= 8 {
                            println!("  xz diff word {i}: gpu={gv:#x} ref={rv:#x}");
                            if let Some((sig, meta)) = program
                                .signals
                                .iter()
                                .enumerate()
                                .find(|(_, m)| (m.offset..m.offset + m.words).contains(&(i as u32)))
                            {
                                let nm = design.names.get(sig).cloned().unwrap_or_default();
                                let cpu = sim_run.get_signal_value(&nm);
                                println!(
                                    "    sig {sig} {nm} off={} width={} cpu_has_xz={:?} cpu_bits={:x?}",
                                    meta.offset,
                                    meta.width,
                                    cpu.as_ref().map(|v| v.has_xz()),
                                    cpu.as_ref().and_then(|v| v.to_u64())
                                );
                                if let Some(full) = design
                                    .names
                                    .iter()
                                    .position(|n| n.ends_with(nm.rsplit('.').next().unwrap_or("")))
                                {
                                    let _ = full;
                                }
                            }
                        }
                    }
                }
            }
        }
        println!(
            "gpu/refcpu final-state diff: value_words={ref_diff}/{} xz_words={xz_diff}",
            ref_run.signals.len()
        );
    }
    let mut agree = 0usize;
    let mut diffs: Vec<(String, u32, u32)> = Vec::new();
    let mut skipped_x = 0usize;
    for (i, name) in design.names.iter().enumerate() {
        if name.contains("rvfi") || name.contains("tracer") {
            continue;
        }
        let Some(c) = sim_run
            .get_signal_value(name)
            .and_then(|v| v.to_u64())
        else {
            skipped_x += 1;
            continue;
        };
        let off = program.signals[i].offset as usize;
        let g = gpu_words[off];
        if (c as u32) == g {
            agree += 1;
        } else {
            diffs.push((name.clone(), c as u32, g));
        }
    }
    println!(
        "final-state agreement: {} agree, {} differ, {} skipped (X/unreadable), gpu stop_cycle={} vs cpu finish at {} ns ({:.0} cycles at 2 ns/period)",
        agree,
        diffs.len(),
        skipped_x,
        stop_cycles,
        cpu_time_ns.min(26072),
        26072f64 / 2.0
    );
    for (n, c, g) in diffs.iter().take(10) {
        println!("  diff {n}: cpu={c:#x} gpu={g:#x}");
    }
}
