//! One-off static analysis of the GPU IR on a design: op histogram,
//! adjacent-pair histogram, redundant LoadSig (CSE), LoadSig-after-store
//! forwarding and Concat2 chain opportunities.
//!
//! Usage: cargo run --release --features gpu --example insn_stats -- \
//!   <ibex-xezim-files.f>
#![cfg(feature = "gpu")]

use std::collections::HashMap;
use std::path::Path;

use xezim::compiler::gpu::ir::{Insn, Op};

fn load_sources(args_file: &Path) -> (Vec<String>, Vec<String>, Vec<String>, Vec<String>, Vec<(String, Option<String>)>, Option<String>) {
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
                defines.push((v.to_string(), None));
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

/// Ops that write the signal plane through field `idx` (sig word index).
fn sig_write_field(op: Op) -> Option<usize> {
    match op {
        Op::Store | Op::WStore => Some(0),
        Op::ConstStore | Op::SigStore => Some(2),
        Op::RangeStore | Op::RangeStoreDyn => Some(0),
        Op::WRangeStore => Some(0),
        Op::ElemStore => Some(0),
        Op::BitStoreDyn => Some(0),
        _ => None,
    }
}

/// Ops that read the signal plane whole-word through field `idx`.
fn sig_read_field(op: Op) -> Option<usize> {
    match op {
        Op::LoadSig => Some(1),
        _ => None,
    }
}

fn is_branch(op: Op) -> bool {
    matches!(op, Op::Jmp | Op::BrFalse | Op::BrNz | Op::BrSigFalse | Op::CaseJmp | Op::CaseMaskJmp | Op::Halt | Op::Finish)
}

fn main() {
    let args_file = std::env::args().nth(1).expect("args file");
    let args_file = Path::new(&args_file);
    let (paths, sources, include_dirs, lib_dirs, defines, top) = load_sources(args_file);
    xezim::set_library_cli(xezim::LibraryCli {
        lib_files: Vec::new(),
        lib_dirs,
        lib_exts: None,
        primitive_verbose: false,
        macro_carry: xezim::LibraryMacroCarry::None,
    });
    let mut sim = xezim::simulate_multi(
        &sources, 0, top.as_deref(), &include_dirs, &paths, None, false, None, None, &defines,
        &[], None, &[], 0, u64::MAX, None, &[], None, None, None, None, false,
    )
    .expect("elaboration");
    sim.prepare_gpu_time_zero();
    let design = sim.gpu_design();
    assert!(design.rejected.is_empty(), "{}", design.capability_report());
    let program = &design.program;
    println!(
        "blocks={} insns={} sig_stride={} n_regs={} reg_words={} mem_stride={}",
        program.blocks.len(),
        program.insns.len(),
        program.sig_stride,
        program.num_regs,
        program.reg_words,
        program.mem_stride
    );
    for (i, seg) in program.mem_segs.iter().enumerate() {
        println!(
            "mem_seg {i}: base={} count={} width={} mask={:#x}",
            seg.base, seg.count, seg.width, seg.mask
        );
    }
    let mut wmax = 0u32;
    let mut wh: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
    for s in &program.signals {
        wmax = wmax.max(s.width);
        *wh.entry(s.width).or_default() += 1;
    }
    println!("signal max width = {wmax}; histogram = {wh:?}");

    let mut op_hist: HashMap<String, u64> = HashMap::new();
    let mut pair_hist: HashMap<(String, String), u64> = HashMap::new();
    let mut redundant_loads: u64 = 0;
    let mut forwarded_loads: u64 = 0;
    let mut total_loads: u64 = 0;
    let mut concat_chain_lens: HashMap<u32, u64> = HashMap::new();
    let mut blocks_with_run_ge: HashMap<u32, u64> = HashMap::new();

    for block in &program.blocks {
        let s = block.start as usize;
        let e = s + block.len as usize;
        let insns: &[Insn] = &program.insns[s..e];
        // longest straight-line run (between branches)
        let mut run = 0u32;
        let mut max_run = 0u32;
        // (sig -> last writer kind) per straight-line region
        let mut region_writers: HashMap<u32, ()> = HashMap::new();
        // (sig -> temp reg holding it)
        let mut loaded: HashMap<u32, u32> = HashMap::new();
        let mut prev_op: Option<Op> = None;
        for insn in insns {
            let op = match Op::from_code(insn.op) {
                Some(o) => o,
                None => continue,
            };
            *op_hist.entry(format!("{op:?}")).or_insert(0) += 1;
            if let Some(prev) = prev_op {
                if !is_branch(prev) {
                    *pair_hist
                        .entry((format!("{prev:?}"), format!("{op:?}")))
                        .or_insert(0) += 1;
                }
            }
            if is_branch(op) {
                run = 0;
                region_writers.clear();
                loaded.clear();
                prev_op = Some(op);
                continue;
            }
            run += 1;
            max_run = max_run.max(run);
            // signal write invalidates cached loads of that word
            if let Some(field) = sig_write_field(op) {
                let sig = insn.f[field];
                region_writers.insert(sig, ());
                loaded.remove(&sig);
            }
            // load: CSE / forwarding accounting
            if let Some(field) = sig_read_field(op) {
                let sig = insn.f[field];
                total_loads += 1;
                if loaded.contains_key(&sig) {
                    redundant_loads += 1;
                } else if region_writers.contains_key(&sig) {
                    forwarded_loads += 1;
                } else {
                    loaded.insert(sig, insn.f[0]);
                }
            }
            // temp-register defs also can serve as "known" values, but
            // conservatively only track same-sig reloads above.
            prev_op = Some(op);
        }
        *blocks_with_run_ge.entry(16).or_insert(0);
        if max_run >= 16 {
            *blocks_with_run_ge.entry(16).or_insert(0) += 1;
        }
        // Concat2 chains: t_{k} = f0 of next chain whose f1 == prev f0
        let mut i = 0usize;
        while i < insns.len() {
            if Op::from_code(insns[i].op) == Some(Op::Concat2) {
                let mut len = 1u32;
                let mut j = i + 1;
                while j < insns.len()
                    && Op::from_code(insns[j].op) == Some(Op::Concat2)
                    && insns[j].f[1] == insns[j - 1].f[0]
                {
                    len += 1;
                    j += 1;
                }
                *concat_chain_lens.entry(len).or_insert(0) += 1;
                i = j;
            } else {
                i += 1;
            }
        }
    }

    let total: u64 = op_hist.values().sum();
    println!("\n=== op histogram (total {total}) ===");
    let mut ops: Vec<_> = op_hist.into_iter().collect();
    ops.sort_by_key(|(_, v)| std::cmp::Reverse(*v));
    for (name, count) in &ops {
        println!("{name:24} {count:7} {:5.1}%", 100.0 * *count as f64 / total as f64);
    }

    println!("\n=== top adjacent pairs ===");
    let mut pairs: Vec<_> = pair_hist.into_iter().collect();
    pairs.sort_by_key(|(_, v)| std::cmp::Reverse(*v));
    for ((a, b), count) in pairs.iter().take(20) {
        println!("{a:24} -> {b:24} {count:7} {:5.1}%", 100.0 * *count as f64 / total as f64);
    }

    println!("\n=== load opportunities ===");
    println!("total LoadSig:          {total_loads}");
    println!("redundant (CSE-able):   {redundant_loads} ({:.1}%)", 100.0 * redundant_loads as f64 / total_loads.max(1) as f64);
    println!("forwardable (store->load): {forwarded_loads} ({:.1}%)", 100.0 * forwarded_loads as f64 / total_loads.max(1) as f64);

    println!("\n=== Concat2 chain lengths ===");
    let mut chains: Vec<_> = concat_chain_lens.into_iter().collect();
    chains.sort_by_key(|(l, _)| *l);
    for (len, count) in &chains {
        println!("chain len {len}: {count}");
    }

    println!("\nblocks with straight-line run >= 16: {}", blocks_with_run_ge.get(&16).copied().unwrap_or(0));
}
