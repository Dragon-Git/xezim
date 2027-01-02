//! Reproducible CPU baseline manifests for the optional GPU regression backend.
//!
//! The oracle state captured here is the same signal and RAM image that the
//! driver reads back. Hashes are deterministic FNV-1a over canonical `u32`
//! records; they deliberately do not rely on a process-randomized hasher. The
//! `seed` field is part of the batch record for a future GPU-resident PRNG, but
//! the current scalar CPU oracle does not consume it.

use super::commands::{CheckFailure, Command};
use super::ir::{DEFAULT_MAX_LANES, Program};
use super::refcpu::{Outcome, RefRun};
use std::fs;
use std::path::Path;

const FNV_OFFSET: u64 = 146_959_810_393_466_560_37;
const FNV_PRIME: u64 = 1_099_511_628_211;

/// Final observable state for one baseline lane.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LaneBaseline {
    pub init: Vec<u32>,
    pub signals: Vec<u32>,
    pub mem: Vec<u32>,
    pub status: u32,
    pub fault_pc: u32,
    pub cycles: u32,
    /// Expected-value comparisons that failed while running this lane.
    pub check_failures: Vec<CheckFailure>,
    /// Deterministic hash of this lane's final signal image, RAM image,
    /// outcome record and checker failures.
    pub state_hash: u64,
}

/// Input, program and output record for one CPU baseline batch.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BatchManifest {
    pub abi: u32,
    pub seed: u64,
    pub lane_count: u32,
    pub cycles: u32,
    pub chunk_cycles: u32,
    /// Hash of every static program record that can affect lane execution.
    pub program_hash: u64,
    pub lanes: Vec<LaneBaseline>,
    /// Hash of the program, seed, dispatch parameters and initial lane images.
    pub input_hash: u64,
    /// Hash of lane `state_hash` values in batch order.
    pub result_hash: u64,
}

impl BatchManifest {
    /// Persist this baseline as a deterministic pretty-printed JSON artifact.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self).map_err(|err| err.to_string())?;
        fs::write(path.as_ref(), json)
            .map_err(|err| format!("write baseline manifest: {err}"))
    }

    /// Reload a baseline artifact previously written by [`Self::save`].
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let text = fs::read_to_string(path.as_ref())
            .map_err(|err| format!("read baseline manifest: {err}"))?;
        serde_json::from_str(&text).map_err(|err| err.to_string())
    }

    /// Verify ABI compatibility, lane counts, stored lane state hashes and the
    /// batch result hash. Program/input agreement still has to be established
    /// against the originating device program and command stream.
    pub fn verify(&self) -> Result<(), String> {
        if self.abi != super::ir::ABI_VERSION {
            return Err(format!(
                "manifest ABI {} does not match device ABI {}",
                self.abi,
                super::ir::ABI_VERSION
            ));
        }
        if self.lane_count != self.lanes.len() as u32 {
            return Err(format!(
                "manifest lane count {} disagrees with {} stored lanes",
                self.lane_count,
                self.lanes.len()
            ));
        }
        if self.cycles == 0 || self.chunk_cycles == 0 {
            return Err("manifest has zero cycle or chunk-cycle budget".to_string());
        }
        for (index, lane) in self.lanes.iter().enumerate() {
            let expected = baseline_state_hash(lane);
            if lane.state_hash != expected {
                return Err(format!("lane {index} state hash does not match its stored state"));
            }
        }

        let mut result_hash = FNV_OFFSET;
        result_hash = mix_u32(result_hash, self.lanes.len() as u32);
        for lane in &self.lanes {
            result_hash = mix_u64(result_hash, lane.state_hash);
        }
        if self.result_hash != result_hash {
            return Err("manifest result hash does not match stored lane state hashes".to_string());
        }
        Ok(())
    }
}

#[inline]
fn mix_u32(mut hash: u64, word: u32) -> u64 {
    hash ^= word as u64;
    hash.wrapping_mul(FNV_PRIME)
}

fn mix_slice(mut hash: u64, words: &[u32]) -> u64 {
    hash = mix_u32(hash, words.len() as u32);
    for &word in words {
        hash = mix_u32(hash, word);
    }
    hash
}

fn mix_u64(mut hash: u64, value: u64) -> u64 {
    hash = mix_u32(hash, value as u32);
    hash = mix_u32(hash, (value >> 32) as u32);
    hash
}

fn outcome_words(outcome: &Outcome) -> [u32; 3] {
    [outcome.status, outcome.fault_pc, outcome.cycles]
}

fn failure_words(failure: &CheckFailure) -> [u32; 6] {
    [
        failure.cycle,
        failure.signal,
        failure.word,
        failure.expected,
        failure.actual,
        failure.mask,
    ]
}

/// Hash the static program layout, instruction stream, descriptor pools and
/// RAM initialization image.
pub fn program_hash(program: &Program) -> u64 {
    let mut hash = FNV_OFFSET;
    hash = mix_u32(hash, super::ir::ABI_VERSION);
    hash = mix_u32(hash, program.num_regs);
    hash = mix_u32(hash, program.nba_cap);
    hash = mix_u32(hash, program.nba_plane_words());
    hash = mix_u32(hash, program.max_settle);
    hash = mix_u32(hash, program.reg_words);
    hash = mix_u32(hash, program.sig_stride);
    hash = mix_u32(hash, program.mem_stride);
    // The four-state mask planes are part of the program's observable
    // behavior: a two-state and a four-state program with identical value
    // images must not share a manifest hash.
    hash = mix_u32(hash, u32::from(program.four_state));
    // The settle execution order is part of the schedule contract: two
    // programs with identical instruction streams but different layerings
    // must not share a manifest hash.
    hash = mix_u32(hash, program.settle_order.len() as u32);
    hash = mix_u32(hash, u32::from(program.has_comb_cycle));
    hash = mix_slice(hash, &program.settle_order);
    // The wavefront pruning tables are part of the schedule contract as well.
    hash = mix_u32(hash, program.max_comb_layer);
    hash = mix_u32(hash, u32::from(program.auto_clock));
    hash = mix_slice(hash, &program.layer_block_offs);
    hash = mix_slice(hash, &program.layer_blocks);
    hash = mix_slice(hash, &program.block_reads_offs);
    hash = mix_slice(hash, &program.block_reads);
    hash = mix_slice(hash, &program.dynamic_read_bits);
    hash = mix_slice(hash, &program.cycle_member_bits);
    hash = mix_slice(hash, &program.block_layer);
    hash = mix_slice(hash, &program.word_readers_offs);
    hash = mix_slice(hash, &program.word_readers);

    for sig in &program.signals {
        hash = mix_u32(hash, sig.width);
        hash = mix_u32(hash, sig.words);
        hash = mix_u32(hash, sig.offset);
        hash = mix_u32(hash, u32::from(sig.signed));
    }
    for block in &program.blocks {
        hash = mix_u32(hash, block.start);
        hash = mix_u32(hash, block.len);
        hash = mix_u32(hash, block.kind as u32);
        hash = mix_u32(hash, block.clock_sig);
        hash = mix_u32(hash, block.edge);
        hash = mix_u32(hash, block.event);
    }
    for insn in &program.insns {
        hash = mix_u32(hash, insn.op);
        for &word in &insn.f {
            hash = mix_u32(hash, word);
        }
    }
    hash = mix_slice(hash, &program.const_words);
    hash = mix_slice(hash, &program.jump_words);
    hash = mix_slice(hash, &program.elem_words);
    for seg in &program.mem_segs {
        hash = mix_u32(hash, seg.base);
        hash = mix_u32(hash, seg.count);
        hash = mix_u32(hash, seg.width);
        hash = mix_u32(hash, seg.mask);
    }
    if program.four_state {
        hash = mix_slice(hash, &program.sig_xz_init);
        hash = mix_slice(hash, &program.mem_xz_init);
    }
    mix_slice(hash, &program.mem_init)
}

fn observable_state_hash(
    signals: &[u32],
    mem: &[u32],
    outcome: &Outcome,
    check_failures: &[CheckFailure],
) -> u64 {
    let mut hash = FNV_OFFSET;
    hash = mix_slice(hash, signals);
    hash = mix_slice(hash, mem);
    for &word in &outcome_words(outcome) {
        hash = mix_u32(hash, word);
    }
    hash = mix_u32(hash, check_failures.len() as u32);
    for failure in check_failures {
        for &word in &failure_words(failure) {
            hash = mix_u32(hash, word);
        }
    }
    hash
}

/// Hash one lane's final observable state.
pub fn lane_state_hash(run: &RefRun) -> u64 {
    let outcome = run.outcome.unwrap_or(Outcome {
        status: 0,
        fault_pc: 0,
        cycles: 0,
    });
    observable_state_hash(&run.signals, &run.mem, &outcome, &run.check_failures)
}

/// Recompute the state hash stored on a persisted baseline lane.
pub fn baseline_state_hash(lane: &LaneBaseline) -> u64 {
    let outcome = Outcome {
        status: lane.status,
        fault_pc: lane.fault_pc,
        cycles: lane.cycles,
    };
    observable_state_hash(
        &lane.signals,
        &lane.mem,
        &outcome,
        &lane.check_failures,
    )
}

fn baseline_lane(init: &[u32], run: RefRun) -> LaneBaseline {
    let outcome = run.outcome.unwrap_or(Outcome {
        status: 0,
        fault_pc: 0,
        cycles: 0,
    });
    let state_hash = lane_state_hash(&run);
    LaneBaseline {
        init: init.to_vec(),
        signals: run.signals,
        mem: run.mem,
        status: outcome.status,
        fault_pc: outcome.fault_pc,
        cycles: outcome.cycles,
        check_failures: run.check_failures,
        state_hash,
    }
}

/// Run the scalar CPU oracle for `inits`, without preloaded commands, then package
/// deterministic input and output hashes in a manifest. This does not touch a GPU adapter.
pub fn cpu_baseline(
    program: &Program,
    inits: &[Vec<u32>],
    cycles: u32,
    chunk_cycles: u32,
    seed: u64,
) -> Result<BatchManifest, String> {
    cpu_baseline_with_commands(program, inits, cycles, chunk_cycles, seed, &[])
}

/// [`cpu_baseline`] with a shared validated-per-cycle command stream for every lane.
pub fn cpu_baseline_with_commands(
    program: &Program,
    inits: &[Vec<u32>],
    cycles: u32,
    chunk_cycles: u32,
    seed: u64,
    commands: &[Command],
) -> Result<BatchManifest, String> {
    program.validate()?;
    if inits.is_empty() {
        return Err("baseline batch has no lanes".to_string());
    }
    if inits.len() > DEFAULT_MAX_LANES as usize {
        return Err(format!(
            "{} baseline lanes exceed the {DEFAULT_MAX_LANES}-lane batch limit",
            inits.len()
        ));
    }
    if cycles == 0 || chunk_cycles == 0 {
        return Err("baseline batch has zero cycles or chunk cycles".to_string());
    }
    super::commands::validate(program, commands, cycles)?;
    for init in inits {
        if init.len() != program.sig_stride as usize {
            return Err(format!(
                "lane init has {} words but the signal stride is {}",
                init.len(),
                program.sig_stride
            ));
        }
    }

    let lanes: Vec<LaneBaseline> = inits
        .iter()
        .map(|init| {
            baseline_lane(
                init,
                super::refcpu::run_lane_with_commands(program, init, cycles, commands),
            )
        })
        .collect();

    let program_hash = program_hash(program);
    let mut input_hash = FNV_OFFSET;
    input_hash = mix_u32(input_hash, super::ir::ABI_VERSION);
    input_hash = mix_u64(input_hash, seed);
    input_hash = mix_u32(input_hash, lanes.len() as u32);
    input_hash = mix_u32(input_hash, cycles);
    input_hash = mix_u32(input_hash, chunk_cycles);
    input_hash = mix_u64(input_hash, program_hash);
    input_hash = mix_u32(input_hash, commands.len() as u32);
    for cmd in commands {
        for &word in &cmd.words() {
            input_hash = mix_u32(input_hash, word);
        }
    }
    for lane in &lanes {
        input_hash = mix_slice(input_hash, &lane.init);
    }

    let mut result_hash = FNV_OFFSET;
    result_hash = mix_u32(result_hash, lanes.len() as u32);
    for lane in &lanes {
        result_hash = mix_u64(result_hash, lane.state_hash);
    }

    Ok(BatchManifest {
        abi: super::ir::ABI_VERSION,
        seed,
        lane_count: lanes.len() as u32,
        cycles,
        chunk_cycles,
        program_hash,
        lanes,
        input_hash,
        result_hash,
    })
}
