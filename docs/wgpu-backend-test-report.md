# wgpu regression backend: implementation and measurement report

Status: implementation branch, **no upstream PR**. The backend is library-only
behind an off-by-default Cargo feature; the interpreter remains the default and
the semantic oracle.

Planning branch: `wgpu-backend` (documentation only).
Implementation branch: `wgpu-backend-impl`, based on `wgpu-backend` @
`9b22aaa6`, which is `origin/main` @ `50a3316e` plus the plan.

## 1. What was built

| File | Lines | Role |
|---|---|---|
| `src/compiler/gpu/ir.rs` | 341 | Versioned device program: fixed-width records, opcodes, width/signedness metadata, shader-side limits |
| `src/compiler/gpu/lower.rs` | 502 | `TsInsn` → device records, whole-block admission, branch fixups |
| `src/compiler/gpu/refcpu.rs` | 371 | Host model of the device interpreter — the fast oracle for kernel bugs |
| `src/compiler/gpu/driver.rs` | 528 | wgpu device/adapter setup, buffers, pipeline, chunked dispatch, readback |
| `src/compiler/gpu/shader.wgsl` | 553 | Private-state WGSL interpreter: one invocation per lane, per-cycle clock/NBA/settle schedule |
| `src/compiler/gpu/shader_mem.wgsl` | — | Storage-buffer WGSL interpreter: per-lane slices for signals, registers and the NBA queue |
| `src/compiler/simulator/gpu_extract.rs` | 399 | `Simulator` → `Design`: block extraction, clock-domain check, capability report |
| `tests/gpu_backend.rs` | ~790 | Admission, kernel-vs-`refcpu`, differential vs CPU, corpus scan, mutants |
| `tests/gpu_perf.rs` | ~350 | Frozen-workload performance measurements with automatic state placement |
| `tests/fixtures/minirisc.sv` | — | Synthesizable two-state RISC core used as the real-RTL workload |
| `examples/sv_check.rs` | 21 | Ad-hoc harness: print a design's capability report |

Existing code touched, all additive and gated:

- `Cargo.toml`: optional `wgpu`/`bytemuck`/`pollster` behind feature `gpu`;
  `naga` as a dev-dependency for WGSL parse checks.
- `src/compiler/mod.rs`, `src/compiler/simulator.rs`: two `#[cfg(feature = "gpu")]`
  module declarations.
- `src/compiler/bytecode/two_state.rs`: `lower_two_state` split into
  `lower_two_state_impl(..., fuse)`; `lower_two_state` still passes `fuse = true`,
  so the CPU lowering is byte-identical. `lower_two_state_unfused` is the new
  entry point the device backend uses, because expanding the CPU's fused pairs
  on the device would add work and enlarge the device opcode set for nothing.

`cargo check --tests` (no features) passes, so a plain build never sees the
backend.

## 2. Admission contract

Admission is per block and all-or-nothing; the batch is refused rather than run
with a silently missing always block. Accepted today:

- two-state code only: the stream comes from the interpreter's own X-free
  lowering (`lower_two_state_unfused`), so a block that can see X/Z was already
  refused upstream;
- values ≤ 32 bits;
- one clock domain (a single `posedge`/`negedge` signal and edge);
- `always_ff`/clocked blocks plus `always_comb`-style combinational entries;
- blocking and nonblocking assignment, arithmetic/bitwise/compare/select/branch,
  bit and part selects, concatenation/replication, static loops.

Refused with a reason in `Design::rejected` and surfaced by
`Design::capability_report()`: wider-than-32-bit values, multiple clock domains,
WAIT/timing controls, AST fallback, element addressing (arrays), and any opcode
the device set does not encode.

Lane faults are explicit statuses, never silent wrong results: `ST_FAULT`
(unknown opcode, divide by zero, hostile index), `ST_SETTLE` (combinational logic
did not converge within `MAX_SETTLE = 128` passes), `ST_NBA_OVERFLOW`,
`ST_DIVERGED` (instruction budget exhausted inside one block).

## 3. Correctness evidence

Run: `cargo test --features gpu --test gpu_backend` → **19 passed, 0 failed**
(93 s). Categories:

- admission: `probe_design_extraction`, `rejects_a_signal_wider_than_the_domain`,
  `rejects_two_clock_domains`, `rejects_four_state_reads`;
- kernel vs host model: `kernel_matches_reference_on_random_programs` (48
  deterministic random straight-line programs over the whole opcode set, checked
  against `refcpu`);
- differential vs the CPU simulator, final images compared signal by signal
  (clock excluded, since the CPU testbench drives it): comb-chain/`assign`
  settle, NBA last-write-wins and blocking order, signed shift/compare,
  concat/replicate/slices, nested `if`/`else` FSM, and
  `tests/fixtures/minirisc.sv` (a synthesizable processor);
- corpus scan over `tests/` (1252 `.sv` files, 400 scanned).

### 3.1 Corpus admission (measured, not estimated)

```
corpus: 1252 files (400 scanned), 397 elaborated, 11 fully admitted, 124 with rejections
corpus blocks: 100 admitted of 8208 (8108 rejected, 1.2% admitted)
  3581  width 48 exceeds the 32-bit device domain
  1288  width 64 exceeds the 32-bit device domain
   710  width 1024 exceeds the 32-bit device domain
   398  width 296 exceeds the 32-bit device domain
   255  interpreted continuous assign is CPU-only
   217  width 128 exceeds the 32-bit device domain
   212  unsupported comb entry is CPU-only
```

This is the honest capability picture: **the 32-bit domain is the binding
constraint, not the opcode set.** Widening to 64 bits (1288 + 264 rejected
blocks) is the single highest-value next step for coverage, and multiword
arithmetic the step after that.

### 3.2 Mutants (oracle sensitivity)

The differential tests above only prove agreement. These mutants are deliberately
broken programs run through the *real kernel*; each must be caught by the same
comparison, otherwise that mechanism's test has no discriminating power.

```
mutant add→sub:        1 signal disagrees: c
mutant NBA→blocking:   2 signals disagree: x, y
mutant no-settle:      lane faulted: combinational logic did not settle
```

Width-mask mutants were deliberately not added: `Store`/`StoreNba` already mask
by the destination signal width, so removing a `Mask` opcode is an equivalent
mutant on these workloads. Truncation is covered by the width-boundary cases in
the differential tests instead of by a mutant that cannot change behavior.

## 4. Performance measurements

Environment: Apple M2 Pro, `backend=Metal`, `type=IntegratedGpu`,
`max_storage_buffer=4294967292`, `max_compute_invocations=1024`.
Command: `cargo test --release --features gpu --test gpu_perf -- --nocapture`.
Median of 5 samples after one discarded warm-up. Both workloads are the same
source on every side; the device image is extracted from the CPU elaboration of
that source. The driver chooses private state arrays when the program fits, and
storage-buffer slices otherwise; the benchmark report does not label that choice.

Programs: MiniRISC = 328 instructions, 7 blocks, 25 signals, 198 regs/lane,
37 NBA slots/lane; `large_signal_array` = 257 instructions, 1 block, 1025
signals, 256 regs/lane, 64 NBA slots/lane. Elaboration (one-off, excluded from
the GPU batch timing): 1.38 ms / 4.80 ms.

### MiniRISC, 2000 cycles per lane

| Side | Wall (median) | lane-cycles/s | vs serial | vs 10-thread |
|---|---|---|---|---|
| CPU serial, run only | 4.53 ms | 441,245 | 1.0x | — |
| CPU 10 threads × 10 | 9.40 ms | 2,127,273 | 4.8x | 1.0x |
| GPU 64 lanes | 139.34 ms | 918,630 | 2.1x | 0.4x |
| GPU 256 lanes | 141.37 ms | 3,621,787 | 8.2x | 1.7x |
| GPU 1024 lanes | 142.79 ms | 14,342,385 | 32.5x | 6.7x |
| GPU 4096 lanes | 146.56 ms | 55,894,100 | 126.7x | 26.3x |

### Large signal plane, 2000 cycles per lane

| Side | Wall (median) | lane-cycles/s | vs serial | vs 10-thread |
|---|---|---|---|---|
| CPU serial, run only | 8.03 ms | 249,203 | 1.0x | — |
| CPU 10 threads × 10 | 21.82 ms | 916,429 | 3.7x | 1.0x |
| GPU 64 lanes | 386.90 ms | 330,831 | 1.3x | 0.4x |
| GPU 256 lanes | 390.14 ms | 1,312,337 | 5.3x | 1.4x |
| GPU 1024 lanes | 403.81 ms | 5,071,715 | 20.4x | 5.5x |
| GPU 4096 lanes | 523.49 ms | 15,648,921 | 62.8x | 17.1x |

### What the numbers say

1. **Batch parallelism works.** Throughput grows with lane count: MiniRISC
   reaches 55.89M lane-cycles/s at 4096 lanes, and the large signal plane reaches
   15.65M lane-cycles/s. The 64–256 lane points are launch/occupancy-bound and
   remain below the 10-thread CPU baseline.
2. **The large signal plane costs more per lane.** At 4096 lanes, MiniRISC is
   about 3.6x faster than the generated large design. The large design's 1025
   signals exceed the private-array signal bound, so its lane state lives in
   storage-buffer slices; this measures the memory-plane path rather than a
   register-heavy processor core.
3. **The win is a batch win, not a single-lane win.** Per-lane kernel startup,
   state access and dispatch overhead are still much larger than the CPU
   interpreter's per-cycle cost; the GPU advantage appears when many independent
   regression vectors fill the device.
4. **The 16384-lane point remains excluded.** The driver still needs an explicit
   lane-count and host-memory budget before that sweep can be trusted.

## 5. What the measurement does *not* cover

- **Lowered program, per-batch pipeline**: the GPU timing covers upload,
  dispatch, readback, and the shader module/bind-group layout/pipeline created
  for that batch; elaboration is excluded. A cached pipeline would remove the
  latter cost on repeated batches, but the current driver does not retain one.
- **CPU baseline includes elaboration** (one `simulate` per instance), 1.38 ms
  and 4.80 ms respectively; the run-only CPU times above exclude elaboration.
- **Final images only.** Signals are compared after the last cycle, not per
  cycle; a transient divergence that reconverges is invisible.
- **Single machine, single backend**: Metal on an integrated GPU. No Linux/
  Vulkan run, no discrete GPU, no CI coverage yet.
- **No chunking / interactive mode**: every batch runs its full cycle budget in
  one dispatch (`chunk_cycles == cycles`); parking, host service and watchdog
  behavior are untested.
- **Not implemented at all yet**: four-state execution, >32-bit values, multiple
  clock domains, GPU-resident stimulus/checker commands, the Rust/DPI host
  service, CLI/manifest wiring, coverage/checkpoint integration.

## 6. Next steps, ordered by measured bottleneck

1. **64-bit values** (and then multiword) — lifts the dominant rejection reason
   and is pure admission/lowering work with an existing oracle.
2. **Profile private vs memory placement** — measure kernel registers,
   occupancy and spill for each path; storage-buffer slices already exist for
   programs that exceed the private-array bounds.
3. **Settle cost** — re-run only blocks whose inputs changed instead of the
   whole combinational set each pass.
4. **Lane compaction** — lanes finish at different cycles; compacting finished
   lanes keeps the tail of a batch from idling the device.
5. **CLI + manifest wiring** and an explicit `--sim-backend=cpu|gpu` with no
   silent fallback, so a batch regression is runnable without a test harness.
6. **Four-state planes** and X/Z differential tests, then GPU-resident
   stimulus/checking, then the DPI host service.

Nothing in this report justifies a speedup claim outside these two workloads on
this one machine.
