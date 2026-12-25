# Optional wgpu regression backend: implementation plan

Status: design only; no backend implementation or performance result is claimed yet.

Planning base: xezim `50a3316e` (`origin/main`), branch `wgpu-backend`.

## 1. Objective and non-goals

Add an opt-in wgpu compute backend that executes a deliberately restricted,
statically admitted SystemVerilog bytecode program on many independent
regression lanes. The primary workload is the same compiled design run with
many independent stimulus streams, seeds, or test vectors. The optimization
target is completed, correct lane-cycles per second for the whole regression,
including data transfer and readback, not shader occupancy in isolation.

The first version must preserve the existing CPU interpreter and optional JIT
as the default. A normal build must not require a GPU, a graphics driver, or
wgpu dependencies. An explicitly requested GPU run must never silently turn an
unsupported or failed execution into a purportedly successful CPU/GPU result.

Non-goals for the initial backend:

- executing arbitrary SystemVerilog or UVM in WGSL;
- bit-blasting a gate netlist, or replacing the existing SV compiler front end;
- parallelizing processes inside one event-driven simulation across GPU
  invocations;
- supporting classes, strings, queues, associative/dynamic arrays, file I/O,
  arbitrary system tasks, callbacks into native code, or dynamic scheduling;
- assuming that GPU execution is faster for one small design or a short run;
- reinterpreting Rust enum, `Value`, `Insn`, or `TsInsn` memory as a GPU ABI.

A single-lane interactive mode and within-design parallelism are possible later
projects. They are not allowed to dilute the batch-regression vertical slice.

## 2. What the current implementation gives us

The current tree already has several execution representations and fast paths:

- `CompiledBlock` owns four-state `Insn` streams, register counts, fallback and
  NBA metadata (`src/compiler/bytecode.rs`, `bytecode/instructions.rs`).
- Two-state lowering converts eligible X-free operations to `TsInsn`; the
  regular edge dispatcher tries native/JIT, two-state arena, ordinary two-state
  execution, then the four-state interpreter
  (`bytecode/two_state.rs`, `simulator/bytecode_runtime.rs`).
- The Cranelift backend demonstrates whole-block admission and the distinction
  between pre-side-effect transient bailout and permanent fallback
  (`src/compiler/jit.rs`). GPU admission needs the same discipline, but cannot
  use its native FFI bridge from a shader.
- Packed memories use value and X/Z planes and narrow cell storage
  (`simulator/packed_mem.rs`). This is a useful semantic and layout reference,
  not a device-addressable format: arena pointers and host indices must be
  explicitly translated.
- Isolated CPU execution already separates read views, writes, and NBA merge
  work. The edge scheduler calibrates serial versus parallel execution because
  a fixed instruction-count parallel gate previously made some workloads about
  6x slower (`simulator/edges.rs`). The GPU backend must therefore amortize by
  independent lanes and long chunks, not dispatch one tiny block per cycle.

These paths remain the semantic references. In particular, the two-state path
is not proof that arbitrary four-state SV may be evaluated with two-state GPU
arithmetic.

## 3. Execution model

### 3.1 One independent regression lane per invocation

Each invocation owns all mutable state for one independent run:

- architectural signals and memory;
- VM registers, program counter and process/block state;
- pending NBA state and combinational dirty state;
- stimulus and checker cursors;
- deterministic seed state, when random stimulus is admitted;
- completion, failure and host-service status.

The compiled program, width/signedness metadata and constant pools are shared
and read-only. No baseline kernel uses cross-lane atomics, workgroup-wide
cooperative scheduling, or a shared architectural-state buffer. Consequently,
GPU workgroup synchronization is not an RTL synchronization mechanism.

A lane executes its own instructions sequentially, preserving blocking order,
NBA program order and deterministic last-write-wins behavior. Independent lanes
provide parallelism. Divergent branches may reduce efficiency but must not
change results.

Initial workgroup size is a measured tuning parameter (start experiments at 64,
then test 32/128/256); it is not part of the semantic ABI. The dispatch size is
the number of active lanes, rounded up with an explicit lane-count guard.

### 3.2 Supported scheduling subset

The initial synthesizable subset is statically elaborated and flattened by the
existing compiler. Admission starts with:

- fixed-width packed integral values and fixed-size unpacked memories;
- continuous assignments, `always_comb`, and clocked `always`/`always_ff` blocks
  with static sensitivity;
- blocking and nonblocking assignments;
- structured arithmetic, bitwise, comparison, select and branch operations.

Stimulus changes top-level inputs at cycle boundaries. The GPU owns active,
NBA/update and combinational-settle phases inside a chunk; there is no host
round-trip for every clock. Combinational settling uses the existing dirty
relations, with a compile-time or run-configured iteration limit. Failure to
settle is an explicit lane fault, not acceptance of the last intermediate
value. A later topological schedule may remove fixed-point iterations only
after an oracle proves equivalence.

Delays, `wait`, named events, fork/join, dynamic process creation, force/release,
and arbitrary testbench timing are outside the first admission set. Interactive
CPU-driven co-simulation may retain those features on the CPU, but the GPU side
still sees only cycle-boundary pokes and samples.

### 3.3 Bounded chunks and recovery

A kernel processes a configurable number of cycles and an instruction/fuel
budget. This bounds driver watchdog risk, permits progress reporting, and
creates committed checkpoints for host service. A lane that needs native code,
I/O, or unsupported dynamic behavior exits only at a defined boundary with a
status such as `NEEDS_HOST`, `FAULT`, `SETTLE_LIMIT`, or `DONE`.

There is no resume-the-interpreter-after-partial-GPU-side-effects fallback.
Whole-design admission happens before execution. If automatic backend selection
is offered later, an ineligible batch stays entirely on CPU. With an explicit
GPU request, ineligibility is an actionable error. A faulted lane may be rerun
on CPU from its initial snapshot for diagnosis, but that rerun is not included
in successful GPU throughput.

## 4. Stable GPU IR and data layout

### 4.1 Lowering pipeline

```text
SV source
  -> existing parse/elaboration and CompiledBlock/TsInsn metadata
  -> whole-design GPU admission and capability report
  -> explicit, versioned GpuProgram (fixed-width records + pools)
  -> WGSL interpreter, shared by all lanes
```

Do not serialize Rust enums with serde/bincode and cast the bytes on the GPU.
Do not bake host pointers, `SigId` indexes into a process-local table, or packed
arena addresses into the program. Lowering resolves all signal and memory
references into GPU-buffer offsets and records width, signedness and four-state
behavior explicitly.

A capability report lists each rejected block, opcode and dynamic property.
This report is available to users and tests; it is not just a debug log.

### 4.2 Versioned records

Start with a fixed 16-byte instruction record:

```text
opcode: u16, flags: u16,
dst: u16, src_a: u16, src_b: u16, src_c: u16,
imm_or_pool_index: u32
```

The program header contains a magic value, ABI version, opcode-set version,
design hash, register/signal/memory strides, NBA capacity and execution limits.
Large constants, widths and auxiliary operands live in aligned constant pools.
Rust host records use explicit `#[repr(C)]`/Pod encoding and static size/alignment
tests; WGSL declarations have matching layout tests. Native endianness is not
an interchange format for snapshots.

The opcode set is append-only within an ABI version. Unknown opcodes fail
admission or validation; they are never treated as NOP.

### 4.3 State planes

The layout is structure-of-arrays, lane-major for per-lane cursors and tiled for
large signal/memory arrays after profiling:

- `program`, `constants`, `metadata`: read-only shared storage;
- `value[]`: per-lane register/signal value words;
- `xz[]`: matching unknown/high-impedance plane in four-state mode;
- `mem_value[]`, `mem_xz[]`: fixed-stride per-lane memory;
- `lane_state[]`: PC, active block, cycle, command cursor, status and fault PC;
- `nba[]`: per-lane pending writes and validity/order metadata;
- `result[]`: checker failures, completion counts and compact trace records.

M1 may execute two-state code with no X/Z plane, but the ABI reserves four-state
semantics from the beginning. Two-state admission requires the same sort of
X-free proof and runtime guards as the existing two-state path; `logic` does not
implicitly mean two-state.

Portable WGSL 32-bit words are the baseline. Values up to 32 bits use one word;
65+ bit values and portable 64-bit arithmetic use explicitly lowered multiword
operations rather than assuming shader `u64` support. Width masks, signed
extension, shifts, multiplication and select out-of-range behavior are opcode
semantics, not incidental WGSL behavior.

Every dynamic memory/index operation has an explicit bounds test. WGSL robust
buffer access must not turn an invalid SV access into a valid access to another
element. Invalid accesses set a deterministic fault/status and follow the SV
admission rule for that operation.

### 4.4 NBA representation

NBA writes are staged per lane and committed in the same observable order as
the CPU executor. Prefer statically allocated per-assignment-site slots plus a
deterministic ordered commit list over a GPU atomic queue. Blocks with repeated
writes to one target are admitted only after ordered last-write-wins and any
NBA-elision behavior match the CPU oracle.

No parallel unordered writes may approximate NBA behavior. Blocking writes and
NBA commits must update the dirty/sensitivity information required by the next
phase.

## 5. Instruction rollout

Each row requires CPU differential tests before the next row is admitted.

| Stage | Instructions/semantics | Explicit exclusions |
|---|---|---|
| I0 | constants, moves, loads/stores, blocking assignment, NOP, halt | dynamic host state |
| I1 | 32-bit two-state add/sub, bitwise ops, shifts, comparisons, select, branches | X/Z, wide values |
| I2 | four-state value/XZ propagation, signedness, equality vs case equality, width truncation | native `Value` shortcuts |
| I3 | static clock edges, NBA, continuous assignment and bounded comb settle | arbitrary event controls |
| I4 | fixed memories, part/bit selects, 64-bit and then wider multiword arithmetic | dynamic/associative arrays |
| I5 | bounded static loops, admitted counters, reduction and multiply/divide where proven | unbounded loops |
| I6 | GPU-resident command stimulus/checking and deterministic PRNG | uncontrolled global RNG |

System tasks, AST fallback, class operations and native DPI calls are never
silently converted to GPU arithmetic. Formatting and logging remain on the host.

## 6. Stimulus and checking

Support two deliberately different operating modes.

### 6.1 Preloaded memory command mode (highest throughput)

Before dispatch, the host writes per-lane input pokes, memory initialization,
expected values/masks and completion conditions into compact command streams.
Commands are ordered by cycle and sequence number. The GPU applies due pokes at
the defined boundary and checks samples after the defined commit phase.

Checkers write compact failure records (lane, cycle, command, observed/expected
value and XZ planes) and continue/stop according to the command policy. The host
formats messages after readback. Large vectors are chunked; result readback is
not performed every cycle.

This mode supports generated tests, reset/clock scripts, directed vectors and
deterministic random streams generated either ahead of time or by an admitted
per-lane PRNG. It is the performance-critical path.

### 6.2 CPU Rust/DPI co-simulation mode

A CPU testbench can service lanes between committed chunks. The GPU cannot call
Rust or C from WGSL. A native service request parks the lane, records a compact
request in its mailbox, and exits the dispatch at a safe boundary. Rust drains
requests, executes native work, writes responses, and resumes the lane.

Expose a small explicit-handle C ABI only after the memory protocol is stable.
Proposed operations are batch create/free, memory write/read, expected-command
enqueue, bounded run, and status/failure query. SV DPI wrappers may be thin
functions such as `xezim_gpu_write`, `xezim_gpu_read`, `xezim_gpu_expect`, and
`xezim_gpu_run`; their exact C signatures and ownership rules belong to the DPI
milestone, not the first shader prototype. No global implicit simulator handle.

Blocking DPI calls use the park/resume protocol. Nonblocking operations may be
batched in a ring. Ring full, invalid lane, invalid address and response timeout
are explicit errors. Per-cycle DPI synchronization is expected to reduce GPU
benefit; benchmarks must report it separately from preloaded mode.

## 7. Rust/wgpu integration

Add an optional Cargo feature, tentatively `wgpu`, with optional `wgpu`,
`bytemuck` and a minimal blocking executor dependency. Keep GPU code under a
feature-gated `compiler::gpu`/batch-runner module and separate shader sources.
The current crates.io survey resolves wgpu 31.0.1 with Rust 1.87, below xezim's
Rust 1.100 MSRV; implementation must pin and lock the tested version, use only
required target backends/WGSL features, and recheck transitive MSRV. This is a
dependency candidate, not an already integrated dependency.

The host abstraction has four separable parts:

1. `GpuCompiler`: admission and `GpuProgram` lowering;
2. `GpuDevice`: adapter/device/queue initialization and capability limits;
3. `GpuBatch`: lane allocation, buffers, command upload and readback;
4. `GpuExecutor`: pipelines, chunk dispatch, parking and result collection.

Adapter selection is explicit and logged (backend, adapter, device limits and
shader/pipeline cache status). Compute-only headless operation is required.
Timestamp queries are optional diagnostics, never required for correctness.
Buffer allocations respect device binding/size limits and return a useful batch
capacity error instead of truncating lanes.

Proposed user controls (names finalized with the CLI milestone):

```text
--features wgpu                         build-time opt-in
--sim-backend=cpu|wgpu                  no silent fallback when wgpu is explicit
--gpu-batch=<manifest>                  preloaded regression description
--gpu-lanes=<n> --gpu-chunk-cycles=<n>   capacity and watchdog/amortization control
--gpu-adapter=<selector>                reproducibility/triage
```

CPU remains the default. Existing AOT/JIT, process, VPI and coverage behavior is
unchanged unless a GPU batch is explicitly requested. GPU coverage export,
checkpointing and waveform dumping are separate features and are not implied by
the backend.

## 8. Correctness contract

The semantic oracle is the existing CPU executor on the same source,
elaboration options, initial state, stimulus, seed and cycle count. The comparison
axis is execution backend; all other conditions stay fixed.

For each lane compare:

- final architectural signals and selected internal signals, including X/Z;
- memory contents and out-of-range behavior;
- NBA results and selected intermediate phase traces;
- checker counts, first failure and completion/fault status;
- exact cycle count and deterministic random stream where applicable.

On mismatch, dump the first divergent lane/cycle/opcode and a minimal lane state
snapshot. A passing final hash alone is insufficient while bring-up tests can
hide transient NBA or settle differences.

The oracle suite must include directed boundaries for 1/31/32/33/63/64/65-bit
values, signed shifts, overflow, X/Z propagation, case equality, multiple NBA
writes, blocking/NBA interaction, comb convergence and memory bounds. Include
mutants that intentionally break sign extension, X propagation, width masking,
NBA order and lane indexing; the differential tests must reject them. Also run
identical input twice on GPU to detect uninitialized state and cross-lane races.

Correctness is required on Metal (macOS) and at least one Linux Vulkan
implementation. A software adapter is valid for CI semantics but not for
hardware performance claims. Tests skip with a clear reason only when no
adapter exists; an explicitly requested hardware test may not silently skip.

## 9. Performance experiment contract

No GPU speedup is asserted by this plan. Before an optimization candidate is
accepted, freeze and record:

- baseline/candidate revisions, compiler features, adapter/driver and device;
- design hash, admitted opcode mix, lane count, cycles per lane and chunk size;
- per-lane state/memory footprint and upload/download bytes;
- stimulus/seed and correctness-oracle result;
- cold initialization, shader/pipeline creation, upload, dispatch, readback and
  total wall time separately;
- warm-up, sample order, repetitions, raw samples and median plus a 95%
  confidence interval when the sample count supports it.

Primary baseline: existing CPU interpreter, same revision and workload, with
profiling extras disabled. Also report the best already-supported CPU mode
(serial/parallel/JIT) as a secondary comparison; do not change CPU and GPU
algorithms in the same A/B candidate.

Workloads:

1. ALU/control microkernel: mechanism and opcode cost, not an end-to-end claim;
2. synchronous FIFO/counter/ALU RTL with long directed vectors;
3. a small memory-heavy synthesizable design;
4. branch-divergent lanes and lanes with different completion lengths;
5. one admitted real RTL design with preloaded stimulus;
6. the same design with CPU/DPI service, reported separately.

Sweep lanes (1, 8, 32, 64, 128, 256 and device-limited higher points) and chunk
cycles. The first acceptance target for the integrated preloaded backend is at
least 2x median completed lane-cycles/s versus the serial CPU baseline on at
least one pre-registered real-RTL workload at 64+ lanes, with the 95% CI lower
bound above 1.2x and exact oracle equality. This target applies only after
functional milestones; it does not justify claiming every design will be 2x
faster. If the target is not met, keep the backend experimental and profile
transfer, divergence, dispatch and memory layout before adding features.

The default CPU path has a separate guard: bit-identical behavior and no
statistically meaningful slowdown beyond a pre-registered 3% tolerance on the
existing benchmark suite. GPU initialization is included in cold end-to-end
regression latency; warm steady-state numbers may not hide it.

Useful optimization candidates, each requiring its own single-variable A/B:

- longer chunks versus watchdog/interactive responsiveness;
- instruction/program buffer layout and constant caching;
- lane-major versus tiled state layout and coalescing;
- two-state specialization versus always carrying X/Z;
- fixed topological comb schedule versus fixed-point settling;
- workgroup size and active-lane compaction;
- opcode fusion only after opcode/dispatch profiles justify it;
- avoiding readback and host synchronization in preloaded mode.

## 10. Delivery stages and PR boundaries

Keep PRs serial and semantically closed. Do not mix UPF, UCIS or unrelated
coverage changes into this branch.

### M0 — contract and reproducible baseline

- Land this plan and an eligibility/ABI checklist.
- Add a repeatable batch-regression manifest and CPU baseline runner without
  changing results.
- Record raw baseline artifacts; no GPU performance claim.

Exit: same input/seed/cycle manifest reproduces CPU state hashes and benchmark
samples.

### M1 — optional scaffold and offline GPU IR

- Add feature-gated dependencies, adapter probe, versioned IR/layout tests and
  WGSL validation smoke test.
- Implement the smallest I0/I1 kernel and an offline CPU differential harness.
- No connection to normal simulator dispatch yet.

Exit: default build/tests unchanged; feature build works; directed ALU/branch
cases match and mutants fail.

### M2 — first end-to-end synchronous batch

- Lower an admitted clocked subset, load independent lanes, execute bounded
  chunks, and read back outputs/status.
- Add preloaded pokes and expected-value commands.
- Keep unsupported designs out with a detailed capability report.

Exit: a small RTL design completes many independent lanes with exact CPU
comparison, including cold/warm accounting.

### M3 — four-state event semantics and memories

- Add X/Z planes, signed/width rules, NBA, continuous/comb settling and fixed
  memories in test-sized increments.
- Extend widths only with multiword boundary tests.

Exit: the declared synthesizable subset and all boundary/mutant tests pass on
the supported CI adapters; settle/fault paths are deterministic.

### M4 — measured batch optimization

- Run the frozen lane/chunk/workload matrix.
- Apply only profile-backed single-variable optimizations; retain raw samples
  and restore any regressed candidate.

Exit: the pre-registered acceptance target is met on a named workload/device,
or the backend remains experimental with the limiting mechanism documented.

### M5 — Rust/DPI host service

- Add explicit-handle batch APIs, parked-lane mailboxes and thin DPI wrappers.
- Test blocking service, ring capacity, invalid requests and batch teardown.

Exit: CPU-driven stimulus/checking matches preloaded and CPU oracle modes;
interactive overhead is reported independently.

### M6 — opt-in product hardening

- Finalize CLI/manifest documentation, adapter diagnostics, resource limits,
  snapshot/triage tools and CI feature matrix.
- Consider GPU-resident deterministic PRNG/checkers only if they remove measured
  host traffic.

Exit: documented supported subset, explicit failure behavior, no default CPU
regression, and reproducible correctness/performance artifacts.

## 11. Immediate implementation order after plan approval

1. Build M0's manifest and CPU oracle first; choose two small RTL designs and
   freeze the initial real-RTL benchmark candidate.
2. Implement M1 as an offline `gpu` module plus WGSL test, not as a new dispatch
   branch in the main simulator.
3. Review the IR, four-state/NBA rules and capability errors before expanding
   the opcode set.
4. Connect the first end-to-end batch in M2, then stop for correctness and
   transfer-overhead measurements before attempting broad SV coverage.

This order produces a useful, falsifiable prototype early while keeping the
CPU simulator and all existing backends untouched by default.
