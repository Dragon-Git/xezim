# Optional wgpu regression backend: implementation plan

Status: retained design document. The implementation lives behind the
off-by-default `gpu` Cargo feature; current capability, tests and measured
limitations are in
[`wgpu-backend-test-report.md`](wgpu-backend-test-report.md). No upstream PR
has been opened.

The earlier squashed fork work was on `wgpu-backend`. The current local
incremental branch is `gpu-event-scheduler`, rebased onto `origin/main` at
`d272f3605`; the last pushed squashed commit is `3293d1c4d`. The 2026-12-31
increment adds multi-clock/async-reset event scheduling, scalar fused gates,
the first 33..=64-bit two-word scalar arithmetic/compare/constant-slice
lowering wave and the updated Ibex admission probe below. The wide-scalar
working-tree slice was not committed or pushed when this document was updated;
verify `git status`, `git diff` and the remote lease before the next amend,
commit or force-push. No upstream PR is opened.

### Milestone status (2026-12-31 re-check)

| Milestone | Status | Current verified scope / remaining gap |
|---|---|---|
| M0 contract and reproducible baseline | Landed for the library surface | Manifest/state hashes, corruption checks, differential harness and local perf artifact exist; user-facing CLI remains M6. |
| M1 optional offline GPU IR | Landed | Feature-gated adapter, ABI/layout tests, WGSL smoke test, CPU oracle and Private/Memory kernels exist. ABI is currently 18; opcodes 96..99 cover `WAdd64`, `WSub64`, `WCmp64` and `WNeg64`. |
| M2 first synchronous batch | Core slice landed | Independent lanes, preloaded commands, narrow and multi-word packed-arena RAM segments, device resource accounting and cold/warm timing are present. Full wide arrays/RAM cells, combinational packed-RAM access and real Ibex firmware execution are not complete. |
| M3 four-state events and memories | Partial, actively advancing | Narrow X masks, packed-RAM cells, wide range stores/dynamic reads, event-edge history, multi-clock/reset first slice, scalar fused gates and 33..=64-bit two-word scalar arithmetic/compare/constant-XOR/slice/equality lowering are tested. Ordinary 33..=64-bit dynamic element reads now use `WElemLoad`; GPU extraction can drain time-zero active/NBA regions into the seed image without advancing to delayed events; complex reset/CDC/gated clocks, full Verilog event ordering, wide real-SV admission, remaining dynamic writes/UDP/fanout shapes and Linux/Vulkan/CI remain. |
| M4 measured optimization | Partial; no performance acceptance yet | Pipeline cache and sweep harness exist, but current-revision release A/B, event-on/event-off isolation, transfer breakdown and CPU/GPU Ibex/CoreMark/Dhrystone comparison are missing. Debug smoke results cannot prove no overhead or GPU speedup. |
| M5 Rust/DPI host service | Open | No explicit batch-service/DPI wrapper completion. |
| M6 product hardening/CLI | Open | CLI, diagnostics, snapshot/triage workflow, CI matrix and final docs remain. |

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

The `wgpu-backend` branch now adds the optional GPU slice on top of these CPU
references: host admission and a capability report, a versioned device
`Program`, the `refcpu` host oracle, Private and Memory WGSL kernels,
preloaded poke/check command streams, packed-RAM segment isolation, baseline
manifest hashes, and differential/performance tests. The CPU interpreter
remains the default execution path and the semantic oracle; the admitted RTL
subset, mirrored four-state planes and remaining gaps are listed in the test
report rather than duplicated here.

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

#### 3.2.1 Multi-clock domains and asynchronous reset first slice

The event scheduler is enabled only when a clocked block carries an asynchronous
reset event or the admitted clock/edge pairs contain more than one distinct
`(clock signal, edge)` key. In event mode each cycle applies command pokes,
evaluates the clock and reset history for every admitted clocked block, and runs
only blocks whose clock edge or reset event fired. The NBA commit, combinational
settle and edge-history update still happen once per simulated cycle.

The first event slice supports:

- one scalar clock edge per clocked block (`posedge` or `negedge`);
- at most one scalar asynchronous reset term per block: `posedge`, `negedge`,
  `any edge`, or explicit level/`LsbEdge` sensitivity encoded as any-edge;
- multiple clock domains represented by distinct clock/edge pairs;
- standard sensitivity lists in either order, using the lowered block's read set
  to distinguish the clock from the reset when both are edge terms;
- a deterministic time-zero active-level convention: a high-active reset already
  high at cycle 0 fires once for a posedge reset, and a low-active reset already
  low at cycle 0 fires once for a negedge reset. This is the backend's
  initialization convention, not a claim that Verilog always emits a time-zero
  edge;
- X/Z history for monitored clock/reset signals. A deterministic command poke
  clears the corresponding X/Z mask bits, so `X/Z -> 0/1` can be recognized as a
  Verilog-style edge at the next cycle boundary.

The event history has two compact planes per lane: the previous known LSB and
the previous X/Z-history bit. It is allocated and initialized only in event mode.
Legacy single-clock, reset-free programs keep the original per-cycle block loop
and do not allocate or index the edge buffer; the shader still has an
`event_mode` uniform branch and a dummy binding, so this is not a claim of zero
measured overhead.

Still outside this slice: multi-bit reset vectors, complex reset expressions or
reset networks, gated/divided clocks, internally generated clocks, CDC
synchronizers, cross-domain handshake semantics, full Verilog event ordering,
and delayed reset release. An NBA-driven reset can be observed by the current
post-NBA/post-settle history update, but the backend does not yet model all
reset assertion/release ordering and latency across clocked blocks; such
ordering-dependent designs remain explicitly limited or rejected.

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

Each instruction is a fixed six-word record (`INSN_WORDS = 6`):

```text
opcode: u32,
f0: u32, f1: u32, f2: u32, f3: u32, f4: u32
```

Operand meaning is opcode-specific; widths, signedness, pool indices and
auxiliary metadata live in program metadata and aligned constant/descriptor
pools rather than in Rust enum memory. The program record carries the ABI
version, register/signal/wide-bank/memory strides, NBA capacity, settle and
dispatch limits, and packed-RAM segment descriptors. Host records use explicit
Pod-compatible encoding with static size/alignment tests; WGSL declarations
have matching layout tests. Native endianness is not an interchange format
for snapshots.

The opcode set is append-only within an ABI version. Unknown opcodes fail
admission or validation; they are never treated as NOP. The current ABI
version is `18`. ABI 18 adds `WAdd64=96`, `WSub64=97`, `WCmp64=98` and
`WNeg64=99` for native 33..=64-bit scalar operations; `WCmp64` uses `f[3]` for
relation and `f[4] == u32::MAX` for unsigned comparison, with signed source
counts otherwise encoded in low/high bytes of `f[4]`. The sixth block descriptor word was formerly reserved zero and
is now the packed async-reset event (`reset signal[15:0]`, edge encoding in
bits `17:16`); `program_hash` mixes that word. The four-state flag itself still
does not participate in the program hash.

### 4.3 State planes

The layout is structure-of-arrays, lane-major for per-lane cursors and tiled for
large signal/memory arrays after profiling:

- `program`, `constants`, `metadata`: read-only shared storage;
- `value[]`: per-lane narrow register, wide-register bank, signal and memory
  value words;
- `xz[]`: matching unknown/high-impedance plane in four-state mode;
- `mem_value[]`, `mem_xz[]`: fixed-stride per-lane packed-RAM and element
  storage;
- `lane_state[]`: PC, active block, cycle, command cursor, status and fault PC;
- `nba[]`: per-lane pending writes, pending-value words and validity/order
  metadata;
- `edge_state[]`: event-mode-only per-lane known-LSB and X/Z-history bitmaps for
  clock/reset edge detection; legacy programs bind a one-word dummy and never
  index it;
- `result[]`: checker failures, completion counts and compact trace records.

A two-state admitted program executes with no X/Z plane, while the ABI reserves
four-state semantics from the beginning. Two-state admission requires the same
sort of X-free proof and runtime guards as the existing two-state path; `logic`
does not implicitly mean two-state.

Phase 1 status (branch `wgpu-backend`): host admission of the narrow X-plane
subset, the `refcpu` CPU-oracle parallel mask plane, and the Memory-kernel mask
mirror for narrow signals, narrow registers, the covered wide-register bank,
packed-RAM cells, narrow element storage and the parallel NBA queue have
landed. The wide register bank now has a parallel mask mirror for the closed
wide-bank ops: wide-to-wide copy, narrow-to-wide move, wide constant, wide
AND/OR/XOR/NOT, wide select, signal load/store, signal range load, replicate,
concat-part, width mask, wide-source slice read, and blocking/NBA wide range
store. Two-state programs bind one-word zero dummy mask buffers but never
allocate an image, index the mask plane, or read mask segments back; the
four-state dispatch flag does not perturb `program_hash` or `ABI_VERSION`
(still 16).

Blocking wide element load/store masks now mirror multi-word packed-RAM cells
and wide signal targets; an unknown index poisons a wide load and drops a wide
store. Wide NBA snapshot masks mirror wide register, packed-RAM cell and signal
sources; an unknown index poisons a wide `WNbaFromElem` entry and drops a pending
`WElemStoreNba`. Wide `WRedOr`/`WRedAnd` unknown-input masks now mirror the
narrow OR/AND reduction rules. The wide arithmetic right shift (`WAShr`) mirrors
the narrow `ts_x.rs` rule: an unknown amount or unknown sign bit poisons the
whole result, while a known amount/sign propagates only the source X plane by
the shift and clears masks on an over-width shift. Private four-state dispatch
now admits only RAM-free programs that fit the Private arrays; packed-RAM
programs and Private-capacity overflows remain Memory-only. The Private kernel
has its local signal, register, wide-bank and NBA mask arrays and the shared
wide-mask binding. The narrow register combinational, arithmetic, comparison,
static bit/range and multiword signal slice select, three-state Boolean logical, select, reduction and concat rules, narrow blocking store, NBA entry,
range-store NBA, dynamic read/write, narrow element masks, the covered
wide-bank register/signal load/store/range/reduction/extract/arithmetic-shift
masks, wide NBA snapshot commits and wide element masks mirror the Memory
kernel.
Narrow array element-index, dynamic bit/range read and dynamic bit/range store
masks have landed on the Memory kernel. The wide dynamic `RangeStoreNbaDyn`
NBA snapshot now mirrors the source register X plane in the oracle, Private and
Memory kernels. Static wide slice/fill NBA and blocking paths remain the next
separate four-state audit.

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

The table below remains the long-range opcode expansion order. The opcodes and
shapes actually admitted on `wgpu-backend`, including narrow/wide operations,
element access, packed RAM, case jumps and dynamic selects, are enumerated in
§2 of the test report. Each admitted row requires CPU/`refcpu` differential
tests before the next row is enabled.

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

The optional Cargo feature is `gpu`. It pulls optional `wgpu`, `bytemuck`,
`pollster` and `naga`; GPU code lives under the feature-gated
`compiler::gpu` module with separate WGSL shader sources. `wgpu` is configured
with default features disabled and only `std`, `metal`, `vulkan` and `wgsl`;
`pollster` provides the blocking executor, and `naga` performs the WGSL parse
check. A plain build therefore requires neither a graphics driver nor the
wgpu dependency tree.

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

Proposed user controls (the CLI wiring belongs to M6; these names are not yet
implemented):

```text
--features gpu                          build-time opt-in
--sim-backend=cpu|gpu                   no silent fallback when GPU is explicit
--gpu-batch=<manifest>                  preloaded regression description
--gpu-lanes=<n> --gpu-chunk-cycles=<n> capacity and watchdog/amortization control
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

The correctness target is Metal (macOS) and at least one Linux Vulkan
implementation; current branch evidence covers the Metal integrated-GPU path
only, so Linux/Vulkan remains open coverage. A software adapter is valid for CI
semantics but not for hardware performance claims. Tests skip with a clear
reason only when no adapter exists; an explicitly requested hardware test may
not silently skip.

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

### M0 — contract and reproducible baseline (core library/test landed; CLI deferred to M6)

- Land this plan and an eligibility/ABI checklist.
- Add a repeatable batch-regression manifest and CPU baseline runner without
  changing results. The library-side runner, deterministic state/result/input
  hashes, JSON save/load, corruption verification, command-check failures and
  differential tests have landed.
- Record raw baseline artifacts; no GPU performance claim. The current perf
  harness writes a local `target/gpu-perf/results.txt`, but a user-facing
  manifest/CLI runner is still open in M6.

Exit: same input/seed/cycle/command manifest reproduces CPU state/result hashes.
Benchmark samples additionally require the frozen perf harness/raw-artifact
run; a CLI manifest workflow is not part of the landed M0 library surface.

### M1 — optional scaffold and offline GPU IR (landed)

- Add feature-gated dependencies, adapter probe, versioned IR/layout tests and
  WGSL validation smoke test.
- Implement the smallest I0/I1 kernel and an offline CPU differential harness.
- No connection to normal simulator dispatch yet.

Exit: default build/tests unchanged; feature build works; directed ALU/branch
cases match and mutants fail.

### M2 — first end-to-end synchronous batch (landed)

- Lower an admitted clocked subset, load independent lanes, execute bounded
  chunks, and read back outputs/status.
- Add preloaded pokes and expected-value commands.
- Keep unsupported designs out with a detailed capability report.

Exit: a small RTL design completes many independent lanes with exact CPU
comparison, including cold/warm accounting.

### M3 — four-state event semantics and memories (partial)

- Add X/Z planes, signed/width rules, NBA, continuous/comb settling and fixed
  memories in test-sized increments.
- Extend widths only with multiword boundary tests.

Landed on the branch: narrow X-plane admission, `refcpu` and Memory-kernel
masks for signals, narrow registers, the covered wide-register bank, packed-RAM
cells, narrow element storage and the NBA pending-mask queue. Two-state
programs allocate, bind and read back no mask plane. Blocking wide element
load/store masks for packed-RAM cells and wide signal targets, plus wide NBA
snapshot masks for register, packed-RAM cell and signal sources, have landed.
Wide `WRedOr`/`WRedAnd` unknown-input masks also mirror the narrow reduction
rules, and the wide arithmetic right shift mirrors the narrow `ts_x.rs`
amount/sign-bit poison and known-path mask-shift rule. Static wide and narrow
range stores, range fills and their NBA twins now propagate the source X mask
through the assigned window; a constant fill clears X only inside that window
and preserves unknown bits outside it. Blocking wide/narrow slice writeback
compares both value and X words before marking a settle change, so a repeated
stable store no longer forces `ST_SETTLE`. These direct-IR paths do not add a
two-state mask buffer, binding or per-instruction unknown branch; the added
writeback comparison is still subject to M4 A/B measurement. Private
four-state execution now admits RAM-free programs within Private capacity;
register, wide-bank and NBA masks remain device-side, and only the signal mask
plane is copied back. Packed-RAM programs and Private-capacity overflows still
route to Memory. The wide dynamic `RangeStoreNbaDyn` NBA entry snapshots the
source register X plane alongside its pending value and live-bit mask; the
dynamic read/write opcode group has since been extended through the narrow
`BitDyn`, `RangeSelW`, `SigRangeDyn` and dynamic-store mask paths.

The first multi-clock/async-reset event scheduler is also present locally:
block descriptors carry the ABI 18 reset event, admission accepts multiple
clock domains and one scalar reset term per block, the CPU oracle and both WGSL
kernels evaluate global-cycle edges and cycle-0 active level initialization,
and a second X/Z-history plane recognizes deterministic `X/Z -> 0/1` transitions
from command pokes. Event-mode edge storage is allocated only for event
programs; legacy `event_mode=0` execution retains the original per-cycle block
loop and dummy edge binding. These are differential correctness results, not
a performance regression measurement.

The scalar fused-gate slice encodes `Buf1`, `Bin2` and `Mux2` directly into the
existing GPU instruction stream. Source bits below 32 use `SigBit`; bits at or
above 32 use `SigBitWide`. Single-bit destinations use a one-bit
`RangeStore`/`RangeStoreW` window instead of a whole-word store, preserving
neighboring bits in a vector. The block's source signal ids are collected for
the existing X-free fixpoint; this slice adds no two-state mask buffer, binding
or per-instruction unknown branch. `UdpLut3`, `UdpCombLut`, vector/fanout
copies and other fused shapes remain explicit admission rejections.

The first native 33..=64-bit scalar wave is also present locally. It uses the
append-only ABI 18 opcodes `WAdd64`, `WSub64`, `WCmp64` and `WNeg64`, with
target-width and signed-source metadata, and extends `XorC`, `EqC`,
`EqCBrFalse`, `Range`, `SigRange` and `SigRangeW` to emit two-word paths when
the destination, source or constant is 33..=64 bits. Narrow operands retain
their existing opcodes; the two-state CPU hot path gains no GPU buffer,
binding or per-instruction unknown check. Direct lowering tests cover
constant XOR/slice/equality shapes, and the GPU integration suite compares
the device kernels with the CPU oracle for the arithmetic/compare semantics.

M3 remains partial because real-SV wide-bank admission, CDC/gated/internal clocks,
complex reset networks, full Verilog event ordering, Linux/Vulkan/CI adapters,
broader settle/fault injection and additional opcode shapes are not closed.

Evidence scope: current device runs are Metal integrated-GPU only. Linux/
Vulkan/CI adapters, broader settle/fault injection and the remaining admitted
opcode shapes are not yet covered, so M3 remains partial even though the tested
local subset is green. The static wide-store tests are direct-IR kernel
differential tests; they do not prove end-to-end real-SV four-state admission,
because `lower_two_state_unfused` still excludes blocks containing wide banks
until the CPU wide-X executor, device mask resource budget and two-state
performance boundary are explicitly closed.

The earlier real-RTL Ibex hello admission probe (source commit
`8dab66b514ab57f9705cfbaaf70d272fa27c58cc`, old base `3649b742e` plus the
event-scheduler and fused-gate slices) reported 7042 signals, 1209 admitted
blocks (20 clocked, 1189 combinational), 8555 instructions, 119 register words
per lane and 223 NBA slots per lane, with 188 structured rejected blocks. That
snapshot is retained as the pre-wide-scalar baseline; its 111
narrow/wide-lowering reports were conservative and were not all actual
>1024-bit signals.

The 2026-12-31 wide-scalar wave is uncommitted in the current `gpu-event-scheduler`
worktree at documentation time. It adds native 33..=64-bit two-word add/sub,
signed/unsigned compare, negation, constant XOR, wide source/target slice
selection, wide constant equality and ordinary 33..=64-bit dynamic element reads,
with matching `refcpu` and both WGSL kernels. The same Ibex hello probe then
reports:

```text
SIGNALS=6875
gpu backend: 1320 blocks admitted (23 clocked, 1297 comb), 10513 instructions,
134 registers/lane, 318 NBA slots/lane
57 block(s) rejected
```

The structured 57-block list classifies as follows:

| Count | Current rejection category |
|---:|---|
| 18 | AST fallback statement |
| 15 | not two-state lowerable / unsupported X-Z or dynamic shape |
| 8 | time-zero read of an undriven/X-Z signal not written by an admitted block |
| 5 | unsupported combinational entry executed on CPU |
| 4 | interpreted continuous assignment executed on CPU |
| 2 | fanout copy executed on CPU |
| 2 | combinational packed-RAM read/write |
| 2 | over-device-domain SHA-2 constants (`CubicRootPrime256` 2048 bits, `CubicRootPrime512` 5120 bits) |
| 1 | fused AND fanout executed on CPU |

The 1320/57 probe used `max_time=0`; the CPU event loop has zero iterations in
that mode, so immediate `initial` assignments and time-zero NBA/combinational
settle did not reach `signal_table`. GPU extraction now has an explicit
`Simulator::prepare_gpu_time_zero()` step that drains only the time-zero active
region and does not advance to `#1` or later delayed events. The same Ibex probe
then reports:

```text
SIGNALS=6875
gpu backend: 1326 blocks admitted (23 clocked, 1303 comb), 10537 instructions,
134 registers/lane, 318 NBA slots/lane
51 block(s) rejected
```

The post-drain structured list is 18 AST-fallback statements, 15 non-two-state/
unsupported dynamic-shape blocks, 5 unsupported combinational entries, 4
interpreted continuous assignments, 2 fanout copies, 2 combinational packed-RAM
accesses, 2 over-domain SHA-2 constants, 1 fused AND fanout and 2 remaining
time-zero X reads. The last two are the compressed-decoder outputs
`compressed_decoder_i.instr_o` and `instr_decompressed`; their producers remain
outside the admitted GPU subset, so they are not evidence that clock/reset
initialization is still missing.

The former narrow-scalar-wide report for a 64-bit `ElemLoad` in `always #817`
is resolved by routing 33..=64-bit ordinary array cells to the existing
`WElemLoad` descriptor path. The fourth element descriptor word is the explicit
cell width on that path; the narrow path retains its element mask. A direct
lowering test checks the emitted opcode/descriptor/register width, and the
existing Private/Memory wide-element differential test now includes width 64.
No current structured rejection is attributed to a narrow scalar wide opcode,
multiple clocks, async reset or clock sensitivity; the capability note detects
three clock domains. Because `Design::admission_error()` is non-empty, the GPU
driver does not execute this whole Ibex image, and the admission probe does not
load `hello.vmem`, run firmware or collect UART. A GPU hello closure still needs
firmware memory initialization/UART/MMIO capture or a benchmark-only
host-service boundary, plus the remaining AST/X-Z/fallback/packed-RAM and
dynamic-write/shape work.

Exit: the declared synthesizable subset and all boundary/mutant tests pass on
the supported CI adapters; settle/fault paths are deterministic.

### M4 — measured batch optimization (partial: cache/sweep harness landed; acceptance evidence open)

- Landed: per-key pipeline cache reuses the shader module, bind-group layout,
  pipeline layout and compute pipeline across batches of the same
  Private/Memory placement and workgroup size. The key excludes program shape;
  per-batch buffers and bind groups remain fresh.
- Landed in the test harness: lane, chunk-cycle and workgroup-size sweeps,
  cold/warm timing, CPU end-to-end/run-only/threaded baselines, clocked/comb
  block counts and settle-limit metadata. The recent Mac verification used
  `XEZIM_GPU_PERF_SCALE=0.1 XEZIM_GPU_PERF_SAMPLES=1` as a low-load smoke run, so
  it is not the frozen full-budget release matrix or a current-revision
  throughput claim.
- Open: settle-delta evidence gate. The harness records the clocked/comb split
  and configured settle limit, but per-pass kernel counters, settle-reevaluation
  profiles and selective dirty-block reruns are not implemented. Do not replace
  full-block settle passes with per-block dirty propagation unless a profile
  shows settle re-evaluation is limiting.
- Open: full current-revision raw samples, median/min/max, confidence interval
  where supported, CPU A/B comparison, transfer/init/readback breakdown and the
  pre-registered 2x lane-cycle/s acceptance evaluation. Apply only
  profile-backed single-variable optimizations and restore regressed
  candidates.
- The ABI 18 event-scheduler and wide-scalar work adds a uniform field, binding and an
  event-only edge buffer. The legacy path avoids edge allocation and per-block
  event evaluation, but no post-change raw A/B or profile sample has been
  captured; therefore zero overhead or no two-state regression must not be
  claimed until the frozen matrix is rerun.

Exit: the pre-registered acceptance target is met on a named workload/device,
or the backend remains experimental with the limiting mechanism documented.
The harness existing does not mean M4 is complete; the frozen evidence and
optimization decisions are still outstanding.

### M5 — Rust/DPI host service (open)

- Add explicit-handle batch APIs, parked-lane mailboxes and thin DPI wrappers.
- Test blocking service, ring capacity, invalid requests and batch teardown.

Exit: CPU-driven stimulus/checking matches preloaded and CPU oracle modes;
interactive overhead is reported independently.

### M6 — opt-in product hardening (open)

- Finalize CLI/manifest documentation, adapter diagnostics, resource limits,
  snapshot/triage tools and CI feature matrix.
- Consider GPU-resident deterministic PRNG/checkers only if they remove measured
  host traffic.

Exit: documented supported subset, explicit failure behavior, no default CPU
regression, and reproducible correctness/performance artifacts.

## 11. Current implementation order

1. Wide-opcode mask audit is closed: the remaining wide register opcodes match
   `refcpu`; `WSel` now mirrors narrow select and merges the two arms on an
   unknown condition on Private and Memory, with a Private/Memory differential
   test and no two-state buffer or binding change.
2. Private four-state execution has landed for RAM-free programs within
   Private capacity; register, wide-bank and NBA masks stay device-side and
   `BatchResult` remains unchanged. Packed RAM and capacity overflows stay on
   Memory.
3. The dynamic read/write mask group and static wide/narrow range propagation
   have been extended through the narrow dynamic bit/range paths. The current
   event-scheduler increment adds multi-clock-domain admission, scalar async
   reset encoding, global-cycle edge scheduling, cycle-0 active-level
   initialization and X/Z edge-history masks on the CPU oracle and both WGSL
   kernels. The fused-gate increment directly lowers scalar
   `Buf1`/`Bin2`/`Mux2` with wide bit extraction and window writeback. The
   33..=64-bit scalar wave adds two-word add/sub/compare/negate, wide
   constant-XOR/slice/equality and ordinary dynamic element-read lowering.
   Explicit time-zero active-region drainage then raises Ibex admission to
   1326 of 1377 blocks (51 rejected) in the current worktree probe. A constant-if
   folding and display-only diagnostic slice then raised it to 1356 admitted /
   39 rejected; the final closure slice (bulk/fanout/constant comb entries,
   read-only comb packed RAM, host task/block omission, ElemBitStore, SExt,
   WMul64, WRedXor and width-phi relaxations) reaches 1392 admitted / 0
   rejected. `$finish`/`$stop` then lowered to a device stop request
   (`Op::Finish`, lane status `ST_FINISH`, abort before NBA commit); only the
   host UART/tracer text output remains unmodeled. The remaining Ibex closure work is
   dominated by the non-two-state/unsupported-shape blocks (including two
   compressed decoder outputs whose producers are still refused), comb
   packed-RAM access, oversized constants, remaining dynamic-write/shape cases
   and host MMIO/UART/system-task semantics, not clock-domain admission. It still needs
   commit/rebase verification and a post-change performance A/B before any claim
   of no two-state overhead.
4. M4 is partially landed: per-placement cached pipeline objects and the
   lane/chunk/workload/workgroup-size sweep harness are in place, but the full
   frozen matrix, current-revision raw throughput evidence, settle-delta
   profiling, lane compaction and broader pipeline keying remain open. The
   low-load smoke run must not be quoted as the M4 acceptance result.
5. Wire explicit CLI/manifest controls and triage diagnostics in M6; keep the
   CPU simulator and existing backends untouched unless the GPU backend is
   explicitly requested.

This order preserves the falsifiable M0–M2 prototype while keeping four-state
completeness, batch throughput and later host-service work in separate
milestones.
