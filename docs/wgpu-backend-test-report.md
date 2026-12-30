# wgpu regression backend: implementation and measurement report

Status: implementation branch, **no upstream PR**. The backend is library-only
behind an off-by-default Cargo feature; the interpreter remains the default and
the semantic oracle.

Design document: [`wgpu-backend-plan.md`](wgpu-backend-plan.md). The earlier
squashed implementation was on `wgpu-backend`; the current local incremental
branch is `gpu-event-scheduler`, rebased onto `origin/main` at
`d272f3605`, with last pushed squashed commit `3293d1c4d`. The 2026-12-31
event-scheduler, scalar fused-gate and first 33..=64-bit scalar lowering
changes are described below. The wide-scalar working-tree slice was not
committed or pushed when this report was updated; the next commit/push must
recheck `git status`, the exact diff and fork lease state.
Historical file line counts in the table below are not maintained as the tree
evolves.

## 1. What was built

| File | Lines | Role |
|---|---:|---|
| `src/compiler/gpu/ir.rs` | 759 | Versioned device program: fixed-width records, opcodes, width/signedness metadata, shader-side limits, NBA entry layout, packed-RAM segments, four-state flag and unknown-mask stride metadata |
| `src/compiler/gpu/lower.rs` | 957 | `TsInsn` → device records, whole-block admission, branch/element-table fixups |
| `src/compiler/gpu/refcpu.rs` | 2346 | Host reference device interpreter; the fast oracle used to catch kernel and RAM-cell bugs; mirrors the parallel X/Z unknown-mask plane for admitted narrow operations, static Bit/Range/SigBit/SigRange and multiword SigBitWide/SigRangeWide source masks, static wide/narrow range stores and range fills, three-state Boolean LogNot/LogAnd/LogOr, covered wide-register bank ops, wide select unknown-condition arm merge, wide OR/AND reductions, the wide arithmetic right shift, blocking wide element slots and wide NBA snapshot entries, including the wide dynamic `RangeStoreNbaDyn` source-mask twin |
| `src/compiler/gpu/driver.rs` | 1340 | wgpu device/adapter setup, command/failure buffers, Private/Memory placement, placement- and workgroup-keyed cached shader module, bind-group layout, pipeline layout and compute pipeline, chunked dispatch, readback, host batch budgets and cold/wall-clock phase accounting with an explicit cache-hit flag; conditional four-state mask buffers and bindings; packed-RAM and Private-capacity guards remain, while RAM-free fitting four-state programs may use Private |
| `src/compiler/gpu/shader.wgsl` | 2177 | Private-state WGSL interpreter: one invocation per lane, command pokes/checks, per-cycle clock/NBA/settle schedule; local signal/register/wide-bank/NBA mask arrays hold the mirrored narrow register combinational, arithmetic, comparison, static bit/range and multiword signal slice select, static wide/narrow range-store and fill masks, three-state Boolean logical, select, reduction, concat, blocking-store, NBA-entry, range-store-NBA, dynamic read/write, narrow element, covered wide-bank register/signal/shift/reduction, wide NBA snapshot commit and wide element rules; RAM-free fitting four-state programs execute in Private |
| `src/compiler/gpu/shader_mem.wgsl` | 2387 | Storage-buffer WGSL interpreter: per-lane value and X/Z slices for signals, narrow and wide registers, NBA queue, RAM image, element storage, command stream and checker failures |
| `src/compiler/gpu/mod.rs` | 179 | Public `Design`, capability report, admission-error checks, feature-gated driver entry points |
| `src/compiler/gpu/commands.rs` | 143 | Cycle-ordered poke/check validation, oracle application, failure records and canonical command hashes |
| `src/compiler/gpu/manifest.rs` | 339 | Deterministic CPU baseline manifest: program/lane/input/result/checker-failure hashes, JSON roundtrip, file save/load and stored-artifact consistency verification |
| `src/compiler/simulator/gpu_extract.rs` | 849 | `Simulator` → `Design`: block extraction, clock-domain and edge checks, X-free fixpoint, element/RAM-segment guards, four-state narrow-subset admission and signal/RAM X/Z seed collection |
| `src/compiler/simulator/packed_mem.rs` | 616 | CPU packed-arena segment metadata and cell identifiers shared with GPU admission; per-cell value and unknown-mask word extraction |
| `tests/gpu_backend.rs` | 5246 | Admission, kernel-vs-`refcpu`, CPU differential, Private/Memory placement, placement/workgroup pipeline reuse, multi-lane isolation, packed-RAM segment isolation, baseline manifest artifacts and corruption checks, device command flow, batch timing accounting, corpus scan, mutants, RTL regressions and narrow/wide-register/static-store four-state oracle/kernel/placement tests |
| `tests/gpu_perf.rs` | 450 | Frozen-workload performance harness with automatic state placement, clocked/comb block split and settle-limit metadata, lane/chunk/workgroup sweeps, cold sample and warm median |
| `tests/fixtures/minirisc.sv` | 99 | Synthesizable two-state RISC core used as a real-RTL workload |
| `examples/sv_check.rs` | 23 | Ad-hoc harness: print a design's GPU capability report |

Existing code touched, all additive and feature-gated:

- `Cargo.toml`: optional `wgpu`, `bytemuck`, `pollster` and `naga` behind
  feature `gpu`; a plain build does not require a graphics driver.
- `src/compiler/mod.rs`, `src/compiler/simulator.rs`: `#[cfg(feature = "gpu")]`
  module declarations.
- `src/compiler/bytecode/two_state.rs`: `lower_two_state` keeps its fused CPU
  path; `lower_two_state_unfused` exposes the unfused stream used by the device
  backend. CPU lowering remains byte-identical. The perf harness reads
  `XEZIM_GPU_PERF_SCALE` and `XEZIM_GPU_PERF_SAMPLES` directly from its own test
  configuration; no shared simulator environment variable registration was
  added.

## 2. Admission contract

Admission is per block and all-or-nothing; the batch is refused rather than run
with a silently missing always block. A `Design` with rejected blocks exposes
them through `Design::rejected` and `Design::capability_report()`; the public
`Design` entry points and raw driver entry both refuse dispatch before a GPU
program is sent to the device.

Detailed rejection-to-layer and rejection-to-milestone mapping:
[`wgpu-admission-gap.md`](wgpu-admission-gap.md).

Admitted shapes today:

- two-state, X-free RTL on the strict two-state path; plus a narrow
  X-plane-capable four-state subset admitted on the host, mirrored by the CPU
  oracle and Memory kernel (see §2.2);
- narrow values up to 32 bits and a multi-word wide bank up to **1024 bits**
  (32 `u32` words per value);
- multiple admitted clock domains: each clocked block has one scalar
  `posedge`/`negedge` clock term; distinct clock/edge pairs are scheduled
  independently in event mode;
- at most one scalar asynchronous reset term per clocked block, encoded as
  posedge, negedge, any-edge or level sensitivity; standard and reversed
  `@(posedge clk or negedge rst_n)` sensitivity order is disambiguated from the
  lowered body's signal reads;
- clocked `always_ff` blocks plus combinational entries;
- blocking and nonblocking assignment;
- arithmetic, including narrow signed division/remainder, bitwise, comparison,
  selection and branches;
- narrow bit/part reads from wide source signals, bit and part selects,
  concatenation and replication;
- scalar fused `Buf1`/`Bin2`/`Mux2` gates, including extraction of bit >=32
  and one-bit window writeback to bit >=32 without clearing adjacent vector
  bits; `UdpLut3`/`UdpCombLut` and fused fanout copies remain rejected;
- wide load/constant/and/or/xor/not/select/reduction/concat/mask/slice/repl,
  whole and slice stores, range fills, arithmetic shift right and register-source
  slice stores;
- `case` jump tables and masked case jumps;
- dynamic bit/part select and dynamic blocking/NBA store;
- fixed, unpacked arrays of narrow elements: element load, blocking store, NBA
  store, signal-source NBA store and NBA read from an element; wide ordinary-
  array element load, blocking store, NBA store and NBA element read;
  uninitialized fixed-array cells, NBA-written scalar flops and initial X/Z
  packed-arena RAM cells are zero-filled in the two-state device image;
  wide packed-RAM cell load, blocking store, NBA store and NBA element read;
  narrow and multi-word packed-arena RAM segments run on the Memory placement
  with a segment-major, per-lane RAM image; segment-local slots remain isolated
  across segments, and the packed NBA target carries a 24-bit slot with up to
  128 segments per program;
- Private register/image placement when a program fits the private bounds;
  otherwise automatic fallback to per-lane storage-buffer slices.

The NBA queue stores an explicit value word set and pending-bit mask per entry.
A slice NBA therefore merges only its assigned bits; it does not overwrite the
same-cycle blocking assignment in the unassigned bits. Fault status, fault PC
and cycle count persist across dispatch chunks instead of being reset by a later
chunk.

### 2.1 Two-state invariance

The event-scheduler increment preserves the two-state execution semantics and
keeps the legacy hot path free of event-state allocation:

- a two-state admitted program still allocates, uploads, binds and reads back
  **no** unknown-mask plane; its `sig_xz_init` and `mem_xz_init` seed vectors stay
  empty;
- legacy `event_mode=0` programs do not allocate or initialize a per-lane edge
  image, and the WGSL event predicates are not evaluated. The shader still has a
  uniform `event_mode` field and a one-word dummy binding, so this is a semantic
  invariance statement, not a measured zero-overhead claim;
- `ABI_VERSION` is **18**: block descriptor word 5 is the packed async-reset
  event (it was reserved zero), and `program_hash` mixes that word. ABI 18
  additionally appends `WAdd64=96`, `WSub64=97`, `WCmp64=98` and `WNeg64=99`;
  signal/RAM strides, value-plane readback order and existing opcode semantics
  are otherwise unchanged. The four-state flag itself remains outside
  `program_hash`;
- the strict two-state written-set X-free fixpoint still drops blocks that read
  an undriven or four-state signal; the fixpoint relaxation applies only to the
  four-state subset described below.

### 2.2 Narrow four-state scope

What landed in this slice:

- **Host admission.** A block whose `TsInsn` stream satisfies the narrow
  X-plane-capable subset (`tsx_insn_ok`: excludes all wide `W*`, real `F*`,
  `Wait*`, fallback/qualifier, wild/case-equality and unsupported element/wait
  shapes) and would otherwise be dropped by the X-free fixpoint is admitted with
  `Program::four_state = true`. Initial signal X/Z masks are seeded from the
  simulator `Value`; packed-RAM cell X/Z masks are seeded from `packed_mem`.
- **CPU oracle mirror.** `refcpu` keeps parallel unknown-mask vectors for signals,
  narrow registers, the wide register bank and packed-RAM cells, plus a parallel
  NBA pending-mask queue. The wide bank mirror tracks one mask word per wide
  value word and propagates through the closed wide-bank copy, move, constant,
  bitwise, select, signal load/store, range load, replicate, concat-part,
  wide OR/AND reduction and blocking range-store ops listed in §4.3 of the plan.
  The Kleene rules mirror `simulator/ts_x.rs` on the admitted narrow subset:
  `Const`, `LoadSig`, `SigBit`, `SigRange`, `SigBitWide`, `SigRangeWide`,
  `Bit`, `Range`, `And`, `Or`,
  `Xor`, `Not`, `LogNot`, `LogAnd`, `LogOr`, `Add`, `Sub`, `Mul`, `Eq`,
  `Neq`, `Lt`, `Leq`, `Gt`, `Geq`, `CmpS`, `Sel`, `Shl`, `Shr`, `AShr`,
  `RedOr`, `RedAnd`, `RedXor`, `Store`, `StoreNba`, `RangeStoreNba`,
  `BitDyn`, `RangeSelW`, `SigRangeDyn`, `BitStoreDyn`, `RangeStoreDyn`,
  `RangeStoreNbaDyn`, `ElemLoad`, `ElemStore`,
  `ElemStoreNba`, `ElemStoreNbaFromSig` and
  `NbaFromElem` (and the masked bitwise/equality helpers
  `and_p/or_p/xor_p/eq_p/ne_p/merge_p`). Unknown operands poison arithmetic,
  shifts and comparisons to `(0, mask)`. Reductions match `ts_x.rs`: a known
  one forces `RedOr` to 1, a known-zero bit clears `RedAnd`, `RedAnd` poisons
  when a masked bit remains unknown, and `RedXor` poisons on any unknown bit.
  The wide `WRedOr`/`WRedAnd` opcodes mirror these same per-word unknown rules.
  The wide `WAShr` mirrors the narrow `ts_x.rs` shift rule: an unknown amount or
  unknown sign bit poisons the whole result; a known amount/sign shifts only the
  source X plane right, and an over-width shift clears the destination mask.
  Narrow and wide select on an unknown condition merge the two arms;
  narrow and blocking wide element loads/stores, plus narrow and wide NBA
  element twins, commit masks alongside pending values. An unknown array index
  poisons the `ElemLoad`/`WElemLoad` result; blocking, NBA and signal-source
  NBA element writes skip the pending element update;
  `NbaFromElem` queues a poison NBA entry; `ElemStoreNbaFromSig` snapshots
  its source signal in the scratch register before index validity is checked.
  Wide NBA entries snapshot the source wide register, packed-RAM cell or signal
  X/Z plane into their pending mask; an unknown index poisons a wide
  `WNbaFromElem` entry and drops the pending `WElemStoreNba` store.
  Static bit/range and multiword signal slice selects shift the source X plane
  by the fixed amount and retain only the selected destination bits in the mask.
  Static narrow/wide range stores and range fills merge the source X mask into
  the assigned destination window, preserve X outside that window, and clear
  the fill window's old X bits; their NBA twins write the matching X data and
  assignment mask into the pending entry. Blocking wide/narrow writeback marks
  settle changes from actual value/X word differences rather than every store
  invocation. An unknown dynamic
  bit/range select index poisons the destination field; a known index
  propagates only the selected source bit or slice mask.
- **Memory kernel mirror.** The Memory kernel binds parallel signal, narrow
  register, wide-register bank, packed-RAM, ordinary-array element and NBA X/Z
  planes. The same admitted narrow opcode set and covered wide-bank ops
  propagate masks through value operations, element storage and NBA commits;
  kernel results are compared against the `refcpu` mask plane, including a
  mask-mutation mutant.
- **Placement and dispatch guards.** Automatic dispatch keeps packed-RAM
  programs on `Placement::Memory`; a RAM-free program that fits the Private
  arrays uses Private, and a capacity overflow falls back to Memory. The
  explicit Private guard still rejects packed-RAM and over-capacity programs.
  The Private shader keeps local mask arrays and the shared wide-mask binding,
  and its narrow register combinational, arithmetic, comparison, select,
  reduction, concat, blocking-store, NBA-entry, range-store-NBA, dynamic
  read/write, narrow element, covered wide-bank register/signal/shift/
  reduction, wide NBA snapshot commit and wide element masks mirror the
  Memory kernel.

Unsupported on Private, as on Memory: any opcode outside the listed narrow
subset and the covered wide-bank ops.

Direct-IR kernel differential tests can exercise `W*` instruction semantics
without passing simulator block admission; they do not claim end-to-end real-SV
four-state admission for wide-bank blocks.

### 2.3 Event scheduling and unknown reset/clock history

The first event-scheduler slice compares CPU oracle, Private WGSL and Memory
WGSL for:

- two independent clock rise edges, a reset rise edge, a clock fall followed by
  another rise, and state carried across chunk boundaries;
- a high-active reset already active at global cycle 0;
- a low-active reset initial-active, release and re-assertion;
- two admitted clock domains and standard/reversed `@(posedge clk or negedge
  rst_n)` sensitivity order;
- an initial X/Z reset that becomes deterministic through a command poke,
  requiring the X/Z-history plane to recognize `X -> 0` as a negedge.

The CPU and both kernels use global cycle numbers (`base_cycle + local chunk
cycle`) so a reset active at cycle 0 is not retriggered when a run is split into
chunks. Command pokes clear X/Z mask bits for the written bit mask; internal NBA
driven reset transitions and full Verilog time-zero event semantics remain
outside the current command-driven admission model.

Still refused with a reported reason: wide-bank (`W*`) opcodes on the four-state
real-RTL admission path, real registers/arrays (`F*`), WAIT and delay controls, coverage/qualifier
operations, AST fallback, unsupported combinational entries, multiple clock
edges per block beyond the clock/reset pair, multi-bit or complex reset
expressions, gated/divided/internal clocks, CDC synchronization and cross-domain
handshake semantics, and any opcode the device set does not encode. Multiple
clock domains and one scalar async reset term are now admitted by the first
event-scheduler slice; the admitted reset model is cycle-boundary and does not
implement full Verilog event ordering or delayed reset release.

### 2.3.1 Native 33..=64-bit scalar lowering

The current worktree adds a bounded two-word scalar path for real Ibex
counters, CSR values, constants and slices. It is enabled only when the GPU
feature and GPU lowering path are active; the default CPU two-state compiler
does not gain a mask plane, buffer, binding or per-instruction unknown check.

- `WAdd64`/`WSub64` carry destination, two sources and destination width;
  `WNeg64` carries destination, source and width; `WCmp64` carries relation,
  two sources and signed-source metadata (`f[4] == u32::MAX` means unsigned).
- Wide constants use `WConst`; wide XOR uses `WXor` plus `WMask`; wide
  equality uses `WCmp64`; wide slices and signed slices use the existing
  `WRange`/`WSigRange` primitives after the source is placed in the wide
  bank. Narrow source/destination shapes remain on the original opcodes.
- The CPU `refcpu` and both WGSL kernels implement the same low/high word
  arithmetic, signed high-word comparison, sign extension and destination
  masking. The host oracle also models the separate `WNeg64` width slot.
- Direct lowering tests assert the emitted wide opcode shape for constant
  XOR, slice and equality, and retain narrow-opcode coverage for widths that
  remain ≤32 bits. Integration tests compare arithmetic, comparison and sign
  extension against the CPU oracle on both placements.

Ordinary 33..=64-bit dynamic element reads now use `WElemLoad` with an explicit
width descriptor; the existing Private/Memory wide-element differential test
covers width 64. This is still not a general dynamic-write, packed-RAM
combinational-access, wide-array or 64-bit memory path: `ElemStore`, NBA
element writes and packed-RAM shapes retain their separate admission rules.

Lane faults are explicit statuses, never silent wrong results: `ST_FAULT`
(unknown opcode, divide by zero, hostile index), `ST_SETTLE` (combinational
logic did not converge within `MAX_SETTLE = 128` passes), `ST_NBA_OVERFLOW`
and `ST_DIVERGED` (instruction budget exhausted inside one block).

### 2.4 Ibex hello-test admission after event and scalar fused-gate slices

The current `gpu-event-scheduler` tree (base `3649b742e`, event-scheduler and
fused-gate changes in the 2026-12-31 increment) was probed against Ibex source
commit `8dab66b514ab57f9705cfbaaf70d272fa27c58cc` using
`examples/sw/simple_system/hello_test` and `build-zig/hello.vmem`. The probe
elaborated `ibex-xezim-files.f` with `RVFI` and `DV_FCOV_DISABLE`; it did not
initialize SRAM or execute the firmware.

The earlier event-only probe reported 7042 signals, 1003 admitted blocks
(20 clocked, 983 combinational), 7854 instructions and 394 rejection-report
lines. Those lines are not the same denominator as structured rejected block
tuples.

After the scalar `Buf1`/`Bin2`/`Mux2` fused-gate slice, the same probe reported:

```text
SIGNALS=7042
gpu backend: 1209 blocks admitted (20 clocked, 1189 comb), 8555 instructions,
119 registers/lane, 223 NBA slots/lane
```

Structured parsing of `REJECTED=[...]` found **188 rejected blocks**:

| Count | Structured rejection category |
|---:|---|
| 111 | narrow scalar/wide-lowering report (`Reject::Wide`; includes widths below the 1024-bit device domain) |
| 28 | time-zero read of an undriven/X-Z signal not written by an admitted block |
| 18 | AST fallback statement |
| 15 | non-two-state or unsupported shape |
| 5 | unsupported combinational entry |
| 4 | interpreted continuous assign CPU-only |
| 2 | fanout copy CPU-only |
| 2 | combinational packed-RAM access |
| 2 | over-domain SHA-2 package constants (`CubicRootPrime256` 2048 bits, `CubicRootPrime512` 5120 bits) |
| 1 | remaining fused-AND fanout CPU-only |

The fused-gate implementation covers direct scalar gates and wide bit
extraction/window writeback; it does not yet cover `FusedAndFanout`,
`FusedBufFanout`, `VectorGate`, `ScatterGate`, UDP LUTs or other fused shapes.
The `Reject::Wide` user message now separates values above the 1024-bit device
domain from operands that the current narrow scalar opcode path cannot lower.
Some `n32()` calls can still pass a conservative masked-operand width, so the
message is clearer than before but not a complete source-width diagnosis.

No structured rejection is attributed to a clock edge, async reset, multiple
clock domains, or clock/reset sensitivity error. The capability note reports
three clock domains and the event scheduler evaluates each admitted clocked
block on its own clock/reset event. This is an admission improvement, not an
Ibex GPU execution result: `Design::admission_error()` still returns the first
rejected signal/block, and the GPU driver refuses to dispatch a whole design
with remaining rejected blocks.

The current dirty `gpu-event-scheduler` worktree at HEAD `3293d1c4d` was
rerun on the Mac mini with the corrected top-level SRAM initialization
argument (`-GSRAMInitFile="<absolute hello.vmem path>"`). It exited 0,
finished at simulation time 26072 with software `$finish`, and
`ibex_simple_system.log` contained `Hello simple system`, `DEADBEEF`,
`BAADF00D`, `Tick!` and `Tock!`. This closes the current-tree CPU oracle,
SRAM initialization, startup address, UART/MMIO character output and software
termination path; it does not execute the GPU backend.

After the 33..=64-bit scalar lowering and dynamic element-read slice, the same
admission probe reported:

```text
SIGNALS=6875
gpu backend: 1320 blocks admitted (23 clocked, 1297 comb), 10513 instructions,
134 registers/lane, 318 NBA slots/lane
57 block(s) rejected
```

The structured current rejection list is:

| Count | Category |
|---:|---|
| 18 | AST fallback statement |
| 15 | non-two-state lowerable / unsupported X-Z or dynamic shape |
| 8 | time-zero read of an undriven/X-Z signal not written by an admitted block |
| 5 | unsupported combinational entry executed on CPU |
| 4 | interpreted continuous assignment executed on CPU |
| 2 | fanout copy executed on CPU |
| 2 | combinational packed-RAM read/write |
| 2 | over-domain SHA-2 constants (2048 and 5120 bits) |
| 1 | fused AND fanout executed on CPU |

The former `always #817` narrow-scalar report was isolated with temporary
lowering diagnostics as a 64-bit `ElemLoad` (`lo=0`, `hi=31`, `w=64`,
`two_state=false`, `journal=false`). It is now routed to `WElemLoad`; direct
lowering checks the width descriptor and register-bank sizing, while the
Private/Memory wide-element differential test includes width 64. The remaining
list no longer contains a narrow scalar wide-opcode report.

The initial 1320/57 probe used `max_time=0`; the CPU event loop therefore executed
zero iterations and had not run testbench `initial` assignments or time-zero
settle. A new `Simulator::prepare_gpu_time_zero()` helper drains only time-zero
active/NBA work and leaves the simulation time at zero. The GPU differential
harness and Ibex admission probe call it before extracting the seed. The same
Ibex source then reports 1326 admitted blocks (23 clocked, 1303 combinational),
10537 instructions, 6875 signals, 134 registers/lane, 318 NBA slots/lane and 51
rejected blocks. Classification is 18 AST fallbacks, 15 non-two-state/dynamic
shapes, 5 unsupported combinational entries, 4 interpreted continuous assigns,
2 fanout copies, 2 packed-RAM combinational accesses, 2 oversized SHA-2 constants,
1 fused AND fanout and 2 remaining X reads. The final two are
`compressed_decoder_i.instr_o` and `instr_decompressed`; their producer blocks
remain refused, so this is not a missing clock/reset initialization result.
A focused regression,
`prepares_time_zero_initial_assignments_before_admission`, verifies the seed
value and admission of an `initial`-driven clock/reset/data design.

A GPU hello closure still requires firmware/SRAM initialization, UART/MMIO
output collection or an explicit benchmark host-service boundary, and the
remaining AST/X-Z/fallback/packed-RAM/dynamic-element/constant limitations.
The CPU rerun is current-tree evidence; the GPU run is still refused by
admission and no GPU CoreMark/Dhrystone result exists yet.

## 3. Correctness evidence

Current event-scheduler, fused-gate and wide-scalar verification: debug build on
the Mac mini, serial Cargo invocations, one GPU suite per run:

```text
cargo test --no-default-features --features gpu --lib gpu::lower -- --nocapture
                                                                           # 9 passed / 0 failed
cargo test --no-default-features --features gpu --test gpu_backend        # 96 passed / 0 failed
cargo test --no-default-features --features gpu --lib                     # 277 passed / 0 failed
cargo clippy --no-default-features --features gpu --tests                  # exit 0; warnings only
```

The 96-test `gpu_backend` run includes the event-scheduler Private/Memory
differential tests, `rtl_fused_scalar_gates_and_wide_bit_refs_match_cpu`, the
two-word arithmetic/compare/sign-extension tests and the two-array packed-RAM
pool-offset test on both placements. The latter originally sampled packed RAM
combinationally; it now samples it inside a clocked block because combinational
packed-RAM reads remain an explicit admission rejection. This preserves
pool-offset coverage but does not claim combinational packed-RAM closure. The
9 lowering unit tests include wide constant XOR/slice/equality and 64-bit
dynamic element-read shape checks, plus narrow-opcode preservation. Clippy for
the final ElemLoad slice exits 0; remaining warnings are pre-existing library,
integration-test and macOS linker warnings rather than errors. A full
`cargo clippy --all-targets -- -D warnings` run is not currently clean because
of unrelated pre-existing Rust 1.100 lint/deny findings.

The default no-feature library suite passes: 265 passed / 0 failed. The
default integration run reports 2408 passed and 12 failures, all in class
method subprocess tests that invoke GNU `timeout`; this macOS environment has
no `timeout`/`gtimeout` binary (`NotFound` at process spawn), so those failures
are environmental and not a GPU-lowering regression. A full
`git diff --check` and a review separating semantic hunks from the temporary
Rust 1.100 whole-repository formatting churn are still required before staging.
The separate `wgsl_parse_check` target is an untracked local probe; actual WGSL
compilation and execution were exercised by the passing GPU integration suite.

A post-event-scheduler low-load debug smoke (`XEZIM_GPU_PERF_SCALE=0.1
XEZIM_GPU_PERF_SAMPLES=1`, 200 cycles) passed on 2026-12-31: MiniRISC reached
about 9.40M lane-cycles/s at 1024 lanes and 33.34M at 4096 lanes; the large
signal-plane workload reached about 2.58M and 5.52M lane-cycles/s respectively.
This is only a runnability smoke on the integrated Metal GPU, not a
same-revision release A/B or a proof of zero two-state overhead. The frozen
release matrix, CPU/GPU comparison and event-on/event-off isolation remain
outstanding. Earlier appendix numbers describe older revisions and must not
be presented as current-revision performance evidence.

`cached_pipeline_objects_reused_per_placement` is covered by the current GPU
suite: two Private batches share the same init vector and compare cycles and
signals, the Memory batch uses a different init vector and only its cycles are
asserted, and reuse is recorded by the explicit `BatchTiming::pipeline_hit` flag instead of
comparing wall-clock pipeline-phase durations. All other backend, library and
perf suites pass; the cached path changes only pipeline-object reuse, with
per-batch buffers and bind groups still created fresh each dispatch.

The four-state tests cover two-state flag/stride/hash invariance,
Private/Memory differential execution for RAM-free programs, undriven-X seed
propagation in oracle and Memory
kernel, narrow Kleene propagation, NOT source-mask preservation, unknown shift
source/amount poisoning, relational poisoning, static fixed-index bit/range
source masks, three-state Boolean
LogNot/LogAnd/LogOr masks, narrow and wide select
unknown-condition arm merge, `ts_x.rs`-aligned narrow and
wide OR/AND reduction masks, wide arithmetic-shift amount/sign-bit poison and
known-path mask shift, concat mask partitioning, narrow/wide blocking element load/store and
narrow/wide NBA element mask agreement, wide NBA register/RAM/signal snapshot
masks with unknown-index poison and drop, unknown array-index differential behavior,
dynamic read unknown-index poisoning and known-index source-slice masks, dynamic
select store masks, covered wide-register-bank mask agreement, kernel-oracle
mask agreement, and detection of a deliberate mask-plane mutation. The
undriven-X fixture exercises `refcpu::run_lane` and then the real Memory
dispatch and mask readback.

Backend test categories:

- admission: extraction, width-limit rejection, two-clock rejection,
  two-state X-free fixpoint rejection, four-state narrow-subset admission and
  program-metadata validation before dispatch;
- kernel vs host model: deterministic direct programs across the narrow, wide,
  case/dynamic, element and scalar fused-gate/bit-window opcodes, checked against
  `refcpu` on both Private and Memory kernels;
- CPU simulator differential: combinational `assign`/chain settle, NBA
  last-write-wins and blocking order, NBA slice masks, signed shift/compare and
  division/remainder, concat/replicate/slices, nested `if`/`else` FSM,
  Private-bound overflow,
  wide signals, range fills, slice stores, RTL register files, uninitialized
  fixed-array, NBA-flop and packed-RAM storage, two-array pool offsets,
  multiple packed-RAM segment isolation, and packed-RAM status, signal and
  RAM-image agreement;
- chunked execution: a divide-by-zero fault records its own status, fault PC and
  early cycle count, and a subsequent chunk does not overwrite them;
- multi-lane isolation: three independent inits are compared one lane at a time
  against the CPU oracle on both Private and Memory kernels;
- device command stream: cycle-ordered pokes apply before clocked blocks and
  expected-value checks run after settle in both Private and Memory kernels;
  failures are read back per lane, and the manifest records checker failures
  while including the shared command stream in the input hash;
- baseline manifest: a saved JSON artifact reloads through file save/load and
  verifies ABI, lane count, lane state hashes and batch result hash; corrupted
  lane state, result hash and ABI are rejected;
- batch timing: the driver records adapter/device initialization, pipeline
  creation (measured only on a cache miss; warm batches reuse the cached
  pipeline), upload, dispatch, readback and total wall time; the perf harness
  keeps the first cold sample separate from the warm median;
- corpus scan over `tests/` `.sv` files; the test elaborates the first 400
  files and requires at least one admissible fixture.

### 3.1 Mutants (oracle sensitivity)

The differential tests prove agreement; these deliberately broken programs run
through the real kernel and must be detected by the same comparison:

```text
mutant add→sub:        algebra result disagrees
mutant NBA→blocking:   NBA/blocking order signals disagree
mutant no-settle:      lane faulted: combinational logic did not settle
```

Width masking is covered by width-boundary direct programs rather than a mutant
that cannot change behavior on the masked destination workloads.

## 4. Performance measurements

The release harness measures MiniRISC and a generated 1024-signal design. It
times `driver::run_batch` over lane counts, full/half/quarter/eighth cycle
chunks and 32/64/128-lane workgroup sizes: device initialization, pipeline
creation, upload, dispatch, readback and the total batch wall time; elaboration
is excluded. The first run is retained as the cold sample, while later
repetitions feed the warm median. The driver chooses private state arrays when
the program fits and storage-buffer slices otherwise; the benchmark report
does not label that choice.

The current low-load debug matrix has one clocked block and six combinational
blocks in MiniRISC, while the large signal-plane workload has one clocked block
and no combinational block; both use the 128 settle limit. A settle-delta
change could therefore affect only MiniRISC in this matrix; host phase timing
still does not separate per-pass settle cost from dispatch.

The release numbers in the appendix below were captured on an earlier revision
of this branch. They illustrate batch-parallelism scaling on the two fixed
workloads; they must not be read as current-revision throughput for every RTL
design. Re-run the release harness after changing kernel state layout, opcode
lowering or placement policy before quoting new absolute numbers.

### What the prior numbers showed

1. **Batch parallelism works.** Throughput grows with lane count on both fixed
   workloads; the small lane counts remain launch/occupancy-bound.
2. **The large signal plane costs more per lane.** It exceeds the private-array
   signal bound, so its lane state lives in storage-buffer slices.
3. **The win is a batch win, not a single-lane win.** Per-lane startup, state
   access and dispatch overhead still dominate the CPU interpreter's per-cycle
   cost; the GPU advantage appears when many independent regression vectors fill
   the device.
4. **16384 lanes remain excluded.** Lane-count, cycle, chunk and host program/
   image word budgets are checked before adapter creation; device buffer sizing
   still falls back to the adapter's storage-buffer limit.

## 5. What the measurement does *not* cover

- **Per-batch pipeline creation, first pass.** Shader module, bind-group
  layout, pipeline layout and compute pipeline are cached by placement and
  workgroup size, and reused by warm batches with the same key; no program
  descriptor or ABI hash enters the key, and per-batch buffers and bind groups
  are still created fresh. Settle delta, lane compaction and broader pipeline
  keying remain open.
- **Final images only.** Signals are compared after the last cycle; a transient
  divergence that reconverges is invisible to those RTL regressions.
- **Single machine, single backend:** Metal on an integrated GPU. No Linux/
  Vulkan run, discrete GPU or CI coverage is recorded here.
- **Chunk/interactive limits.** The low-load perf harness now sweeps full,
  half, quarter and eighth cycle chunks at a fixed 1024-lane baseline; parking,
  host service and watchdog behavior remain untested.
- **Remaining four-state work:** packed-RAM four-state programs and
  Private-capacity overflows remain Memory-only; unsupported opcodes outside
  the admitted narrow subset and covered wide-bank ops are still refused. The
  Memory kernel mirrors packed-RAM initial masks and NBA mask commits, and
  combinational packed-RAM access remains refused by the existing admission
  guard.
- **Event-scheduler boundaries:** multiple clock domains and one scalar async
  reset term are admitted, but CDC synchronizers, gated/internal clocks,
  multi-bit/complex reset expressions, delayed release, full Verilog event
  ordering and internal-NBA reset transitions are not yet closed. The current
  cycle-0 active-level behavior is an explicit initialization convention.
- **Performance and product work:** current-revision CPU/GPU A/B samples,
  settle deltas, lane compaction, per-lane stimulus/checker command streams,
  Rust/DPI host service, CLI wiring for baseline manifest artifacts and
  coverage/checkpoint integration remain open.

### 5.1 Pre-commit audit on 2026-12-31

The event-scheduler/fused-gate diff was audited against the pre-rebase
`gpu-event-scheduler` base. No new dispatch-blocking defect was found in the
event ABI, edge-buffer accounting, CPU/Private/Memory update order, or fused bit
writeback path. The pre-rebase verification was:

```text
git diff --check
AR=/Library/Developer/CommandLineTools/usr/bin/ar \
RANLIB=/Library/Developer/CommandLineTools/usr/bin/ranlib \
PATH="/opt/homebrew/opt/rustup/bin:/usr/bin:/bin:$PATH" \
cargo test --no-default-features --features gpu --test gpu_backend
# 93 passed; 0 failed
AR=/Library/Developer/CommandLineTools/usr/bin/ar \
RANLIB=/Library/Developer/CommandLineTools/usr/bin/ranlib \
PATH="/opt/homebrew/opt/rustup/bin:/usr/bin:/bin:$PATH" \
cargo test --no-default-features --features gpu --lib
# 269 passed; 0 failed
cargo clippy --no-default-features --features gpu --tests
# exit 0; existing warnings remain, including manual_div_ceil style hints
```

After rebasing the squashed commit onto `origin/main` (`d272f3605`), the
upstream two-state lowering refactor was merged by adding a `fuse` field to
`TsLoweringState`; the fused CPU path keeps its default and the GPU unfused
entry disables fusion. The post-rebase `gpu_backend` integration run passed
93/0 and the GPU-feature library run passed 269/0. Clippy exited 0; no clippy
error was present.

The later wide-scalar worktree increment supersedes those test counts for the
current dirty tree: `gpu::lower` 7/0, `gpu_backend` 95/0 and GPU-feature lib
275/0, with Clippy exit 0 for GPU tests. This increment has not yet had a
fresh base→head code audit, default-feature test run, commit, rebase, push or
release performance A/B. The prior audit applies only to the earlier
event/fused-gate diff and must not be presented as audit coverage of the
33..=64-bit scalar changes or the formatting cleanup.

Two semantic boundaries remain explicit rather than hidden:

- The scheduler is event-driven only for the multi-clock/reset ABI. The
  legacy single-clock path still uses the original per-cycle schedule and
  allocates no edge buffer. The cycle-zero active-reset level is an intentional
  backend initialization convention, not a claim that Verilog emits a time-zero
  edge. A clock already high at the first evaluated cycle can likewise be
  observed as an initial rising edge by the edge-history implementation; strict
  time-zero event equivalence needs a separate initialization-delay model.
- Verilog edge direction on a vector sensitivity operand is determined from
  its LSB, so the scalar LSB edge plane is consistent with the language rule for
  `@(posedge wide_clk)` / `@(negedge wide_clk)`. This does not make wide vector
  clocks fully supported: body use of other clock bits, gated/divided clocks,
  internal clocks and complex reset networks remain outside this slice.
- The two-edge-term classifier uses the body read set to distinguish a reset
  term from a second clock. Both terms are still monitored by the event ABI; the
  remaining ambiguity is reset-polarity/reset-condition metadata and the special
  cycle-zero active-level convention. A conservative AST reset-role classifier
  or explicit rejection of unproven two-clock/two-reset shapes is the next
  hardening step if a design violates the common async-reset idiom.

## 6. Next steps, ordered by workload gap

1. **Wide-opcode mask audit closed.** The remaining wide register opcodes were
   compared against `refcpu`; `WSel` now mirrors the narrow unknown-condition
   arm merge on Private and Memory, covered by a Private/Memory differential
   test. The two-state path remains on its existing value-only buffers.
2. **Private four-state execution landed.** RAM-free programs within Private
   capacity run in Private; register/wide-bank/NBA masks stay device-side, and
   only signal masks return to the host. Packed RAM and capacity overflows
   remain Memory-only.
3. **Multi-clock/async-reset first slice landed locally.** Event scheduling,
   global-cycle chunk handling, cycle-0 active reset convention and X/Z edge
   history are covered by Private/Memory differential tests. Before commit,
   recheck branch history and run the current-revision two-state/perf A/B; the
   event-only buffer and uniform branch cannot be claimed zero-overhead without
   samples.
3a. **Ibex wide-scalar closure and dynamic element read.** The
   33..=64-bit arithmetic/compare/constant-slice wave and ordinary 64-bit
   dynamic element-read lowering and explicit time-zero seed drainage are
   tested locally. The Ibex probe improved to 1326 admitted / 51 rejected and no
   longer reports a narrow scalar wide opcode or missing clock/reset initial
   values. Two compressed-decoder outputs remain X because their producers are
   still outside admission. The next Ibex closure slices should be selected from
   the remaining AST fallback, non-two-state/dynamic-shape, compressed-decoder
   producer, combinational packed-RAM, oversized-constant and host
   MMIO/UART/system-task categories; dynamic wide writes and NBA element
   twins remain separate correctness work if admission exposes them. CoreMark
   and Dhrystone remain benchmark work, not a current GPU result.
4. **Settle delta.** The perf harness now records the clocked/comb block split
   and settle limit. Per-pass kernel counters and a profile are still required
   before re-running only blocks whose inputs changed; per-placement pipeline
   reuse is in place, and any broader program-shaped cache key remains a later
   candidate.
5. **Lane compaction and CLI/manifest wiring.** Compact finished lanes so the
   batch tail does not idle the device, then expose an explicit
   `--sim-backend=cpu|gpu` choice with no silent fallback.
6. **Broader RTL coverage after the above:** remaining unsupported control
   shapes, real arithmetic where synthesizable, and additional corpus-derived
   opcodes.

Nothing in this report justifies a speedup claim outside the two fixed
workloads on this one machine.

## Appendix: prior release harness results

Environment: Apple M2 Pro, `backend=Metal`, `type=IntegratedGpu`,
`max_storage_buffer=4294967292`, `max_compute_invocations=1024`. Command:
`cargo test --release --features gpu --test gpu_perf -- --nocapture`. Median of
5 samples after one discarded warm-up. Both workloads use the same source on
every side; the device image is extracted from CPU elaboration of that source.

Programs: MiniRISC = 328 instructions, 7 blocks, 25 signals, 198 regs/lane,
37 NBA slots/lane; `large_signal_array` = 257 instructions, 1 block, 1025
signals, 256 regs/lane, 64 NBA slots/lane. Elaboration (one-off, excluded from
GPU batch timing): 1.38 ms / 4.80 ms.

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
