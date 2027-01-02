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

### 2.4.1 Constant-if folding and display-only diagnostic slice

Two further slices re-probed the same Ibex hello source after the worktree
changes above:

1. **Constant `if` folding in bytecode generation.** An elaborated generate
   guard such as `if (i == 0)` keeps both arms in the AST after the genvar is
   substituted. In `g_rvfi_stages[0]` the statically dead `else` arm held an
   out-of-range 2-D unpacked array row copy which the compiled path refused as
   `nba_index_other`. Compiling only the selected arm when the condition folds
   to a constant removes the dead store; the same rule applies to every
   generated constant-if guard.
2. **Display-only system tasks.** `$display`/`$write`/`$strobe`/`$monitor`
   output-class tasks (and `$info`/`$warning`) whose arguments are
   side-effect-free write no RTL state. The two-state lowering drops them and
   the GPU admission gate no longer refuses a block for carrying one; the CPU
   four-state interpreter still executes the statement. `$fwrite`, `$fopen`,
   `$fflush`, `$finish`, `$error` and `$fatal` are deliberately excluded: they
   reach the host file/control/status surface and stay explicit fallbacks.
   The Ibex controller's illegal-instruction `$display` block (`always_ff #34`)
   is now admitted through this rule.

The re-probe reports:

```text
SIGNALS=7042
gpu backend: 1356 blocks admitted (24 clocked, 1332 comb), 11706 instructions,
7042 signals, 287 registers/lane, 442 NBA slots/lane
39 block(s) rejected
```

Structured rejection categories: 19 non-two-state/unsupported dynamic shapes,
5 unsupported combinational entries, 4 interpreted continuous assignments,
2 over-domain SHA-2 constants, 2 AST fallback blocks, 2 fanout copies,
2 combinational packed-RAM accesses, 2 time-zero non-X-free reads and 1 fused
AND fanout. The remaining two AST-fallback blocks are the host-side surfaces:
the RVFI tracer (`always_ff #98`, file open/format/write task calls) and
`simulator_ctrl` (`always_ff #103`, `$fwrite` UART output and `$finish`
software termination plus `$fflush`). They remain explicit refusals until the
host MMIO/UART/simulation-control boundary is modeled; no display string or
file output is claimed to be produced by the device path.

Regression coverage added in `tests/gpu_backend.rs`:
`constant_if_dead_arm_is_folded_out_of_admission`,
`display_only_statement_is_diagnostic_on_gpu_path` and
`host_output_and_control_tasks_remain_explicit_fallbacks`.

### 2.4.2 Full Ibex hello admission closure (0 rejected)

The remaining 39 rejections were closed in the following slice groups; the
Ibex hello elaboration probe now finishes with `ADMISSION_ERROR=None`:

```text
SIGNALS=7042
gpu backend: 1392 blocks admitted (28 clocked, 1364 comb), 17476 instructions,
7042 signals, 621 registers/lane, 463 NBA slots/lane
0 block(s) rejected
```

- **Combinational entry classes.** `BulkArrayCopy` runs lower to per-element
  signal copies; `FastDirectFanout` lowers to one source load plus one store
  per destination (narrow or wide); `FusedAndFanout` lowers to shared-common
  scalar AND/NAND gates; synthesized all-zero typed-pattern `ContAssign`
  defaults lower to constant-zero stores.
- **Read-only combinational packed RAM.** A comb block that only reads packed
  RAM is admitted: clocked NBAs commit before the settle phase, so the comb
  pass observes the same post-edge image as the CPU. Comb **writes** to packed
  RAM remain rejected.
- **Unreferenced over-width signals.** The SHA-2 package round constants
  (`2048`/`5120` bits) are not touched by any admitted block; their signal
  entries are kept in the name table with a 1-bit placeholder image and a
  capability note instead of refusing the design. A referenced over-width
  signal still rejects.
- **Two-state lowering closures.**
  - `$bits()` of a wildcard-imported package typedef resolves through a leaf
    alias of `cast_widths` (`ibex_mubi_t`).
  - Unbased fill literals materialize at their consumer width in `Resize`,
    `BinOpConst` and array stores; internal X literals materialize from their
    value-plane bits on the GPU-only lowering path.
  - Truncating `Resize` always emits its width mask; width-phi conflicts are
    accepted only for width-committing readers (truthiness branches, masked
    `Move`/`MoveResize`, `RangeSelectConst`, `Concat`, truncating `Resize`,
    `Select` condition).
  - Generated constant `if` arms are folded before lowering.
  - `BlockingAssignArrayRange` lowers to `TsInsn::ElemBitStore`, implemented
    in the CPU executors and expanded on the device to element load/mask/or/
    store using temporary registers (no new device opcode).
  - Wide `^` reduction lowers to `TsInsn::WRedXor` → `Op::WRedXor` in both
    kernels and `refcpu`.
  - 33..=64-bit signed widening lowers to `TsInsn::SExt` → `Op::SExt`; the
    narrow-source case reads the narrow register file and writes the two-word
    bank, the wide-source case extends in place.
  - 33..=64-bit `TsInsn::Mul` lowers to `Op::WMul64` (16-bit-limb high-half
    multiply in WGSL, `u64` in `refcpu`).
- **Host-only diagnostics and `$finish`.** Display-class tasks and host file
  tasks (`$fwrite`, `$fflush`, `$fclose`) are dropped on the GPU path; CPU
  paths keep them. `$finish`/`$stop` lower to `TsInsn::Finish` → `Op::Finish`
  (opcode 103): the interpreter returns the new `ST_FINISH` lane status at the
  end of the current block, before NBA commit — the same abort point the
  four-state interpreter uses — and the batch run stops that lane (later
  dispatch chunks skip it via the `lane_info` guard). `LaneOutcome::is_finished`
  reports it. A block whose only RTL writes are internal signals not read by
  any other block and whose fallbacks are file/trace tasks (the Ibex RVFI
  tracer) is omitted with a capability note. The `simulator_ctrl` block keeps
  its RTL state updates and its `$finish` stop request.

Limitations of this closure, stated explicitly:

- The device path does not print the UART/tracer text; a device run of Ibex
  stops itself through the modeled `$finish` (status `ST_FINISH`) but cannot
  yet produce the `Hello simple system` console stream. End-to-end device
  execution of the complete image was not performed in this slice.
- Device `$finish` takes effect at the end of the finishing block, before NBA
  commit: statements after `$finish` in the same block do not run, matching
  the interpreter's abort point, but the cycle counter records the finishing
  cycle and the rest of that dispatch is skipped for the lane.
- The memory kernel's settle `changed` flag is set on intermediate stores; a
  comb block that clears an element and rewrites the same value within one
  pass can keep `changed` set even at a fixed point. The Ibex `mhpmevent`
  loop has this shape and would need settle change tracking against the
  block-entry snapshot before a device hello run.
- The tracer block omission and host-task dropping are diagnostic-side-effect
  removals; cumulative CPU-vs-GPU comparison of an Ibex run must exclude those
  diagnostic signals.

### 2.4.3 Post-review runtime closure and device `$finish`

An external review of `wgpu-backend@0d8530b` flagged six defects; all are
closed in the working tree, and running the full Ibex image for the first
time exposed four further runtime defects that admission could not see:

Review items (all fixed, regression-tested):

1. **Critical — 33–64-bit `FastDirectCopy`.** The comb fast path emitted the
   narrow `LoadSig`/`Store` pair for every width, leaving the upper word of
   the destination stale. It now selects the wide bank by destination width
   (mirroring `DirectCopy`) and records its write for the oversized-signal
   check. Test: `wide_direct_copy_updates_upper_word`.
2. **Mixed-width `top_word_mask`/`WRedAnd`.** `reg_words` is the lane-wide
   maximum; words past a value's width now mask to zero in `refcpu` and both
   kernels, so a narrower value's stale upper words cannot satisfy an
   all-ones reduction or survive a top mask. Test:
   `mixed_width_top_mask_and_reduction_match_cpu`.
3. **refcpu narrow NBA layout in wide programs.** `push_nba_narrow` appended
   three words while wide pushes append `1 + 2*reg_words`; any mixed program
   shifted every later queue entry (Ibex's first device run died reading a
   mask word as a packed segment). The narrow push now pads to the stride;
   the kernels were already offset-correct.
4. **`tsx_insn_ok` vs the X executor.** `DivS`, `ElemBitStore` and `Finish`
   were accepted by `tsx_insn_ok` but stop the X executor. The predicate now
   refuses them, keeping the two lists in lockstep.
5. **Manifest hash.** `program_hash` now mixes `four_state` and, for
   four-state programs, the `sig_xz_init`/`mem_xz_init` planes.
6. **32-bit `AShr` by zero.** `mask_of(amt) << vac` with `amt == 0` shifts by
   the full width; the zero-amount case is handled separately. Test:
   `arithmetic_shr_by_zero_matches_cpu`.

Runtime defects found by actually running the image (also fixed):

7. **`WSigRange` underflow** — the `reg_words` loop subtracted past a
   narrower target width (debug panic in `refcpu`, wrap-to-full-mask in the
   kernels). Words past the value's width now read as zero.
8. **refcpu `push_nba_narrow`** — see item 3 (found together with item 7 as
   the first Ibex device run faulted at cycle 0).
9. **Narrow `SigBit`/`SigRange` on 33–64-bit signals** — the two-state
   lowering split at `<= 64` while the narrow opcodes only read signal word
   0; a `SigBit` of bit >= 32 shifted out of range. The split now sits at
   `<= 32`, routing wider signals to the existing wide (cross-word) ops.
10. **Narrow shifts of wide sources** — `Shl`/`Shr` on a 33–64-bit source
    emitted the narrow opcodes, which read the narrow register file the
    wide `WLoadSig` never populates; `RedOr`/`RedAnd`/`RedXor` split at the
    same wrong threshold and `RedAnd`'s 40-bit mask overflowed `n32`. New
    opcodes `WShl` (104) / `WShr` (105) carry wide-bank logical shifts, and
    the reductions split at 32 bits. Tests:
    `mixed_width_top_mask_and_reduction_match_cpu` (whole-image GPU vs
    `refcpu` comparison) and `wide_direct_copy_updates_upper_word`.

Also recorded: **narrow constant NBA** (`NbaAssignConst` of 33–64 bits) now
materializes through `WConst` + `WStoreNba`; the narrow opcode commits one
word per entry and would leave the upper word stale.

### 2.4.4 First full device runs and the settle net-change fix

Running the complete image (refcpu first, then the kernels) surfaced a
second wave of runtime defects, all fixed with the differential suite back
at 106/106 green:

- **Settle convergence by net change.** A settle pass whose comb blocks
  clear-then-rewrite cells (the Ibex `mhpmevent[24..31]` loop) kept the
  per-store `changed` mark set at a fixed point, burning all 128 iterations
  and reporting `ST_SETTLE`. Convergence is now the NET change against a
  per-pass snapshot: `refcpu` snapshots the signal plane, the Memory kernel
  uses a new per-lane `settle_shadow` plane (bind group 22, Memory-only),
  and the Private kernel snapshots its private arrays. The store marks are
  recomputed from the delta, never leaked into the decision.
- **Out-of-range element loads read zero.** An internally-X index
  materializes as `0xFFFFFFFF` on the two-state path; `array[x]` loads
  faulted instead of reading a defined value. Loads now read zero (the
  four-state plane keeps X semantics for unknown indices); OOB stores stay
  dropped.
- **`BrSigFalse` word split and whole-value test.** The bit index can reach
  word 1 of a 33–64-bit signal, and `f[1] == u32::MAX` is a whole-value
  truthiness test (`if (sig)`); both cases are now handled in all three
  backends.
- **Range stores into 33–64-bit destinations.** The two-state lowering's
  `wide_dest` split sat at `> 64`, sending word-1 slices through the
  one-word narrow opcodes (a `wm << lo` overflow in `refcpu`, silent
  corruption in the kernels). The split is `> 32`; window splices wider
  than 32 bits from a narrow source are gated. `RangeStoreW`/
  `RangeStoreNbaW` keep their narrow-source register semantics (the WGSL
  `switch` `continue` pitfall — it targets the enclosing fetch loop and
  skips `p = np` — was caught by the differential suite while wiring the
  zero-read path).
- **`refcpu` wide-range NBA merging.** `Op::WRangeStoreNba` now merges into
  an existing pending entry for the same signal, matching the kernels'
  `find_nba` and fixing a batch overflow the device path did not have.

The bench harness (`examples/ibex_bench.rs`) packs the time-zero image by
`signals[i].offset/words` (the test harness's names-1:1 layout is only valid
for all-narrow designs) and reports device/refcpu/CPU timings; the CPU
four-state run of the complete hello image terminates through the modeled
`$finish` ("Terminating simulation by software request") while the device
run's stop-request path (software MMIO → `sim_finish` → `$finish`) is still
unverified end-to-end.

Known unrelated defect (tracked, not fixed here): the **four-state
interpreter's shift operators on >32-bit operands are broken** — `>>`
returns 0 and `<<` returns a truncated/mangled result for 33–64-bit values
(minimal case: `reg [63:0] w; w <= w >> 1;` reads back 0). The mixed-width
test therefore checks the wide-shift path against the `refcpu` oracle
instead of the four-state interpreter, and the CPU subset excludes `shf`.

The probe after this closure still admits the full Ibex hello image with
zero rejections:

```text
SIGNALS=7042
gpu backend: 1392 blocks admitted (28 clocked, 1364 comb), 17486 instructions,
7042 signals, 621 registers/lane, 463 NBA slots/lane
0 block(s) rejected
```

### 2.4.5 Settle topological layering (S1–S3)

`layer.rs` extracts per-block signal-plane read/write sets from the two-state
op stream (exhaustive op match — an unclassified plane-touching opcode panics
at build time; a missed classification can only cost performance, the
snapshot fallback repairs the plane), builds the writer→reader graph, layers
it (Kahn), aligns multi-writer signals onto the deepest writer's layer
(preserving last-writer-wins by block id) and emits
`Program::settle_order`. A read-write self-loop or a signal-level pseudo-cycle
sets `has_comb_cycle` and keeps the legacy block-id order; NBA stores are not
plane writes and create no comb-to-comb edges. `program_hash` mixes the new
fields. refcpu runs the settle loop in `settle_order` (`XEZIM_NO_TOPO`
reverts to block order); `XEZIM_SETTLE_STATS` reports the per-cycle pass
histogram.

Measured on Ibex hello (release, 2000 cycles, both orders):

```text
admission: signals=6875 rejected=0; program: 1372 blocks (26 clocked), 17343 insns, sig_stride=8057
[settle-stats] cycles=2000 mean=1.000 max=2 topo=1346 hist={1: 1999, 2: 1}   layered
[settle-stats] cycles=2000 mean=1.000 max=2 topo=1346 hist={1: 1999, 2: 1}   XEZIM_NO_TOPO
```

Findings: the elaborator already topologically sorts comb entries
(`comb_compilation.rs::order_comb_entries`), so the inherited block order was
dependency-valid all along and the legacy settle was already one-pass
(R=1.000). Layering on Ibex keeps R at 1.000 with no cycle detected — the
direct speedup estimate from the plan (3–4×) does not materialize on Ibex;
the layering is kept as (a) the dependency infrastructure for active-block
pruning, (b) a general guarantee for designs whose block order is not
pre-sorted, and (c) the observable R metric. With R=1 established, the
per-cycle device cost decomposes into ~17.3k op dispatches plus the settle
snapshot tax (8057 words × copy+compare) — the next levers are active-block
pruning and the dirty-bit convergence check.

New tests: six `layer.rs` unit tests (chain, diamond, multi-writer
alignment, self-loop fallback, pseudo-cycle fallback, all-clocked), the
elaborated-design differential `topo_settle_order_matches_legacy_and_cpu`
and the hand-built reversed-block-order executor test
`topo_reversed_block_order_settle_matches_legacy`. Suite: 108/108.

#### S4 — both WGSL kernels consume the layered order

`Params` gained `n_comb` (0 = legacy block-id fallback, also forced by
`XEZIM_NO_TOPO`); binding 23 carries `settle_order` as a read-only storage
buffer on **both** placements (the Private kernel skips binding 22, which
belongs to the Memory-only settle shadow). The settle loop selects
`k = select(n_clocked + idx, settle_order[idx], n_comb != 0)` under the
unified bound `n_comb_eff`; the out-of-range read in the fallback arm is
dropped by `select` and WebGPU robustness defines out-of-bounds storage
reads as 0. `naga` validation passes for both kernels; the full suite is
108/108 with every Private/Memory placement test now exercising the layered
path.

Ibex end to end (release, layered kernels, `Memory` placement, 20000
cycles): three GPU runs all `status=0` at 15.601–15.603 ms/cycle with
`stop_cycle=20000` matching refcpu (`status=0`, 2.300 ms/cycle) — the
layered kernel path is bit-consistent with the layered refcpu oracle on the
full image. Throughput probes (8 and 64 lanes, 1000 cycles) also return
`status lane0=0`. No speed change was expected: R was already 1.000 and the
order matches block order on this design (§ above).

Also fixed here: the bench's CPU baseline `chdir`s into a scratch dir
before re-elaborating, so relative `-I`/source paths parsed from a relative
args-file path broke the include search (`prim_assert.sv` not found). The
bench now resolves its CLI paths against the original working directory;
the CPU arm runs again (0.65 s).

One flaky note: the first full-suite run after the S4 kernel edits showed a
single corpus RTL failure (`vpi_control(vpiFinish) did not end the run`)
that never reproduced across three corpus reruns and two further full-suite
runs (all 108/108). Root cause unknown; watch for recurrence.

### 2.4.6 Active-block pruning: wavefront settle, and the Ibex signal-level cycle wall

`layer::build` now also emits wavefront pruning tables: comb blocks grouped
by topological layer (`layer_blocks` CSR) plus each comb block's
signal-plane read set (`block_reads` CSR). The refcpu settle becomes a
per-layer wavefront: a block executes only when one of its read signals
carries a dirty bit (`mark_dirty` is called at every plane-write site after
the value actually differs — `store_sig`/`store_sig_xz`, `WStore`,
`BitStoreDyn`/`RangeStoreDyn`, the wide/narrow range-store and fill helpers,
`commit_nba` value and X/Z commits, and pokes), and every block fires at
most once per settle (acyclic networks guarantee its inputs are final by
its layer). No full-plane snapshot is needed: a clear-then-rewrite block
only dirties its signal when the net value differs. `XEZIM_NO_PRUNE`
reverts to the layered full-block settle; `XEZIM_SETTLE_STATS` now reports
the per-cycle executed-block count and ratio.

Two correctness issues surfaced and were fixed during bring-up:

1. **Time-zero comb outputs are unmaterialized.** The packed init image
   carries CPU-side values for registers only; comb wires stay 0 until the
   first evaluation, which the legacy full-block settle silently rebuilt on
   every run. The wavefront (which skips unchanged blocks) exposed this:
   cycle 0 now forces every comb block once.
2. **Loop-bound mismatch** between `max_comb_layer` (a count) and the CSR
   access, caught immediately by the differential suite.

Suite: 108/108 with pruning on (every differential now exercises the
wavefront). Hand-probing a mixed-width fixture confirmed pruned == legacy
bit-for-bit after fix 1.

**Ibex status: pruning is safely disabled there.** Cycle diagnostics show
**10 read-write self-loop blocks** (`ALU_MAXU`, `INSN_JALR`, `RV32BNone`,
`SETADDR_NONE`, `SwHashStartWhenShaDisabled`, … — constant/localparam-style
wires reading their own signal) and **419 signal-level SCC members**
(`PC_BOOT`, `PC_BP`, `PC_JUMP`, `PC_ERET`, `P6`/`P8`/`P12`, `PERMS_W`, … —
PC-next candidate chains where disjoint bit ranges of shared signals alias
into one cycle at signal granularity). The wavefront therefore falls back
to the layered full-block settle (bit-identical to legacy, R still 1.000).
Next lever: **word- or bit-granular read/write sets** so these alias cycles
dissolve and pruning enables on real RTL; until then the wavefront is the
correct and faster path only for designs without signal-level cycles.

### 2.4.7 Bit-granular sets + cycle-member iteration: pruning enables on Ibex

The follow-up replaced signal-level sets with **bit ranges** and turned the
Ibex cycle wall into an iterative mode:

* `layer::build` now extracts per-block read/write **bit ranges** (each op's
  operand mapping audited against its executor: window ops carry `lo`/`hi`,
  dynamic-index ops contribute no static range). Cycle detection — self
  loops, dependency edges, and the writer-alignment fixed point — all work
  on bit-range intersection, dissolving the word-alias false cycles. The
  runtime dirty bitmap is one bit per **plane word** (`block_reads` entries
  are plane word indices); word granularity trades precision for a single
  bit test per read entry.
* **Cycle members** (iterative Tarjan: SCC size > 1 plus read-write
  self-loops) keep a layer position — lowest layer strictly above every
  acyclic predecessor — and **always execute, re-running every wavefront
  round** until the plane stops changing: the delta-cycle semantics of the
  event-driven scheduler. Blocks with a runtime-index read op
  (`dynamic_read_bits`) also always run: their dynamic target plane value
  is fixed before settle, so one execution suffices, and their static read
  set excludes the dynamic op (this dissolved most of the 419-member SCC).
  The wavefront repeats (`round <= max_settle`, convergence when a round's
  end dirty set equals its start); acyclic blocks re-run whenever the cycle
  members' stores dirty their inputs.
* Ibex measurement (release, 2000 cycles, `XEZIM_SETTLE_STATS`): **prune on,
  active 187.7 / 1346 blocks per cycle (13.9%), 2.002 rounds/cycle,
  status=0** — a 7.2× execution-volume cut. Cycle diagnostics name the real
  loops: 9 self-loops (decoder interlocks like `opcode_alu`, the ALU barrel
  shifter's `shift_result`/`shift_fill` priority chain, multdiv
  `div_counter_d`, CSR counters' `counter_load`/`we`) and 318 SCC members
  (controller FSM priority-arbitration chains). Steady state vs reset
  differs as expected (first ~20 cycles run 33.8% while the reset domain
  initializes).

Suite: 108/108 with bit-granular pruning on. Remaining lever for the GPU
side: kernel (WGSL) adoption of the wavefront tables (the kernels still run
the layered full-block settle), plus layer-loop scan cost tuning.

### 2.4.8 WGSL kernels adopt the wavefront tables

Both kernels now implement the same wavefront settle as refcpu:

* **Writes route through centralized setters.** Memory kernel: `sset`/
  `sxset` gained a value compare and call `mark_dirty(plane_word)` (one bit
  per plane word in a per-lane dirty bitmap pair `dirty | dirty_next`,
  binding 25). Private kernel: a new `sset` wraps `S[i]` and every direct
  `S[...] =` write site was converted to it; `sxset` compares the mask
  plane. `mark_dirty` no-ops when `n_prune == 0`.
* **Packed tables.** The six read-only pruning tables ride in one storage
  buffer (binding 24) with segment offsets in Params — the WebGPU
  per-stage buffer-binding limit (29 on this adapter) had no room for one
  binding per table (7 new bindings vs 31 total). The dirty bitmap is
  binding 25. Params gained `n_prune`, `max_comb_layer`, `dirty_words`,
  `dirty_stride`, and six table offsets.
* **Selective settle.** The wavefront runs in `wf_pass(llo, lhi, dbase,
  first, always)` (extracted from `main` — Metal rejects compute functions
  whose stack exceeds 32 KB and the Private kernel's private arrays were at
  the brim; its layered-fallback snapshot arrays also moved to a storage
  binding 26, which recovered 8 KB of stack).
* **Net-change fixed point.** Convergence is judged on whole-plane deltas
  via a shadow copy (settle_shadow / settle_snap), not on mark_dirty
  events: a clear-then-rewrite block (mhpmevent pattern) fires mark_dirty
  twice per execution but leaves the net plane unchanged — an event-based
  convergence check never terminates on such blocks in the cycle layer.
  Cycle members (the dedicated top layer) iterate in place until a pass is
  net-zero; outer rounds repeat until a whole round is net-zero.
  `n_prune` is forced off for four-state programs and XEZIM_NO_PRUNE /
  XEZIM_NO_TOPO.

Measured (release, Ibex hello, 20000 cycles, Memory placement):

| | before wavefront | after wavefront | speedup |
|---|---|---|---|
| GPU single lane | 15.60 ms/cycle | **9.23 ms/cycle** | **1.69×** |
| refcpu | 2.30 ms/cycle | **0.61 ms/cycle** | **3.8×** |

GPU correctness: three runs all `status=0` at `stop_cycle=20000`; refcpu
`status=0`; 64-lane probe `status lane0=0`. The GPU gain is far below the
7.2× active-volume cut because convergence snapshots copy and compare the
whole signal plane (sig_stride 8057) several times per cycle per lane —
next optimization: dirty-word-level net-change tracking instead of full
plane snapshots. Suite 108/108 (all Private/Memory differential tests run
the wavefront path).

### 2.4.9 Dirty-word net-change snapshots

Whole-plane snapshots are replaced by per-word lazy snapshots:

* `sset` records the *pre-pass* value of a plane word the first time the word
  actually changes in the current pass (`snap_touch`: saves the old value to
  settle_shadow / settle_snap and sets a bit in a third per-lane bitmap
  region `snap_touched`, `dirty_stride = 3 * dirty_words`).
* `snap_net()` scans only the touched bitmap (251 words for sig_stride 8030,
  and within it only the words actually touched) and compares each touched
  word with its saved pre-pass value; it clears the bitmap as it goes.
  Semantics are identical to the whole-plane compare: a clear-then-rewrite
  block touches the word but ends on the saved value, so net = 0.
* The touched bitmap is cleared on entry to the prune block so pre-settle
  writes (NBA commit, clocked blocks, pokes) cannot leak into the first
  pass's baseline.
* `git` history / suite: 108/108.

Short-run measurement (`XEZIM_BENCH_CYCLES=200`, Memory placement, release):

| | plane snapshot | dirty-word snapshot | speedup |
|---|---|---|---|
| GPU single lane (warm runs) | 9.51 ms/cycle | **5.81 ms/cycle** | **1.63×** |
| GPU 8 lanes × 200 cycles | 2.19 s | 1.25 s | 1.75× |
| GPU 64 lanes × 200 cycles | 3.12 s | 1.53 s | 2.04× |

All runs `status=0` at `stop_cycle=200`. Remaining GPU cost is now dominated
by the per-layer dirty-bitmap merges in `wf_pass` (dirty_words words per
layer per round, 19 layers) and block execution itself.

Full-run confirmation (`20000` cycles, Memory placement, release, same command
as the §2.4.8 baseline):

| | plane snapshot | dirty-word snapshot | speedup |
|---|---|---|---|
| GPU single lane (3 runs, 20000 cycles) | 9.23 ms/cycle | **5.60 ms/cycle** (112.0 s) | **1.65×** |
| refcpu | 0.61 ms/cycle | 0.61 ms/cycle (12.11 s) | 1.00× |
| GPU 8 lanes × 1000 cycles | — | 6.000 s (6.00 ms/lane-cycle) | — |
| GPU 64 lanes × 1000 cycles | — | 7.236 s (7.24 ms/lane-cycle) | — |

All three GPU runs and refcpu `status=0` at `stop_cycle=20000`; 8/64-lane probes
`status lane0=0`; prune tables `layer_blocks=1346`, `max_layer=19`,
`reads=2245`, `cycle_members=76`, `dynamic_reads=12`. Note: the bench's optional
third CLI argument is `cpu_time_ns`; with `0` the CPU arm runs 0 ns, so the
printed `final-state agreement` line is not a CPU-vs-GPU check in this run
(GPU-vs-refcpu status/stop-cycle agreement is asserted).

### 2.4.10 4096-lane batch ceiling probe

`DEFAULT_MAX_LANES` is 4096, but Ibex hello's per-lane `mem_stride = 262144`
words (1 MiB) makes a 4096-lane batch hit three separate ceilings:

1. Host budget: `HOST_BATCH_WORDS = 256 << 20` words (1 GiB); 4096 lanes need
   `1,108,532,357` words (~4.13 GiB). An opt-in `XEZIM_HOST_BATCH_WORDS`
   override was added to `driver.rs` (default unchanged) for probing.
2. Adapter storage buffer: `packed RAM: need 1073741824 words, adapter allows
   1073741823` — 4096 lanes need exactly 4 GiB, exceeding the 4 GiB − 4 B
   Metal/wgpu limit by **one word**.
3. Readback buffer (merges all per-lane signal + RAM planes): 4095 lanes reach
   `4,425,515,640` bytes > `4,294,967,295` bytes, so the practical ceiling is
   ~3974 lanes on this 16 GB M2 Pro.

`ibex_bench` gained `XEZIM_TP_ONLY`, `XEZIM_TP_LANES`, `XEZIM_TP_CYCLES` for
independent throughput probes. Steady-state (1000 cycles, Memory placement):

| lanes | wall | M lane-cycles/s | status lane0 |
|---|---|---|---|
| 64 | 7.236 s | 0.01 | 0 |
| 512 | 7.882 s | 0.06 | 0 |
| 2048 | 10.638 s | 0.19 | 0 |
| 3900 | 15.154 s | 0.26 | 0 |

Relative to 64 lanes, 3900 lanes (60.9×) deliver 29× throughput (~48% scaling
efficiency). True 4096 lanes would require shaving at least one word per lane
off `mem_stride` and splitting the readback buffer so sigs and RAM are copied
back separately; on this host 3900 lanes already approaches the memory limit.

### 2.4.11 Sparse dirty-word event dispatch + compressed active-block lists

The wavefront scheduler no longer scans every layer's full block list or
merges the full dirty bitmap per layer:

* `layer.rs` builds a reverse CSR (`word_readers_offs` / `word_readers`,
  plane word -> reader comb blocks in `(layer, block)` order) plus
  `block_layer`; both are packed into `prune_buf` (binding 24) and mixed into
  `program_hash`.
* `mark_dirty` appends the changed plane-word index to a per-lane sparse
  list (`dirty_len <= sig_stride`), deduplicated by the existing dirty bitmap.
* Each wavefront round seeds cycle-0 and dynamic-read blocks, then drains
  newly appended dirty words once per layer via `wf_drain_events`, enqueuing
  reader blocks (deduplicated by `active_seen`) into per-layer compressed
  active-block lists (`layer_active_len` + `layer_active_blocks`).
  `wf_run_layer` executes only that compact list. The dirty bitmap + sparse
  list persist across outer rounds so cycle-layer writes can wake lower-layer
  blocks on the next round.
* `dirty_stride` grows to `3*dirty_words + sig_stride + 1 + active_seen_words
  + max_comb_layer + n_comb` u32 words per lane (~9.6 KB/lane on Ibex).
  No new storage binding was needed (still within the 29-buffer limit).

Measured (release, Ibex hello, Memory placement, 20000 cycles):

| | dirty-word snapshot | sparse dispatch | speedup |
|---|---|---|---|
| GPU single lane (3 runs) | 5.60 ms/cycle | **4.78 ms/cycle** (95.62 s) | **1.17×** |
| GPU 8 lanes × 1000 cycles | 6.000 s | 4.952 s | 1.21× |
| GPU 64 lanes × 1000 cycles | 7.236 s | 5.486 s | 1.32× |
| refcpu | 0.61 ms/cycle | 0.61 ms/cycle (12.17 s) | 1.00× |

All three GPU runs and refcpu `status=0` at `stop_cycle=20000`; 108/108
differential suite (both placements) passes. The gain is smaller than the
initial scheduling-overhead estimate: after removing full-bitmap merges and
per-block read-set scans, the dominant cost is block execution itself
(~2422 executed instructions/cycle plus per-word `snap_touch`/`mark_dirty`).
Cumulative gain since wavefront enablement: 15.60 -> 4.78 ms/cycle (3.26×).

### 2.4.12 Design-specialized private arrays and targeted per-cycle clear

Dynamic opcode profiling over 200 Ibex cycles (641,588 executed instructions,
3208/cycle) showed `Const` 21.3%, `LoadSig` 8.5%, `Store` 8.2%, `BrFalse` 6.4%,
`Range` 6.3%, `Jmp` 3.8%, `ElemStore` 3.5%. Two follow-up changes were tested:

* Instruction records padded from 6 to 8 `u32` (`INSN_WORDS = 8`) so both
  kernels fetch them as two aligned `vec4<u32>` loads, and `snap_touch` +
  `mark_dirty` merged into `note_write` on every value-changing plane write.
  20000-cycle result: 4.767 ms/cycle vs 4.78 ms/cycle (within noise) —
  fetch coalescing and snapshot bitmap updates were not the bottleneck.
* The Memory kernel's thread-private array lengths are now **specialized from
  the design** (`@XEZIM_OLDW_WORDS@` = `program.reg_words`,
  `@XEZIM_PRIVATE_REGS@` = `program.num_regs` when it fits a 20 KiB private
  stack budget), with the pipeline cache key including the specialization.
  Designs exceeding the budget transparently stay on the lane storage bank;
  no fixed register/signal upper bound rejects large designs. Measured on
  Metal, a dynamically indexed private register array is slower than the
  storage bank (5.37 ms/cycle at 200 cycles with an exact-sized 621-word
  array; 5.19 ms/cycle with a 4096-word array), so `P.private_regs` defaults
  to 0 and `XEZIM_PRIVATE_REGS=1` opts into the private path for experiments.
* Targeted per-cycle clear: the end-of-cycle loop previously zeroed the entire
  `dirty_stride` (~10,192 words/lane on Ibex); the sparse dirty-word list and
  per-layer active block lists are bounded by their length counters, so only
  the two bitmaps and the bitmaps/length counters used for event dispatch are
  cleared (~565 words, 18× fewer writes).

Measured (release, Ibex hello, Memory placement, 20000 cycles):

| | previous (sparse dispatch) | this version | speedup |
|---|---|---|---|
| GPU single lane (3 runs) | 4.78 ms/cycle | **4.474 ms/cycle** (89.48 s) | **1.065×** |
| GPU 8 lanes × 1000 cycles | 4.952 s | 4.642 s | 1.067× |
| GPU 64 lanes × 1000 cycles | 5.486 s | 5.197 s | 1.056× |
| refcpu | 0.61 ms/cycle | 0.61 ms/cycle (12.18 s) | 1.00× |

All three GPU runs and refcpu `status=0` at `stop_cycle=20000`; 108/108
differential suite (both placements) and 6/6 layer tests pass. Cumulative gain
since wavefront enablement: 15.60 -> 4.47 ms/cycle (3.49×).

### 2.4.13 Compile-time peephole fusion and four-state shader specialization

Two compile-time changes applied together (ABI_VERSION 18 -> 19):

* `src/compiler/gpu/peephole.rs` runs on each lowered block before device
  packing. It fuses the highest-frequency adjacent pairs into single records
  (`Const2`, `ConstLoadSig`, `ConstStore`, `SigStore`, `LoadSigBrNz`), folds a
  constant feeding `BrFalse`/`BrNz` into an unconditional jump or dead branch,
  and drops the trailing `Halt` (the fetch loop already returns `ST_OK` at
  `pc >= block.len`). Every PC-bearing field and `jump_words` entry is remapped
  through a PC map, so a jump to the second instruction of a fused pair lands
  after it; a pair is never fused when its second instruction is a branch
  target. The X-free driver collector in `gpu_extract.rs` was updated for the
  two fused store destinations (`f[2]`), and `layer.rs` classifies the new
  opcodes' signal read/write ranges. Ibex instruction count drops 17507 ->
  15116 (-13.7%) with `rejected=0`.
* `four()` in both WGSL kernels is specialized from `@XEZIM_FOUR_STATE@` at
  pipeline creation and included in the pipeline cache key. On two-state
  designs the constant `0u` lets the Metal backend eliminate every X/Z branch
  and plane access along the hot path without changing the bind-group layout.

Measured (release, Ibex hello, Memory placement, 20000 cycles):

| | previous (§2.4.12) | this version | speedup |
|---|---|---|---|
| GPU single lane (3 runs) | 4.474 ms/cycle | **3.926 ms/cycle** (79.460 / 78.034 / 78.056 s) | **1.14×** |
| GPU 8 lanes × 1000 cycles | 4.642 s | 4.056 s | 1.14× |
| GPU 64 lanes × 1000 cycles | 5.197 s | 4.524 s | 1.15× |
| refcpu | 0.609 ms/cycle (12.18 s) | 0.552 ms/cycle (11.040 s) | 1.10× |

All three GPU runs and refcpu `status=0` at `stop_cycle=20000`; 108/108
differential suite, 286/286 lib unit tests (including 4 new peephole tests and
both specialized WGSL validation forms) pass. Since refcpu is unaffected by
the shader specialization, its 1.10× gain isolates the peephole contribution;
the remaining ~1.04× is the two-state shader specialization. Cumulative gain
since wavefront enablement: 15.60 -> 3.93 ms/cycle (3.97×).

### 2.4.14 CPU-backend-inspired IR passes (ABI 19 -> 20)

Borrowing three techniques from the CPU backend — the two-state Cranelift
JIT's straight-line `known` value map (`ts_jit.rs`), the bytecode peephole's
liveness-driven fusion, and its width/2-state proof discipline — this round
extends the GPU peephole with three more compile-time passes (ABI 19 -> 20):

* **Value tracking** (the JIT's `known` map): within each straight-line
  region (cleared at every jump-target entry), track which register holds
  each signal word and which register holds a `Range` slice of another.
  A redundant `LoadSig` becomes a register rename (single use), a register
  copy, or a deletion; `LoadSig` feeding exactly one `Range`/`Bit` becomes a
  direct `SigRange`/`SigBit` signal read; chained `Range` extractions merge
  into one. This removes dependent signal-plane reads from execute chains.
* **Concat chains**: runs of `Concat2` fuse into `Concat3` records
  (`f=[d, s1, w1, s2, w2, s3, w3]`), roughly halving the fetch/dispatch cost
  of wide bit concatenation (Ibex chains up to 31 links).
* **`LoadSig2`** fuses two adjacent loads into one record.

To carry `Concat3` operands the record widened from five to seven operand
words (`op + f[0..7]`, exactly two aligned `vec4<u32>` fetches — the previous
layout wasted three pad words). `insn_stats`, a new static-analysis example,
quantified the opportunities on the Ibex IR first: Concat2→Concat2 7.5% of
adjacent pairs, 10% of `LoadSig`s redundant, `Range` chains ~5%.

**Latent bug found and fixed**: `pc_field` had no entry for
`Op::LoadSigBrNz`, so the fused pair's block-local target was never PC-
remapped. The bug was latent since ABI 19 (benign whenever no earlier fusion
shrank positions before a `LoadSigBrNz` target); the new `LoadSig2` fusion
at an earlier position exposed it as a wrong branch in the `minirisc`
differential test. Both executors agreed on the mis-mapped stream, which is
what pinned the bug to the shared encoding rather than to one kernel.
`pc_field` now covers `LoadSigBrNz` and the suite gained a fused-vs-unfused
final-state agreement test.

**Results** (release, 20000 cycles, Memory placement, same command as
§2.4.13): Ibex instructions 15116 -> **14454** (-4.4%). GPU single lane
79.785 / 79.749 / 79.752 s = **3.988 ms/cycle**; 8 lanes × 1000 cycles
4.145 s; 64 lanes × 1000 cycles 4.665 s; refcpu 0.561 ms/cycle (11.213 s).
All runs `status=0` at `stop_cycle=20000`. The GPU delta vs §2.4.13
(3.926 -> 3.988) is measurement noise: a same-binary, same-load A/B over
5000 cycles toggling each pass (all-on / no-value / no-concat / no-LoadSig2)
keeps every variant within 0.8% (3.995 / 3.989 / 4.003 / 4.019 ms/cycle),
with all-on fastest, while refcpu gains 2-3% from the shorter stream
(581 vs 594-599 µs/cycle). The passes are kept for the instruction-count and
refcpu/chain-depth wins; 109/109 differential (including the new LoadSig2
agreement test) and 295/295 lib unit tests pass.

### 2.4.15 Sparse paged packed RAM: mem_stride 262144 -> 16384 words/lane (ABI 20 -> 21)

Ibex's packed RAM is one genuine segment of 262144 x 32-bit words (1 MiB of
SRAM), so the logical stride itself cannot shrink. What can shrink is the
*backing* footprint: each lane only dirties a handful of 4 KiB pages.

**Design (page-table virtualization, semantics-safe and deterministic):**

* Page = 1024 words (`RAM_PAGE_SHIFT = 10`); per-lane quota
  `RAM_QUOTA_PAGES = 16` pool pages, capped at the logical page count so
  small-RAM designs never page. `Program::mem_stride` (logical dense stride)
  is unchanged.
* `rams` buffer layout: `[0 .. mem_stride)` is the shared read-only init
  image (uploaded once, 1 MiB); then per-lane pools of `quota * 1024` words
  (64 KiB/lane, 16x smaller than the old 1 MiB/lane). Only the init image is
  uploaded; wgpu zero-initialises the rest.
* Binding 27 (Memory placement only, the 28th of 29) is the page table:
  per lane `ram_pages` slot entries (0xFFFFFFFF = untouched) followed by the
  allocated-page count.
* Untouched pages read straight from the shared init image. The first write
  to a page allocates a pool slot via the lane's own counter (single thread
  per lane, no atomics), copies that page's init slice into the slot
  (copy-on-write; the four-state mask plane allocates in lockstep over the
  same table), and writes proceed in the slot. Exceeding the quota sets a
  sticky flag that surfaces as `ST_RAM_OVERFLOW = 6` at the same
  instruction boundary the NBA-overflow check uses; `refcpu` mirrors the
  page accounting byte-for-byte (dense host image retained, same status).
* Readback returns the sparse structures (`BatchResult::ram_init`,
  `ram_tables`, `ram_pool` + optional `_xz` mirrors); `lane_mem(lane)`
  materializes a dense logical image on demand, so `BatchResult` no longer
  allocates 4 GiB of dense host RAM at 4096 lanes.

**Measured (release, Ibex hello, 1000-cycle throughput probes, Memory):**

| lanes | before (dense) | after (sparse) | gain |
|---|---|---|---|
| 64 | 4.671 s | 4.640 s | 0.7% |
| 512 | 5.177 s | 4.922 s | 5.2% |
| 2048 | 6.743 s (0.30 M lane-cyc/s) | 5.719 s (0.36 M) | 17.9% |
| 3900 | 10.411 s (0.37 M) | **7.445 s (0.52 M)** | **39.8%** |
| 4096 | infeasible (4 GiB buffer + readback cap) | **7.939 s (0.52 M)** | newly unlocked |

Upload at 3900 lanes drops 0.907 -> 0.103 s (init 1 MiB + 4 MiB table vs
3.9 GiB dense image); the merged readback stage and host image shrink by the
same ~16x. Default `HOST_BATCH_WORDS` (1 GiB) now covers 4096 lanes without
`XEZIM_HOST_BATCH_WORDS`, and 4096 is bounded only by `DEFAULT_MAX_LANES`.
The 4096-lane run adds no throughput over 3900 (0.52 M both): waves are
already saturating the 16-core GPU.

Single-lane latency is unchanged: 20000 cycles 3.980 / 3.979 ms/cycle
(previous 3.988, within noise), refcpu 0.563 ms/cycle, every run `status=0`
at `stop_cycle=20000` (Ibex dirties well under the 16-page quota). Tests:
112/112 differential (new: sparse cross-page/init-copy/lane-isolation,
17-page quota overflow fault matching refcpu, within-quota success) and
295/295 lib unit tests pass. ABI 20 -> 21.

### 2.4.16 Lane-fastest transposed storage layout (coalesced warp access)

One thread still owns one lane, but every per-lane array was stored
lane-major (`lane * stride + word`): the 32 threads of a warp hit addresses
~9 KiB apart, so each warp-wide storage instruction issued up to 32 separate
128-byte transactions. With ~2000 executed instructions per lane-cycle the
demand exceeded memory bandwidth long before lanes saturated, which is why
the 1000-cycle throughput curve was flat between 3900 and 4096 lanes
(0.52 M lane-cycles/s both).

Both kernels now index every per-lane array word-major, lane-fastest through
a single helper `lidx(i) = i * n_lanes + lane`: `sigs`, `sigs_xz`, `regs`,
`regs_xz`, `wregs`, `wregs_xz`, `nba`, `nba_xz`, `lane_info`, `failures`,
`edge_state`, `prune_dirty`, the settle snapshot planes, `ram_tables`, and
the sparse packed-RAM pool (the shared init image stays lane-independent).
The driver fills upload images transposed (lane-independent mask/edge/page-
table init reduces to row replication) and un-transposes readback into the
existing lane-major `BatchResult` API, so host-facing layouts are unchanged.
A new `XEZIM_MAX_LANES` env override raises the default 4096-lane cap for
probing only.

**Measured (release, Ibex hello, 1000-cycle throughput probes, Memory):**

| lanes | before (§2.4.15) | after | gain |
|---|---|---|---|
| 8 | 4.111 s (latency floor) | 4.111 s | — |
| 64 | 4.640 s | 4.332 s | 7.1% |
| 512 | 4.922 s | 4.643 s | 6.0% |
| 2048 | 5.719 s (0.36 M) | 5.105 s (0.40 M) | 12.0% |
| 3900 | 7.445 s (0.52 M) | 5.745 s (0.68 M) | 29.6% |
| 4096 | 7.939 s (0.52 M) | 5.880 s (0.70 M) | 35.0% |
| 6144 (override) | — | 6.304 s (0.97 M) | — |
| 8192 (override) | — | 8.056 s (1.02 M) | — |

The 4096-lane ceiling moved from 0.52 to 0.70 M lane-cycles/s (+35%) and
keeps scaling to ~1.02 M at 8192 lanes (2x the old hard ceiling); the
single-lane floor is unchanged (3.98 ms/cycle, layout identical for one
lane), and per-lane upload unchanged. Single-lane 20000-cycle runs:
status=0, stop_cycle=20000, 4.064/3.981/3.981 ms/cycle; refcpu 0.560
ms/cycle. Tests: 112/112 differential and 295/295 lib unit tests pass.

Remaining gap: single-instance latency (~4 ms/cycle) is a serial dependent-
load chain in one thread; breaking it needs workgroup-cooperative block
execution (parallel blocks within a layer + barriers), a kernel rewrite.

### 2.4.17 16384-lane batches: raised defaults, trimmed readback, tiled transposes

The transposed layout made 16384 lanes runnable; this section turns it into
default-supported, cheaper, and non-silent on failure.

**Defaults.** `DEFAULT_MAX_LANES` 4096 -> 16384 and `HOST_BATCH_WORDS`
256M -> 512M words (2 GiB). A 16384-lane Ibex hello batch needs 404M host
words (1.6 GiB; `sig_stride 8030` + RAM pool/tables 16641 + failures per
lane) and ~6.1 GiB of device buffers (per lane: NBA 119 KiB, wide bank
79.5 KiB, RAM pool 64 KiB, prune/dirty 41 KiB, signals 32 KiB, settle
shadow 32 KiB). `XEZIM_MAX_LANES` / `XEZIM_HOST_BATCH_WORDS` still override.
On 16 GiB hosts 8192 lanes remains the comfortable operating point.

**Host path.**
* Readback un-transpose is now a 32x32 tiled transpose (both source rows and
  destination rows stay cache-resident) instead of a column-scatter loop.
* Sparse RAM page-pool readback is trimmed: the driver first maps the small
  page table (phase A), takes the maximum allocated-page count over lanes,
  and copies only that pool prefix (`used_pool_stride`) in phase B. Slots
  are allocated sequentially from 0 and untouched slots are zero on both
  sides, so trimming is lossless. `BatchResult::ram_pool_stride` now reports
  the stored (trimmed) stride; `lane_mem` still materializes dense images.
  On the Ibex probe no RAM pages are written (`used_ram_pages=0`), so the
  entire 1 GiB pool copy disappears.
* Initial signal image fill is blocked in 32-lane groups and the width-mask
  sweep is hoisted to contiguous lane rows (full masks skipped).

**Failure handling.** Upload/dispatch/readback are wrapped in wgpu error
scopes (OutOfMemory, Validation, Internal) and the batch fails with
`GpuError::Device` if any error was captured. A lane that reports OK with
zero cycles (status OK where a positive-cycle run must have advanced) is
rejected as a dropped-work error, so an intermittent device no-op can never
return stale zero-filled state as a successful result.

**Measured (release, Ibex hello, 1000-cycle probes, Memory, defaults only):**

| lanes | §2.4.16 | now | gain |
|---|---|---|---|
| 4096 | 5.880 s (0.70 M) | 5.093 s (0.80 M) | +14% |
| 8192 | 8.056 s (1.02 M) | 6.6-7.2 s (1.14-1.24 M) | +12-21% |
| 12288 | 10.374 s (0.99 M)* | 10.204 s (1.20 M) | +21% |
| 16384 | 18.798 s (0.87 M)* | **15.896 s (1.03 M)** | +18% |

*Earlier 12288/16384 numbers needed `XEZIM_MAX_LANES`/`XEZIM_HOST_BATCH_WORDS`
overrides; now they run on defaults. All lanes report `status=0`
(`bad_lanes=0`, 16384 statuses checked). 16384 steady-state slope (200 vs
1000 cycles): (15.9-4.3)/800 = 14.5 ms/cycle -> **1.13 M lane-cycles/s**;
the remaining ~1.9 s per batch is fixed host cost (upload 0.58 s + readback
copy/untranspose ~1.3 s).

Single-lane 20000-cycle regression check: 3.982/3.980/3.981 ms/cycle,
status=0 stop_cycle=20000, refcpu 0.563 ms/cycle; 8/64-lane probes
4.104/4.313 s. Tests: 113/113 differential (new 8192-lane per-lane
independence test across both placements) and 295/295 lib unit tests pass.

### 2.4.18 Scaling audit: why 16384 lanes is not 2x 8192, and remaining architectural limits

**Measured steady-state GPU throughput** (readback-time slope between 100 and 400
cycles, which cancels the fixed host upload/readback cost):

| lanes | steady M lane-cycles/s | notes |
|---|---|---|
| 2048 | 0.45 | latency-limited |
| 4096 | 0.85 | |
| 8192 | 1.26 | |
| 12288 | 1.31 | plateau |
| 16384 | 1.04 | 21% below plateau |

A 1200-cycle sustained run reproduces the same shape: 8192 reaches ~1.5 M
(short-run variance 1.26-1.55 M), while 16384 stays at ~1.15 M. The device
saturates between 8192 and 12288 lanes, so doubling lanes cannot double
throughput: each lane is one serial scalar thread with dependent storage
loads, and the 16-core GPU already hides the memory latency at ~8K threads
(16 warps/core). The 16384 shortfall is a per-lane efficiency loss, not a
lane-count limit.

**Layout experiment (reverted).** A warp-blocked layout (`((lane>>s)*words+i)<<s | (lane&mask)`,
each 32-lane warp owning a contiguous plane image) was implemented and
measured both with a runtime shift (12-35% slower at 4096-16384) and with the
shift baked into the shader at pipeline creation like `four_state` (still
5-17% slower than the plane-global lane-fastest layout: 8192 1.06 vs 1.26 M,
16384 1.03 vs 1.04 M). The extra address arithmetic costs more than any
per-warp locality gain, and cross-warp co-access of the same word index in
the plane-global layout is a contiguous 64 KiB stream. Reverted; the layout
is not the limiter.

**Benchmark validity.** The throughput probe seeded only lane 0 with the real
Ibex init. Added `XEZIM_TP_FULL_INIT=1` to clone the init image into every
lane; measured throughput is within 3% of the lane-0-only probe (4096 0.70 vs
0.71, 8192 1.05 vs 1.03, 16384 0.88 vs 0.88 M), so the probe reflects real
per-lane work.

**Remaining architectural issues (audited):**

1. **Per-lane footprint 371 KiB** drives the 16384 device image to ~6.1 GiB
   (3.0 GiB at 8192) on a 16 GiB unified-memory host. Breakdown: NBA queue
   119 KiB (459 entries x 65 words), wide register bank 79.5 KiB
   (`num_regs 621 x reg_words 32`), RAM pool 64 KiB (16 pages), prune/dirty
   41 KiB, signals 32 KiB, settle shadow 32 KiB. Ibex's `reg_words=32` comes
   from two real 1024-bit signals (signal width histogram peaks at 1/12/32/64
   bits with max 1024), and both the wide bank and NBA stride are sized for
   the global max width. Memory pressure/working-set cost is the main
   suspected cause of the 16384 efficiency drop; compacting the wide bank
   and NBA to per-width storage (or sizing the RAM quota per design) would
   cut ~2.5-3 GiB at 16384, likely restoring the plateau.
2. **Throughput ceiling is instruction/issue-bound**: ~1.3 M lane-cycles/s on
   16 cores. Raising it requires fewer executed instructions or storage ops
   per lane-cycle (peephole already cut 13.7%), or wider-SIMD packing with
   block-level compilation, not more lanes.
3. **Fixed host cost ~1.9 s per batch at 16384** (upload 0.58 s + readback
   copy/untranspose ~1.3 s). It is 12% of a 1000-cycle probe but <1% of a
   realistic 20000-cycle run; pipelining readback with the next batch would
   hide it for short batches.
4. **Single-instance latency ~4 ms/cycle** is unchanged by batch scaling: a
   single thread's serial dependent-load chain; workgroup-cooperative block
   execution remains the only large lever there.


## 3. Correctness evidence

Current event-scheduler, fused-gate and wide-scalar verification: debug build on
the Mac mini, serial Cargo invocations, one GPU suite per run:

```text
cargo test --no-default-features --features gpu --lib gpu::lower -- --nocapture
                                                                           # 9 passed / 0 failed
cargo test --no-default-features --features gpu --test gpu_backend        # 106 passed / 0 failed
cargo test --no-default-features --features gpu --lib                     # 277 passed / 0 failed
cargo test --lib                                                          # 265 passed / 0 failed
cargo clippy --no-default-features --features gpu --tests                  # exit 0; warnings only
```

The 106-test `gpu_backend` run includes the event-scheduler Private/Memory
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
WGSL compilation and execution were exercised by the passing GPU integration
suite; temporary local parser and admission probes are not retained in the
repository.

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
   values. Constant-if folding and display-only diagnostic skipping then moved
   the probe to 1356 admitted / 39 rejected (11706 instructions, 287
   registers/lane, 442 NBA slots/lane); the remaining two AST-fallback
   blocks are host-side tracer/simulator-control I/O and control tasks. The
   subsequent closure slice (2.4.2) then reaches 1392 admitted / 0 rejected
   (17476 instructions, 621 registers/lane, 463 NBA slots/lane).
   Two compressed-decoder outputs remain X because their producers are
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

### 2.4.19 Four-state pruning, cycle-layer gating, and the frozen-benchmark finding

Optimizations landed in this round (kernel + driver + layer):

- **Wavefront pruning enabled for four-state programs.** The wavefront
  scheduler was previously forced off whenever `Program::four_state` was set.
  Net-change snapshots (`settle_shadow`) now cover both the value plane and
  the X/Z mask plane (second shadow plane at `sig_stride` in Memory; existing
  `snap_x` half in Private), and `sset`/`sxset` both snapshot pre-pass values
  through one `snap_touch`. Ibex's four-state legacy path (~17.5 ms/cycle
  single lane) dropped to ~5 ms/cycle.
- **Event-driven cycle layer.** Cycle-layer members (SCC/self-loop comb
  blocks) now enter the same active-block lists as acyclic layers instead of
  running unconditionally every pass; the inner fixed-point loop iterates only
  the active list while `snap_net` reports a net change.
- **Memory register/path cleanups.** `run_block` prefetches the next sequential
  instruction before the opcode switch; the cycle-end dirty clear covers only
  the dirty bitmap; `store_sig`/`store_sig_xz`/`wput_s` no longer load the old
  word twice, and value+X/Z stores share one `sset_pair_old` dirty touch.
  Signal operands are pre-resolved by the driver into packed
  `tag|offset|words<<21` references (fallback to `sig_meta` for raw ids and
  element descriptors), removing the dependent metadata load from signal ops.
- **Per-thread stack shrink.** The Memory kernel previously declared
  `R: array<u32, num_regs>` (621 words on Ibex) and `oldw/oldx` scratch arrays
  even when the private-register path was disabled. `R` is now specialized to
  one word when disabled and the wide-shift helpers shift in place.
- **Layer dynamic-read refinement.** `SigRangeDyn` and signal-backed
  `ElemLoad/WElemLoad/NbaFromElem/WNbaFromElem` blocks add their descriptor
  signal range to the static read set instead of always running; packed-RAM
  targets stay always-active. Ibex `dynamic_reads` 13 -> 2.

Measured on the previously used bench workload (before the clock fix below),
release Ibex hello, Memory placement, 300-cycle probes:

| step | 4096 lanes | 8192 lanes | 16384 lanes |
|---|---|---|---|
| session start (4-state prune disabled) | 0.14 M | 0.21 M | 0.15 M |
| + 4-state wavefront pruning | 0.50 M | 0.70 M | 0.50 M |
| + cycle-layer event gating | 0.78 M | 1.12 M | 0.76 M |
| + stack shrink / path cleanups | 0.87 M | **1.27 M** | **0.89 M** |

**Critical finding: the GPU Ibex bench was frozen at time zero.** Ibex's
`always_ff @(posedge clk or negedge rst_ni)` blocks made the program
`event_mode`, but the device kernel only fires blocks on a measured clock edge
and the testbench clock/reset come from non-synthesizable `initial` processes
(`#1` clock loop, `#8` reset release) that GPU extraction does not execute.
The device and refcpu therefore stayed in reset: at 300 GPU cycles the state
matched CPU at 0 ns (139 word diffs) and differed from CPU at 600 ns (599
diffs), and clocked blocks ran ~0.1 times/cycle.

Fixes: (1) `gpu_design` detects designs whose clocked blocks are all driven by
externally driven, combinationally derived clocks (no clock written by a
clocked block) and clears their edge/reset event words so one device cycle
models one clock period; `Program::event_mode` ignores `edge == 0` entries.
(2) `ibex_bench` injects a single scheduled `Command::Poke` that releases
`rst_sys_n` at `XEZIM_RST_CYCLE` (default 4), passed to both GPU and refcpu.

With the fix, Ibex genuinely executes: refcpu `clk_exec=669`, `ac_exec=5507`,
`cyc_exec=14559` dynamic instructions/cycle (~20.7k total, 1100 block runs);
single-lane GPU ~22 ms/cycle (refcpu ~4.7 ms/cycle), and 4096 lanes reach
~0.14 M lane-cycles/s over a 30-cycle run (still startup-dominated; reset
release at cycle 4). GPU and refcpu agree word-for-word (0 value/XZ diffs at
60 cycles), and the device stops following real state changes. Remaining
CPU mismatch at 60 cycles is 232 words rooted at `u_bus.rst_ni` staying 0
while the other reset ports release (hierarchical port alias gap to fix);
once that is closed, real Ibex throughput (`~0.1-0.2 M lane-cycles/s`) is
~10x below the 2 M target and would need a different optimization tier
(block code generation / cycle-layer false-SCC elimination).

Library unit tests: 295/295 pass.

### 2.4.20 False-SCC elimination, SCC-condensation layering, single-round settle

Real-load (Ibex hello) follow-up focused on false SCCs and multi-round
convergence:

- **Ordered must-write analysis (`layer.rs`).** Each comb block's signal
  reads/writes are analysed per instruction over the block's instruction CFG:
  a forward must-write dataflow tracks the bit ranges the block has written on
  every path from entry. A read covered by an earlier definite write (the
  "compute a temporary, then read it" pattern inside one always block) is
  internal and excluded from the block's read set. False self-loops vanished
  (decoder/ALU/controller temporaries); remaining cycles are three SCCs:
  one ALU self-loop (`shift_result_rev`, induced by a statically-true loop
  guard), the four-block multdiv `accum -> mac_res_* -> mac_res` loop, and an
  87-block controller/ID/EX/LSU/bus combinational loop. Cycle members:
  100 -> 92, cycle static insns 5904 -> 1900.
- **SCC-condensation layering.** Every SCC is one unit in the condensation
  DAG; longest-path layering places each cyclic component at its true
  topological layer instead of all at one top layer. Writer order for
  overlapping writes is encoded as dependency edges (smaller block id first)
  instead of layer alignment. `cycle_member_bits` still marks the members.
- **Single-round wavefront settle (kernels + refcpu).** Layers sweep in DAG
  order; a layer holding cyclic members iterates to a fixed point; the outer
  sweep repeats only if a late event wakes an already-passed layer. Ibex now
  converges in exactly 1 round on 300/300 cycles (was mean 3.62, max 5).
- **Delta cyclic iteration.** Each cyclic pass wakes only readers of words
  whose net value changed in that pass (snapshot delta), instead of rerunning
  the whole cumulative active list; the dirty list cursor is consumed after
  the layer so same-layer readers are not re-delivered as late wakeups.
  Cyclic block runs/cycle 115.5 -> 31.5 (layer 13: 99 -> 23).
- **Hot path and kernel cleanups.** `snap_touch` records settle snapshots only
  inside cyclic passes (`wf_snap`); removed instruction prefetch (lower
  register pressure / fewer instruction-fetch loads); specialized the kernels
  for prune/event-mode/reg-words/private-regs; replaced intentional OOB
  `select` reads with conditionals and compiled the kernels with wgpu
  `ShaderRuntimeChecks::unchecked()` (no naga-injected bounds checks, loop
  bounding or integer-division guards).
- **Correctness fixes found on the way.** `ConstStoreNba` in both kernels
  queued only the value NBA and not its X/Z mask twin (caused an X-plane
  divergence in `ram_1p.rvalid_o`); added the missing
  `push_nba_xz_narrow`. Clock-network detection now uses instruction-level
  writes and an explicit `Program::auto_clock` flag instead of clearing
  block edge/event fields, so single external clock networks run one clock
  period per device cycle while multi-clock/reset field encodings stay intact.

Measured on real Ibex hello (release, Memory placement, 4-state):

| metric | before this round | after |
|---|---|---|
| settle rounds/cycle (mean) | 3.62 | **1.00** |
| dynamic IR insns/cycle | 23 541 | **3 070-3 180** |
| active comb block runs/cycle | 1 172 | **180-186** |
| cyclic layer block runs/cycle | 634.7 | **31.5-38.9** |
| single-lane GPU | 22 ms/cycle | **4.52 ms/cycle** |
| throughput 4096 lanes | ~0.14 M lane-cycles/s | **0.45-0.50 M** |
| throughput 8192 lanes | ~0.14 M | **0.55-0.58 M** |
| throughput 16384 lanes | — | **0.53 M** |

GPU and refcpu agree with 0 value / 0 XZ word differences at 60 and 1000
cycles; 298/298 lib tests and 113/113 differential tests pass.

**Remaining gap to 2 M lane-cycles/s.** The real workload now executes
~3.1k IR insns/cycle; reaching 2 M requires ~6.2 G IR insns/s, about 3.6x
the measured ~1.7 G/s kernel rate. Effective residency is ~5-6 warps/core
(8192 lanes take ~2.9x single-lane time), and each single-lane cycle is
memory-latency bound across the per-lane storage planes. Closing the gap
needs a structural kernel change (occupancy-friendly state caching or
design-specialized generated kernels), not further scheduling tweaks.

### 2.4.21 P1+P2: hash-indexed NBA entries and summary-guided snap_net

Per-instruction cost work, stage 1 (P1 NBA queue, P2 sparse snapshot/clear):

- **P1 — NBA queue hash index.** The Memory kernel's `find_nba` linear scan
  over `nba_len` entries (stride `entry_words`) is replaced by a per-lane
  open-addressed hash table keyed by the signal's plane offset
  (`sig_off`), with an explicit per-entry home-slot word so `commit_nba`
  clears the index in O(1). Packed-RAM targets and duplicate appends stay
  out of the table (falling back to a scan), preserving first-match
  semantics. Every append path (`push_nba`, `push_nba_wide*`,
  `push_nba_sig`, ...) registers its slot.
- **P1 — program-width NBA entries.** Entry stride was fixed at
  `1 + 2*reg_words` (65 words for Ibex because of unrelated 1024-bit
  signals). The extractor now computes `Program::nba_words` as the maximum
  word count of any signal an NBA op can target (including element-backed
  signals and packed-RAM cells), and the stride becomes `1 + 2*nba_words`
  (11 words for Ibex, `nba_words = 5`). Hand-built test programs keep
  `nba_words = 0` and derive the old stride from `reg_words`, so existing
  fixtures are unchanged. NBA state per lane drops from ~240 KiB to
  ~46.7 KiB (entries + hash index + home slots; value and X/Z planes),
  cutting the 16384-lane device footprint by ~3.2 GiB.
- **P1 — dynamic range-store path.** `dyn_range_store_nba` now chooses the
  wide snapshot path on `sig_w(sig) > 1` instead of the program-wide
  `reg_words > 0`, so narrow signals in wide programs take the cheap
  single-word merge path.
- **P2 — sparse cyclic-layer snapshot net.** `snap_net` used to scan all
  `dirty_words` (257) touched-bitmap words on every cyclic-layer pass
  (~10.3 passes/cycle on Ibex). `snap_touch` now maintains a compact summary
  bitmask over the touched-bitmap words in the former `dirty_next` region
  (`d_touch_summary`), so `snap_net` visits only nonzero groups while
  preserving the original ascending plane-word order (and therefore the
  wake order). The cycle-end touched-bitmap clear is gone (each visited word
  is cleared by the scan), leaving only the dirty bitmap clear.

Measured on real Ibex hello (release, Memory placement, 4-state, 300 cycles):

| metric | before | after |
|---|---|---|
| NBA entry stride (words) | 65 | **11** |
| NBA state per lane (value+xz, incl. index) | ~240 KiB | **~46.7 KiB** |
| GPU 4096 lanes | 0.50 M lane-cycles/s | **0.55-0.57 M** |
| GPU 8192 lanes | 0.61 M | **0.70-0.73 M** |
| GPU 12288 lanes | 0.62 M (from 0.68 peak probe) | **0.68-0.69 M** |
| GPU 16384 lanes | 0.53-0.55 M | **0.55-0.56 M** |
| single-lane, 60 cycles | 4.52 ms/cycle | **4.28 ms/cycle** |

The gain is real but modest (~15-20% at 8192), below what removing the NBA
scan alone suggested: the scheduler and snapshot scans were not the dominant
share of per-instruction cost, which stays instruction-fetch, register-plane
traffic and single-lane latency. P3 (delayed second instruction word, guard
on backward branches) and P4 (packed value/XZ planes) remain the next
levers.

Correctness: GPU vs refcpu final state 0 value / 0 XZ word diffs at 60 and
1000 cycles; 298/298 lib tests and 113/113 differential tests pass (three
consecutive full runs).

### 2.4.22 P3/P5/P6/P7: Halt removal, branch guard, two fusions, layer-cyclic table, workgroup tuning

Remaining per-instruction-cost items, with A/B measurements:

- **P6 — trailing Halt removal actually kept.** `lower_block`'s peephole already
  dropped the trailing `Halt`, but `gpu_extract` re-appended one to every
  block (`run_block` exits on `p >= len` anyway). Removing that re-append
  dropped 1392 static instructions and 214 dynamic instructions per cycle
  (`Halt` was 7% of the dynamic stream); the two synthetic fast-direct-copy
  blocks lost their Halts too. Dynamic IR insns/cycle: 3179.7 -> 2896.6
  (-8.9%), program 14570 -> 12799 instructions.
- **P3 — guard on backward control flow only.** `run_block` no longer
  increments/compares the divergence guard on every instruction; the count is
  charged only when `np <= p`. Same divergence bound, one compare/branch per
  instruction removed from the hot path.
- **P5 — two new peephole fusions** (ABI 22 -> 23), plus a second pair pass so
  pairs exposed by the first pass also fuse:
  - `ConstStore d,v,sig,mask; Jmp t` -> `ConstStoreJmp`
    (`f=[d,v,sig,mask,t]`, `pc_field` remapped, blocking sig write);
  - `LoadSig d,sig; StoreNba dst,d,w,mask` -> `SigStoreNba`
    (`f=[d,sig,dst,mask]`, keeps the register definition, feeds the NBA).
  Admission X-free driven-set lists, layer read/write analysis and refcpu arms
  were updated for both opcodes.
- **Cross-lane constant reuse (RTL-shared)** — precomputed per-layer
  cyclic-member bitmap. `layer_is_cyclic(layer)` used to scan the layer's
  block list (and each block's cycle bit) on every lane and every cyclic
  pass; the driver now bakes a `t_layer_cyclic` bitmap into the shared
  prune-tables buffer once, and the kernels read one bit.
- **P7 — workgroup sizing (occupancy/quantization).** Clean per-process
  warm-up matrix on M2 Pro (300 cycles, M lanes):

  | lanes | wg=64 | wg=256 | wg=512 |
  |---|---|---|---|
  | 2048 | 0.33 M | 0.33 M | 0.31 M |
  | 4096 | 0.58 M | **0.59 M** | 0.57 M |
  | 8192 | 0.72 M | **0.81 M** | 0.75 M |
  | 12288 | 0.68 M | 0.66 M | **0.73 M** |
  | 16384 | 0.57 M | 0.57 M | **0.71 M** |

  `driver::default_workgroup_for(lanes)` now picks 64 (<4096), 256 (>=4096),
  512 (>=12288); a `workgroup` argument of 0 (the new default in all driver
  entries, and the benchmark when `XEZIM_WORKGROUP` is unset) selects it.
  Larger threadgroups amortize per-group resource allocation and pack more
  resident warps; 8192 lanes gains ~12% and 16384 lanes ~25%.
- **P3 lazy second instruction fetch: tried and reverted.** Skipping the
  second `vec4` fetch for opcodes that never read `f[3..6]` (driver-generated
  4-word mask) was measured both ways: always-load (`XEZIM_HI_ALL`) was
  consistently 2-4% faster at every workgroup size, so the branch/shift cost
  outweighed the saved fetch. The code was reverted to unconditional load.
- **P4 packed value/XZ planes: not attempted in this round.** It needs a
  buffer-layout/readback refactor across both placements and the earlier
  packed-signal experiment was negative; the workgroup matrix shows the
  active limiter is residency/latency rather than pure byte traffic, so its
  expected value is low compared with the workgroup/occupancy change.

Measured on real Ibex hello (release, Memory placement, 4-state, 300 cycles,
warm pipelines). Before this round = commit `b1de7ac80`:

| lanes | before | after |
|---|---|---|
| 4096 | 0.55-0.57 M | **0.59 M** |
| 8192 | 0.70-0.73 M | **0.78-0.81 M** |
| 12288 | 0.68-0.69 M | **0.72-0.73 M** |
| 16384 | 0.55-0.56 M | **0.69-0.71 M** |
| dynamic IR insns/cycle | 3179.7 | **2896.6** |

Relative to the start of the per-instruction-cost work (commit `bfdfbdbd4`,
8192 = 0.61 M, 16384 = 0.53 M), 8192 lanes is now ~+33% and 16384 ~+34%.
Correctness: GPU vs refcpu 0 value / 0 XZ word diffs at 60 and 1000 cycles;
298/298 lib tests and 113/113 differential tests pass.

### 2.4.23 WGPU-JIT feasibility probe, bottleneck ablations, and signal-ref resolution fix

This round evaluated a Metal/WGSL JIT (`Program` -> specialized WGSL) and ran
targeted shader ablations to locate the remaining limiter. Outcome: the JIT is
not viable on this Metal stack, the interpreter's per-op fixed costs were
already near the floor of the generic kernel, and one real micro-fix (missing
signal-reference pre-resolution for the two fused opcodes) was kept.

**JIT compile-time probe (Metal).** `wgpu` translates WGSL to MSL with naga
(1.27 MB WGSL -> ~230 ms), then Apple's Metal compiler does the expensive
work. A synthetic specialized kernel with 87 blocks x 147 straight-line
instructions (12,799 constant-operand sites, 1.27 MB WGSL / 7615 lines MSL)
took ~49 s in `create_compute_pipeline` on first compile (~4 ms per IR
instruction). When the same generator calls out to 20 shared helper functions
(30 statements each, 14k WGSL lines) to model real op handlers, Metal inlines
them and compilation exceeded 6 minutes and had to be killed. Metal does cache
compiled libraries across processes by source hash (a second run of the same
probe returned in ~36 ms), but every distinct design/source still pays the
cold multi-minute compile, so a per-design JIT cannot be the default path.

**Bottleneck ablations** (Ibex hello, full-init lanes, 8192 lanes, 300 cycles,
release, Memory placement; shader variants swapped via a temporary file hook):

| variant | effect on wall/readback | conclusion |
|---|---|---|
| baseline | ~2.6-3.2 s readback, ~0.81-0.88 M lane-cycles/s total | - |
| dynamic state summary | 2783 executed IR ops/cycle, 208 block runs | - |
| X/Z plane disabled (`four()=0`) | ~20% faster (wrong results) | four-state is not dominant |
| `XEZIM_PRIVATE_REGS=1` | neutral/-3% | register bank in storage is fine |
| all 105 opcase bodies moved to WGSL functions | +7% slower, compile 1.7 s | Metal inlines them anyway |
| next-instruction software prefetch | +28% slower | extra selects/branches, register pressure |
| 8-register scalar window | +26% slower, compile 6.2 s | extra switch/registers cost more than L1 hits |
| hot-24 / cold-91 two-level dispatch | neutral | switch depth is not the bottleneck |
| case clauses reordered by dynamic frequency | neutral | Metal reorders/handles layout itself |
| dirty-word dedup bitmap removed + private dirty_len | neutral | dirty tracking is not the bottleneck |
| per-insn overflow/guard checks removed | ~0-5% (within noise) | not a large lever |
| JIT (synthetic) | 4 ms/insn cold compile | not viable |

Subtracting host staging (~0.23 s upload + ~0.29 s readback at 8192 lanes,
independent of cycles) the peak compute-only rate is ~1.0 M lane-cycles/s at
8192 lanes; 4096 lanes is ~0.72 M, 12288/16384 lower. With full-init
identical lanes each warp runs 2783 IR ops per simulated cycle at ~8 warps per
core residency, so the kernel is dominated by per-op storage round trips and
the interpreter's fixed dispatch/fetch overhead; shrinking bytes (vec2
packing, bit-packed signals) or adding warps is bounded by that.

**Kept fix.** `resolve_insn_signal_fields` in `driver.rs` pre-resolves signal
ids to tagged `(offset, words<<21)` refs, which removes the dependent
`sig_meta` lookup from `sig_off`/`sig_w` in the hot path. The two fused
opcodes added in the previous round were missing from the table:
`ConstStoreJmp` (field 2, store target) and `SigStoreNba` (fields 1 = source
signal and 2 = NBA target; `sig_off`/`sig_w` accept resolved refs everywhere,
including NBA hash/commit and `find_nba`). Both are now resolved, removing one
dependent metadata load per execution of these ops and in the NBA queue path.

**Diagnostics.** `ibex_bench` now prints a `state-size:` line (signal count,
total bits, tight word count vs allocated word slots, multi-word signals) and
the throughput line reports the full phase breakdown
`[init pipeline hit upload dispatch readback total]`, which showed that a
300-cycle 8192-lane batch spends ~0.5 s in host upload/readback staging
(independent of cycles).

Results after the fix (300 cycles, full init, warm): 4096 = 0.62 M, 8192 =
0.81-0.88 M, 16384 = 0.66-0.69 M lane-cycles/s (within noise of 0.78-0.84 M
at 8192; the change's value is removing a dependent load on two hot fused
ops). Correctness: GPU vs refcpu final state 0/8197 value words and 0/8197 XZ
words differ at 60 cycles; `cargo test --release --features gpu --lib --test
gpu_backend` passes (298 lib + 113 differential tests).
