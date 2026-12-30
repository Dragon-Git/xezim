# wgpu backend: admission rejection and gap map

Status: documentation-only Wave 0 slice. This report maps every current GPU
admission rejection to the pipeline layer that emits it, the backend contract
behind the refusal, and the milestone or layout gap that would have to close
before the shape could be admitted. It does not change `refcpu`, WGSL,
lowering semantics, or any test expectation.

Related documents:

- [`wgpu-backend-plan.md`](wgpu-backend-plan.md): milestones, execution model
  and non-goals.
- [`wgpu-backend-test-report.md`](wgpu-backend-test-report.md): admitted
  shapes, current test baseline and measured limitations.

## 1. Admission pipeline

A design reaches the GPU program in this order:

1. **Elaboration extraction** (`src/compiler/simulator/gpu_extract.rs`):
   iterate compiled edge blocks and combinational entries, check clock shape,
   lower each block, run the X-free fixpoint, and mirror packed-RAM segments.
2. **Two-state lowering** (`src/compiler/gpu/lower.rs`): convert the unfused
   `TsInsn` stream into fixed-width device records; unsupported opcodes,
   timing controls, real values and out-of-range shapes return `Reject`.
3. **IR layout validation** (`Program::validate` in `src/compiler/gpu/ir.rs`):
   check signal/RAM metadata and initial-image strides that the dispatch
   buffers must represent.
4. **Driver batch limits** (`src/compiler/gpu/driver.rs`): reject empty batches,
   private-placement overflow, block-order violations, and adapter storage
   limits before any lane is dispatched.

Admission is all-or-nothing. A rejected block appears in `Design::rejected`;
`Design::admission_error()` and `ensure_admitted()` refuse dispatch instead of
running a program with a missing block or silently falling back to the CPU.

## 2. Rejection inventory

### 2.1 Elaboration and schedule extraction

| Rejection / visible reason | Source | Layer | Current contract | Gap classification |
|---|---|---|---|---|
| Signal width exceeds `MAX_WIDTH` (1024 bits) | `gpu_extract.rs` width pre-check; repeated by `ir.rs` validation | Extraction → IR metadata | A signal wider than the device value bank cannot be mirrored without truncation. | Static layout limit. Expansion needs multiword descriptor/state support beyond the current 32-word bank; not a near-term semantic bug. |
| Active edge block has no edge-block metadata | `gpu_extract.rs`, missing `edge_blocks` entry | Extraction invariant | The GPU re-encodes compiled CPU structures; it cannot invent missing block metadata. | Defensive internal invariant. Keep rejecting; this should not become a supported RTL shape. |
| Active block has no compiled two-state block (`slot == None`) | `gpu_extract.rs`, AST fallback block | Extraction → two-state lowering | The device consumes a compiled two-state stream, not the AST fallback. | Same as `Reject::AstFallback` below. |
| `iff` guard in the sensitivity list | `gpu_extract.rs` sensitivity scan | Clocked schedule | The current kernel supports one plain clock edge per block; `iff` guards are not encoded in the cycle schedule. | Deferred control-shape expansion. Requires schedule/IR representation before any kernel change. |
| More than one edge term, or async reset / level / anyedge / multi-term sensitivity | `gpu_extract.rs` edge-term scan | Clocked schedule | One `posedge` or `negedge` signal per clocked block; async reset and level-sensitive terms are outside the admitted subset. | Deferred control-shape expansion. Multi-clock and reset handling must be designed against the CPU oracle before lowering. |
| Edge-sensitive `always_comb` / `always_latch` | `gpu_extract.rs` block-kind check | Clocked/comb schedule | The schedule separates clocked blocks from combinational settle blocks; an edge-sensitive comb/latch shape is not schedulable in that model. | Deferred control-shape expansion. Latch semantics and NBA/settle interaction need explicit CPU-differential tests. |
| Multiple clock/edge pairs in one batch | `gpu_extract.rs` `clock_domain` map | Clocked schedule | Current cycle model advances one edge per simulated cycle across all admitted clocked blocks. | Later control-domain expansion. Not part of the initial single-clock batch-regression contract. |
| CPU-only combinational entry: interpreted continuous assign, fanout copy, fused buffer/AND fanout, fused gate, vector gate, scatter gate, net delay, interpreted always block, or unsupported comb entry | `gpu_extract.rs` `CombItem::other` arm | Extraction input coverage | These CPU fast paths have already lost their AST or bit-level original; the GPU cannot reconstruct a device instruction stream from the fused form. | Lowering-input gap. Either preserve an unfused compiled stream for these entries or keep the explicit rejection. Net delay is also a timing control outside the cycle-boundary model. |
| Reads a signal that is not X-free at time zero and is not written by an admitted block | `gpu_extract.rs` X-free fixpoint | Extraction dependency analysis | The narrow X-plane subset admits matching undriven reads on the Memory kernel; blocks outside that subset still have no unknown-mask plane and would otherwise read as zero and diverge from the interpreter. | Remaining four-state gap: wide registers/signals, wide element accesses and other unsupported opcodes are refused until their masks match the CPU oracle rather than being silently zero-filled. |
| Packed RAM segment does not exist | `gpu_extract.rs` packed-segment metadata lookup | Extraction → RAM metadata | A descriptor references a CPU arena segment that `packed` metadata cannot resolve. | Defensive consistency check. Keep rejecting. |
| Combinational read or write of packed RAM | `gpu_extract.rs` segment scan; repeated in `lower_one` | RAM schedule / memory semantics | Phase 1 mirrors only clocked RAM segments. Combinational RAM access belongs to the deferred memory-settlement path. | M3/later memory gap. Needs CPU differential tests for comb reads, writes, NBA interaction and settle convergence before kernel support. |
| Packed RAM segment has unsupported shape: zero/oversized cell count, zero/oversized width, too many words, or empty narrow mask | `gpu_extract.rs` segment-shape check; `ir.rs` validation | RAM ABI layout | Each admitted segment has a fixed count, width, mask and per-cell word count inside the device RAM image. | Static layout limit. Expansion requires descriptor/pool redesign, segment chunking, or wider multiword cell support. |
| Descriptor covers a different cell count than the CPU segment | `gpu_extract.rs` descriptor-count check | Extraction consistency | The element descriptor span must match the real segment; a mismatch would address the wrong RAM cells. | Defensive consistency check. Keep rejecting. |
| Element array span addresses a signal outside the mirrored signal table | `gpu_extract.rs` span bounds guard in `lower_one` | Extraction → element bounds | A span past the signal table would let the device read or write out-of-bounds storage. | Defensive bounds guard. Keep rejecting; runtime hostile indices remain lane faults inside admitted programs. |

### 2.2 Two-state block lowering (`Reject`)

| `Reject` variant | Visible reason | Trigger in `lower.rs` | Gap classification |
|---|---|---|---|
| `NotTwoState` | Block is not two-state lowerable (X/Z or unsupported shape) | `lower_two_state_unfused` declined the block before device lowering | M3 four-state gap. The current backend intentionally admits only X-free two-state RTL. |
| `Wide(w)` | Value width exceeds the 1024-bit backend limit | Narrow/wide value tracking, concat/replication, wide X-store paths and unsupported wide save paths | Static value-bank limit. The wide bank already covers 65..=1024 bits in 32 `u32` words; larger values need a layout/ABI expansion. |
| `Opcode(name)` | Opcode is not in the device set | Coverage/qualifier operations, real arithmetic, simulation time, real store, and branch/case target failures | Split by semantic area: coverage/qualifier and host-side system tasks remain outside the regression kernel; real arithmetic/time are later non-near-term features; target-outside-block cases are defensive lowerer invariants. |
| `AstFallback` | Block contains an AST fallback statement | `cb.has_fallback`; `TsInsn::Fallback` | The device cannot execute native AST fallback code. Keep rejecting; fallback must remain on the CPU interpreter. |
| `Element` | Block performs dynamic array/element addressing | Negative or out-of-range descriptor bounds, packed segment index above `MEM_MAX_SEGS`, ordinary element ID above `u32::MAX`, real element store | Partly static descriptor limit, partly unsupported dynamic addressing. Admitted fixed arrays already use element load/store/NBA ops; unsupported dynamic forms need explicit IR index and bounds semantics. |
| `Timing` | Block contains a delay, wait, or event control | `has_wait`, `WaitEdge`, raw/integer wait delay, NBA delay, abort | Outside the cycle-boundary batch model. Delays, events and `wait` belong to host/interactive simulation, not the initial preloaded regression kernel. |
| `JumpTable` | Block contains an unencoded case jump table | Reserved IR rejection; current lowering encodes supported case tables in `jump_words` | No current trigger in the admitted opcode path. If a future `TsInsn` shape reaches this arm, it needs a device jump-table record and differential branch tests. |
| `TooLarge` | Block exceeds the per-block instruction budget | Lowered instruction count above `MAX_BLOCK_INSNS` | Static compile-size limit. Expansion requires block splitting or a larger IR budget, with branch/NBA metadata preserved. |

#### Explicit unsupported opcode groups

- **Coverage / qualifier**: `CovHit`, `QualCheck`, `QualViolation`. These are
  verification-side operations, not RTL computation; they should stay on the
  host/CPU path.
- **Real arithmetic and conversion**: `FAdd`, `FSub`, `FMul`, `FDiv`,
  constant real forms, real compare/negate/zero-test, `IToF`, `FToI`,
  `FMath`. Real registers and real arrays are likewise outside the current
  integer `u32` device state.
- **Simulation time**: `RealTime`, `TimeInt`. Time queries require host
  service or a preloaded command model; they cannot be evaluated as pure
  lane-local arithmetic.
- **Real store**: `FStore`, `FStoreNba`; real element store returns
  `Reject::Element`.
- **X-store / wide save paths** mapped to `Reject::Wide(0)`: dynamic NBA bit
  store, X-filled range stores/NBA fills, X range stores, constant X stores,
  and wide signal save. These are four-state or unsupported wide paths; they
  belong with M3 unknown-plane work rather than generic width expansion.

### 2.3 Program IR validation (`Program::validate`)

These checks protect buffer layout after a program has been assembled:

| Validation failure | Layout reason | Gap classification |
|---|---|---|
| Signal width above `MAX_WIDTH` | Signal metadata cannot describe the value bank. | Same static value-bank limit as extraction. |
| Signal word count above `MAX_SIG_WORDS` | One signal would exceed the validated per-signal word image. | Static metadata/state limit. |
| RAM segment count above `MEM_MAX_SEGS` (128) | The program carries more packed segments than the segment descriptor pool encodes. | RAM ABI limit; expansion needs more segment slots or multi-segment lowering. |
| RAM cell count zero or above `MEM_MAX_COUNT` (2²⁴) | A segment's per-lane RAM image would overflow the count/descriptor contract. | RAM ABI limit; large memories may need chunked admission or separate lane batches. |
| RAM element width zero or above `MAX_WIDTH` | Cell width must fit the wide/narrow value representation. | Static memory-cell width limit. |
| RAM element words above `MAX_WORDS` (32) | A cell would occupy more words than the 1024-bit bank supports. | Static memory-cell layout limit. |
| Narrow RAM element mask is zero | A ≤32-bit cell with no active bits is not a valid initialized memory cell. | Defensive metadata check. |
| Initial RAM image length disagrees with `mem_stride` | The host initial image and computed per-lane stride would not match. | Defensive invariant; keep rejecting to prevent out-of-bounds image readback. |

### 2.4 Driver and batch admission

| Driver rejection | `GpuError` area | Contract | Gap classification |
|---|---|---|---|
| Zero lanes or zero cycles | `Empty` | A regression batch must contain at least one lane and one cycle. | Usage guard, not an RTL feature. |
| Program has no blocks | `Empty` | An admitted design must expose at least one clocked or combinational block. | Usage/extraction guard. |
| Blocks are not ordered clocked-first | `Empty` | The shader's clocked range is a prefix followed by combinational blocks. | IR/lowering schedule invariant; `gpu_extract` sorts pending blocks before assembly. |
| Signal width/word overflow before dispatch | `Limits` | Duplicates the validated program metadata against driver state bounds. | Static state limit. |
| Private placement: too many signals, registers, signal words, wide-bank words, NBA words, or NBA entries | `Limits` | The private kernel stages per-thread arrays with explicit compile-time bounds; it does not truncate them. | Placement/layout gap. Programs above private bounds can use the Memory placement; packed RAM already requires Memory placement. |
| Per-array adapter storage-buffer overflow: signals, registers, wide registers, NBA, instructions, blocks, metadata, pools, RAM metadata or packed RAM | `Limits` | Each checked array is sized as lanes × per-lane state; refusal occurs before buffer creation rather than silently truncating lanes. | Per-batch resource limit. Lane compaction, state packing, pool compression and smaller per-lane footprint are M4 optimization areas; host-side batch budget checks belong to the separate resource-guard slice. |

The host-side lane, cycle, initial-image and program-word budget guard is a
planned separate resource-guard slice. Those batch-level checks must not be
described as implemented in this report until their own changes land.

## 3. Gap categories for planning

### 3.1 Refusals that should remain explicit

These shapes are outside the initial backend contract and must keep reporting
a reason instead of degrading to CPU execution:

- AST fallback blocks and native fallback statements;
- delay, `wait`, event, abort and net-delay timing controls;
- coverage/qualifier operations;
- real arithmetic, real registers/arrays and simulation-time queries;
- unsupported fused CPU combinational fast paths whose original stream is
  unavailable;
- zero-size or internally inconsistent descriptor/RAM metadata;
- out-of-bounds element spans and block-order or empty-program invariants.

### 3.2 Near-term semantic gaps after the current two-state prototype

1. **Four-state planes (M3).** Add value/unknown state storage, copy semantics,
   NBA unknown merge, and then bitwise/comparison/select/reduction/concat/dynamic-select unknown
   derivation; narrow reduction, concat, array element-index, dynamic select
   read and dynamic select store masks have landed. The wide register bank
   mirror now covers wide copy, narrow-to-wide move, wide constant, wide
   AND/OR/XOR/NOT, select, signal load/store, range load, replicate,
   concat-part, width mask, wide-source slice read, and blocking/NBA wide
   range store. Remaining wide-plane gaps: wide signal/RAM bank masks, wide
   element masks, wide NBA snapshot masks, Private four-state dispatch, wide
   reduction unknown-input propagation, and arithmetic-shift mask propagation.
   The X-free fixpoint and X-store rejections are the current
   two-state boundary; each new plane path needs `refcpu`-versus-CPU
   differential tests before the Private and Memory kernels share it.
2. **Combinational packed RAM.** Clock-packed RAM storage is already mirrored;
   comb RAM access remains rejected. This needs settle-order and read/write
   differential coverage before admission.
3. **Large-memory descriptor/layout expansion.** Very large arrays or many
   segments may hit RAM count/segment/word limits. The design choice is between
   wider ABI descriptors, segment chunking, or splitting a memory across batch
   admission; it should follow the four-state memory-cell work, not precede it.
4. **Multi-edge, async-reset and multi-clock control shapes.** These require a
   schedule representation beyond one edge per cycle. Keep rejected until the
   command/cycle model and CPU oracle comparison are specified.

### 3.3 Later or non-goal areas

- **Rust/DPI host service and system tasks**: lane parking, mailboxes and
  native responses belong to M5; WGSL cannot call Rust/C directly.
- **GPU-resident stimulus, checkers and PRNG**: preloaded command mode and
  deterministic seed handling are separate from RTL admission.
- **Classes, strings, queues, associative/dynamic arrays, file I/O and
  arbitrary callbacks**: listed plan non-goals for the initial backend.
- **Single-lane interactive or inside-design parallelism**: separate future
  projects; they must not dilute the independent-lane regression slice.

## 4. Reporting improvements that do not change semantics

The current report already exposes each rejected block and reason. The next
reporting-only additions, when needed, can be:

1. A stable reason taxonomy separating schedule shape, lowering opcode, four-
   state limitation, static layout limit, defensive invariant, and driver
   resource limit.
2. Opcode or `CombItem` tags for CPU-only combinational entries, so fused
   fast paths can be counted without exposing internal block addresses.
3. Per-milestone labels in the capability report, while keeping the displayed
   reason unchanged for tests and CLI output.

These are documentation/metadata changes only; they do not admit any new RTL
shape.

## 5. Evidence currently covered by tests

- Admission extraction, width-limit rejection, two-clock rejection and
  four-state-read rejection are covered in `tests/gpu_backend.rs`.
- The corpus scan elaborates repository `.sv` fixtures, accumulates rejection
  reasons, and requires at least one admissible fixture; a new unsupported
  shape appears as a reported rejection rather than a crash.
- IR metadata and bounds guards are exercised by direct-program validation and
  kernel-vs-`refcpu` tests on both Private and Memory placements.
- Driver empty-batch, placement and storage-limit paths are checked by
  existing backend tests; performance claims remain limited to the fixed
  workloads and adapter recorded in the test report.
