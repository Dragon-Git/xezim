//! wgpu device plumbing for the optional regression backend.
//!
//! Compute-only: no surface, window, or swapchain is ever created, so the
//! backend works headless over Metal or Vulkan. The device is created lazily
//! once per process and reused across batches; a failing adapter probe is a
//! hard, reported error rather than a silent fallback to the CPU.
//!
//! # Data movement
//!
//! Per dispatch the host uploads the program (immutable for the life of the
//! batch), the per-lane initial signal image, and the run parameters, then
//! reads back the final signal image and per-lane status. That is two
//! transfers per chunk, independent of cycle count, which is what makes the
//! backend worth running at all: the amortisation knob is `chunk_cycles`,
//! not shader occupancy.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use super::commands::{CheckFailure, Command};
use super::ir::{
    Block, DEFAULT_MAX_LANES, HOST_BATCH_WORDS, INSN_WORDS, MAX_BATCH_CYCLES, NBA_CAP,
    MAX_REGS, MAX_SIG_WORDS, MAX_SIGS, MAX_WIDTH, Op, PRIVATE_NBA_WORDS, PRIVATE_SIG_WORDS,
    PRIVATE_WREG_WORDS, Program, RAM_PAGE_WORDS,
};
use super::Design;

/// Words in one lane's checker-failure record in the command ABI.
const FAILURE_WORDS: u32 = 6;

/// Status word values, mirrored from `shader.wgsl`.
pub const ST_OK: u32 = 0;
pub const ST_FAULT: u32 = 1;
pub const ST_SETTLE: u32 = 2;
pub const ST_NBA_OVERFLOW: u32 = 3;
pub const ST_DIVERGED: u32 = 4;
/// `$finish`/`$stop` executed: the lane stops at the current cycle. Lanes with
/// this status keep their final image and skip every later dispatch chunk.
pub const ST_FINISH: u32 = 5;

pub const DEFAULT_WORKGROUP: u32 = 64;

/// Workgroup size that measured best on the Metal adapter for large batches:
/// larger threadgroups amortize per-group scheduling until the workgroup size
/// caps resident warps. Small batches keep the classic 64-thread group.
pub fn default_workgroup_for(lanes: u32) -> u32 {
    if lanes >= 12288 {
        512
    } else if lanes >= 4096 {
        256
    } else {
        DEFAULT_WORKGROUP
    }
}

#[derive(Debug)]
pub enum GpuError {
    NoAdapter(String),
    Device(String),
    Shader(String),
    Limits(String),
    Rejected(String),
    Empty(&'static str),
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuError::NoAdapter(m) => write!(f, "no usable GPU adapter: {m}"),
            GpuError::Device(m) => write!(f, "GPU device creation failed: {m}"),
            GpuError::Shader(m) => write!(f, "GPU shader/pipeline error: {m}"),
            GpuError::Limits(m) => write!(f, "GPU resource limit: {m}"),
            GpuError::Rejected(m) => write!(f, "GPU design rejected: {m}"),
            GpuError::Empty(m) => write!(f, "GPU batch rejected: {m}"),
        }
    }
}

impl std::error::Error for GpuError {}

fn validate_workgroup(workgroup: u32, max_invocations: u32) -> Result<(), GpuError> {
    if workgroup == 0 || !workgroup.is_power_of_two() || workgroup > max_invocations {
        return Err(GpuError::Limits(format!(
            "workgroup size {workgroup} must be a power of two up to the device limit {max_invocations}"
        )));
    }
    Ok(())
}

/// Adapter identity, reported so a performance number is never detached from
/// the device it came from.
#[derive(Clone, Debug)]
pub struct AdapterInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub max_storage_buffer: u64,
    pub max_compute_invocations: u32,
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: AdapterInfo,
    init_time: Duration,
    /// Cached pipeline objects keyed by placement and workgroup size. The two
    /// kernel sources are constant strings, the bind-group layout entry array is
    /// fixed, and the compute entry point is `main` for both, so the shader
    /// module, bind-group layout, pipeline layout and pipeline are identical
    /// across batches with the same key. Nothing program-shaped enters it: the
    /// layout never carries per-program descriptors, and buffers are bound
    /// fresh per batch.
    pipelines: std::sync::Mutex<PipelineCache>,
}

/// Compiled pipeline objects reused across batches with the same placement and
/// workgroup size; a miss builds the full chain once, a hit reuses the cached
/// [`PlacedPipeline`]. Cloned through `Arc` so batch-side references outlive the
/// cache guard.
/// Per-design thread-private array layout for the device-memory kernel.
/// Metal budgets a fixed thread stack, so array lengths are specialized from
/// the actual program instead of fixed: designs that fit stage their narrow
/// register window privately; larger designs transparently stay on the lane
/// storage bank, so there is no hard design-size limit.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MemPrivateLayout {
    oldw_words: u32,
    private_regs_words: u32,
    private_regs: u32,
    /// Compile-time X/Z-plane specialization. `four()` is baked into the WGSL
    /// source so two-state pipelines eliminate every unknown-mask branch and
    /// plane access, without a per-instruction runtime uniform load.
    four_state: u32,
    /// Compile-time settle/scheduling specializations.
    prune_on: u32,
    event_mode: u32,
    reg_words: u32,
}

/// Conservative per-thread private budget (20 KiB of u32 words), leaving
/// headroom for Metal's ~32 KiB compute stack and local temporaries.
const MEM_PRIVATE_STACK_BUDGET_WORDS: u32 = 5120;

fn prune_enabled(program: &Program) -> bool {
    !program.layer_blocks.is_empty()
        && !program.settle_order.is_empty()
        && std::env::var_os("XEZIM_NO_PRUNE").is_none()
        && std::env::var_os("XEZIM_NO_TOPO").is_none()
}

fn mem_private_layout(program: &Program) -> MemPrivateLayout {
    let oldw_words = program.reg_words.max(1);
    let fixed = 2u32.saturating_mul(oldw_words) + 1024;
    let avail = MEM_PRIVATE_STACK_BUDGET_WORDS.saturating_sub(fixed);
    let fits = program.num_regs > 0 && program.num_regs <= avail;
    // Metal's dynamically indexed thread-private arrays fall back to
    // thread-local memory, which measured slower than the lane storage bank on
    // Ibex (5.37 vs 4.98 ms/cycle with an exact-sized 621-word array; 5.19
    // ms/cycle with a 4096-word array). Stage narrow registers on storage by
    // default; XEZIM_PRIVATE_REGS opts into the private path for experiments.
    // Designs that exceed the stack budget always stay on storage, so there is
    // no fixed design-size limit.
    let private_regs = u32::from(fits && std::env::var_os("XEZIM_PRIVATE_REGS").is_some());
    // Shrink the private register array to one word whenever the private path
    // is disabled: the shader still references R under a runtime guard, so a
    // full-size array would reserve a dead per-thread stack image.
    let private_regs_words = if private_regs != 0 {
        program.num_regs
    } else {
        1
    };
    MemPrivateLayout {
        oldw_words,
        private_regs_words,
        private_regs,
        four_state: u32::from(program.four_state),
        prune_on: u32::from(prune_enabled(program)),
        event_mode: u32::from(program.event_mode()),
        reg_words: program.reg_words,
    }
}

struct PipelineCache {
    slots: HashMap<(Placement, u32, MemPrivateLayout), Option<Arc<PlacedPipeline>>>,
}

struct PlacedPipeline {
    _module: wgpu::ShaderModule,
    _bgl: wgpu::BindGroupLayout,
    _layout: wgpu::PipelineLayout,
    pipeline: wgpu::ComputePipeline,
}

impl PipelineCache {
    fn slot(
        &mut self,
        placement: Placement,
        workgroup: u32,
        layout: MemPrivateLayout,
    ) -> &mut Option<Arc<PlacedPipeline>> {
        self.slots.entry((placement, workgroup, layout)).or_insert(None)
    }
}

static GPU: OnceLock<Result<Gpu, String>> = OnceLock::new();

fn gpu() -> Result<&'static Gpu, GpuError> {
    let cell = GPU.get_or_init(|| {
        let init_start = Instant::now();
        pollster::block_on(async {
            let instance =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: None,
                    apply_limit_buckets: false,
                })
                .await
                .map_err(|e| format!("request_adapter: {e}"))?;
            let ai = adapter.get_info();
            // wgpu's default limits cap storage buffers below what a real
            // multi-lane batch needs; take the adapter's own compute limits
            // and only raise what this backend actually indexes.
            let limits = adapter.limits();
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("xezim-gpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits.clone(),
                    default_queue: wgpu::QueueDescriptor::default(),
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    memory_hints: wgpu::MemoryHints::Performance,
                    trace: wgpu::Trace::Off,
                })
                .await
                .map_err(|e| format!("request_device: {e}"))?;
            Ok(Gpu {
                device,
                queue,
                info: AdapterInfo {
                    name: ai.name,
                    backend: format!("{:?}", ai.backend),
                    device_type: format!("{:?}", ai.device_type),
                    max_storage_buffer: limits.max_storage_buffer_binding_size as u64,
                    max_compute_invocations: limits.max_compute_invocations_per_workgroup,
                },
                init_time: init_start.elapsed(),
                pipelines: std::sync::Mutex::new(PipelineCache {
                    slots: HashMap::new(),
                }),
            })
        })
    });
    match cell {
        Ok(g) => Ok(g),
        Err(e) => {
            if e.starts_with("request_adapter") {
                Err(GpuError::NoAdapter(e.clone()))
            } else {
                Err(GpuError::Device(e.clone()))
            }
        }
    }
}

/// Probe the adapter without running anything. Used by tests and by the CLI's
/// capability report so an explicit GPU request fails loudly.
pub fn adapter_info() -> Result<AdapterInfo, GpuError> {
    gpu().map(|g| g.info.clone())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n_lanes: u32,
    n_cycles: u32,
    n_blocks: u32,
    n_insns: u32,
    n_regs: u32,
    n_sigs: u32,
    nba_cap: u32,
    max_settle: u32,
    n_clocked: u32,
    base_cycle: u32,
    sig_stride: u32,
    reg_words: u32,
    mem_stride: u32,
    n_commands: u32,
    n_checks: u32,
    // Runtime-only dispatch flag: 1 when the program carries an unknown-mask
    // plane. This uniform record is host→kernel per dispatch; it is not part
    // of the cached program record, so adding it does not change
    // [`super::ir::ABI_VERSION`] or the two-state `program_hash`.
    four_state: u32,
    /// 1 when clock/reset events are evaluated per block. The legacy path runs
    /// every clocked block once per tick and does not index edge_state.
    event_mode: u32,
    /// Comb blocks in (topological layer, block id) order. 0 disables the
    /// layered settle: the kernels fall back to the legacy block-id order.
    n_comb: u32,
    /// 1 enables the wavefront settle (pruning tables + cycle-member
    /// iteration); 0 keeps the layered full-block settle.
    n_prune: u32,
    max_comb_layer: u32,
    dirty_words: u32,
    dirty_stride: u32,
    // Segment offsets of the packed prune-tables buffer (binding 24).
    t_layer_off: u32,
    t_layer_blocks: u32,
    t_reads_offs: u32,
    t_reads: u32,
    t_dyn_bits: u32,
    t_cyc_bits: u32,
    t_word_readers_offs: u32,
    t_word_readers: u32,
    t_block_layer: u32,
    active_seen_words: u32,
    // Per-lane dirty_buf segment offsets (relative to lane * dirty_stride).
    d_dirty_list: u32,
    d_dirty_len: u32,
    d_active_seen: u32,
    d_layer_len: u32,
    d_layer_blocks: u32,
    private_regs: u32,
    // Sparse packed-RAM paging: logical pages per lane, the per-lane pool
    // quota in pages, and pool words backing one lane (quota * page words).
    ram_pages: u32,
    ram_quota: u32,
    ram_pool_stride: u32,
    // Sparse touched-word summary for the cyclic-layer delta snapshot: per
    // lane this points at a small bitmask of which touched-bitmap words are
    // nonzero (reuses the former dirty_next region).
    d_touch_summary: u32,
    // NBA geometry: value words per entry plane, and (Memory placement only)
    // the per-lane hash index base/size plus the per-entry home-slot array.
    nba_words: u32,
    nba_ht_base: u32,
    nba_ht_size: u32,
    nba_home_base: u32,
    // Segment offset of the per-layer cyclic-member bitmap in `tables`.
    t_layer_cyclic: u32,
}

/// Outcome of one lane after the chunked run finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneOutcome {
    pub status: u32,
    pub fault_pc: u32,
    pub cycles: u32,
}

impl LaneOutcome {
    pub fn is_ok(&self) -> bool {
        self.status == ST_OK
    }

    /// The lane executed `$finish`/`$stop` and stopped at `cycles`.
    pub fn is_finished(&self) -> bool {
        self.status == ST_FINISH
    }

    pub fn describe(&self) -> &'static str {
        match self.status {
            ST_OK => "ok",
            ST_FAULT => "fault (bad opcode, divide by zero, or hostile index)",
            ST_SETTLE => "combinational logic did not settle",
            ST_NBA_OVERFLOW => "nonblocking queue overflow",
            ST_DIVERGED => "instruction budget exhausted inside one block",
            ST_FINISH => "finished ($finish/$stop executed)",
            _ => "unknown status",
        }
    }
}

/// Wall-clock accounting for one batch. Phase durations are host-side, so the
/// dispatch phase ends when submissions are enqueued; actual device execution
/// before the next readback poll appears in [`BatchTiming::readback`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchTiming {
    /// Adapter/device creation on the first process-wide `gpu()` call.
    pub init: Duration,
    /// Shader module, bind-group layout, pipeline layout and pipeline creation.
    /// Measured only on a cache miss; cached placements reuse the process-wide
    /// pipeline and record a near-zero hit in this phase.
    pub pipeline: Duration,
    /// Whether the batch reused a cached pipeline for this placement rather
    /// than building a fresh module, layout and compute pipeline.
    pub pipeline_hit: bool,
    /// Host image preparation and input buffer initialization.
    pub upload: Duration,
    /// Chunk command-encoder creation, pass configuration and submission.
    pub dispatch: Duration,
    /// Readback copy submission, device poll/map and result parsing.
    pub readback: Duration,
    /// Whole batch after admission validation; includes every phase above.
    pub total: Duration,
}

/// Result of a batch run: the final signal image for every lane plus its
/// status. Packed RAM is returned in its sparse paged form (shared init image,
/// per-lane page table and page pool); [`BatchResult::lane_mem`] materializes
/// one lane's dense logical image on demand.
pub struct BatchResult {
    pub lanes: Vec<LaneOutcome>,
    /// `lanes * sig_stride` words, lane-major (one `u32` word per signal bit chunk).
    pub signals: Vec<u32>,
    /// Words in one lane's signal image (`Program::sig_stride`).
    pub sig_stride: u32,
    /// Logical packed-RAM stride per lane in words (`Program::mem_stride`);
    /// the size of a dense [`BatchResult::lane_mem`] image.
    pub mem_stride: u32,
    /// Shared packed-RAM init image (`mem_stride` words).
    pub ram_init: Vec<u32>,
    /// Four-state mask mirror of [`BatchResult::ram_init`]; `None` two-state.
    pub ram_init_xz: Option<Vec<u32>>,
    /// Page-table readback: per lane `ram_pages` slot entries (0xFFFFFFFF =
    /// page untouched, reads come from the init image) followed by the lane's
    /// allocated-page count.
    pub ram_tables: Vec<u32>,
    /// Page-pool readback: `lanes * ram_pool_stride` words, trimmed to the
    /// pages at least one lane allocated (slots never written read as zero).
    pub ram_pool: Vec<u32>,
    /// Logical RAM pages per lane (`Program::ram_pages`).
    pub ram_pages: u32,
    /// Per-lane pool page quota in force (`Program::ram_quota`).
    pub ram_quota: u32,
    /// Pool words stored per lane in [`BatchResult::ram_pool`]: only the
    /// allocated pages (`<= Program::ram_pool_stride()`).
    pub ram_pool_stride: u32,
    /// Checker failures recorded for each lane, in command order.
    pub check_failures: Vec<Vec<CheckFailure>>,
    /// Parallel unknown-mask mirror of [`BatchResult::signals`]; `None` on the
    /// two-state path, where no mask plane is allocated, uploaded or read back.
    pub signals_xz: Option<Vec<u32>>,
    /// Four-state mask mirror of [`BatchResult::ram_pool`] (same sparse
    /// layout); `None` on the two-state path.
    pub ram_pool_xz: Option<Vec<u32>>,
    /// Host-side cold/warm batch phase timings.
    pub timing: BatchTiming,
}

impl BatchResult {
    pub fn lane_signals(&self, lane: usize) -> &[u32] {
        let n = self.sig_stride as usize;
        &self.signals[lane * n..(lane + 1) * n]
    }

    /// Materialize one lane's dense logical packed-RAM image: the shared init
    /// image overlaid with the lane's allocated pool pages.
    pub fn lane_mem(&self, lane: usize) -> Vec<u32> {
        self.lane_plane(lane, &self.ram_init, &self.ram_pool)
    }

    /// Four-state mirror of [`BatchResult::lane_mem`]; `None` two-state.
    pub fn lane_mem_xz(&self, lane: usize) -> Option<Vec<u32>> {
        let init = self.ram_init_xz.as_ref()?;
        // A program without packed RAM has no pool words; the mask image is
        // then just the (empty) init image.
        let pool: &[u32] = self.ram_pool_xz.as_deref().unwrap_or(&[]);
        Some(self.lane_plane(lane, init, pool))
    }

    fn lane_plane(&self, lane: usize, init: &[u32], pool: &[u32]) -> Vec<u32> {
        let n = self.mem_stride as usize;
        let mut dense = vec![0u32; n];
        let init_n = init.len().min(n);
        dense[..init_n].copy_from_slice(&init[..init_n]);
        if self.ram_pages == 0 || self.ram_pool_stride == 0 {
            return dense;
        }
        let stride = self.ram_pool_stride as usize;
        let page_words = crate::compiler::gpu::ir::RAM_PAGE_WORDS as usize;
        let tbase = lane * (self.ram_pages as usize + 1);
        for page in 0..self.ram_pages as usize {
            let slot = self.ram_tables[tbase + page];
            if slot == 0xFFFF_FFFF || slot >= self.ram_quota {
                continue;
            }
            let dst = page * page_words;
            let len = n.saturating_sub(dst).min(page_words);
            if len == 0 {
                continue;
            }
            let src = lane * stride + slot as usize * page_words;
            if src + len > pool.len() {
                continue;
            }
            dense[dst..dst + len].copy_from_slice(&pool[src..src + len]);
        }
        dense
    }
}

/// Run `lanes` independent instances of `program` for `cycles` cycles each.
///
/// `init` supplies each lane's initial signal image (`n_sigs` words); missing
/// lanes start from zero. `chunk_cycles` bounds one dispatch so a long run
/// cannot trip a driver watchdog and so progress is observable.
/// Where a lane keeps its architectural state, register window and NBA queue.
///
/// The two kernels are the same interpreter with one mechanism swapped, so they
/// exist only to be compared: `Private` is the fast-per-access baseline,
/// `Memory` trades dependent-read latency for a tiny per-thread footprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Placement {
    /// Per-lane copies in private memory, staged in and written back once.
    Private,
    /// No copy: `lane * stride` slices of the storage buffers, accessed in place.
    Memory,
}

impl Placement {
    fn source(self) -> &'static str {
        match self {
            Placement::Private => super::SHADER,
            Placement::Memory => super::SHADER_MEM,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Placement::Private => "private",
            Placement::Memory => "memory",
        }
    }
}

/// Signal-id instruction fields resolved to packed (offset, words) references
/// for the GPU kernels; raw ids remain valid for meta lookups, so only these
/// hot opcodes are rewritten. Element descriptors and block/command records
/// keep raw ids and are resolved through the meta fallback (elem_ref converts).
fn signal_ref(program: &Program, raw: u32) -> u32 {
    if let Some(meta) = program.signals.get(raw as usize) {
        if meta.offset < (1 << 21) && meta.words < 64 {
            return 0x4000_0000u32 | meta.offset | (meta.words << 21);
        }
    }
    raw
}

fn resolve_insn_signal_fields(program: &Program) -> Vec<u32> {
    use Op::*;
    let map: &[(u32, &[u8])] = &[
        (LoadSig.code(), &[1]),
        (SigBit.code(), &[1]),
        (SigRange.code(), &[1]),
        (Store.code(), &[0]),
        (StoreNba.code(), &[0]),
        (ConstStoreNba.code(), &[0]),
        (RangeStore.code(), &[0]),
        (RangeStoreNba.code(), &[0]),
        (BrSigFalse.code(), &[0]),
        (WLoadSig.code(), &[1]),
        (WSigRange.code(), &[1]),
        (WStore.code(), &[0]),
        (WStoreNba.code(), &[0]),
        (WRangeStore.code(), &[0]),
        (WRangeStoreNba.code(), &[0]),
        (SigRangeDyn.code(), &[1]),
        (BitStoreDyn.code(), &[0]),
        (RangeStoreDyn.code(), &[0]),
        (RangeStoreNbaDyn.code(), &[0]),
        (ElemStoreNbaFromSig.code(), &[2]),
        (NbaFromElem.code(), &[1, 2]),
        (RangeFillW.code(), &[0]),
        (RangeFillNbaW.code(), &[0]),
        (RangeStoreW.code(), &[0]),
        (RangeStoreNbaW.code(), &[0]),
        (WNbaFromElem.code(), &[1, 2]),
        (SigBitWide.code(), &[1]),
        (SigRangeWide.code(), &[1]),
        (ConstLoadSig.code(), &[3]),
        (ConstStore.code(), &[2]),
        (ConstStoreJmp.code(), &[2]),
        (SigStore.code(), &[1, 2]),
        (SigStoreNba.code(), &[1, 2]),
        (LoadSigBrNz.code(), &[1]),
        (LoadSig2.code(), &[1, 3]),
    ];
    let mut words = program.insn_words();
    for chunk in words.chunks_mut(INSN_WORDS) {
        let op = chunk[0];
        for &(code, fields) in map {
            if code == op {
                for &fi in fields {
                    let at = 1 + fi as usize;
                    chunk[at] = signal_ref(program, chunk[at]);
                }
                break;
            }
        }
    }
    words
}

pub fn run_batch(
    program: &Program,
    init: &[Vec<u32>],
    lanes: u32,
    cycles: u32,
    chunk_cycles: u32,
) -> Result<(BatchResult, AdapterInfo), GpuError> {
    run_batch_with_workgroup(program, init, lanes, cycles, chunk_cycles, 0)
}

/// [`run_batch`] with an explicit workgroup size for occupancy A/B measurements.
/// A `workgroup` of 0 selects [`default_workgroup_for`] (the batch-size tuned
/// default); any nonzero value is validated and used verbatim. This does not alter program
/// semantics, buffer bindings or per-instruction state.
pub fn run_batch_with_workgroup(
    program: &Program,
    init: &[Vec<u32>],
    lanes: u32,
    cycles: u32,
    chunk_cycles: u32,
    workgroup: u32,
) -> Result<(BatchResult, AdapterInfo), GpuError> {
    let placement = if program.mem_stride > 0 {
        Placement::Memory
    } else if private_fits(program) {
        Placement::Private
    } else {
        Placement::Memory
    };
    run_batch_with_commands_and_workgroup(
        program,
        init,
        lanes,
        cycles,
        chunk_cycles,
        placement,
        &[],
        workgroup,
    )
}

/// Dispatch an admitted [`Design`]. Unlike [`run_batch`], this refuses designs
/// carrying block rejections or program-local metadata over the kernel limits.
pub fn run_design(
    design: &Design,
    init: &[Vec<u32>],
    lanes: u32,
    cycles: u32,
    chunk_cycles: u32,
) -> Result<(BatchResult, AdapterInfo), GpuError> {
    if let Some(err) = design.admission_error() {
        return Err(GpuError::Rejected(err));
    }
    run_batch(&design.program, init, lanes, cycles, chunk_cycles)
}

/// `run_batch` with an explicit state placement; see [`Placement`].
pub fn run_batch_with(
    program: &Program,
    init: &[Vec<u32>],
    lanes: u32,
    cycles: u32,
    chunk_cycles: u32,
    placement: Placement,
) -> Result<(BatchResult, AdapterInfo), GpuError> {
    run_batch_with_commands_and_workgroup(
        program,
        init,
        lanes,
        cycles,
        chunk_cycles,
        placement,
        &[],
        0,
    )
}

/// [`run_batch_with`] with cycle-ordered Poke/Check commands shared by all lanes.
pub fn run_batch_with_commands(
    program: &Program,
    init: &[Vec<u32>],
    lanes: u32,
    cycles: u32,
    chunk_cycles: u32,
    placement: Placement,
    commands: &[Command],
) -> Result<(BatchResult, AdapterInfo), GpuError> {
    run_batch_with_commands_and_workgroup(
        program,
        init,
        lanes,
        cycles,
        chunk_cycles,
        placement,
        commands,
        0,
    )
}

/// [`run_batch_with_commands`] with an explicit workgroup size.
pub fn run_batch_with_commands_and_workgroup(
    program: &Program,
    init: &[Vec<u32>],
    lanes: u32,
    cycles: u32,
    chunk_cycles: u32,
    placement: Placement,
    commands: &[Command],
    workgroup: u32,
) -> Result<(BatchResult, AdapterInfo), GpuError> {
    if let Err(err) = program.validate() {
        return Err(GpuError::Rejected(err));
    }
    if let Err(err) = super::commands::validate(program, commands, cycles) {
        return Err(GpuError::Rejected(err));
    }
    if lanes == 0 || cycles == 0 || chunk_cycles == 0 {
        return Err(GpuError::Empty("zero lanes, cycles, or chunk cycles"));
    }
    let max_lanes = std::env::var("XEZIM_MAX_LANES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(DEFAULT_MAX_LANES);
    if lanes > max_lanes {
        return Err(GpuError::Limits(format!(
            "{lanes} lanes exceed the batch limit of {max_lanes} lanes"
        )));
    }
    if cycles > MAX_BATCH_CYCLES {
        return Err(GpuError::Limits(format!(
            "{cycles} cycles exceed the batch limit of {MAX_BATCH_CYCLES} cycles"
        )));
    }
    if init.len() > lanes as usize {
        return Err(GpuError::Empty("more initial lane images than requested lanes"));
    }
    if program.blocks.is_empty() {
        return Err(GpuError::Empty("program has no blocks"));
    }
    if let Some((index, bad)) = program
        .signals
        .iter()
        .enumerate()
        .find(|(_, s)| s.width > MAX_WIDTH || s.words > MAX_SIG_WORDS)
    {
        return Err(GpuError::Limits(format!(
            "signal #{index}: width {} exceeds {MAX_WIDTH} or word count {} exceeds {MAX_SIG_WORDS}",
            bad.width, bad.words
        )));
    }
    let n_sigs = program.signals.len() as u32;
    let sig_stride = program.sig_stride;
    let wreg_stride = program.wreg_stride();
    let entry_words = program.nba_entry_words();
    // The private-memory kernel keeps a lane's whole image, register window and
    // NBA queue in per-thread arrays; those array bounds are explicit placement
    // limits, never truncations. The device-memory kernel has no per-thread
    // arrays, so its only bound is the adapter's storage-buffer size checked below.
    if placement == Placement::Private && program.mem_stride > 0 {
        return Err(GpuError::Limits(
            "packed RAM programs must use the device-memory placement".into(),
        ));
    }
    if placement == Placement::Private && !private_fits(program) {
        if n_sigs > MAX_SIGS {
            return Err(GpuError::Limits(format!(
                "{n_sigs} signals exceed the kernel's private image ({MAX_SIGS} signals)"
            )));
        }
        if program.num_regs > MAX_REGS {
            return Err(GpuError::Limits(format!(
                "{} registers per lane exceed the kernel's private window ({MAX_REGS} regs)",
                program.num_regs
            )));
        }
        if sig_stride > PRIVATE_SIG_WORDS {
            return Err(GpuError::Limits(format!(
                "{sig_stride} signal words exceed the kernel's private image ({PRIVATE_SIG_WORDS} words)"
            )));
        }
        if wreg_stride > PRIVATE_WREG_WORDS {
            return Err(GpuError::Limits(format!(
                "{wreg_stride} wide-bank words exceed the kernel's private image ({PRIVATE_WREG_WORDS} words)"
            )));
        }
        let nba_words = program.nba_cap * program.nba_entry_words();
        if nba_words > PRIVATE_NBA_WORDS {
            return Err(GpuError::Limits(format!(
                "{nba_words} NBA words exceed the kernel's private queue ({PRIVATE_NBA_WORDS} words)"
            )));
        }
        return Err(GpuError::Limits(format!(
            "NBA capacity {} exceeds the kernel's private queue ({NBA_CAP} entries)",
            program.nba_cap
        )));
    }
    let n_blocks = program.blocks.len() as u32;
    let n_clocked = program.blocks.iter().filter(|b| is_clocked(b)).count() as u32;
    if n_clocked
        != program
            .blocks
            .iter()
            .take(n_clocked as usize)
            .filter(|b| is_clocked(b))
            .count() as u32
    {
        return Err(GpuError::Empty(
            "blocks are not ordered clocked-first; the shader assumes that layout",
        ));
    }

    // Host allocations are checked before opening the adapter. The lane signal
    // and RAM images are the only per-lane host Vecs; register/NBA state lives
    // in device buffers and is checked against adapter limits below.
    let command_words: Vec<u32> = commands.iter().flat_map(Command::words).collect();
    let n_checks = commands
        .iter()
        .filter(|command| matches!(command, Command::Check { .. }))
        .count() as u32;
    let failure_stride = 1 + n_checks * FAILURE_WORDS;
    // Sparse packed-RAM paging geometry (identical in the Memory kernel and
    // the refcpu oracle): each lane backs at most `ram_quota` pages in a pool;
    // untouched pages read from the shared init image.
    let ram_pages = program.ram_pages();
    let ram_quota = program.ram_quota();
    let ram_pool_stride = program.ram_pool_stride();
    let host_xz_lane_words = if program.four_state {
        program.sig_xz_stride() as u64
            + program.narrow_reg_xz_words() as u64
            + program.wreg_xz_stride() as u64
            + ram_pool_stride as u64
            + program.nba_stride() as u64
    } else {
        0
    };
    let event_mode = program.event_mode();
    // Legacy programs bind only the one-word dummy edge buffer and never
    // index it, so its size must not participate in host/device limits.
    let edge_words = if event_mode {
        program.edge_state_words()
    } else {
        0
    };
    let host_edge_lane_words = edge_words as u64;
    let host_lane_words = program.sig_stride as u64
        + (ram_pool_stride + ram_pages + 1) as u64
        + failure_stride as u64
        + host_xz_lane_words
        + host_edge_lane_words;
    let host_pool_words = program.insns.len() as u64 * INSN_WORDS as u64
        + program.blocks.len() as u64 * 6
        + program.const_words.len() as u64
        + program.jump_words.len() as u64
        + program.elem_words.len() as u64
        + program.signals.len() as u64 * 2
        + program.mem_segs.len() as u64 * 4
        + command_words.len() as u64;
    let host_words = lanes as u64 * host_lane_words + host_pool_words;
    let host_budget = std::env::var("XEZIM_HOST_BATCH_WORDS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(HOST_BATCH_WORDS);
    if host_words > host_budget {
        return Err(GpuError::Limits(format!(
            "host batch needs {host_words} words, above the {host_budget}-word budget"
        )));
    }
    let batch_start = Instant::now();
    let g = gpu()?;
    let workgroup = if workgroup == 0 {
        default_workgroup_for(lanes)
    } else {
        workgroup
    };
    validate_workgroup(workgroup, g.info.max_compute_invocations)?;

    // Storage-buffer sizing: refuse rather than silently truncate lanes.
    let words = |bytes: u64| bytes / 4;
    let limit_words = words(g.info.max_storage_buffer);
    let need_sigs = lanes as u64 * sig_stride as u64;
    let need_regs = lanes as u64 * program.num_regs as u64;
    let need_wregs = lanes as u64 * wreg_stride as u64;
    // The value NBA plane carries the per-lane hash index and home-slot
    // table on the Memory placement (the Private kernel scans linearly).
    let nba_index_words = if placement == Placement::Memory {
        program.nba_index_words() as u64
    } else {
        0
    };
    let need_nba =
        lanes as u64 * (program.nba_cap as u64 * entry_words as u64 + nba_index_words);
    let need_insn = program.insn_words().len() as u64;
    let need_block = program.block_words().len() as u64;
    let need_const = program.const_words.len() as u64;
    let need_jump = program.jump_words.len() as u64;
    let need_elem = program.elem_words.len() as u64;
    let need_mem_meta = program.mem_segs.len() as u64 * 4u64;
    let need_mem = program.mem_stride as u64 + lanes as u64 * ram_pool_stride as u64;
    let need_ram_tables = lanes as u64 * (ram_pages as u64 + 1);
    let need_meta = n_sigs as u64 * 2u64;
    let need_commands = command_words.len() as u64;
    let need_failures = lanes as u64 * failure_stride as u64;
    let need_sigs_xz = lanes as u64 * program.sig_xz_stride() as u64;
    let need_regs_xz = lanes as u64 * program.narrow_reg_xz_words() as u64;
    let need_wregs_xz = lanes as u64 * program.wreg_xz_stride() as u64;
    let need_mem_xz = if program.four_state {
        program.mem_stride as u64 + lanes as u64 * ram_pool_stride as u64
    } else {
        0
    };
    let need_nba_xz = lanes as u64 * program.nba_stride() as u64;
    let need_edge = lanes as u64 * edge_words as u64;
    for (what, need) in [
        ("signals", need_sigs),
        ("registers", need_regs),
        ("wide registers", need_wregs),
        ("nba", need_nba),
        ("instructions", need_insn),
        ("blocks", need_block),
        ("signal metadata", need_meta),
        ("constant pool", need_const),
        ("jump table", need_jump),
        ("element pool", need_elem),
        ("RAM metadata", need_mem_meta),
        ("packed RAM", need_mem),
        ("RAM page table", need_ram_tables),
        ("command records", need_commands),
        ("checker failures", need_failures),
        ("signal unknown masks", need_sigs_xz),
        ("register unknown masks", need_regs_xz),
        ("wide register unknown masks", need_wregs_xz),
        ("RAM unknown masks", need_mem_xz),
        ("nba unknown masks", need_nba_xz),
        ("edge event state", need_edge),
    ] {
        if need > limit_words {
            return Err(GpuError::Limits(format!(
                "{what}: need {need} words, adapter allows {limit_words}"
            )));
        }
    }

    let insns = resolve_insn_signal_fields(program);
    let blocks = program.block_words();
    let mem_stride = program.mem_stride;
    let mut meta_words: Vec<u32> = Vec::with_capacity(n_sigs as usize * 2);
    for meta in &program.signals {
        meta_words.push(meta.offset);
        meta_words.push(meta.words);
    }
    let mut mem_meta_words: Vec<u32> = Vec::with_capacity(program.mem_segs.len() * 4);
    for seg in &program.mem_segs {
        mem_meta_words.extend_from_slice(&[seg.base, seg.count, seg.width, seg.mask]);
    }
    // Unknown-mask plane mirrors. Two-state: every plane stays a one-word zero
    // dummy bound to the matching binding; the per-lane arrays below are empty.
    let nl = lanes as usize;
    let mut sig_xz_image: Vec<u32> = Vec::new();
    if program.four_state {
        // Lane-fastest layout: word i of lane l at i * nl + l. The mask init
        // image is lane-independent, so each word repeats `nl` times.
        let xz_stride = program.sig_xz_stride() as usize;
        sig_xz_image = vec![0u32; nl * xz_stride];
        let n = program.sig_xz_init.len().min(xz_stride);
        for i in 0..n {
            let v = program.sig_xz_init[i];
            if v != 0 {
                sig_xz_image[i * nl..(i + 1) * nl].fill(v);
            }
        }
    }

    // Compiled shader module, bind-group layout, pipeline layout and pipeline
    // are cached by placement and workgroup size (see [`PipelineCache`]). The
    // cached objects are device-global and outlive every batch; batch buffers
    // and the bind group are still created below per dispatch. The `pipeline`
    // timing covers only a cache miss, so the cold sample still shows one-off
    // pipeline creation.
    let layout = if placement == Placement::Memory {
        mem_private_layout(program)
    } else {
        MemPrivateLayout {
            oldw_words: 1,
            private_regs_words: 1,
            private_regs: 0,
            four_state: u32::from(program.four_state),
            prune_on: u32::from(prune_enabled(program)),
            event_mode: u32::from(event_mode),
            reg_words: program.reg_words,
        }
    };
    let workgroup_marker = format!("@workgroup_size({workgroup})");
    let mut wgsl_source = placement
        .source()
        .replacen("@workgroup_size(64)", &workgroup_marker, 1);
    if !wgsl_source.contains(&workgroup_marker) {
        return Err(GpuError::Shader(format!(
            "workgroup size marker not found in {} kernel",
            placement.label()
        )));
    }
    // Bake the design's four-state flag into `four()` so two-state pipelines
    // eliminate every X/Z branch and plane access at shader compile time.
    if !wgsl_source.contains("@XEZIM_FOUR_STATE@") {
        return Err(GpuError::Shader(format!(
            "four-state specialization marker not found in {} kernel",
            placement.label()
        )));
    }
    wgsl_source = wgsl_source
        .replace("@XEZIM_FOUR_STATE@", &layout.four_state.to_string())
        .replace("@XEZIM_PRUNE_ON@", &layout.prune_on.to_string())
        .replace("@XEZIM_EVENT_MODE@", &layout.event_mode.to_string())
        .replace("@XEZIM_REG_WORDS@", &layout.reg_words.to_string());
    if placement == Placement::Memory {
        if !wgsl_source.contains("@XEZIM_OLDW_WORDS@")
            || !wgsl_source.contains("@XEZIM_PRIVATE_REGS@")
        {
            return Err(GpuError::Shader(
                "private-array specialization markers not found in Memory kernel".into(),
            ));
        }
        wgsl_source = wgsl_source
            .replace("@XEZIM_OLDW_WORDS@", &layout.oldw_words.to_string())
            .replace("@XEZIM_PRIVATE_REGS@", &layout.private_regs_words.to_string())
            .replace("@XEZIM_PRIVATE_REGS_ON@", &layout.private_regs.to_string());
    }
    let pipeline_start = Instant::now();
    // The cached objects live on the `'static` device Gpu; an `Arc` clone
    // carries the handle out of the mutex guard instead of borrowing through it.
    let (cached, pipeline_hit): (Arc<PlacedPipeline>, bool) = {
        let mut cache = g.pipelines.lock().expect("pipeline cache lock");
        match cache.slot(placement, workgroup, layout) {
            Some(cached) => (cached.clone(), true),
            slot @ None => {
            // The kernels carry their own index guards: every per-lane and
            // pool access is derived from validated block/instruction
            // metadata, and the one intentionally out-of-range pool read
            // (the stable `select` arms in the legacy settle lane) has been
            // rewritten as a conditional. Disable naga's per-access bounds
            // checks, loop-bounding counters and integer division guards:
            // they cost several instructions on every memory access and loop
            // iteration in the hot interpreter.
            let module = unsafe {
                g.device.create_shader_module_trusted(
                    wgpu::ShaderModuleDescriptor {
                        label: Some(match placement {
                            Placement::Private => "xezim-gpu-interp-private",
                            Placement::Memory => "xezim-gpu-interp-memory",
                        }),
                        source: wgpu::ShaderSource::Wgsl(wgsl_source.into()),
                    },
                    wgpu::ShaderRuntimeChecks::unchecked(),
                )
            };

            let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if read_only {
                        wgpu::BufferBindingType::Storage { read_only: true }
                    } else {
                        wgpu::BufferBindingType::Storage { read_only: false }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            // The Memory kernel binds one extra plane (the per-lane settle
            // snapshot); wgpu rejects bind-group entries the shader never
            // touches, so the layout is built per placement.
            let mut bgl_entries: Vec<wgpu::BindGroupLayoutEntry> = vec![
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ];
            bgl_entries.extend([
                storage(1, true),
                storage(2, true),
                    storage(3, false),
                    storage(4, false),
                    storage(5, false),
                    storage(6, false),
                    storage(7, false),
                    storage(8, true),
                    storage(9, true),
                    storage(10, true),
                    storage(11, true),
                    storage(12, true),
                    storage(13, false),
                    storage(14, true),
                    storage(15, false),
                    // Unknown-mask (X/Z) plane mirrors, Memory kernel only.
                    // On the two-state path these bindings point at a
                    // one-word zero dummy; no mask plane is allocated,
                    // uploaded or read back.
                    storage(16, false),
                    storage(17, false),
                    storage(18, false),
                    storage(19, false),
                    storage(20, false),
                    storage(21, false),
                ]);
            if placement == Placement::Memory {
                bgl_entries.push(storage(22, false));
            }
            // Both kernels execute the settle loop over the topological comb
            // order (binding 23); an empty order selects the legacy block-id
            // path inside the shader via `n_comb == 0`.
            bgl_entries.push(storage(23, true));
            // Wavefront pruning: packed read-only tables + per-lane dirty
            // bitmap (both placements).
            bgl_entries.extend([storage(24, true), storage(25, false)]);
            if placement == Placement::Memory {
                // Sparse packed-RAM page table (binding 27), Memory kernel only.
                bgl_entries.push(storage(27, false));
            }
            if placement == Placement::Private {
                // Private kernel keeps its layered-settle snapshot planes in
                // a storage buffer (binding 26) instead of a private array:
                // the private-storage thread stack is at the Metal limit.
                bgl_entries.push(storage(26, false));
            }
            let bgl = g
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("xezim-gpu-bgl"),
                    entries: &bgl_entries,
                });
            let layout = g
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("xezim-gpu-pl"),
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                });
            let pipeline = g
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("xezim-gpu-pipeline"),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
            slot.replace(Arc::new(PlacedPipeline {
                _module: module,
                _bgl: bgl,
                _layout: layout,
                pipeline,
            }));
            (slot.clone().expect("cached pipeline"), false)
        }
    }
    };
    let pipeline = &cached.pipeline;
    let pipeline_time = pipeline_start.elapsed();

    // Capture device-side failures (OOM, validation, internal) instead of
    // letting a failed allocation/submission surface as stale buffer contents.
    let scope_oom = g.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let scope_val = g.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let scope_int = g.device.push_error_scope(wgpu::ErrorFilter::Internal);
    let upload_start = Instant::now();
    use wgpu::util::DeviceExt;
    let buf = |label: &str, data: &[u32]| {
        g.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
    };

    let insn_buf = buf("xezim-insns", &insns);
    let block_buf = buf("xezim-blocks", &blocks);

    // Lane state lives in one buffer that survives across chunks.
    // Per-lane arrays are stored lane-fastest: word `i` of lane `l` lives at
    // `i * nl + l`, so a warp's 32 lanes touch adjacent words (coalesced
    // transactions). The kernel mirrors this layout via `lidx(i)`.
    let ss = sig_stride as usize;
    let mut sig_image = vec![0u32; nl * ss];
    // Fill lane blocks of 32: each word write is one contiguous 128-byte line
    // while each lane's init image is still read sequentially.
    let provided = init.len().min(nl);
    let mut lane0 = 0usize;
    while lane0 < provided {
        let lane1 = (lane0 + 32).min(provided);
        let rows = lane1 - lane0;
        let common = init[lane0..lane1]
            .iter()
            .map(|img| img.len().min(ss))
            .min()
            .unwrap_or(0);
        for i in 0..common {
            let base = i * nl + lane0;
            for k in 0..rows {
                sig_image[base + k] = init[lane0 + k][i];
            }
        }
        for k in 0..rows {
            let image = &init[lane0 + k];
            let len = image.len().min(ss);
            for i in common..len {
                sig_image[i * nl + lane0 + k] = image[i];
            }
        }
        lane0 = lane1;
    }
    // Apply each signal's per-word width mask so a lane started from a wide
    // literal still begins in-domain: top word masked, higher words cleared.
    // Rows are lane-contiguous in the transposed image, so each non-trivial
    // mask is one contiguous sweep instead of per-lane scattered writes.
    for meta in &program.signals {
        for word in 0..meta.words {
            let live = meta.width - (meta.words - 1) * 32;
            let mask = if word + 1 < meta.words {
                u32::MAX
            } else if live >= 32 {
                u32::MAX
            } else {
                (1u32 << live) - 1
            };
            if mask != u32::MAX {
                let row = (meta.offset + word) as usize * nl;
                for v in &mut sig_image[row..row + nl] {
                    *v &= mask;
                }
            }
        }
    }

    // Compact previous-value bitmaps for clock/reset edge detection. Each
    // lane has a known-LSB plane followed by an X/Z-history plane, allowing
    // X->0/X->1 transitions to follow Verilog edge semantics.
    let edge_plane_words = (edge_words / 2) as usize;
    let mut edge_image = vec![0u32; nl * edge_words as usize];
    if event_mode {
        for lane in 0..nl {
            for sig in 0..n_sigs as usize {
                let meta = &program.signals[sig];
                let offset = meta.offset as usize;
                let unknown = program.four_state
                    && sig_xz_image
                        .get(offset * nl + lane)
                        .copied()
                        .unwrap_or(0)
                        != 0;
                let word = sig >> 5;
                let bit = 1u32 << (sig & 31);
                if unknown {
                    edge_image[(edge_plane_words + word) * nl + lane] |= bit;
                } else if (sig_image[offset * nl + lane] & 1) != 0 {
                    edge_image[word * nl + lane] |= bit;
                }
            }
        }
    }

    let dummy_mask_buf = g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("xezim-mask-dummy"),
        contents: bytemuck::cast_slice(&[0u32]),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let sig_buf = g
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("xezim-sigs"),
            contents: bytemuck::cast_slice(if sig_image.is_empty() {
                &[0u32]
            } else {
                &sig_image
            }),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
    let reg_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("xezim-regs"),
        size: (lanes as u64 * program.num_regs as u64).max(1) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let wreg_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("xezim-wregs"),
        size: (lanes as u64 * wreg_stride as u64).max(1) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let nba_lane_words = {
        let mut w = program.nba_cap as u64 * entry_words as u64;
        if placement == Placement::Memory {
            w += program.nba_index_words() as u64;
        }
        w
    };
    let nba_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("xezim-nba"),
        size: (lanes as u64 * nba_lane_words).max(1) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let meta_buf = g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("xezim-sig-meta"),
        contents: bytemuck::cast_slice(if meta_words.is_empty() {
            &[0u32]
        } else {
            &meta_words
        }),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    // A narrow program has no constant pool; the binding still needs a non-empty
    // storage buffer, so allocate one zero word.
    let const_words: &[u32] = &program.const_words;
    let const_buf = g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("xezim-const"),
        contents: bytemuck::cast_slice(if const_words.is_empty() {
            &[0u32]
        } else {
            const_words
        }),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let jump_words: &[u32] = &program.jump_words;
    let jump_buf = g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("xezim-jump"),
        contents: bytemuck::cast_slice(if jump_words.is_empty() {
            &[0u32]
        } else {
            jump_words
        }),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let elem_words: &[u32] = &program.elem_words;
    let elem_buf = g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("xezim-elem"),
        contents: bytemuck::cast_slice(if elem_words.is_empty() {
            &[0u32]
        } else {
            elem_words
        }),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let mem_meta_buf = g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("xezim-mem-meta"),
        contents: bytemuck::cast_slice(if mem_meta_words.is_empty() {
            &[0u32]
        } else {
            &mem_meta_words
        }),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    // Sparse packed-RAM image: the shared init image at [0..mem_stride),
    // then per-lane page pools of `ram_pool_stride` words. Only the init
    // region is uploaded; pools start zeroed and allocate on first write.
    let ram_words = program.mem_stride as u64 + lanes as u64 * ram_pool_stride as u64;
    let mem_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("xezim-mem"),
        size: ram_words.max(1) * 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if program.mem_stride > 0 {
        g.queue
            .write_buffer(&mem_buf, 0, bytemuck::cast_slice(&program.mem_init));
    }
    // Page table + per-lane allocated-page counts: `ram_pages` slot entries
    // (0xFFFFFFFF = page untouched) followed by the count.
    let mut ram_tables_init: Vec<u32> = Vec::new();
    if ram_pages > 0 {
        // Lane-fastest page table: entry e of lane l at e * nl + l. Every
        // lane's slot entries start empty (0xFFFFFFFF) and its count starts 0,
        // so the transposed init is just `ram_pages` all-ones rows then one
        // zero row.
        ram_tables_init = vec![0xFFFF_FFFFu32; nl * ram_pages as usize];
        ram_tables_init.resize(nl * (ram_pages as usize + 1), 0);
    }
    let ram_tables_buf = buf(
        "xezim-ram-tables",
        if ram_tables_init.is_empty() {
            &[0u32]
        } else {
            &ram_tables_init[..]
        },
    );
    let command_buf = g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("xezim-commands"),
        contents: bytemuck::cast_slice(if command_words.is_empty() {
            &[0u32]
        } else {
            &command_words
        }),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let failure_image = vec![0u32; lanes as usize * failure_stride as usize];
    let failure_buf = g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("xezim-check-failures"),
        contents: bytemuck::cast_slice(&failure_image),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
    });
    let info_words = vec![0u32; lanes as usize * 3];
    let info_buf = g
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("xezim-lane-info"),
            contents: bytemuck::cast_slice(&info_words),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
    let param_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("xezim-params"),
        size: std::mem::size_of::<Params>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // Unknown-mask plane buffers. On the two-state path all four bindings share
    // this one-word zero dummy; the kernel must not index a mask array then.
    let sig_xz_buf = if program.four_state {
        if sig_xz_image.is_empty() {
            g.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("xezim-sigs-xz"),
                size: 4,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        } else {
            g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("xezim-sigs-xz"),
                contents: bytemuck::cast_slice(&sig_xz_image),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
        }
    } else {
        dummy_mask_buf.clone()
    };
    let regs_xz_words = lanes as u64 * program.narrow_reg_xz_words() as u64;
    let regs_xz_buf = if program.four_state {
        g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("xezim-regs-xz"),
            size: regs_xz_words.max(1) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    } else {
        dummy_mask_buf.clone()
    };
    let mem_xz_buf = if program.four_state {
        let b = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("xezim-mem-xz"),
            size: ram_words.max(1) * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if program.mem_stride > 0 {
            g.queue
                .write_buffer(&b, 0, bytemuck::cast_slice(&program.mem_xz_init));
        }
        b
    } else {
        dummy_mask_buf.clone()
    };
    let nba_xz_words = lanes as u64 * program.nba_stride() as u64;
    let nba_xz_buf = if program.four_state {
        g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("xezim-nba-xz"),
            size: nba_xz_words.max(1) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    } else {
        dummy_mask_buf.clone()
    };
    // Wide-bank mirror mirrors one mask word per wide value word; it starts
    // zero (register masks have no seed image) and lives device-side only.
    let wregs_xz_words = lanes as u64 * program.wreg_xz_stride() as u64;
    let wregs_xz_buf = if program.four_state {
        g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("xezim-wregs-xz"),
            size: wregs_xz_words.max(1) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    } else {
        dummy_mask_buf.clone()
    };
    let edge_buf = if event_mode {
        g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("xezim-edge-state"),
            contents: bytemuck::cast_slice(&edge_image),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        })
    } else {
        dummy_mask_buf.clone()
    };
    // Per-lane settle snapshot plane (Memory kernel). One word per signal
    // image word per lane; contents are written at the top of every settle
    // pass, so zero initialization is fine.
    // Four-state programs keep a second shadow plane for the X/Z mask at
    // offset `sig_stride` so net-change convergence covers mask-only edits.
    let settle_planes: u64 = if program.four_state { 2 } else { 1 };
    let settle_buf = if placement == Placement::Memory {
        g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("xezim-settle-shadow"),
            size: (lanes as u64 * sig_stride as u64 * settle_planes * 4).max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    } else {
        dummy_mask_buf.clone()
    };
    // Comb-block settle order for the layered settle (both placements). An
    // empty order binds a one-word zero buffer and `n_comb == 0` keeps the
    // legacy block-id order inside the kernel.
    let order_buf = g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("xezim-settle-order"),
        contents: bytemuck::cast_slice(if program.settle_order.is_empty() {
            &[0u32]
        } else {
            &program.settle_order
        }),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    // Wavefront pruning tables (both placements): layer grouping CSR, block
    // read sets, dynamic-read and cycle-member bitmaps, plus the per-lane
    // dirty bitmap pair (dirty + dirty_next, zero-initialized).
    let table_buf = |label: &'static str, words: &Vec<u32>| {
        g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(if words.is_empty() {
                &[0u32]
            } else {
                words
            }),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        })
    };
    // Pack the six read-only pruning tables into one storage buffer: the
    // WebGPU per-stage buffer-binding limit (29 on this adapter) leaves no
    // room for one binding each, so segment offsets ride in Params instead.
    let mut prune_tables: Vec<u32> = Vec::new();
    let t_layer_off = prune_tables.len() as u32;
    prune_tables.extend_from_slice(&program.layer_block_offs);
    let t_layer_blocks = prune_tables.len() as u32;
    prune_tables.extend_from_slice(&program.layer_blocks);
    let t_reads_offs = prune_tables.len() as u32;
    prune_tables.extend_from_slice(&program.block_reads_offs);
    let t_reads = prune_tables.len() as u32;
    prune_tables.extend_from_slice(&program.block_reads);
    let t_dyn_bits = prune_tables.len() as u32;
    prune_tables.extend_from_slice(&program.dynamic_read_bits);
    let t_cyc_bits = prune_tables.len() as u32;
    prune_tables.extend_from_slice(&program.cycle_member_bits);
    let t_word_readers_offs = prune_tables.len() as u32;
    prune_tables.extend_from_slice(&program.word_readers_offs);
    let t_word_readers = prune_tables.len() as u32;
    prune_tables.extend_from_slice(&program.word_readers);
    let t_block_layer = prune_tables.len() as u32;
    prune_tables.extend_from_slice(&program.block_layer);
    // Per-layer cyclic-member bitmap: derived once here so the kernels do not
    // re-scan each layer's block list on every lane and pass.
    let t_layer_cyclic = prune_tables.len() as u32;
    let n_layers_t = program.max_comb_layer.max(1);
    let mut layer_cyclic = vec![0u32; ((n_layers_t + 31) / 32) as usize];
    for l in 0..program.max_comb_layer as usize {
        let lo = program
            .layer_block_offs
            .get(l)
            .copied()
            .unwrap_or(0) as usize;
        let hi = program
            .layer_block_offs
            .get(l + 1)
            .copied()
            .unwrap_or(0) as usize;
        let mut cyc = false;
        for &b in program.layer_blocks.get(lo..hi).unwrap_or(&[]) {
            let bi = b as usize;
            if (program.cycle_member_bits.get(bi / 32).copied().unwrap_or(0) >> (bi % 32)) & 1 != 0
            {
                cyc = true;
                break;
            }
        }
        if cyc {
            layer_cyclic[l / 32] |= 1u32 << (l % 32);
        }
    }
    prune_tables.extend_from_slice(&layer_cyclic);
    let prune_buf = table_buf("xezim-prune-tables", &prune_tables);
    let dirty_words_u32 = ((sig_stride + 31) / 32).max(1);
    // Per-lane regions: dirty, dirty_next (unused), snap-touched,
    // sparse dirty-word list + length, active-block seen bitmap,
    // per-layer active block count, per-layer compressed active block list.
    let active_seen_words = (program.blocks.len() as u32 + 31) / 32;
    let d_touch_summary = dirty_words_u32;
    let d_dirty_list = dirty_words_u32 * 3;
    // Sparse list stores plane-word indices (0..sig_stride), one per bit.
    let d_dirty_len = d_dirty_list + sig_stride;
    let d_active_seen = d_dirty_len + 1;
    let d_layer_len = d_active_seen + active_seen_words;
    let d_layer_blocks = d_layer_len + program.max_comb_layer;
    let dirty_stride = d_layer_blocks + program.layer_blocks.len() as u32;
    let dirty_init = vec![0u32; lanes as usize * dirty_stride as usize];
    let dirty_buf = g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("xezim-prune-dirty"),
        contents: bytemuck::cast_slice(&dirty_init),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
    });
    // Private kernel layered-settle snapshot planes (binding 26): [snap |
    // snap_x] per lane, sig_stride words each.
    let priv_snap_buf = if placement == Placement::Private {
        g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("xezim-priv-settle-snap"),
            size: (lanes as u64 * sig_stride as u64 * 2 * 4).max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    } else {
        dummy_mask_buf.clone()
    };

    let mut bind_group_entries: Vec<wgpu::BindGroupEntry> = vec![
        wgpu::BindGroupEntry {
            binding: 0,
            resource: param_buf.as_entire_binding(),
        },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: insn_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: block_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: sig_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: reg_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: nba_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: info_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wreg_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: meta_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: const_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: jump_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: elem_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: mem_meta_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: mem_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 14,
                resource: command_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 15,
                resource: failure_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 16,
                resource: sig_xz_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 17,
                resource: regs_xz_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 18,
                resource: mem_xz_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 19,
                resource: nba_xz_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 20,
                resource: wregs_xz_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 21,
                resource: edge_buf.as_entire_binding(),
            },
        ];
    if placement == Placement::Memory {
        bind_group_entries.push(wgpu::BindGroupEntry {
            binding: 22,
            resource: settle_buf.as_entire_binding(),
        });
    }
    bind_group_entries.push(wgpu::BindGroupEntry {
        binding: 23,
        resource: order_buf.as_entire_binding(),
    });
    bind_group_entries.push(wgpu::BindGroupEntry {
        binding: 24,
        resource: prune_buf.as_entire_binding(),
    });
    bind_group_entries.push(wgpu::BindGroupEntry {
        binding: 25,
        resource: dirty_buf.as_entire_binding(),
    });
    if placement == Placement::Memory {
        bind_group_entries.push(wgpu::BindGroupEntry {
            binding: 27,
            resource: ram_tables_buf.as_entire_binding(),
        });
    }
    if placement == Placement::Private {
        bind_group_entries.push(wgpu::BindGroupEntry {
            binding: 26,
            resource: priv_snap_buf.as_entire_binding(),
        });
    }
    let bind_group = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("xezim-gpu-bg"),
        layout: &cached._bgl,
        entries: &bind_group_entries,
    });
    let upload_time = upload_start.elapsed();
    let dispatch_start = Instant::now();

    let chunk = chunk_cycles.max(1);
    let mut done = 0u32;
    while done < cycles {
        let this = (cycles - done).min(chunk);
        let params = Params {
            n_lanes: lanes,
            n_cycles: this,
            n_blocks,
            n_insns: (insns.len() / INSN_WORDS) as u32,
            n_regs: program.num_regs,
            n_sigs,
            nba_cap: program.nba_cap,
            max_settle: program.max_settle,
            n_clocked,
            base_cycle: done,
            sig_stride,
            reg_words: program.reg_words,
            mem_stride,
            n_commands: commands.len() as u32,
            n_checks,
            four_state: u32::from(program.four_state),
            event_mode: u32::from(event_mode),
            // XEZIM_NO_TOPO matches the refcpu revert switch: force the
            // legacy block-id settle inside the kernels.
            n_comb: if std::env::var_os("XEZIM_NO_TOPO").is_some() {
                0
            } else {
                program.settle_order.len() as u32
            },
            n_prune: u32::from(prune_enabled(program)),
            max_comb_layer: program.max_comb_layer,
            dirty_words: dirty_words_u32,
            dirty_stride,
            t_layer_off,
            t_layer_blocks,
            t_reads_offs,
            t_reads,
            t_dyn_bits,
            t_cyc_bits,
            t_word_readers_offs,
            t_word_readers,
            t_block_layer,
            active_seen_words,
            d_dirty_list,
            d_dirty_len,
            d_active_seen,
            d_layer_len,
            d_layer_blocks,
            private_regs: layout.private_regs,
            ram_pages,
            ram_quota,
            ram_pool_stride,
            d_touch_summary,
            nba_words: program.nba_plane_words(),
            nba_ht_base: if placement == Placement::Memory {
                program.nba_cap * entry_words
            } else {
                0
            },
            nba_ht_size: if placement == Placement::Memory {
                program.nba_ht_size()
            } else {
                0
            },
            nba_home_base: if placement == Placement::Memory {
                program.nba_cap * entry_words + program.nba_ht_size()
            } else {
                0
            },
            t_layer_cyclic,
        };
        g.queue
            .write_buffer(&param_buf, 0, bytemuck::bytes_of(&params));

        let mut enc = g
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("xezim-gpu-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("xezim-gpu-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(lanes.div_ceil(workgroup), 1, 1);
        }
        g.queue.submit(Some(enc.finish()));
        done += this;
    }
    let dispatch_time = dispatch_start.elapsed();
    let readback_start = Instant::now();

    // Read back the final signal image, packed RAM image, and per-lane outcomes.
    // Unknown-mask segments are appended after the failure image and exist only
    // on the four-state path; the two-state stage size, segment order and
    // `BatchResult` two-state fields are unchanged.
    let sig_bytes = sig_image.len() as u64 * 4;
    let info_bytes = lanes as u64 * 3 * 4;
    let failure_bytes = failure_image.len() as u64 * 4;
    let sig_xz_bytes = if program.four_state {
        sig_xz_image.len() as u64 * 4
    } else {
        0
    };
    let ram_tables_bytes = if ram_pages > 0 {
        lanes as u64 * (ram_pages as u64 + 1) * 4
    } else {
        0
    };
    // Phase A: pull the page table first (small) so the pool copy can be
    // limited to pages that at least one lane allocated. Slots are allocated
    // sequentially from 0 and untouched slots are zero on device, so copying
    // only the first `used_pool_stride` words per lane is lossless.
    let ram_tables_raw: Vec<u32> = if ram_tables_bytes > 0 {
        let tstage = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("xezim-readback-tables"),
            size: ram_tables_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = g
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("xezim-gpu-readback-tables"),
            });
        enc.copy_buffer_to_buffer(&ram_tables_buf, 0, &tstage, 0, ram_tables_bytes);
        g.queue.submit(Some(enc.finish()));
        let slice = tstage.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        g.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::Device(format!("device poll: {e:?}")))?;
        rx.recv()
            .map_err(|e| GpuError::Device(format!("map_async channel: {e}")))?
            .map_err(|e| GpuError::Device(format!("map_async: {e:?}")))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| GpuError::Device(format!("get_mapped_range: {e:?}")))?;
        let v: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        tstage.unmap();
        v
    } else {
        Vec::new()
    };
    let max_used_pages = if ram_pages > 0 {
        let counts =
            &ram_tables_raw[ram_pages as usize * nl..(ram_pages as usize + 1) * nl];
        counts
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .min(ram_quota)
    } else {
        0
    };
    let used_pool_stride = (max_used_pages as usize * RAM_PAGE_WORDS as usize)
        .min(ram_pool_stride as usize);
    let ram_pool_bytes = nl as u64 * used_pool_stride as u64 * 4;
    let ram_pool_xz_bytes = if program.four_state {
        ram_pool_bytes
    } else {
        0
    };
    let stage = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("xezim-readback"),
        size: sig_bytes
            + info_bytes
            + failure_bytes
            + sig_xz_bytes
            + ram_pool_bytes
            + ram_pool_xz_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = g
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("xezim-gpu-readback"),
        });
    let mut off = 0u64;
    enc.copy_buffer_to_buffer(&sig_buf, 0, &stage, off, sig_bytes);
    off += sig_bytes;
    enc.copy_buffer_to_buffer(&info_buf, 0, &stage, off, info_bytes);
    off += info_bytes;
    enc.copy_buffer_to_buffer(&failure_buf, 0, &stage, off, failure_bytes);
    off += failure_bytes;
    if program.four_state {
        enc.copy_buffer_to_buffer(&sig_xz_buf, 0, &stage, off, sig_xz_bytes);
        off += sig_xz_bytes;
    }
    if ram_pool_bytes > 0 {
        // Used pool prefix only: shared init is already on the host and the
        // untouched pool suffix is zero on device.
        enc.copy_buffer_to_buffer(
            &mem_buf,
            program.mem_stride as u64 * 4,
            &stage,
            off,
            ram_pool_bytes,
        );
        off += ram_pool_bytes;
    }
    if ram_pool_xz_bytes > 0 {
        enc.copy_buffer_to_buffer(
            &mem_xz_buf,
            program.mem_stride as u64 * 4,
            &stage,
            off,
            ram_pool_xz_bytes,
        );
        off += ram_pool_xz_bytes;
    }
    g.queue.submit(Some(enc.finish()));

    let slice = stage.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    g.device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| GpuError::Device(format!("device poll: {e:?}")))?;
    rx.recv()
        .map_err(|e| GpuError::Device(format!("map_async channel: {e}")))?
        .map_err(|e| GpuError::Device(format!("map_async: {e:?}")))?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|e| GpuError::Device(format!("get_mapped_range: {e:?}")))?;
    let words: &[u32] = bytemuck::cast_slice(&mapped);
    // Device state is linearized lane-fastest; un-transpose into the
    // lane-major host `BatchResult` view. 32x32 tiles keep both the strided
    // source rows and the strided destination rows cache-resident.
    let untranspose = |raw: &[u32], words_per_lane: usize| -> Vec<u32> {
        const TILE: usize = 32;
        let mut out = vec![0u32; nl * words_per_lane];
        let mut w0 = 0usize;
        while w0 < words_per_lane {
            let w1 = (w0 + TILE).min(words_per_lane);
            let mut l0 = 0usize;
            while l0 < nl {
                let l1 = (l0 + TILE).min(nl);
                for w in w0..w1 {
                    let src = &raw[w * nl + l0..w * nl + l1];
                    for (k, &v) in src.iter().enumerate() {
                        out[(l0 + k) * words_per_lane + w] = v;
                    }
                }
                l0 = l1;
            }
            w0 = w1;
        }
        out
    };
    let signals = untranspose(&words[..sig_image.len()], ss);
    let mut pos = sig_image.len();
    let info = &words[pos..pos + info_words.len()];
    pos += info_words.len();
    let failure_words = &words[pos..pos + failure_image.len()];
    pos += failure_image.len();
    let signals_xz = if program.four_state {
        let v = untranspose(
            &words[pos..pos + sig_xz_image.len()],
            program.sig_xz_stride() as usize,
        );
        pos += sig_xz_image.len();
        Some(v)
    } else {
        None
    };
    let ram_pool = if ram_pool_bytes > 0 {
        let v = untranspose(&words[pos..pos + nl * used_pool_stride], used_pool_stride);
        pos += nl * used_pool_stride;
        v
    } else {
        Vec::new()
    };
    let ram_pool_xz = if ram_pool_xz_bytes > 0 {
        let v = untranspose(&words[pos..pos + nl * used_pool_stride], used_pool_stride);
        pos += nl * used_pool_stride;
        Some(v)
    } else {
        None
    };
    let ram_tables = if ram_tables_bytes > 0 {
        let entries = ram_pages as usize + 1;
        untranspose(&ram_tables_raw, entries)
    } else {
        Vec::new()
    };
    let mut outcomes = Vec::with_capacity(lanes as usize);
    let mut check_failures: Vec<Vec<CheckFailure>> = Vec::with_capacity(lanes as usize);
    for lane in 0..nl {
        // Lane info and failure records are stored lane-fastest too.
        outcomes.push(LaneOutcome {
            status: info[lane],
            fault_pc: info[nl + lane],
            cycles: info[2 * nl + lane],
        });
        let count = failure_words[lane] as usize;
        let mut lane_failures = Vec::with_capacity(count);
        for index in 0..count {
            let record = 1 + index * FAILURE_WORDS as usize;
            let f = |k: usize| failure_words[(record + k) * nl + lane];
            lane_failures.push(CheckFailure {
                cycle: f(0),
                signal: f(1),
                word: f(2),
                expected: f(3),
                actual: f(4),
                mask: f(5),
            });
        }
        check_failures.push(lane_failures);
    }
    drop(mapped);
    stage.unmap();
    let readback_time = readback_start.elapsed();
    // Pop the scopes in reverse order; any captured error fails the batch.
    let mut device_error: Option<wgpu::Error> = None;
    for scope in [scope_int, scope_val, scope_oom] {
        if let Some(e) = pollster::block_on(scope.pop()) {
            device_error.get_or_insert(e);
        }
    }
    if let Some(e) = device_error {
        return Err(GpuError::Device(format!("GPU batch failed: {e}")));
    }
    // A lane that ran and returned OK must have advanced at least one cycle;
    // status OK with zero cycles means the device silently dropped the work.
    if outcomes
        .iter()
        .any(|o| o.status == super::refcpu::ST_OK && o.cycles == 0)
    {
        return Err(GpuError::Device(format!(
            "GPU kernel made no progress for at least one of {lanes} lanes over {cycles} cycles"
        )));
    }
    let timing = BatchTiming {
        init: g.init_time,
        pipeline: pipeline_time,
        pipeline_hit,
        upload: upload_time,
        dispatch: dispatch_time,
        readback: readback_time,
        total: batch_start.elapsed(),
    };

    Ok((
        BatchResult {
            lanes: outcomes,
            signals,
            sig_stride,
            mem_stride,
            ram_init: program.mem_init.clone(),
            ram_init_xz: if program.four_state {
                Some(program.mem_xz_init.clone())
            } else {
                None
            },
            ram_tables,
            ram_pool,
            ram_pages,
            ram_quota,
            ram_pool_stride: used_pool_stride as u32,
            check_failures,
            signals_xz,
            ram_pool_xz,
            timing,
        },
        g.info.clone(),
    ))
}

fn private_fits(program: &Program) -> bool {
    let nba_words = program.nba_cap * program.nba_entry_words();
    program.signals.len() as u32 <= MAX_SIGS
        && program.num_regs <= MAX_REGS
        && program.nba_cap <= NBA_CAP
        && program.sig_stride <= PRIVATE_SIG_WORDS
        && program.wreg_stride() <= PRIVATE_WREG_WORDS
        && nba_words <= PRIVATE_NBA_WORDS
}

fn is_clocked(b: &Block) -> bool {
    matches!(b.kind, super::ir::BlockKind::Clocked)
}
