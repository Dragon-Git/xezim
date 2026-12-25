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

use std::sync::OnceLock;

use super::ir::{
    Block, INSN_WORDS, NBA_CAP, MAX_REGS, MAX_SIG_WORDS, MAX_SIGS, MAX_WIDTH,
    PRIVATE_NBA_WORDS, PRIVATE_SIG_WORDS, PRIVATE_WREG_WORDS, Program,
};
use super::Design;

/// Status word values, mirrored from `shader.wgsl`.
pub const ST_OK: u32 = 0;
pub const ST_FAULT: u32 = 1;
pub const ST_SETTLE: u32 = 2;
pub const ST_NBA_OVERFLOW: u32 = 3;
pub const ST_DIVERGED: u32 = 4;

const WORKGROUP: u32 = 64;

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
}

static GPU: OnceLock<Result<Gpu, String>> = OnceLock::new();

fn gpu() -> Result<&'static Gpu, GpuError> {
    let cell = GPU.get_or_init(|| {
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
    reserved0: u32,
    reserved1: u32,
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

    pub fn describe(&self) -> &'static str {
        match self.status {
            ST_OK => "ok",
            ST_FAULT => "fault (bad opcode, divide by zero, or hostile index)",
            ST_SETTLE => "combinational logic did not settle",
            ST_NBA_OVERFLOW => "nonblocking queue overflow",
            ST_DIVERGED => "instruction budget exhausted inside one block",
            _ => "unknown status",
        }
    }
}

/// Result of a batch run: the final signal image for every lane plus its
/// status.
pub struct BatchResult {
    pub lanes: Vec<LaneOutcome>,
    /// `lanes * sig_stride` words, lane-major (one `u32` word per signal bit chunk).
    pub signals: Vec<u32>,
    /// Words in one lane's signal image (`Program::sig_stride`).
    pub sig_stride: u32,
}

impl BatchResult {
    pub fn lane_signals(&self, lane: usize) -> &[u32] {
        let n = self.sig_stride as usize;
        &self.signals[lane * n..(lane + 1) * n]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

pub fn run_batch(
    program: &Program,
    init: &[Vec<u32>],
    lanes: u32,
    cycles: u32,
    chunk_cycles: u32,
) -> Result<(BatchResult, AdapterInfo), GpuError> {
    let placement = if private_fits(program) {
        Placement::Private
    } else {
        Placement::Memory
    };
    run_batch_with(program, init, lanes, cycles, chunk_cycles, placement)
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
    let g = gpu()?;
    if lanes == 0 || cycles == 0 {
        return Err(GpuError::Empty("zero lanes or zero cycles"));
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

    // Storage-buffer sizing: refuse rather than silently truncate lanes.
    let words = |bytes: u64| bytes / 4;
    let limit_words = words(g.info.max_storage_buffer);
    let need_sigs = lanes as u64 * sig_stride as u64;
    let need_regs = lanes as u64 * program.num_regs as u64;
    let need_wregs = lanes as u64 * wreg_stride as u64;
    let need_nba = lanes as u64 * program.nba_cap as u64 * entry_words as u64;
    let need_insn = program.insn_words().len() as u64;
    let need_block = program.block_words().len() as u64;
    let need_const = program.const_words.len() as u64;
    let need_jump = program.jump_words.len() as u64;
    let need_elem = program.elem_words.len() as u64;
    let need_meta = n_sigs as u64 * 2u64;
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
    ] {
        if need > limit_words {
            return Err(GpuError::Limits(format!(
                "{what}: need {need} words, adapter allows {limit_words}"
            )));
        }
    }

    let insns = program.insn_words();
    let blocks = program.block_words();
    let mut meta_words: Vec<u32> = Vec::with_capacity(n_sigs as usize * 2);
    for meta in &program.signals {
        meta_words.push(meta.offset);
        meta_words.push(meta.words);
    }

    let shader = g.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(match placement {
            Placement::Private => "xezim-gpu-interp-private",
            Placement::Memory => "xezim-gpu-interp-memory",
        }),
        source: wgpu::ShaderSource::Wgsl(placement.source().into()),
    });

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
    let bgl = g
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("xezim-gpu-bgl"),
            entries: &[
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
            ],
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
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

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
    let mut sig_image = vec![0u32; lanes as usize * sig_stride as usize];
    for (lane, image) in init.iter().enumerate().take(lanes as usize) {
        let n = image.len().min(sig_stride as usize);
        let base = lane * sig_stride as usize;
        sig_image[base..base + n].copy_from_slice(&image[..n]);
    }
    // Apply each signal's per-word width mask so a lane started from a wide
    // literal still begins in-domain: top word masked, higher words cleared.
    for lane in 0..lanes as usize {
        let base = lane * sig_stride as usize;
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
                let idx = base + (meta.offset + word) as usize;
                sig_image[idx] &= mask;
            }
        }
    }

    let sig_buf = g
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("xezim-sigs"),
            contents: bytemuck::cast_slice(&sig_image),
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
    let nba_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("xezim-nba"),
        size: (lanes as u64 * program.nba_cap as u64 * entry_words as u64).max(1) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let meta_buf = buf("xezim-sig-meta", &meta_words);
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

    let bind_group = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("xezim-gpu-bg"),
        layout: &bgl,
        entries: &[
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
        ],
    });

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
            reserved0: sig_stride,
            reserved1: program.reg_words,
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
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(lanes.div_ceil(WORKGROUP), 1, 1);
        }
        g.queue.submit(Some(enc.finish()));
        done += this;
    }

    // Read back the final signal image and per-lane outcomes.
    let sig_bytes = sig_image.len() as u64 * 4;
    let info_bytes = lanes as u64 * 3 * 4;
    let stage = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("xezim-readback"),
        size: sig_bytes + info_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = g
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("xezim-gpu-readback"),
        });
    enc.copy_buffer_to_buffer(&sig_buf, 0, &stage, 0, sig_bytes);
    enc.copy_buffer_to_buffer(&info_buf, 0, &stage, sig_bytes, info_bytes);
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
    let signals = words[..sig_image.len()].to_vec();
    let info = &words[sig_image.len()..];
    let mut outcomes = Vec::with_capacity(lanes as usize);
    for lane in 0..lanes as usize {
        outcomes.push(LaneOutcome {
            status: info[lane * 3],
            fault_pc: info[lane * 3 + 1],
            cycles: info[lane * 3 + 2],
        });
    }
    drop(mapped);
    stage.unmap();

    Ok((
        BatchResult {
            lanes: outcomes,
            signals,
            sig_stride,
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
