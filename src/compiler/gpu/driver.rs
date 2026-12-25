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

use super::ir::{Block, INSN_WORDS, Program};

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
    Empty(&'static str),
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuError::NoAdapter(m) => write!(f, "no usable GPU adapter: {m}"),
            GpuError::Device(m) => write!(f, "GPU device creation failed: {m}"),
            GpuError::Shader(m) => write!(f, "GPU shader/pipeline error: {m}"),
            GpuError::Limits(m) => write!(f, "GPU resource limit: {m}"),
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
    /// `lanes * n_sigs` words, lane-major.
    pub signals: Vec<u32>,
    pub n_sigs: u32,
}

impl BatchResult {
    pub fn lane_signals(&self, lane: usize) -> &[u32] {
        let n = self.n_sigs as usize;
        &self.signals[lane * n..(lane + 1) * n]
    }
}

/// Run `lanes` independent instances of `program` for `cycles` cycles each.
///
/// `init` supplies each lane's initial signal image (`n_sigs` words); missing
/// lanes start from zero. `chunk_cycles` bounds one dispatch so a long run
/// cannot trip a driver watchdog and so progress is observable.
pub fn run_batch(
    program: &Program,
    init: &[Vec<u32>],
    lanes: u32,
    cycles: u32,
    chunk_cycles: u32,
) -> Result<(BatchResult, AdapterInfo), GpuError> {
    let g = gpu()?;
    if lanes == 0 || cycles == 0 {
        return Err(GpuError::Empty("zero lanes or zero cycles"));
    }
    if program.blocks.is_empty() {
        return Err(GpuError::Empty("program has no blocks"));
    }
    let n_sigs = program.signals.len() as u32;
    // The kernel keeps a lane's whole image in private memory; these are its
    // array bounds, and exceeding them is a refusal, never a truncation.
    if n_sigs > crate::compiler::gpu::ir::MAX_SIGS {
        return Err(GpuError::Limits(format!(
            "{n_sigs} signals exceed the kernel's private image ({} signals)",
            crate::compiler::gpu::ir::MAX_SIGS
        )));
    }
    if program.num_regs > crate::compiler::gpu::ir::MAX_REGS {
        return Err(GpuError::Limits(format!(
            "{} registers per lane exceed the kernel's private window ({} regs)",
            program.num_regs,
            crate::compiler::gpu::ir::MAX_REGS
        )));
    }
    if program.nba_cap * 2 > 128 {
        return Err(GpuError::Limits(format!(
            "NBA capacity {} exceeds the kernel's private queue (64 entries)",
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
    let need_sigs = lanes as u64 * n_sigs as u64;
    let need_regs = lanes as u64 * program.num_regs as u64;
    let need_nba = lanes as u64 * program.nba_cap as u64 * 2;
    let need_insn = program.insn_words().len() as u64;
    let need_block = program.block_words().len() as u64;
    for (what, need) in [
        ("signals", need_sigs),
        ("registers", need_regs),
        ("nba", need_nba),
        ("instructions", need_insn),
        ("blocks", need_block),
    ] {
        if need > limit_words {
            return Err(GpuError::Limits(format!(
                "{what}: need {need} words, adapter allows {limit_words}"
            )));
        }
    }

    let insns = program.insn_words();
    let blocks = program.block_words();
    let widths = program.sig_widths();

    let shader = g.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("xezim-gpu-interp"),
        source: wgpu::ShaderSource::Wgsl(super::SHADER.into()),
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
    let mut sig_image = vec![0u32; lanes as usize * n_sigs as usize];
    for (lane, image) in init.iter().enumerate().take(lanes as usize) {
        let n = image.len().min(n_sigs as usize);
        sig_image[lane * n_sigs as usize..lane * n_sigs as usize + n].copy_from_slice(&image[..n]);
    }
    // Apply each signal's width mask so a lane started from a wide literal
    // still begins in-domain.
    for lane in 0..lanes as usize {
        for (sig, w) in widths.iter().enumerate() {
            let mask = if *w >= 32 { u32::MAX } else { (1u32 << *w) - 1 };
            sig_image[lane * n_sigs as usize + sig] &= mask;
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
    let nba_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("xezim-nba"),
        size: (lanes as u64 * program.nba_cap as u64 * 2).max(1) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let info_buf = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("xezim-lane-info"),
        size: (lanes as u64 * 3).max(1) * 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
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
            reserved0: 0,
            reserved1: 0,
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
            n_sigs,
        },
        g.info.clone(),
    ))
}

fn is_clocked(b: &Block) -> bool {
    matches!(b.kind, super::ir::BlockKind::Clocked)
}
