//! Optional wgpu regression backend.
//!
//! The backend runs many independent instances of one elaborated design on the
//! GPU, at the cycle level, for the synthesizable subset that
//! [`ir::Reject`] does not exclude. It never replaces the interpreter: the
//! CPU path stays the default and the correctness oracle.
//!
//! Layering:
//!
//! * [`ir`] — device program format (fixed-width records, `u32` domain).
//! * [`lower`] — two-state primitive stream → device records, whole-block
//!   admission.
//! * [`driver`] — wgpu device/buffer/dispatch plumbing (feature `gpu`).
//! * `extract` — `Simulator` side: which blocks, which clock, which signals.
//!
//! The full contract, capability boundary and staged plan live in
//! `docs/wgpu-backend-plan.md`.

pub mod commands;
pub mod ir;
pub mod layer;
pub mod lower;
pub mod manifest;
pub mod peephole;
pub mod refcpu;

#[cfg(feature = "gpu")]
pub mod driver;

/// The device interpreter, compiled into the binary so a shipped build never
/// depends on a runtime file path.
///
/// This is the *private-memory* kernel: each lane stages its signal image,
/// register window and NBA queue into per-thread arrays. Fast per access, but
/// the private footprint caps how many lanes a workgroup can keep resident.
pub const SHADER: &str = include_str!("shader.wgsl");

/// The *device-memory* kernel: identical interpreter, but lane state is
/// addressed in place through `lane * stride` slices of the storage buffers,
/// so nothing per-thread but a handful of scalars is live. Every dependent
/// read becomes a device-memory round trip instead.
pub const SHADER_MEM: &str = include_str!("shader_mem.wgsl");

/// A compiled, admitted design ready for `driver::run_batch`.
#[derive(Clone, Debug)]
pub struct Design {
    pub program: ir::Program,
    /// Signal names, parallel to `program.signals`.
    pub names: Vec<String>,
    /// Blocks the backend refused, with the reason. Never empty silently:
    /// the capability report surfaces it.
    pub rejected: Vec<(String, String)>,
    /// Notes that constrain what a matching result means (e.g. the single
    /// clock domain the schedule assumes).
    pub notes: Vec<String>,
}

impl Design {
    /// `None` when the design may be dispatched; otherwise the first admission
    /// reason a driver must report instead of running an unsupported program.
    pub fn admission_error(&self) -> Option<String> {
        if let Some((what, why)) = self.rejected.first() {
            return Some(format!("{what}: {why}"));
        }
        self.program.validate().err()
    }

    /// Human-readable capability summary, used by the CLI and the report.
    pub fn capability_report(&self) -> String {
        let clocked = self.program.clocked_blocks().count();
        let comb = self.program.comb_blocks().count();
        let mut out = String::new();
        out.push_str(&format!(
            "gpu backend: {} blocks admitted ({} clocked, {} comb), {} instructions, {} signals, \
             {} registers/lane, {} NBA slots/lane\n",
            clocked + comb,
            clocked,
            comb,
            self.program.insns.len(),
            self.program.signals.len(),
            self.program.num_regs,
            self.program.nba_cap
        ));
        if !self.rejected.is_empty() {
            out.push_str(&format!("{} block(s) rejected:\n", self.rejected.len()));
            for (what, why) in &self.rejected {
                out.push_str(&format!("  - {what}: {why}\n"));
            }
        }
        for note in &self.notes {
            out.push_str(&format!("note: {note}\n"));
        }
        out
    }
}

#[cfg(feature = "gpu")]
impl Design {
    /// Reject designs the admission pass refused before any lane is dispatched.
    pub fn ensure_admitted(&self) -> Result<(), driver::GpuError> {
        match self.admission_error() {
            Some(err) => Err(driver::GpuError::Rejected(err)),
            None => Ok(()),
        }
    }

    /// [`driver::run_batch`] after [`Self::ensure_admitted`].
    pub fn run_batch(
        &self,
        init: &[Vec<u32>],
        lanes: u32,
        cycles: u32,
        chunk_cycles: u32,
    ) -> Result<(driver::BatchResult, driver::AdapterInfo), driver::GpuError> {
        self.ensure_admitted()?;
        driver::run_batch(&self.program, init, lanes, cycles, chunk_cycles)
    }

    /// [`driver::run_batch_with`] after [`Self::ensure_admitted`].
    pub fn run_batch_with(
        &self,
        init: &[Vec<u32>],
        lanes: u32,
        cycles: u32,
        chunk_cycles: u32,
        placement: driver::Placement,
    ) -> Result<(driver::BatchResult, driver::AdapterInfo), driver::GpuError> {
        self.ensure_admitted()?;
        driver::run_batch_with(&self.program, init, lanes, cycles, chunk_cycles, placement)
    }

    /// [`driver::run_batch_with_commands`] after [`Self::ensure_admitted`].
    pub fn run_batch_with_commands(
        &self,
        init: &[Vec<u32>],
        lanes: u32,
        cycles: u32,
        chunk_cycles: u32,
        placement: driver::Placement,
        commands: &[commands::Command],
    ) -> Result<(driver::BatchResult, driver::AdapterInfo), driver::GpuError> {
        self.ensure_admitted()?;
        driver::run_batch_with_commands(
            &self.program,
            init,
            lanes,
            cycles,
            chunk_cycles,
            placement,
            commands,
        )
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::{SHADER, SHADER_MEM};

    /// The kernel must parse as WGSL in-tree: a syntax error has to fail here,
    /// with naga's line number, instead of surfacing as an opaque validation
    /// panic from inside the driver.
    #[test]
    fn shader_parses() {
        for (name, src) in [("shader.wgsl", SHADER), ("shader_mem.wgsl", SHADER_MEM)] {
            // The driver bakes design-dependent constants into the source
            // before creating the shader module, so validate the specialized
            // form for both two-state and four-state designs.
            for four in [0u32, 1u32] {
                let specialized = src
                    .replace("@XEZIM_FOUR_STATE@", &four.to_string())
                    .replace("@XEZIM_OLDW_WORDS@", "2")
                    .replace("@XEZIM_PRIVATE_REGS@", "1")
                    .replace("@XEZIM_PRIVATE_REGS_ON@", "1")
                    .replace("@XEZIM_PRUNE_ON@", "1")
                    .replace("@XEZIM_EVENT_MODE@", "0")
                    .replace("@XEZIM_REG_WORDS@", "1");
                let module = match naga::front::wgsl::parse_str(&specialized) {
                    Ok(m) => m,
                    Err(e) => panic!(
                        "{name} (four={four}): WGSL parse error: {}",
                        e.emit_to_string(&specialized)
                    ),
                };
                let mut validator = naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                );
                if let Err(e) = validator.validate(&module) {
                    panic!("{name} (four={four}): WGSL validation error: {e:?}");
                }
            }
        }
    }
}
