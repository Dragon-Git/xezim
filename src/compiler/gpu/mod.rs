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

pub mod ir;
pub mod lower;
pub mod refcpu;

#[cfg(feature = "gpu")]
pub mod driver;

/// The device interpreter, compiled into the binary so a shipped build never
/// depends on a runtime file path.
pub const SHADER: &str = include_str!("shader.wgsl");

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
    /// Human-readable capability summary, used by the CLI and the report.
    pub fn capability_report(&self) -> String {
        let clocked = self.program.clocked_blocks().count();
        let comb = self.program.comb_blocks().count();
        let mut out = String::new();
        out.push_str(&format!(
            "gpu backend: {} blocks admitted ({} clocked, {} comb), {} instructions, {} signals, \
             {} registers/lane\n",
            clocked + comb,
            clocked,
            comb,
            self.program.insns.len(),
            self.program.signals.len(),
            self.program.num_regs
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

#[cfg(test)]
mod tests {
    use super::SHADER;

    /// The kernel must parse as WGSL in-tree: a syntax error has to fail here,
    /// with naga's line number, instead of surfacing as an opaque validation
    /// panic from inside the driver.
    #[test]
    fn shader_parses() {
        let module = match naga::front::wgsl::parse_str(SHADER) {
            Ok(m) => m,
            Err(e) => panic!("WGSL parse error: {}", e.emit_to_string(SHADER)),
        };
        // Parsing alone would accept a shader the driver then rejects (wrong
        // binding types, uniform layout, entry point signature), so validate
        // the module the way `create_shader_module` will.
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        if let Err(e) = validator.validate(&module) {
            panic!("WGSL validation error: {e:?}");
        }
    }
}
