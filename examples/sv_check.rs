//! Dev helper: elaborate an SV file and print the device capability report.
//!
//! `cargo run --features gpu --example sv_check -- file.sv [cycles]`
#![cfg(feature = "gpu")]

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("path to a .sv file");
    let src = std::fs::read_to_string(&path).expect("read");
    match xezim::simulate(&src, 0) {
        Ok(mut sim) => {
            sim.prepare_gpu_time_zero();
            if let Some(name) = args.next() {
                println!("t0 {name} = {:?}", sim.get_signal(&name));
            }
            let design = sim.gpu_design();
            println!("{}", design.capability_report());
            for (what, why) in &design.rejected {
                println!("rejected {what}: {why}");
            }
        }
        Err(e) => println!("ELAB ERROR: {e}"),
    }
}
