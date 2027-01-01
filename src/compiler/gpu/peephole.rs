//! Compile-time peephole optimization on one block's device instruction stream.
//!
//! Runs immediately after [`super::lower::lower_block`] and before the program
//! is packed into device buffers. Every rewrite is a local, semantics-preserving
//! transformation on adjacent instructions:
//!
//! * Fuse the highest-frequency pairs emitted by the two-state lowerer into a
//!   single instruction record (`Const2`, `ConstLoadSig`, `ConstStore`,
//!   `SigStore`, `LoadSigBrNz`). Each fusion removes one instruction fetch, one
//!   `switch op` dispatch, and (for store pairs) a redundant register read.
//! * Fold a constant directly feeding `BrFalse`/`BrNz` into an unconditional
//!   jump or a dead branch.
//! * Drop the trailing `Halt`: `run_block` already returns `ST_OK` when `pc`
//!   reaches `block.len`, so the explicit opcode is redundant.
//!
//! Branch targets (both block-local PC fields and `jump_words` entries) are
//! remapped through a PC map so a jump to the second instruction of a fused
//! pair lands *after* the fused instruction, skipping neither side effects nor
//! extra work. A pair is never fused when its second instruction is a branch
//! target.

use std::collections::HashSet;

use super::ir::{Insn, Op};

/// PC field holding a block-local target for each control-flow opcode.
fn pc_field(op: Op) -> Option<usize> {
    match op {
        Op::Jmp => Some(0),
        Op::BrFalse | Op::BrNz => Some(1),
        Op::BrSigFalse => Some(2),
        Op::CaseJmp => Some(3),
        _ => None,
    }
}

/// `None` = no fusion; `Some(Some(insn))` = emit one fused instruction;
/// `Some(None)` = emit nothing (dead constant branch).
type Fusion = Option<Option<Insn>>;

fn fuse_pair(a: Insn, b: Insn) -> Fusion {
    match (Op::from_code(a.op), Op::from_code(b.op)) {
        // Const d1,v1; Const d2,v2 -> Const2
        (Some(Op::Const), Some(Op::Const)) => Some(Some(Insn::new(
            Op::Const2,
            [a.f[0], a.f[1], b.f[0], b.f[1], 0],
        ))),
        // Const d1,v1; LoadSig d2,sig -> ConstLoadSig
        (Some(Op::Const), Some(Op::LoadSig)) => Some(Some(Insn::new(
            Op::ConstLoadSig,
            [a.f[0], a.f[1], b.f[0], b.f[1], 0],
        ))),
        // Const d,v; Store sig,d,mask -> ConstStore
        (Some(Op::Const), Some(Op::Store)) if a.f[0] == b.f[1] => Some(Some(Insn::new(
            Op::ConstStore,
            [a.f[0], a.f[1], b.f[0], b.f[2], 0],
        ))),
        // LoadSig d,sig; Store sig2,d,mask -> SigStore
        (Some(Op::LoadSig), Some(Op::Store)) if a.f[0] == b.f[1] => Some(Some(Insn::new(
            Op::SigStore,
            [a.f[0], a.f[1], b.f[0], b.f[2], 0],
        ))),
        // LoadSig d,sig; BrNz d,t -> LoadSigBrNz
        (Some(Op::LoadSig), Some(Op::BrNz)) if a.f[0] == b.f[0] => Some(Some(Insn::new(
            Op::LoadSigBrNz,
            [a.f[0], a.f[1], b.f[1], 0, 0],
        ))),
        // Const d,v; BrFalse/BrNz d,t -> constant branch fold
        (Some(Op::Const), Some(Op::BrFalse)) if a.f[0] == b.f[0] => {
            if a.f[1] == 0 {
                Some(Some(Insn::new(Op::Jmp, [b.f[1], 0, 0, 0, 0])))
            } else {
                Some(None)
            }
        }
        (Some(Op::Const), Some(Op::BrNz)) if a.f[0] == b.f[0] => {
            if a.f[1] != 0 {
                Some(Some(Insn::new(Op::Jmp, [b.f[1], 0, 0, 0, 0])))
            } else {
                Some(None)
            }
        }
        _ => None,
    }
}

/// Optimize one block's instruction stream in place, remapping `jump_words`
/// (the block's slice of the program-wide case-jump pool) to match.
pub(crate) fn optimize(insns: &mut Vec<Insn>, jump_words: &mut [u32]) {
    let old_len = insns.len();
    if old_len == 0 {
        return;
    }

    // Collect every PC that can be reached by a jump, so we never fuse away an
    // entry point.
    let mut targets: HashSet<u32> = HashSet::new();
    for insn in insns.iter() {
        if let Some(field) = pc_field(Op::from_code(insn.op).unwrap_or(Op::Nop)) {
            targets.insert(insn.f[field]);
        }
    }
    for &t in jump_words.iter() {
        targets.insert(t);
    }

    let mut remap = vec![0u32; old_len + 1];
    let mut out = Vec::with_capacity(old_len);
    let mut i = 0usize;
    while i < old_len {
        remap[i] = out.len() as u32;
        let a = insns[i];
        let fusion = if i + 1 < old_len && !targets.contains(&((i + 1) as u32)) {
            fuse_pair(a, insns[i + 1])
        } else {
            None
        };
        match fusion {
            None => {
                out.push(a);
                i += 1;
            }
            Some(fused) => {
                if let Some(insn) = fused {
                    out.push(insn);
                }
                // A jump to the second instruction of the pair must land after
                // the fused instruction (or after the deleted dead branch).
                remap[i + 1] = out.len() as u32;
                i += 2;
            }
        }
    }
    remap[old_len] = out.len() as u32;

    // The trailing Halt is redundant: run_block returns ST_OK on pc >= len.
    // Leave `remap[old_len]` pointing at the pre-pop len so any jump to the
    // former Halt (or one-past-the-end) exits the fetch loop directly.
    if out.last().is_some_and(|i| i.op == Op::Halt.code()) {
        out.pop();
    }

    let fallback = out.len() as u32;
    for insn in &mut out {
        if let Some(field) = pc_field(Op::from_code(insn.op).unwrap_or(Op::Nop)) {
            let t = insn.f[field] as usize;
            insn.f[field] = remap.get(t).copied().unwrap_or(fallback);
        }
    }
    for t in jump_words.iter_mut() {
        let idx = *t as usize;
        *t = remap.get(idx).copied().unwrap_or(fallback);
    }

    *insns = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuses_const_pairs_and_remaps_branch_targets() {
        // 0: Const r0,1   -> fused with 1: Const r1,2 into Const2
        // 2: LoadSig r2,s -> fused with 3: Store s2,r2,m into SigStore
        // 4: BrFalse r0, 6 (target 6 = trailing Halt)
        // 5: Halt (removed)
        let mut insns = vec![
            Insn::new(Op::Const, [0, 1, 0, 0, 0]),
            Insn::new(Op::Const, [1, 2, 0, 0, 0]),
            Insn::new(Op::LoadSig, [2, 7, 0, 0, 0]),
            Insn::new(Op::Store, [8, 2, 0xff, 0, 0]),
            Insn::new(Op::BrFalse, [0, 6, 0, 0, 0]),
            Insn::new(Op::Halt, [0; 5]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        assert_eq!(insns.len(), 3);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::Const2));
        assert_eq!(insns[0].f, [0, 1, 1, 2, 0]);
        assert_eq!(Op::from_code(insns[1].op), Some(Op::SigStore));
        assert_eq!(insns[1].f, [2, 7, 8, 0xff, 0]);
        // Target 6 (one past old end) maps to pre-pop len = 4, so the fetch
        // loop exits immediately (4 >= new len 3), matching the former Halt.
        assert_eq!(Op::from_code(insns[2].op), Some(Op::BrFalse));
        assert_eq!(insns[2].f[1], 4);
    }

    #[test]
    fn never_fuses_a_branch_target_second_instruction() {
        let mut insns = vec![
            Insn::new(Op::Const, [0, 1, 0, 0, 0]),
            Insn::new(Op::Const, [1, 2, 0, 0, 0]),
            Insn::new(Op::Jmp, [1, 0, 0, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        assert_eq!(insns.len(), 3);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::Const));
        assert_eq!(Op::from_code(insns[1].op), Some(Op::Const));
    }

    #[test]
    fn folds_constant_branch() {
        // Const 0; BrFalse is an unconditional jump.
        let mut insns = vec![
            Insn::new(Op::Const, [0, 0, 0, 0, 0]),
            Insn::new(Op::BrFalse, [0, 3, 0, 0, 0]),
            Insn::new(Op::Halt, [0; 5]),
            Insn::new(Op::Const, [1, 9, 0, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        // [Jmp, original Halt, Const]; the jump to old pc=3 is remapped to 2.
        assert_eq!(insns.len(), 3);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::Jmp));
        assert_eq!(insns[0].f[0], 2);
        assert_eq!(Op::from_code(insns[1].op), Some(Op::Halt));
        assert_eq!(Op::from_code(insns[2].op), Some(Op::Const));

        // Const 1; BrFalse is dead code.
        let mut insns = vec![
            Insn::new(Op::Const, [0, 1, 0, 0, 0]),
            Insn::new(Op::BrFalse, [0, 3, 0, 0, 0]),
            Insn::new(Op::Halt, [0; 5]),
            Insn::new(Op::Const, [1, 9, 0, 0, 0]),
        ];
        let mut jumps = Vec::new();
        optimize(&mut insns, &mut jumps);
        // The original Halt at pc=2 remains inline; the dead branch is gone
        // and a jump to pc=3 lands on the Const at remapped pc=2.
        assert_eq!(insns.len(), 2);
        assert_eq!(Op::from_code(insns[0].op), Some(Op::Halt));
        assert_eq!(Op::from_code(insns[1].op), Some(Op::Const));
        assert_eq!(insns[1].f[1], 9);
    }
}
