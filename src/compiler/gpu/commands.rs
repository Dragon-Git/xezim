//! Preloaded per-cycle stimulus and checker commands for one regression lane.
//!
//! These records are host-side batch input in the current slice: the static
//! [`Program`](super::ir::Program) remains unchanged, and the scalar oracle
//! applies pokes before a clocked block and evaluates checks after the cycle
//! settles. Device-buffer encoding is added only after the oracle semantics and
//! manifest differential are closed.

use super::ir::Program;

/// One preloaded lane command.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Command {
    /// Replace the selected bits of a signal word at the start of `cycle`.
    Poke {
        cycle: u32,
        signal: u32,
        word: u32,
        value: u32,
        mask: u32,
    },
    /// Compare the selected bits of a signal word after `cycle` settles.
    Check {
        cycle: u32,
        signal: u32,
        word: u32,
        expected: u32,
        mask: u32,
    },
}

impl Command {
    /// 0 for a poke, 1 for a check; part of the canonical command hash.
    pub fn kind(&self) -> u32 {
        match self {
            Command::Poke { .. } => 0,
            Command::Check { .. } => 1,
        }
    }

    pub fn cycle(&self) -> u32 {
        match self {
            Command::Poke { cycle, .. } | Command::Check { cycle, .. } => *cycle,
        }
    }

    pub fn signal(&self) -> u32 {
        match self {
            Command::Poke { signal, .. } | Command::Check { signal, .. } => *signal,
        }
    }

    pub fn word(&self) -> u32 {
        match self {
            Command::Poke { word, .. } | Command::Check { word, .. } => *word,
        }
    }

    pub fn mask(&self) -> u32 {
        match self {
            Command::Poke { mask, .. } | Command::Check { mask, .. } => *mask,
        }
    }

    /// Value stored by a poke, or expected value stored by a check.
    pub fn value(&self) -> u32 {
        match self {
            Command::Poke { value, .. } => *value,
            Command::Check { expected, .. } => *expected,
        }
    }

    /// Canonical six-word record for hashing or later device encoding.
    pub fn words(&self) -> [u32; 6] {
        [self.kind(), self.cycle(), self.signal(), self.word(), self.value(), self.mask()]
    }
}

/// A failed expected-value comparison captured by the host oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CheckFailure {
    pub cycle: u32,
    pub signal: u32,
    pub word: u32,
    pub expected: u32,
    pub actual: u32,
    pub mask: u32,
}

fn top_word_mask(width: u32, word: u32) -> u32 {
    let bits = width.saturating_sub(word * 32);
    if bits >= 32 {
        u32::MAX
    } else if bits == 0 {
        0
    } else {
        (1u32 << bits) - 1
    }
}

/// Validate command bounds, masks and masked values against the program and
/// requested cycle count. Commands may share a cycle; pokes precede checks.
pub fn validate(program: &Program, commands: &[Command], cycles: u32) -> Result<(), String> {
    if cycles == 0 {
        return Err("command batch has zero cycles".to_string());
    }
    for (index, cmd) in commands.iter().enumerate() {
        let cycle = cmd.cycle();
        if cycle >= cycles {
            return Err(format!(
                "command {index} targets cycle {cycle} but the batch has {cycles} cycles"
            ));
        }
        let signal = cmd.signal() as usize;
        let meta = program
            .signals
            .get(signal)
            .ok_or_else(|| format!("command {index} targets unknown signal {signal}"))?;
        let word = cmd.word() as usize;
        if word >= meta.words as usize {
            return Err(format!(
                "command {index} targets word {word} of signal {signal}, which has {} words",
                meta.words
            ));
        }
        let mask = cmd.mask();
        if mask == 0 {
            return Err(format!("command {index} has an empty comparison/poke mask"));
        }
        let usable = mask & top_word_mask(meta.width, cmd.word());
        if usable != mask {
            return Err(format!(
                "command {index} mask includes bits outside signal {signal} word {word}"
            ));
        }
        if cmd.value() & !mask != 0 {
            return Err(format!(
                "command {index} stores bits outside its selected mask"
            ));
        }
    }
    Ok(())
}
