//! A voice: a reference recording as the model reads it, the tokens of what it says and the
//! delayed codes of how it sounds. Every request of the voice continues from this prefix.

use std::fs;
use std::path::Path;

use crate::models::codeclm::native::{CODEBOOK_SIZE, CODEBOOKS, PAGE, TABLE_PAGES};
use crate::models::tinf::{integers, tensors};
use crate::{Error, Result};

pub(super) struct Voice {
    /// The prompt up to the reference codes, special tokens included.
    pub tokens: Vec<i32>,
    /// The reference's rows of codes under the delay pattern.
    pub codes: Vec<[i32; CODEBOOKS]>,
}

impl Voice {
    pub fn read(path: &Path) -> Result<Self> {
        let invalid = |reason: &str| Error::Validation(format!("invalid codeclm voice {}: {reason}", path.display()));
        let bytes = fs::read(path).map_err(|error| Error::Validation(error.to_string()))?;
        let tensors = tensors(&bytes).ok_or_else(|| invalid("not a TINF file"))?;
        let column = |name: &str| tensors.get(name).and_then(integers).ok_or_else(|| invalid(&format!("no int32 {name} tensor")));
        let (tokens, codes) = (column("tokens")?, column("codes")?);
        if tokens.is_empty() || tokens.iter().any(|token| *token < 0) {
            return Err(invalid("tokens must be token ids"));
        }
        if codes.is_empty() || codes.len() % CODEBOOKS != 0 || codes.iter().any(|code| !(0..CODEBOOK_SIZE as i32).contains(code)) {
            return Err(invalid("codes must be rows of eight codes"));
        }
        let codes = codes.chunks_exact(CODEBOOKS).map(|row| row.try_into().expect("eight codes a row")).collect::<Vec<_>>();
        // A table lists no more pages, and a prefix must be listed whole.
        if tokens.len() + codes.len() > TABLE_PAGES * PAGE {
            return Err(invalid(&format!("a voice is at most {} tokens and rows", TABLE_PAGES * PAGE)));
        }
        Ok(Self { tokens, codes })
    }

    /// Positions the voice takes as a prefix.
    pub fn length(&self) -> usize {
        self.tokens.len() + self.codes.len()
    }
}
