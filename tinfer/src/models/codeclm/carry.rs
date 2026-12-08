//! What a stream's next sentence continues from: the text and the audio of the sentence
//! before it. Its prompt then reads as one text whose first sentence is already said, so the
//! voice goes on as it was instead of starting again from the reference.

use super::native::{BEGIN_CODE, CODEBOOKS};
use super::serve::Serve;
use super::shared::Request;
use crate::Result;
use crate::gpu::{Event, Pinned};

/// The most rows of audio a unit carries, thirty seconds: about what the longest sentence the
/// engine sends makes. After a longer unit the next starts from the reference, so its prompt
/// leaves its table room for its own audio.
pub(super) const CARRY_ROWS: usize = 750;

pub(super) struct Carry {
    /// The unit's voice and the styles open where it ended.
    delivery: (String, Vec<String>),
    /// The unit's text.
    pub ids: Vec<i32>,
    /// The last token of each of its words, for the next unit's word pointer.
    pub words: Vec<usize>,
    rows: Pinned<i32>,
    /// Rows of `rows` that are the unit's audio.
    pub count: usize,
    /// Marks the end of the copy of `rows` from the device.
    copied: Event,
}

impl Carry {
    /// Whether `request` goes on as the unit ended: in its voice, with the same styles open.
    /// After a style closes or the voice changes, audio said the old way would pull the new
    /// unit back into it, so that unit starts from the reference.
    pub fn continued_by(&self, request: &Request) -> bool {
        request.params.carry && self.delivery.0 == request.voice && self.delivery.1 == request.opens
    }

    /// The unit's rows under the delay pattern, up to where its first codebook ended. A unit
    /// that itself continued one has, where a stream's first rows hold the begin code, the
    /// end of the audio before it; that is no part of this unit, so the begin code goes back.
    pub fn codes(&self) -> Result<Vec<[i32; CODEBOOKS]>> {
        self.copied.wait()?;
        let rows = self.rows.values()[..self.count * CODEBOOKS].chunks_exact(CODEBOOKS).enumerate();
        Ok(rows.map(|(row, codes)| std::array::from_fn(|codebook| if codebook > row { BEGIN_CODE } else { codes[codebook] })).collect())
    }
}

impl Serve {
    /// Whether `request` continues a unit that is still being generated.
    pub(super) fn follows(&self, request: &Request) -> bool {
        request.params.carry && self.takes.iter().any(|take| take.stream == request.stream)
    }

    /// The prompt rows `request` gets before its own text: what its stream carries, when
    /// it asks to continue.
    pub(super) fn carried_rows(&self, request: &Request) -> usize {
        let carry = self.carried.get(&request.stream).filter(|carry| carry.continued_by(request));
        carry.map_or(0, |carry| self.frame.shift(carry.ids.len()) + carry.count)
    }

    /// Keeps the take at `position`, whose last chunk is leaving, for its stream's next
    /// unit: its text, and a copy of its rows queued behind the steps that recorded them.
    pub(super) fn keep(&mut self, position: usize) -> Result<()> {
        let take = &self.takes[position];
        // The rows after the first codebook's end code only close the other codebooks.
        let count = take.rows.saturating_sub(CODEBOOKS - 1);
        self.carried.remove(&take.stream);
        if !take.carry || count == 0 || count > CARRY_ROWS {
            return Ok(());
        }
        let mut rows = Pinned::new(self.lm.context, CARRY_ROWS * CODEBOOKS)?;
        self.state.read_rows_later(&mut self.lm, take.slot(), &mut rows, count)?;
        let carry = Carry { delivery: take.delivery.clone(), ids: take.ids.clone(), words: take.words.clone(), rows, count, copied: self.lm.mark_event()? };
        self.carried.insert(take.stream, carry);
        Ok(())
    }
}
