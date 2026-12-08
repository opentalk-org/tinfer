//! One unit being spoken: its text in the pool, the rows of codes sampled so far, and how much
//! of their audio has been handed out.

use std::ops::Range;

use super::align::Pointer;
use super::native::{CODEBOOKS, PAGE, TABLE_PAGES};
use super::sampling::{Delay, Random, frames};
use crate::{Alignment, AlignmentType};

/// The most rows a unit generates: 82 seconds.
const MAX_ROWS: usize = 2048;
/// Rows a unit may generate before any for its text, and for each text token. Speech takes
/// about five rows a token; the allowance leaves room for slow delivery and pauses, and stops
/// a unit that never samples the end code.
const BASE_ROWS: usize = 64;
const ROWS_PER_TOKEN: usize = 20;
/// Frames decoded before a chunk's first, so its start continues the audio before it.
const CONTEXT: usize = 8;
/// The newest frames are held back until the frames after them exist: the decoder's output
/// for a frame depends on what follows it.
const HOLD: usize = 4;
/// Frames in a unit's first chunk, so its first audio leaves early.
const FIRST: usize = 4;
/// The most frames in a later chunk; until then a chunk is as long as all sent before it, so
/// a listener who started at the first chunk never waits while generation keeps ahead.
const EVERY: usize = 50;

/// A prompt in the pool: a table, the pages it lists so far, and the tokens it starts with.
pub(super) struct Track {
    pub table: usize,
    pub pages: Vec<u32>,
    pub tokens: Vec<i32>,
    /// Tokens already written to the pool.
    pub filled: usize,
    /// Positions written, tokens and rows.
    pub length: usize,
}

impl Track {
    pub fn new(table: usize, tokens: Vec<i32>) -> Self {
        Self { table, pages: Vec::new(), tokens, filled: 0, length: 0 }
    }

    /// The most pages the track ever lists, for a unit of at most `rows` rows.
    pub fn most_pages(&self, rows: usize) -> usize {
        (self.tokens.len() + rows).div_ceil(PAGE)
    }
}

/// Frames of a take to decode and the part of them to hand out.
pub(super) struct Window {
    /// The frames decoded, with left context.
    pub decoded: Range<usize>,
    /// The frames handed out, as frames of the take.
    pub sent: Range<usize>,
    /// The take's last audio.
    pub last: bool,
}

pub(super) struct Take {
    pub unit: u64,
    pub text: String,
    pub alignment: AlignmentType,
    /// Where the take is in its words, when it reports timings.
    pub pointer: Option<Pointer>,
    /// The cached voice the take continues from, and its length in positions.
    pub voice: usize,
    pub prefix_length: usize,
    /// The unit's text as written, tags included.
    pub tagged: Track,
    /// The text without its tags, when tags are guided: both tracks are fed the same rows, and
    /// the rows are sampled from how the two tracks' predictions differ.
    pub plain: Option<Track>,
    pub guidance: f32,
    pub temperature: f32,
    pub top_k: usize,
    pub random: Random,
    pub delay: Delay,
    pub rows: Vec<[i32; CODEBOOKS]>,
    /// The row sampled last, which the next pass feeds back; none while the text fills in.
    pub next: Option<[i32; CODEBOOKS]>,
    /// More rows follow.
    pub live: bool,
    /// Frames handed out.
    pub emitted: usize,
}

/// The most rows a unit of `tokens` prompt tokens generates.
pub(super) fn row_limit(tokens: usize) -> usize {
    (BASE_ROWS + ROWS_PER_TOKEN * tokens).min(MAX_ROWS).min(TABLE_PAGES * PAGE - tokens)
}

impl Take {
    pub fn tracks(&mut self) -> impl Iterator<Item = &mut Track> {
        std::iter::once(&mut self.tagged).chain(&mut self.plain)
    }

    pub fn row_limit(&self) -> usize {
        row_limit(self.tagged.tokens.len())
    }

    /// Pages the take may still ask for.
    pub fn reserved(&self) -> usize {
        let rows = self.row_limit();
        std::iter::once(&self.tagged).chain(&self.plain).map(|track| track.most_pages(rows) - track.pages.len()).sum()
    }

    /// The timings of a window's audio.
    pub fn timings(&self, window: &Window) -> Option<Alignment> {
        self.pointer.as_ref()?.alignment(self.alignment, &self.text, &window.sent, window.last)
    }

    /// The next chunk of audio, once enough new frames are settled.
    pub fn window(&self) -> Option<Window> {
        let complete = frames(self.rows.len());
        let last = !self.live;
        let settled = if last { complete } else { complete.saturating_sub(HOLD) };
        let fresh = settled.saturating_sub(self.emitted);
        let due = match self.emitted {
            0 => fresh >= FIRST,
            emitted => fresh >= EVERY.min(emitted),
        };
        (last || due).then(|| Window { decoded: self.emitted.saturating_sub(CONTEXT)..complete, sent: self.emitted..settled, last })
    }
}

#[cfg(test)]
mod tests {
    use super::{Take, Track, row_limit};
    use crate::models::codeclm::sampling::{Delay, Random};

    fn take(rows: usize, emitted: usize, live: bool) -> Take {
        Take {
            unit: 0,
            text: String::new(),
            alignment: crate::AlignmentType::None,
            pointer: None,
            voice: 0,
            prefix_length: 0,
            tagged: Track::new(0, vec![1, 2, 3]),
            plain: None,
            guidance: 1.0,
            temperature: 0.8,
            top_k: 50,
            random: Random::new(1),
            delay: Delay::default(),
            rows: vec![[0; 8]; rows],
            next: None,
            live,
            emitted,
        }
    }

    #[test]
    fn the_first_chunk_leaves_after_four_settled_frames() {
        // 14 rows are 7 frames, 3 of them settled.
        assert!(take(14, 0, true).window().is_none());
        let window = take(15, 0, true).window().unwrap();
        assert_eq!((window.decoded, window.sent, window.last), (0..8, 0..4, false));
    }

    #[test]
    fn a_later_chunk_is_as_long_as_all_before_it_up_to_fifty_frames() {
        assert!(take(7 + 4 + 4 + 3, 4, true).window().is_none());
        assert_eq!(take(7 + 4 + 4 + 4, 4, true).window().unwrap().sent, 4..8);
        assert!(take(7 + 4 + 200 + 49, 200, true).window().is_none());
        let window = take(7 + 4 + 200 + 50, 200, true).window().unwrap();
        assert_eq!((window.decoded, window.sent), (192..254, 200..250));
    }

    #[test]
    fn the_last_chunk_takes_every_frame_left() {
        let window = take(7 + 9, 4, false).window().unwrap();
        assert_eq!((window.decoded, window.sent, window.last), (0..9, 4..9, true));
    }

    #[test]
    fn a_unit_generates_within_its_tokens_allowance_and_its_table() {
        assert_eq!(row_limit(10), 264);
        assert_eq!(row_limit(600), 2048);
    }
}
