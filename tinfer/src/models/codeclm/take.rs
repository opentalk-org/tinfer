//! What the host keeps about a unit being generated: the slots it holds, the text rows still
//! to run, the pages under it and how much of its audio has left.

use std::collections::VecDeque;
use std::ops::Range;
use std::time::Instant;

use super::align::Pointer;
use super::native::{CODEBOOKS, PAGE, Slot, TABLE_PAGES};
use crate::AlignmentType;
use crate::gpu::{Event, Pinned};

/// Frames of left context a codec window decodes before the frames it hands out.
pub(super) const CONTEXT: usize = 8;
/// Frames held back until the frames after them exist, as the codec reads ahead.
pub(super) const HOLD: usize = 4;
/// Frames of a take's first chunk, and the most of a later one.
const FIRST: usize = 4;
const EVERY: usize = 50;
/// Rows a take may generate: a floor for the shortest texts, then so many a token.
const BASE_ROWS: usize = 64;
const ROWS_PER_TOKEN: usize = 20;
pub(super) const MAX_ROWS: usize = 2048;

/// The rows a text of `tokens` tokens may generate after a prompt of `prompt` rows, within
/// what its table holds.
pub(super) fn row_limit(tokens: usize, prompt: usize) -> usize {
    (BASE_ROWS + ROWS_PER_TOKEN * tokens).min(MAX_ROWS).min(TABLE_PAGES * PAGE - prompt - 1)
}

/// One slot of a take: its prompt and how far it is in the pool.
pub(super) struct Track {
    pub slot: usize,
    pub tokens: Vec<i32>,
    /// The audio carried from the unit before, which the prompt goes on with after its
    /// tokens: rows of codes under the delay pattern.
    pub codes: Vec<[i32; CODEBOOKS]>,
    /// The last rows of `codes` that the take itself generated, before its text grew.
    pub own: usize,
    /// Prompt rows handed to a step so far.
    pub filled: usize,
    pub pages: Vec<u32>,
}

impl Track {
    /// Pages for its prompt and the take's `rows` generated rows, within what a table lists.
    pub fn pages_for(&self, rows: usize) -> usize {
        (self.prompt() - self.own + rows).div_ceil(PAGE).min(TABLE_PAGES)
    }

    /// Rows of its prompt.
    pub fn prompt(&self) -> usize {
        self.tokens.len() + self.codes.len()
    }
}

/// What a take's log line says of how it went, noted as it goes.
pub(super) struct Heard {
    pub started: Instant,
    pub first_audio: Option<Instant>,
    /// The sum of its samples' squares and their count: how loud it is over all.
    pub energy: f64,
    pub samples: usize,
    /// How loud its last 80 ms are, before they fade out.
    pub tail: f64,
    /// Its pointer stood so long that the take was let end with words unsaid.
    pub lost: bool,
}

/// Samples of the 80 ms a take's end is judged by.
const TAIL_SAMPLES: usize = 1920;
/// Rows a word takes at the fastest and the slowest a voice speaks: a take outside them
/// skipped words or went on without them.
const PACE: Range<usize> = 3..40;

impl Heard {
    pub fn new() -> Self {
        Self { started: Instant::now(), first_audio: None, energy: 0.0, samples: 0, tail: 0.0, lost: false }
    }

    /// Notes a chunk of the take's audio as it leaves.
    pub fn chunk(&mut self, audio: &[f32]) {
        let energy = |samples: &[f32]| samples.iter().map(|sample| f64::from(*sample).powi(2)).sum::<f64>();
        self.first_audio.get_or_insert_with(Instant::now);
        self.energy += energy(audio);
        self.samples += audio.len();
        let tail = &audio[audio.len().saturating_sub(TAIL_SAMPLES)..];
        self.tail = (energy(tail) / tail.len().max(1) as f64).sqrt();
    }
}

pub(super) struct Take {
    pub heard: Heard,
    pub stream: u64,
    pub unit: u64,
    pub text: String,
    /// The text's tokens, for the stream's next unit to carry.
    pub ids: Vec<i32>,
    /// Whether the stream's next unit continues from this one.
    pub carry: bool,
    /// The voice's name and the styles open where the unit ends: what a unit must start
    /// with to continue from this one.
    pub delivery: (String, Vec<String>),
    pub alignment: AlignmentType,
    /// The adapter its rows run with, held while it runs.
    pub adapter: Option<usize>,
    /// The last token of each of the text's words, for the word pointer of the unit that
    /// continues from this one.
    pub words: Vec<usize>,
    /// Where the take is in its words, when it reports timings or its steering changes.
    pub pointer: Option<Pointer>,
    /// Changes of the tag guidance to come: each holds once so many words are said.
    pub schedule: VecDeque<(usize, f32)>,
    /// Words of the text to say before pausing for more of it; none says it all.
    pub until: Option<usize>,
    /// Kept from ending until its pointer is at its last word.
    pub held: bool,
    /// Rows it may record wherever its pointer stands; its slots' cap is this or less.
    pub limit: usize,
    /// The rows it had when those words were said: its audio stops there until its text grows.
    pub pause: Option<usize>,
    /// Paused with all the audio it can give handed out; it takes no steps.
    pub resting: bool,
    /// Its rows as of its pause, which its longer text is followed by, and the end of their copy.
    pub record: Option<(Pinned<i32>, Event)>,
    /// The text it carries from the unit before, and how its slots sample.
    pub carried: Option<Vec<i32>>,
    pub sampling: Slot,
    /// Times its prompt ran, once and again each time its text grew, and the rows of those runs.
    pub prompts: usize,
    pub prompt_rows: usize,
    pub voice: usize,
    /// The slot that samples, and with guidance the slot of the text without tags after it.
    pub tracks: Vec<Track>,
    /// The turn after whose steps its slots went live; none while its text fills in.
    pub ready: Option<u64>,
    /// Rows recorded, as of the last counters the host saw.
    pub rows: usize,
    /// The counters showed it ended: its frames are all there.
    pub ended: bool,
    /// Its last chunk went to the codec. Until then the loop keeps taking turns, so the
    /// counters are looked at again once a chunk in flight has left.
    pub sealed: bool,
    /// Frames handed to the codec.
    pub emitted: usize,
    /// A codec job holds its next chunk; it asks for no other until that is handed over.
    pub decoding: bool,
    /// The stream closed: its audio goes nowhere and its slots are given back.
    pub cancelled: bool,
}

/// A chunk's frames: `decoded` go through the codec, `sent` of them are handed out.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Window {
    pub decoded: Range<usize>,
    pub sent: Range<usize>,
    pub last: bool,
}

impl Take {
    /// What looks wrong with a finished take, for its log line: words left unsaid, a pointer
    /// that was lost, a take cut at its row limit, an end in the middle of a sound, and a
    /// pace no voice speaks at.
    pub fn suspects(&self) -> Vec<&'static str> {
        let said = self.pointer.as_ref().map(Pointer::said);
        let level = (self.heard.energy / self.heard.samples.max(1) as f64).sqrt();
        let pace = self.rows.saturating_sub(CODEBOOKS - 1) / self.words.len().max(1);
        [
            ("unsaid", said.is_some_and(|said| said < self.words.len())),
            ("lost", self.heard.lost),
            ("runaway", self.rows >= self.sampling.cap as usize),
            ("loud_end", self.heard.tail > 0.25 * level),
            ("pace", !self.words.is_empty() && !PACE.contains(&pace)),
        ]
        .into_iter()
        .filter_map(|(name, wrong)| wrong.then_some(name))
        .collect()
    }

    pub fn slot(&self) -> usize {
        self.tracks[0].slot
    }

    /// The next chunk of audio once enough new frames are settled, from windows of at most
    /// `limit` frames; a longer one is cut and the rest follows.
    pub fn window(&self, limit: usize) -> Option<Window> {
        let first = self.emitted.saturating_sub(CONTEXT);
        let all = self.rows.saturating_sub(CODEBOOKS - 1);
        let complete = all.min(first + limit);
        let last = self.ended && complete == all;
        let settled = if last { complete } else { complete.saturating_sub(HOLD) };
        let fresh = settled.saturating_sub(self.emitted);
        let due = match (self.pause, self.emitted) {
            // A listener who gets less than a first chunk and then the pause runs out of
            // audio before the take goes on, so a take that pauses that early sends nothing.
            (_, 0) => fresh >= FIRST,
            // Nothing follows a pause for a while, so what is settled leaves at once.
            (Some(_), _) => fresh > 0,
            (None, emitted) => fresh >= EVERY.min(emitted),
        };
        (last || due).then(|| Window { decoded: first..complete.max(first + 1), sent: self.emitted..settled.max(self.emitted), last })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::{Heard, Take, Track, Window, row_limit};
    use crate::models::codeclm::native::Slot;
    use crate::AlignmentType;

    fn take(rows: usize, emitted: usize, ended: bool) -> Take {
        Take {
            heard: Heard::new(),
            stream: 0,
            unit: 0,
            text: String::new(),
            ids: Vec::new(),
            carry: false,
            delivery: (String::new(), Vec::new()),
            alignment: AlignmentType::None,
            adapter: None,
            words: Vec::new(),
            pointer: None,
            schedule: VecDeque::new(),
            until: None,
            held: false,
            limit: 0,
            pause: None,
            resting: false,
            record: None,
            carried: None,
            sampling: Slot::default(),
            prompts: 1,
            prompt_rows: 3,
            voice: 0,
            tracks: vec![Track { slot: 0, tokens: vec![1, 2, 3], codes: Vec::new(), own: 0, filled: 3, pages: Vec::new() }],
            ready: Some(0),
            rows,
            ended,
            sealed: false,
            emitted,
            decoding: false,
            cancelled: false,
        }
    }

    #[test]
    fn the_first_chunk_leaves_after_four_settled_frames() {
        assert_eq!(take(14, 0, false).window(96), None);
        assert_eq!(take(15, 0, false).window(96), Some(Window { decoded: 0..8, sent: 0..4, last: false }));
    }

    #[test]
    fn a_later_chunk_is_as_long_as_all_before_it_up_to_fifty_frames() {
        assert_eq!(take(18, 4, false).window(96), None);
        assert_eq!(take(19, 4, false).window(96), Some(Window { decoded: 0..12, sent: 4..8, last: false }));
        assert_eq!(take(160, 100, false).window(96), None);
        assert_eq!(take(161, 100, false).window(96), Some(Window { decoded: 92..154, sent: 100..150, last: false }));
    }

    #[test]
    fn the_last_chunk_takes_every_frame_left() {
        assert_eq!(take(30, 12, true).window(96), Some(Window { decoded: 4..23, sent: 12..23, last: true }));
        assert_eq!(take(7, 0, true).window(96), Some(Window { decoded: 0..1, sent: 0..0, last: true }));
    }

    #[test]
    fn a_paused_take_gives_what_is_settled_and_no_last_chunk() {
        let paused = |rows, emitted| Take { pause: Some(rows), ..take(rows, emitted, false) };
        assert_eq!(paused(40, 12).window(96), Some(Window { decoded: 4..33, sent: 12..29, last: false }));
        assert_eq!(paused(40, 29).window(96), None);
        assert_eq!(paused(9, 0).window(96), None);
    }

    #[test]
    fn a_window_past_the_limit_is_cut_and_not_the_last() {
        assert_eq!(take(207, 20, true).window(96), Some(Window { decoded: 12..108, sent: 20..104, last: false }));
    }

    #[test]
    fn a_unit_generates_within_its_tokens_allowance_and_its_table() {
        assert_eq!(row_limit(10, 12), 264);
        assert_eq!(row_limit(500, 502), 2048);
        assert_eq!(row_limit(500, 2000), 48 * 64 - 2001);
    }

    #[test]
    fn pages_cover_the_prompt_and_the_rows() {
        let track = Track { slot: 0, tokens: vec![0; 20], codes: vec![[0; 8]; 10], own: 0, filled: 0, pages: Vec::new() };
        assert_eq!((track.pages_for(34), track.pages_for(35), track.pages_for(100_000)), (1, 2, 48));
        // Rows it generated and runs again with a longer text are counted once.
        let again = Track { own: 6, ..track };
        assert_eq!((again.pages_for(40), again.pages_for(41)), (1, 2));
    }
}
