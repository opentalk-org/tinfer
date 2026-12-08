//! One unit's per-token features after the encoder, laid out over frames window by window.

use super::native::{SAMPLES_PER_FRAME, WINDOW_CORE, WINDOW_FRAMES, WINDOW_PRE};
use crate::gpu::Rows;

/// Each half of a style: the prosodic style, and the acoustic reference.
pub(super) const STYLE_HALF: usize = 128;
/// Harmonic phases the source carries from one window to the next.
pub(super) const PHASES: usize = 9;
const HARMONICS: u64 = 9;

/// What a stream carries from one unit to the next: the source's phases, so voicing continues
/// without a jump, and its noise, which counts samples from the stream's first unit. No features
/// cross units: each is decoded within its own edges, as the model decodes a whole utterance.
pub(super) struct Carry {
    pub phase: [f32; PHASES],
    seed: u64,
    frame_offset: u64,
}

impl Carry {
    pub fn first(seed: u64) -> Self {
        Self { phase: [0.0; PHASES], seed, frame_offset: 0 }
    }
}

pub(super) struct Utterance {
    /// The pool rows of the unit's tokens, in order.
    rows: Rows,
    /// The first frame of each token.
    starts: Vec<usize>,
    frames: usize,
    /// The first frame of the next window's core.
    pub cursor: usize,
    /// `[128]` prosodic style and `[128]` acoustic reference.
    pub style: Vec<f32>,
    pub reference: Vec<f32>,
    /// The factor on the predicted F0 that shifts the unit's pitch.
    pub pitch: f32,
    pub carry: Carry,
}

/// One window's decoder inputs for one item, as `Decoder` takes them.
pub(super) struct WindowItem {
    /// `[176]`: the pool row of each frame.
    pub rows: Vec<i32>,
    /// The window frame the core starts at, and the frames it renders.
    pub core: [i32; 2],
    pub seed: u64,
}

/// Frames per token: the predicted duration at the unit's speed, rounded, at least one frame.
pub(super) fn frames_per_token(durations: &[f32], speed: f32) -> Vec<i32> {
    durations.iter().map(|duration| ((duration / speed).round() as i32).max(1)).collect()
}

impl Utterance {
    pub fn new(rows: Rows, durations: &[i32], style: Vec<f32>, reference: Vec<f32>, pitch: f32, carry: Carry) -> Self {
        assert_eq!(rows.count, durations.len(), "one pool row per token");
        let mut starts = Vec::with_capacity(durations.len());
        let mut frames = 0;
        for duration in durations {
            starts.push(frames);
            frames += usize::try_from(*duration).expect("durations are at least one frame");
        }
        Self { rows, starts, frames, cursor: 0, style, reference, pitch, carry }
    }

    /// Frames the next window renders.
    pub fn next_count(&self) -> usize {
        WINDOW_CORE.min(self.frames - self.cursor)
    }

    /// Whether the next window renders the last frame.
    pub fn completes(&self) -> bool {
        self.cursor + self.next_count() == self.frames
    }

    /// The pool row of `frame`; past the unit's end, which only a unit shorter than a window
    /// reaches, the last token's, so the window ends on the unit's final sound.
    fn frame(&self, frame: usize) -> i32 {
        let token = self.starts.partition_point(|start| *start <= frame) - 1;
        (self.rows.start + token) as i32
    }

    /// The next window: up to `WINDOW_PRE` frames of context before its core and the rest after,
    /// within the unit wherever it is long enough. The model renders an utterance's edges from
    /// where its features end; frames of silence or of another unit beyond them sound as noise.
    pub fn window(&self) -> WindowItem {
        let first = self.cursor.saturating_sub(WINDOW_PRE).min(self.frames.saturating_sub(WINDOW_FRAMES));
        let rows = (first..first + WINDOW_FRAMES).map(|frame| self.frame(frame)).collect();
        let core = [(self.cursor - first) as i32, self.next_count() as i32];
        let sample = (self.carry.frame_offset + first as u64) * SAMPLES_PER_FRAME as u64;
        WindowItem { rows, core, seed: self.carry.seed.wrapping_add(sample.wrapping_mul(HARMONICS)) }
    }

    /// What the stream's next unit continues from, once this one is rendered.
    pub fn finish(self) -> Carry {
        Carry { frame_offset: self.carry.frame_offset + self.frames as u64, ..self.carry }
    }
}
