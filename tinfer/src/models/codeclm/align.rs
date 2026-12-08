//! Word timings from a pointer head on the model's middle layer: at every generated row the
//! row's hidden state points at how many of the text's words have been said by then. Each
//! word has a key, the hidden state of its last token, and "no word yet" has the text token's.

use std::ops::Range;
use std::path::Path;

use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};

use super::native::HIDDEN;
use crate::{Alignment, AlignmentItem, AlignmentType, Error, Result};

/// Milliseconds of audio a row of codes is.
const FRAME_MS: u64 = 40;
/// Scores are the query-key products over this, as the head was trained.
const SCORE_SCALE: f32 = 16.0;
const NORM_EPSILON: f32 = 1e-5;

struct Linear {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

pub(super) struct Head {
    audio_norm: Norm,
    key_norm: Norm,
    query: [Linear; 2],
    key: Linear,
}

/// A dot product in eight running sums, which the compiler turns into vector code.
fn dot(left: &[f32], right: &[f32]) -> f32 {
    let mut sums = [0.0f32; 8];
    let (left_chunks, right_chunks) = (left.chunks_exact(8), right.chunks_exact(8));
    let tail = left_chunks.remainder().iter().zip(right_chunks.remainder()).map(|(left, right)| left * right).sum::<f32>();
    for (left, right) in left_chunks.zip(right_chunks) {
        for lane in 0..8 {
            sums[lane] += left[lane] * right[lane];
        }
    }
    sums.iter().sum::<f32>() + tail
}

impl Linear {
    fn apply(&self, input: &[f32]) -> Vec<f32> {
        self.weight.chunks_exact(input.len()).zip(&self.bias).map(|(row, bias)| dot(row, input) + bias).collect()
    }
}

impl Norm {
    fn apply(&self, input: &[f32]) -> Vec<f32> {
        let mean = input.iter().sum::<f32>() / input.len() as f32;
        let variance = input.iter().map(|value| (value - mean) * (value - mean)).sum::<f32>() / input.len() as f32;
        let scale = (variance + NORM_EPSILON).sqrt().recip();
        input.iter().zip(&self.weight).zip(&self.bias).map(|((value, weight), bias)| (value - mean) * scale * weight + bias).collect()
    }
}

fn gelu(value: f32) -> f32 {
    0.5 * value * (1.0 + libm_erf(value * std::f32::consts::FRAC_1_SQRT_2))
}

/// The error function to fp32 accuracy (Abramowitz and Stegun 7.1.26).
fn libm_erf(value: f32) -> f32 {
    let magnitude = value.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * magnitude);
    let series = t * (0.254_829_6 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    (1.0 - series * (-magnitude * magnitude).exp()).copysign(value)
}

impl Head {
    /// The head beside the weights, when the export has one.
    pub fn load(path: &Path) -> Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let invalid = |message: String| Error::Validation(format!("alignment head {}: {message}", path.display()));
        let bytes = std::fs::read(path).map_err(|error| invalid(error.to_string()))?;
        let file = SafeTensors::deserialize(&bytes).map_err(|error| invalid(error.to_string()))?;
        let tensor = |name: &str| {
            let view = file.tensor(name).map_err(|_| invalid(format!("{name} is missing")))?;
            if view.dtype() != Dtype::F32 {
                return Err(invalid(format!("{name} is not fp32")));
            }
            Ok(view
                .data()
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four-byte chunk")))
                .collect::<Vec<f32>>())
        };
        let linear =
            |name: &str| Ok::<_, Error>(Linear { weight: tensor(&format!("{name}.weight"))?, bias: tensor(&format!("{name}.bias"))? });
        let norm = |name: &str| Ok::<_, Error>(Norm { weight: tensor(&format!("{name}.weight"))?, bias: tensor(&format!("{name}.bias"))? });
        let head = Self {
            audio_norm: norm("audio_norm")?,
            key_norm: norm("key_norm")?,
            query: [linear("query.0")?, linear("query.2")?],
            key: linear("key")?,
        };
        if head.audio_norm.weight.len() != HIDDEN || head.key_norm.weight.len() != HIDDEN || head.key.bias.len() != head.query[1].bias.len()
        {
            return Err(invalid("its sizes do not fit the model".into()));
        }
        Ok(Some(head))
    }

    /// A word's key from the hidden state of its last token.
    pub fn key(&self, hidden: &[f32]) -> Vec<f32> {
        self.key.apply(&self.key_norm.apply(hidden))
    }

    fn query(&self, hidden: &[f32]) -> Vec<f32> {
        let inner = self.query[0].apply(&self.audio_norm.apply(hidden)).into_iter().map(gelu).collect::<Vec<_>>();
        self.query[1].apply(&inner)
    }

    /// For each row's hidden state, the key it points at: how many of its text's words are
    /// said by that row. `rows` pairs a hidden state with its text's keys, one after another.
    pub fn said(&self, rows: &[(&[f32], &[f32])]) -> Vec<usize> {
        rows.par_iter()
            .map(|(hidden, keys)| {
                let query = self.query(hidden);
                let scores = keys.chunks_exact(query.len()).map(|key| dot(&query, key) / SCORE_SCALE);
                scores.enumerate().max_by(|left, right| left.1.total_cmp(&right.1)).expect("a text has the no-word key").0
            })
            .collect()
    }
}

/// How far into its words a take is, row by row.
pub(super) struct Pointer {
    /// Each word's span of the unit's text and the token whose hidden state is its key.
    pub words: Vec<(Range<usize>, usize)>,
    /// The projected keys, "no word yet" first; filled in as the text's rows run.
    pub keys: Vec<f32>,
    /// Words said by the end of each row; it never steps back.
    pub said: Vec<usize>,
}

impl Pointer {
    pub fn new(words: Vec<(Range<usize>, usize)>) -> Self {
        Self { words, keys: Vec::new(), said: Vec::new() }
    }

    /// Takes the hidden state of the prompt's token `token` when it is the next key: the
    /// text token first, then each word's last token, which come one position later in the
    /// prompt than in the text.
    pub fn key(&mut self, head: &Head, token: usize, hidden: &[f32]) {
        let held = self.keys.len() / head.key.bias.len();
        let wanted = match held {
            0 => Some(0),
            held => self.words.get(held - 1).map(|(_, last)| last + 1),
        };
        if wanted == Some(token) {
            self.keys.extend(head.key(hidden));
        }
    }

    pub fn advance(&mut self, pointed: usize) {
        let before = self.said.last().copied().unwrap_or(0);
        self.said.push(pointed.max(before));
    }

    /// The first frame by whose end `count` words are said; `frames` when not said yet.
    fn reached(&self, count: usize, frames: usize) -> usize {
        self.said[..frames].partition_point(|said| *said < count).min(frames)
    }

    /// The words heard in frames `sent` of a take whose text is `text`, timed from the start
    /// of those frames. A word runs from the end of the word before it to its own end; in the
    /// take's last chunk the words not pointed at yet end with the audio. Characters share
    /// their word's time evenly.
    pub fn alignment(&self, kind: AlignmentType, text: &str, sent: &Range<usize>, last: bool) -> Option<Alignment> {
        if self.words.is_empty() || !matches!(kind, AlignmentType::Word | AlignmentType::Char) {
            return None;
        }
        let ends = (1..=self.words.len()).map(|count| {
            if last { self.reached(count, sent.end).min(sent.end.saturating_sub(1)) + 1 } else { self.reached(count, sent.end) + 1 }
        });
        let mut start = 0;
        let mut items = Vec::new();
        for ((span, _), end) in self.words.iter().zip(ends) {
            let (from, to) = (start.max(sent.start), end.min(sent.end));
            start = end;
            if from >= to {
                continue;
            }
            let (from_ms, to_ms) = ((from - sent.start) as u64 * FRAME_MS, (to - sent.start) as u64 * FRAME_MS);
            let word = &text[span.clone()];
            if kind == AlignmentType::Word {
                items.push(AlignmentItem { item: word.to_owned(), span: span.clone(), start_ms: from_ms, end_ms: to_ms });
                continue;
            }
            let count = word.chars().count() as u64;
            for (index, (offset, character)) in word.char_indices().enumerate() {
                let at = span.start + offset;
                let index = index as u64;
                items.push(AlignmentItem {
                    item: character.to_string(),
                    span: at..at + character.len_utf8(),
                    start_ms: from_ms + (to_ms - from_ms) * index / count,
                    end_ms: from_ms + (to_ms - from_ms) * (index + 1) / count,
                });
            }
        }
        Some(Alignment { items, kind })
    }
}

#[cfg(test)]
mod tests {
    use super::{Pointer, libm_erf};
    use crate::AlignmentType;

    fn pointer(said: &[usize]) -> Pointer {
        Pointer { words: vec![(0..3, 0), (4..6, 1), (7..11, 2)], keys: Vec::new(), said: said.to_vec() }
    }

    #[test]
    fn a_word_runs_from_the_end_of_the_one_before_to_its_own() {
        let pointer = pointer(&[0, 0, 1, 1, 1, 2, 2, 3, 3, 3]);
        let alignment = pointer.alignment(AlignmentType::Word, "Ala ma kota", &(0..10), true).unwrap();
        let timed = alignment.items.iter().map(|item| (item.item.as_str(), item.start_ms, item.end_ms)).collect::<Vec<_>>();
        assert_eq!(timed, [("Ala", 0, 120), ("ma", 120, 240), ("kota", 240, 320)]);
    }

    #[test]
    fn a_chunk_holds_the_parts_of_words_inside_it_timed_from_its_start() {
        let pointer = pointer(&[0, 0, 1, 1, 1, 2, 2, 3, 3, 3]);
        let alignment = pointer.alignment(AlignmentType::Word, "Ala ma kota", &(4..8), false).unwrap();
        let timed = alignment.items.iter().map(|item| (item.item.as_str(), item.start_ms, item.end_ms)).collect::<Vec<_>>();
        assert_eq!(timed, [("ma", 0, 80), ("kota", 80, 160)]);
    }

    #[test]
    fn words_never_pointed_at_end_with_the_last_audio() {
        let pointer = pointer(&[0, 1, 1, 1]);
        let alignment = pointer.alignment(AlignmentType::Word, "Ala ma kota", &(0..4), true).unwrap();
        let timed = alignment.items.iter().map(|item| (item.item.as_str(), item.start_ms, item.end_ms)).collect::<Vec<_>>();
        assert_eq!(timed, [("Ala", 0, 80), ("ma", 80, 160)]);
    }

    #[test]
    fn characters_share_their_word_evenly() {
        let pointer = pointer(&[0, 0, 1, 1, 1, 2]);
        let alignment = pointer.alignment(AlignmentType::Char, "Ala ma kota", &(0..3), false).unwrap();
        let timed =
            alignment.items.iter().map(|item| (item.item.as_str(), item.span.clone(), item.start_ms, item.end_ms)).collect::<Vec<_>>();
        assert_eq!(timed, [("A", 0..1, 0, 40), ("l", 1..2, 40, 80), ("a", 2..3, 80, 120)]);
    }

    #[test]
    fn the_error_function_is_close() {
        for (value, expected) in [(0.0f32, 0.0f32), (0.5, 0.520_5), (1.0, 0.842_700_8), (-2.0, -0.995_322_3)] {
            assert!((libm_erf(value) - expected).abs() < 2e-6, "erf({value})");
        }
    }
}
