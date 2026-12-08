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
/// Keys past the pointer that a row may point at to move it on a word. The head scores every
/// key of the text, and a word that comes again later scores as well as where the speech is,
/// so only the words just ahead can call the pointer on.
const AHEAD: usize = 2;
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

    /// Each row's query, from its hidden state.
    pub fn queries(&self, rows: &[&[f32]]) -> Vec<Vec<f32>> {
        rows.par_iter().map(|hidden| self.query(hidden)).collect()
    }
}

/// How far into its words a take is, row by row. A take that continues a unit points into
/// one text, the carried words and then its own, as its prompt reads; the carried ones are
/// said before its first row.
pub(super) struct Pointer {
    /// Each of the unit's words: its span of the unit's text.
    pub words: Vec<Range<usize>>,
    /// The prompt tokens whose hidden states are the keys: the text token, "no word yet",
    /// then the last token of each carried word and of each word of the unit.
    tokens: Vec<usize>,
    /// Words of the carried text.
    carried: usize,
    /// The projected keys, in the order of `tokens`; filled in as the text's rows run.
    keys: Vec<f32>,
    /// Words said by the end of each row, the carried ones among them; a row moves it on
    /// by a word at most.
    said: Vec<usize>,
}

impl Pointer {
    /// `carried` and `words` name each word's last token in its own text; in the prompt the
    /// text token comes before them, and `shift` more tokens before the unit's.
    pub fn new(carried: &[usize], words: Vec<(Range<usize>, usize)>, shift: usize) -> Self {
        let own = words.iter().map(|(_, last)| last + 1 + shift);
        let tokens = std::iter::once(0).chain(carried.iter().map(|last| last + 1)).chain(own).collect();
        Self { words: words.into_iter().map(|(span, _)| span).collect(), tokens, carried: carried.len(), keys: Vec::new(), said: Vec::new() }
    }

    /// Takes the hidden state of the prompt's token `token` when it is the next key.
    pub fn key(&mut self, head: &Head, token: usize, hidden: &[f32]) {
        let held = self.keys.len() / head.key.bias.len();
        if self.tokens.get(held) == Some(&token) {
            self.keys.extend(head.key(hidden));
        }
    }

    /// Moves on a word when a row's `query` points past where the pointer is.
    pub fn advance(&mut self, query: &[f32]) {
        let before = self.said.last().copied().unwrap_or(self.carried);
        let last = (before + AHEAD).min(self.tokens.len() - 1);
        let scores = (before..=last).map(|key| dot(query, &self.keys[key * query.len()..][..query.len()]));
        let moved = scores.enumerate().max_by(|left, right| left.1.total_cmp(&right.1)).is_some_and(|(best, _)| best > 0);
        self.said.push(before + usize::from(moved));
    }

    /// Words of the unit said so far.
    pub fn said(&self) -> usize {
        self.said.last().map_or(0, |said| said - self.carried)
    }

    /// The first frame by whose end `count` of the unit's words are said; `frames` when not said yet.
    fn reached(&self, count: usize, frames: usize) -> usize {
        self.said[..frames].partition_point(|said| *said < count + self.carried).min(frames)
    }

    /// The words that start in frames `sent` of a take whose text is `text`, timed from the
    /// start of those frames; each word is in one chunk. A word runs from the end of the word
    /// before it to its own end, which may lie past the chunk's audio: the rows are known
    /// before their audio is. A word still being said ends with the rows so far, and in the
    /// take's last chunk the words not pointed at yet end with the audio. Characters share
    /// their word's time evenly.
    pub fn alignment(&self, kind: AlignmentType, text: &str, sent: &Range<usize>, last: bool) -> Option<Alignment> {
        if self.words.is_empty() || !matches!(kind, AlignmentType::Word | AlignmentType::Char) {
            return None;
        }
        let known = if last { sent.end } else { self.said.len() };
        let mut start = 0;
        let mut items = Vec::new();
        for (count, span) in self.words.iter().enumerate() {
            let reached = self.reached(count + 1, known);
            let (from, to) = (start.min(known), (reached + 1).min(known));
            // The word after one still being said starts in a later chunk.
            start = if reached == known && !last { usize::MAX } else { to };
            if from < sent.start || (from >= sent.end && !last) {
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
        Pointer { said: said.to_vec(), ..Pointer::new(&[], vec![(0..3, 0), (4..6, 1), (7..11, 2)], 0) }
    }

    #[test]
    fn a_word_runs_from_the_end_of_the_one_before_to_its_own() {
        let pointer = pointer(&[0, 0, 1, 1, 1, 2, 2, 3, 3, 3]);
        let alignment = pointer.alignment(AlignmentType::Word, "Ala ma kota", &(0..10), true).unwrap();
        let timed = alignment.items.iter().map(|item| (item.item.as_str(), item.start_ms, item.end_ms)).collect::<Vec<_>>();
        assert_eq!(timed, [("Ala", 0, 120), ("ma", 120, 240), ("kota", 240, 320)]);
    }

    fn timed(pointer: &Pointer, sent: std::ops::Range<usize>, last: bool) -> Vec<(String, u64, u64)> {
        let alignment = pointer.alignment(AlignmentType::Word, "Ala ma kota", &sent, last).unwrap();
        alignment.items.into_iter().map(|item| (item.item, item.start_ms, item.end_ms)).collect()
    }

    #[test]
    fn a_word_is_in_the_chunk_it_starts_in() {
        let pointer = pointer(&[0, 0, 1, 1, 1, 2, 2, 3, 3, 3]);
        assert_eq!(timed(&pointer, 0..4, false), [("Ala".to_owned(), 0, 120), ("ma".to_owned(), 120, 240)]);
        assert_eq!(timed(&pointer, 4..8, false), [("kota".to_owned(), 80, 160)]);
        assert_eq!(timed(&pointer, 8..10, true), []);
        // A word the rows have not finished ends with them, and the next waits for a later chunk.
        let saying = Pointer { said: vec![0, 0, 1, 1, 1], ..pointer };
        assert_eq!(timed(&saying, 0..4, false), [("Ala".to_owned(), 0, 120), ("ma".to_owned(), 120, 200)]);
    }

    #[test]
    fn words_never_pointed_at_end_with_the_last_audio() {
        let pointer = pointer(&[0, 1, 1, 1]);
        assert_eq!(timed(&pointer, 0..4, true), [("Ala".to_owned(), 0, 80), ("ma".to_owned(), 80, 160), ("kota".to_owned(), 160, 160)]);
    }

    #[test]
    fn a_row_moves_the_pointer_to_the_next_word_only_and_carried_words_are_said() {
        // One carried word, two of the unit; a key is one number, the query the other factor.
        let mut pointer = Pointer { keys: vec![0.0, 1.0, 2.0, 9.0], ..Pointer::new(&[0], vec![(0..3, 0), (4..6, 1)], 2) };
        assert_eq!(pointer.tokens, [0, 1, 3, 4]);
        // The last word scores best from the first row; the pointer still goes word by word.
        pointer.advance(&[1.0]);
        assert_eq!(pointer.said(), 1);
        pointer.advance(&[-1.0]);
        assert_eq!(pointer.said(), 1);
        pointer.advance(&[1.0]);
        pointer.advance(&[1.0]);
        assert_eq!(pointer.said(), 2);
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
