//! Word timings from a pointer head on the model's middle layer: at every generated row the
//! row's hidden state points at how many of the text's words have been said by then. Each
//! word has a key, the hidden state of its last token, and "no word yet" has the text token's.

use std::ops::{Range, RangeInclusive};

use crate::{Alignment, AlignmentItem, AlignmentType};

/// Milliseconds of audio a row of codes is.
const FRAME_MS: u64 = 40;
/// Keys past the pointer that a row may point at to move it on a word. The head scores every
/// key of the text, and a word that comes again later scores as well as where the speech is,
/// so only the words just ahead can call the pointer on.
const AHEAD: usize = 2;
/// How far above the pointer's word one of the next must score to move it on. The pointer never
/// goes back, so a step taken on a near tie is an error that stays: without the margin those
/// errors add up over a long text, and the pointer is done with it at half its audio. The
/// head's scores are trained at a sixteenth of the dot product, where the margin is 2.
const MARGIN: f32 = 32.0;
/// Rows in a row that must point at the unit's own words before a pointer still among the
/// carried ones gives those up. A take's first rows open its codebooks one by one and point
/// anywhere, so one row is no proof that the unit before was said to its end.
const SURE: usize = 12;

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

/// How far into its words a take is, row by row. A take that continues a unit points into
/// one text, the carried words and then its own, as its prompt reads. The unit before may
/// have ended before its text did, and the take then says the rest of it first.
pub(super) struct Pointer {
    /// Each of the unit's words: its span of the unit's text.
    pub words: Vec<Range<usize>>,
    /// The prompt tokens whose hidden states are the keys: the text token, "no word yet",
    /// then the last token of each carried word and of each word of the unit.
    tokens: Vec<usize>,
    /// Words of the carried text.
    carried: usize,
    /// The carried words said before the take's first row.
    start: usize,
    /// The last rows in a row that pointed past the carried words while the pointer was among them.
    past: usize,
    /// The projected keys, in the order of `tokens`; filled in as the text's rows run.
    keys: Vec<f32>,
    /// Words said by the end of each row, the carried ones among them; a row moves it on
    /// by a word at most.
    said: Vec<usize>,
}

impl Pointer {
    /// `carried` and `words` name each word's last token in its own text; in the prompt the
    /// text token comes before them, and `shift` more tokens before the unit's. `start` of
    /// the carried words were heard in the unit before.
    pub fn new(carried: &[usize], start: usize, words: Vec<(Range<usize>, usize)>, shift: usize) -> Self {
        let own = words.iter().map(|(_, last)| last + 1 + shift);
        let tokens = std::iter::once(0).chain(carried.iter().map(|last| last + 1)).chain(own).collect();
        Self { words: words.into_iter().map(|(span, _)| span).collect(), tokens, carried: carried.len(), start, past: 0, keys: Vec::new(), said: Vec::new() }
    }

    /// Points into a longer text from here on: `words` as `new` takes them, with `rows` rows
    /// generated. The keys come again as the text's rows run again.
    pub fn extend(&mut self, words: Vec<(Range<usize>, usize)>, shift: usize, rows: usize) {
        self.tokens.truncate(1 + self.carried);
        self.tokens.extend(words.iter().map(|(_, last)| last + 1 + shift));
        self.words = words.into_iter().map(|(span, _)| span).collect();
        self.keys.clear();
        self.said.truncate(rows);
    }

    /// Takes `key`, the head's key of the prompt's token `token`, when it is the next one.
    pub fn key(&mut self, token: usize, key: &[f32]) {
        let held = self.keys.len() / key.len();
        if self.tokens.get(held) == Some(&token) {
            self.keys.extend(key);
        }
    }

    /// Moves on a word when a row's `query` points clearly past where the pointer is.
    pub fn advance(&mut self, query: &[f32]) {
        let before = self.said.last().copied().unwrap_or(self.start);
        let last = (before + AHEAD).min(self.tokens.len() - 1);
        let score = |key: usize| dot(query, &self.keys[key * query.len()..][..query.len()]);
        let best = |keys: RangeInclusive<usize>| keys.map(score).fold(f32::NEG_INFINITY, f32::max);
        // The pointer may have ended the unit before behind its speech. A row that points at
        // the unit's own words, not at the carried ones the pointer is among, says so.
        let behind = before < self.carried && best(self.carried..=(self.carried + AHEAD).min(self.tokens.len() - 1)) > best(before..=last.min(self.carried - 1)) + MARGIN;
        let moved = (before + 1..=last).any(|key| score(key) > score(before) + MARGIN);
        self.past = if behind { self.past + 1 } else { 0 };
        self.said.push(if self.past >= SURE { self.carried } else { before + usize::from(moved) });
    }

    /// Text tokens from the word the pointer is at to the end of the last word.
    pub fn left(&self) -> usize {
        let at = self.said.last().copied().unwrap_or(self.start);
        self.tokens[self.tokens.len() - 1] - self.tokens[at]
    }

    /// Text tokens from the start of the word the pointer is at to the end of the last word.
    pub fn ahead(&self) -> usize {
        let at = self.said.last().copied().unwrap_or(self.start);
        self.tokens[self.tokens.len() - 1] - self.tokens[at.saturating_sub(1)]
    }

    /// Rows since the pointer last moved on a word.
    pub fn stood(&self) -> usize {
        self.said.iter().rev().take_while(|said| Some(*said) == self.said.last()).count()
    }

    /// Words of the unit said so far.
    pub fn said(&self) -> usize {
        self.said.last().map_or(0, |said| said.saturating_sub(self.carried))
    }

    /// The first frame by whose end `count` of the unit's words are said; `frames` when not said yet.
    fn reached(&self, count: usize, frames: usize) -> usize {
        self.said[..frames].partition_point(|said| *said < count + self.carried).min(frames)
    }

    /// The words that start in frames `sent` of a take whose text is `text`, timed from the
    /// start of those frames; each word is in one chunk. A word runs from the end of the word
    /// before it to its own end, which may lie past the chunk's audio: the rows are known
    /// before their audio is. A word still being said ends with the rows so far and is open, and in the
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
            let open = reached == known && !last;
            start = if open { usize::MAX } else { to };
            if from < sent.start || (from >= sent.end && !last) {
                continue;
            }
            let (from_ms, to_ms) = ((from - sent.start) as u64 * FRAME_MS, (to - sent.start) as u64 * FRAME_MS);
            let word = &text[span.clone()];
            if kind == AlignmentType::Word {
                items.push(AlignmentItem { item: word.to_owned(), span: span.clone(), start_ms: from_ms, end_ms: to_ms, open });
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
                    open,
                });
            }
        }
        Some(Alignment { items, kind, whole: true })
    }
}

#[cfg(test)]
mod tests {
    use super::{Pointer, SURE};
    use crate::AlignmentType;

    fn pointer(said: &[usize]) -> Pointer {
        Pointer { said: said.to_vec(), ..Pointer::new(&[], 0, vec![(0..3, 0), (4..6, 1), (7..11, 2)], 0) }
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
        let mut pointer = Pointer { keys: vec![0.0, 100.0, 200.0, 900.0], ..Pointer::new(&[0], 1, vec![(0..3, 0), (4..6, 1)], 2) };
        assert_eq!(pointer.tokens, [0, 1, 3, 4]);
        // The last word scores best from the first row; the pointer still goes word by word.
        pointer.advance(&[1.0]);
        assert_eq!(pointer.said(), 1);
        // A next word that scores only a little above the current one does not move it.
        pointer.advance(&[0.01]);
        assert_eq!(pointer.said(), 1);
        pointer.advance(&[-1.0]);
        assert_eq!((pointer.said(), pointer.stood()), (1, 3));
        pointer.advance(&[1.0]);
        pointer.advance(&[1.0]);
        assert_eq!(pointer.said(), 2);
    }

    #[test]
    fn a_longer_text_keeps_what_was_said_and_points_at_its_new_words() {
        let mut pointer = Pointer { keys: vec![0.0, 1.0], said: vec![0, 1, 1, 1], ..Pointer::new(&[], 0, vec![(0..3, 0)], 0) };
        pointer.extend(vec![(0..3, 0), (4..6, 2), (7..11, 3)], 0, 2);
        assert_eq!((pointer.tokens.as_slice(), pointer.said(), pointer.keys.len()), ([0, 1, 3, 4].as_slice(), 1, 0));
        pointer.keys = vec![0.0, 0.0, 500.0, 900.0];
        pointer.advance(&[1.0]);
        assert_eq!((pointer.said(), pointer.words.len()), (2, 3));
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
    fn a_take_first_says_what_the_unit_before_left_unsaid() {
        // Four carried words, one of them heard, and one word of the unit.
        let mut pointer = Pointer { keys: vec![0.0, 100.0, 200.0, 300.0, 300.0, 400.0], ..Pointer::new(&[0, 1, 2, 3], 1, vec![(0..3, 0)], 5) };
        pointer.keys[2] = 500.0;
        pointer.advance(&[1.0]);
        assert_eq!((pointer.said.as_slice(), pointer.said()), ([2].as_slice(), 0));
        // Rows that keep pointing at the unit's own word end the carried ones.
        pointer.keys[5] = 900.0;
        for _ in 0..SURE - 1 {
            pointer.advance(&[1.0]);
        }
        assert_eq!(pointer.said.last(), Some(&2));
        pointer.advance(&[1.0]);
        assert_eq!(pointer.said.last(), Some(&4));
        pointer.advance(&[1.0]);
        assert_eq!(pointer.said(), 1);
    }
}
