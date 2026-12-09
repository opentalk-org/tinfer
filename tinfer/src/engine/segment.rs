//! Cuts a committed chunk's tokens into units the model takes whole. The model says how many
//! tokens fit; where to cut is decided here, the same way for every model, at the strongest
//! text break within reach, so expansion such as numbers spelled out is measured exactly.

use std::ops::Range;

use crate::models::{Cue, Styling, Token};
use crate::text::{Boundary, PreparedChunk};

/// A unit ready to deliver: its text, its span of the stream text, and its tokens, whose
/// sources are relative to `text`.
pub(crate) struct PreparedUnit {
    pub text: String,
    pub source: Range<usize>,
    /// It goes on with the chunk of the unit before it.
    pub continues: bool,
    pub tokens: Vec<Token>,
    /// The styles open at its start and what the markup asks for inside it.
    pub styles: Vec<Styling>,
    pub cues: Vec<Cue>,
}

/// One unit per piece of at most `max` tokens; a chunk that fits is one unit, unchanged.
pub(crate) fn segment(chunk: PreparedChunk, tokens: Vec<Token>, max: usize) -> Vec<PreparedUnit> {
    if tokens.len() <= max {
        return vec![PreparedUnit { text: chunk.text, source: chunk.source, continues: chunk.continues, tokens, styles: Vec::new(), cues: Vec::new() }];
    }
    let cuts = cuts(&tokens, max);
    // A running maximum: the pieces' texts partition the chunk even where sources step back.
    let bytes = cuts
        .iter()
        .map(|cut| cut_byte(&tokens, *cut))
        .chain([chunk.text.len()])
        .scan(0, |reached, byte| {
            *reached = byte.max(*reached);
            Some(*reached)
        })
        .collect::<Vec<_>>();
    let mut tokens = tokens.into_iter();
    let mut units = Vec::with_capacity(cuts.len());
    for (index, start) in cuts.iter().enumerate() {
        let count = cuts.get(index + 1).unwrap_or(&usize::MAX).saturating_sub(*start);
        let (low, high) = (bytes[index], bytes[index + 1]);
        let piece = tokens
            .by_ref()
            .take(count)
            .map(|token| Token { source: rebase(&token.source, low, high), ..token })
            .collect::<Vec<_>>();
        let end = if index + 1 == cuts.len() { chunk.source.end } else { chunk.source.start + high };
        // A piece cut for length is a unit of its own to every model.
        let continues = index == 0 && chunk.continues;
        units.push(PreparedUnit { text: chunk.text[low..high].to_owned(), source: chunk.source.start + low..end, continues, tokens: piece, styles: Vec::new(), cues: Vec::new() });
    }
    units
}

/// The first token of each piece. Each cut takes the strongest break in reach, the latest of
/// equals so pieces stay long; with no break in reach it cuts inside a word, at the limit.
fn cuts(tokens: &[Token], max: usize) -> Vec<usize> {
    let mut cuts = vec![0];
    let mut start = 0;
    while tokens.len() - start > max {
        let cut = (start + 1..=start + max)
            .max_by_key(|index| (tokens[*index].boundary, *index))
            .expect("a piece holds at least one token");
        cuts.push(cut);
        start = cut;
    }
    cuts
}

/// Where the text splits before token `cut`: at its word, or, inside a word, after the word,
/// which stays whole in the earlier piece.
fn cut_byte(tokens: &[Token], cut: usize) -> usize {
    match cut {
        0 => 0,
        _ if tokens[cut].boundary == Boundary::None => tokens[cut].source.end.max(tokens[cut - 1].source.end),
        _ => tokens[cut].source.start,
    }
}

/// A token source relative to the piece `low..high`; tokens of a word kept whole in an earlier
/// piece point at the start of this one.
fn rebase(source: &Range<usize>, low: usize, high: usize) -> Range<usize> {
    let start = source.start.clamp(low, high) - low;
    let end = source.end.clamp(low, high) - low;
    start..end.max(start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::boundary_before;

    /// One token per character, as the stub model gives.
    fn characters(text: &str) -> Vec<Token> {
        text.char_indices()
            .map(|(at, character)| Token { id: 0, source: at..at + character.len_utf8(), boundary: boundary_before(text, at) })
            .collect()
    }

    /// `expansion` tokens per word, all sourced from the word, as a phonemizer gives.
    fn words(text: &str, expansion: usize) -> Vec<Token> {
        expanded(text, &vec![expansion; text.split_whitespace().count()])
    }

    /// `expansions[word]` tokens for each word.
    fn expanded(text: &str, expansions: &[usize]) -> Vec<Token> {
        text.split_whitespace()
            .zip(expansions)
            .flat_map(|(word, expansion)| {
                let at = word.as_ptr() as usize - text.as_ptr() as usize;
                (0..*expansion).map(move |index| Token {
                    id: 0,
                    source: at..at + word.len(),
                    boundary: if index == 0 { boundary_before(text, at) } else { Boundary::None },
                })
            })
            .collect()
    }

    fn units(text: &str, offset: usize, tokens: Vec<Token>, max: usize) -> Vec<PreparedUnit> {
        let chunk = PreparedChunk { text: text.to_owned(), source: offset..offset + text.len() + 1, continues: false };
        let units = segment(chunk, tokens.clone(), max);
        assert!(units.iter().all(|unit| (1..=max).contains(&unit.tokens.len())), "every unit fits");
        assert_eq!(units.iter().map(|unit| unit.text.as_str()).collect::<String>(), text, "unit texts partition the chunk");
        assert_eq!(units.iter().map(|unit| unit.tokens.len()).sum::<usize>(), tokens.len(), "no token is lost");
        assert_eq!((units[0].source.start, units.last().unwrap().source.end), (offset, offset + text.len() + 1));
        assert!(units.windows(2).all(|pair| pair[0].source.end == pair[1].source.start), "sources are contiguous");
        assert!(units.iter().flat_map(|unit| unit.tokens.iter().map(|token| token.source.end <= unit.text.len())).all(|inside| inside));
        units
    }

    fn texts(units: &[PreparedUnit]) -> Vec<&str> {
        units.iter().map(|unit| unit.text.as_str()).collect()
    }

    #[test]
    fn a_chunk_that_fits_is_one_unit_unchanged() {
        let text = "Hello there.";
        let units = units(text, 7, characters(text), 100);
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].tokens, characters(text));
    }

    #[test]
    fn cuts_at_the_strongest_break_in_reach() {
        let text = "One two, three four. Five six seven eight";
        assert_eq!(texts(&units(text, 0, words(text, 2), 12)), ["One two, three four. ", "Five six seven eight"]);
        assert_eq!(texts(&units(text, 0, words(text, 2), 6)), ["One two, ", "three four. ", "Five six seven ", "eight"]);
    }

    #[test]
    fn heavy_expansion_is_measured_in_tokens() {
        let text = "Call 1234567890 now, please.";
        let units = units(text, 3, words(text, 40), 50);
        assert_eq!(texts(&units), ["Call ", "1234567890 ", "now, ", "please."]);
    }

    #[test]
    fn a_word_longer_than_the_limit_is_cut_inside_and_kept_whole_in_the_earlier_piece() {
        let text = "see https://example.com/a/very/long/path ok";
        let units = units(text, 0, expanded(text, &[10, 50, 10]), 20);
        assert_eq!(texts(&units), ["see ", "https://example.com/a/very/long/path", "", " ok"]);
        assert!(units[2].tokens.iter().all(|token| token.source == (0..0)), "the word's later tokens point at their piece's start");
        let units = self::units(text, 0, characters(text), 10);
        assert!(units.len() > 4);
    }

    #[test]
    fn punctuation_and_newlines_are_breaks_too() {
        let text = "a b c d e f\n\ng h i j k l";
        assert_eq!(texts(&units(text, 0, words(text, 1), 8)), ["a b c d e f\n\n", "g h i j k l"]);
        let text = "?!?!?!?!?!?!";
        assert_eq!(units(text, 0, characters(text), 5).len(), 3);
    }
}
