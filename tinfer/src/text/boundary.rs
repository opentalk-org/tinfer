//! How strongly text breaks at a position. The chunker splits committed text at these breaks,
//! and the segmenter cuts a model's tokens at them, so both follow one set of rules.

/// Punctuation that ends a sentence when whitespace follows it.
pub(crate) const SENTENCE_END: &str = ".!?";
/// Punctuation that ends a clause when whitespace follows it.
pub(crate) const CLAUSE_END: &str = ",;";

/// The break before a position, weakest first.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Boundary {
    /// Inside a word.
    None,
    Word,
    Clause,
    Sentence,
    Line,
    Paragraph,
}

/// The break between the text before byte `at` and the text from it on: the whitespace that
/// ends the text before, and the punctuation the whitespace follows.
pub fn boundary_before(text: &str, at: usize) -> Boundary {
    let before = &text[..at];
    let trimmed = before.trim_end();
    let gap = &before[trimmed.len()..];
    if gap.contains("\n\n") {
        return Boundary::Paragraph;
    }
    if gap.contains('\n') {
        return Boundary::Line;
    }
    if gap.is_empty() {
        return Boundary::None;
    }
    match trimmed.chars().last() {
        Some(character) if SENTENCE_END.contains(character) => Boundary::Sentence,
        Some(character) if CLAUSE_END.contains(character) => Boundary::Clause,
        _ => Boundary::Word,
    }
}
