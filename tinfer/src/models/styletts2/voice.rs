//! A StyleTTS2 voice: one speaker's reference styles. A voice with several references picks
//! one for each text it renders, the way the production service does: the reference whose own
//! text ended the same way and is closest in length, so a question is spoken from a question
//! and a short phrase from a short phrase.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use super::preprocessing::STYLE;
use crate::{Error, Result};

/// What a reference's own text looked like; the pick compares it with the text to render.
struct Shape {
    words: i64,
    chars: i64,
    ending: char,
}

pub(super) struct Voice {
    /// `STYLE` floats per reference.
    styles: Vec<f32>,
    /// One per reference; empty for a voice of one reference, which has nothing to pick.
    shapes: Vec<Shape>,
}

struct Tensor<'a> {
    dtype: i32,
    bytes: &'a [u8],
}

impl Voice {
    pub fn read(path: &Path) -> Result<Self> {
        let invalid = |reason: &str| Error::Validation(format!("invalid StyleTTS2 voice {}: {reason}", path.display()));
        let bytes = fs::read(path).map_err(|error| Error::Validation(error.to_string()))?;
        let tensors = tensors(&bytes).ok_or_else(|| invalid("not a TINF file"))?;
        let styles = floats(tensors.get("ref_s").ok_or_else(|| invalid("no ref_s tensor"))?).ok_or_else(|| invalid("ref_s is not float"))?;
        if styles.is_empty() || styles.len() % STYLE != 0 {
            return Err(invalid("ref_s must hold 256 floats per reference"));
        }
        let count = styles.len() / STYLE;
        if count == 1 {
            return Ok(Self { styles, shapes: Vec::new() });
        }
        let column = |name: &str| {
            tensors.get(name).and_then(integers).filter(|values| values.len() == count).ok_or_else(|| invalid(&format!("{name} must hold one int32 per reference")))
        };
        let (words, chars, endings) = (column("words")?, column("chars")?, column("endings")?);
        let shapes = (0..count)
            .map(|index| {
                let ending = u32::try_from(endings[index]).ok().and_then(char::from_u32).ok_or_else(|| invalid("endings must be characters"))?;
                Ok(Shape { words: i64::from(words[index]), chars: i64::from(chars[index]), ending })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { styles, shapes })
    }

    /// The style to render `text` from.
    pub fn style_for(&self, text: &str) -> &[f32] {
        let index = pick(&self.shapes, text);
        &self.styles[index * STYLE..(index + 1) * STYLE]
    }
}

/// The text as the pick sees it: lower case, only letters, spaces and `.,!?`, without Polish
/// diacritics. Reference texts were reduced the same way when the voice was imported.
fn match_key(text: &str) -> String {
    let kept = text.to_lowercase().chars().filter(|character| matches!(character, 'a'..='z' | ' ' | '.' | ',' | '!' | '?') || "ąęśćółńżź".contains(*character)).collect::<String>();
    kept.trim()
        .chars()
        .map(|character| match character {
            'ą' => 'a',
            'ę' => 'e',
            'ś' => 's',
            'ć' => 'c',
            'ó' => 'o',
            'ł' => 'l',
            'ń' => 'n',
            'ż' | 'ź' => 'z',
            other => other,
        })
        .collect()
}

/// Index of the reference for `text`; the first of equally close ones. Only references ending
/// like the text compete, unless there is none. A text ending in anything but `?` counts as
/// ending in a full stop.
fn pick(shapes: &[Shape], text: &str) -> usize {
    if shapes.is_empty() {
        return 0;
    }
    let key = match_key(text);
    let ending = if key.ends_with('?') { '?' } else { '.' };
    let words = key.split(' ').count() as i64;
    let mut chars = 0;
    let mut spaced = false;
    for character in key.chars() {
        // A run of spaces counts once; punctuation does not count.
        if character.is_ascii_lowercase() || (character == ' ' && !spaced) {
            chars += 1;
        }
        spaced = character == ' ';
    }
    // Word and character differences are summed before taking the distance, as production
    // does, so a longer text with shorter words can cancel out.
    let distance = |shape: &Shape| (shape.words - words + shape.chars - chars).abs();
    let alike = shapes.iter().enumerate().filter(|(_, shape)| shape.ending == ending).min_by_key(|(_, shape)| distance(shape));
    let (index, _) = alike.or_else(|| shapes.iter().enumerate().min_by_key(|(_, shape)| distance(shape))).expect("a voice has a reference");
    index
}

/// The named tensors of a TINF file.
fn tensors(bytes: &[u8]) -> Option<HashMap<&str, Tensor<'_>>> {
    let mut at = 0;
    let mut take = |length: usize| {
        let slice = bytes.get(at..at + length)?;
        at += length;
        Some(slice)
    };
    if take(4)? != b"TINF" {
        return None;
    }
    let count = i32::from_le_bytes(take(4)?.try_into().ok()?);
    let mut tensors = HashMap::new();
    for _ in 0..count {
        let name_length = usize::try_from(i32::from_le_bytes(take(4)?.try_into().ok()?)).ok()?;
        let name = std::str::from_utf8(take(name_length)?).ok()?;
        let dtype = i32::from_le_bytes(take(4)?.try_into().ok()?);
        let rank = usize::try_from(i32::from_le_bytes(take(4)?.try_into().ok()?)).ok()?;
        let mut elements = 1usize;
        for _ in 0..rank {
            elements = elements.checked_mul(usize::try_from(i64::from_le_bytes(take(8)?.try_into().ok()?)).ok()?)?;
        }
        let width = [2, 4, 4, 8, 1].get(usize::try_from(dtype).ok()?)?;
        tensors.insert(name, Tensor { dtype, bytes: take(elements.checked_mul(*width)?)? });
    }
    Some(tensors)
}

fn floats(tensor: &Tensor) -> Option<Vec<f32>> {
    match tensor.dtype {
        0 => Some(tensor.bytes.chunks_exact(2).map(|value| half::f16::from_le_bytes(value.try_into().expect("two-byte chunk")).to_f32()).collect()),
        1 => Some(tensor.bytes.chunks_exact(4).map(|value| f32::from_le_bytes(value.try_into().expect("four-byte chunk"))).collect()),
        _ => None,
    }
}

fn integers(tensor: &Tensor) -> Option<Vec<i32>> {
    (tensor.dtype == 2).then(|| tensor.bytes.chunks_exact(4).map(|value| i32::from_le_bytes(value.try_into().expect("four-byte chunk"))).collect())
}

#[cfg(test)]
mod tests {
    use super::{Shape, match_key, pick};

    fn shape(words: i64, chars: i64, ending: char) -> Shape {
        Shape { words, chars, ending }
    }

    #[test]
    fn the_match_key_keeps_letters_and_sentence_punctuation() {
        assert_eq!(match_key("  Zażółć, GĘŚLĄ jaźń 123?  "), "zazolc, gesla jazn ?");
    }

    #[test]
    fn a_question_is_picked_from_questions_and_the_rest_from_statements() {
        let shapes = [shape(2, 10, '.'), shape(9, 60, '?'), shape(2, 10, ',')];
        assert_eq!(pick(&shapes, "Czy to Pan?"), 1);
        assert_eq!(pick(&shapes, "Dobrze!"), 0);
        assert_eq!(pick(&shapes, "Dobrze"), 0);
    }

    #[test]
    fn the_closest_length_wins_and_the_first_of_equals() {
        // "ala ma kota." is three words and eleven counted characters.
        let shapes = [shape(10, 80, '.'), shape(3, 12, '.'), shape(4, 11, '.'), shape(3, 11, '.')];
        assert_eq!(pick(&shapes, "Ala ma kota."), 3);
        assert_eq!(pick(&shapes[..3], "Ala ma kota."), 1);
    }

    #[test]
    fn word_and_character_differences_cancel_before_the_distance() {
        // One word more and one character fewer is a distance of zero.
        let shapes = [shape(3, 12, '.'), shape(4, 10, '.')];
        assert_eq!(pick(&shapes, "Ala ma kota."), 1);
    }

    #[test]
    fn without_a_reference_of_the_same_ending_all_compete() {
        let shapes = [shape(20, 100, '.'), shape(3, 11, '.')];
        assert_eq!(pick(&shapes, "Ala ma kota?"), 1);
    }
}
