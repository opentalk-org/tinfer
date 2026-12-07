use crate::models::base::native::ffi;
use crate::{Alignment, AlignmentItem, AlignmentType, Error, Result};

use super::text::{MappedItem, PreparedText};

pub(super) fn find<'a>(tensors: &'a [ffi::Tensor], name: &str, dtype: ffi::DType) -> Result<&'a ffi::Tensor> {
    tensors
        .iter()
        .find(|tensor| tensor.name == name && tensor.dtype == dtype)
        .ok_or_else(|| Error::Inference(format!("native StyleTTS2 omitted {name}")))
}

pub(super) fn f32_values(tensor: &ffi::Tensor) -> Result<Vec<f32>> {
    if !tensor.data.len().is_multiple_of(4) {
        return Err(Error::Inference(format!("native tensor {} has invalid byte length", tensor.name)));
    }
    Ok(tensor.data.chunks_exact(4).map(|bytes| f32::from_ne_bytes(bytes.try_into().expect("four-byte chunk"))).collect())
}

pub(super) fn i32_values(tensor: &ffi::Tensor) -> Result<Vec<i32>> {
    if !tensor.data.len().is_multiple_of(4) {
        return Err(Error::Inference(format!("native tensor {} has invalid byte length", tensor.name)));
    }
    Ok(tensor.data.chunks_exact(4).map(|bytes| i32::from_ne_bytes(bytes.try_into().expect("four-byte chunk"))).collect())
}

pub(super) fn alignment(kind: AlignmentType, original: &str, text: &PreparedText, durations: &[i32]) -> Option<Alignment> {
    if kind == AlignmentType::None {
        return None;
    }
    let phonemes = phoneme_items(&text.phonemes, &text.mapping, durations);
    let items = match kind {
        AlignmentType::Phoneme => phonemes,
        AlignmentType::Char => character_items(original, &text.mapping, &phonemes),
        AlignmentType::Word => word_items(original, &text.mapping, &phonemes),
        AlignmentType::None => unreachable!("none alignment returned above"),
    };
    Some(Alignment { items, kind })
}

/// Phonemes are not substrings of the input, so each spans the input word it was produced from.
fn phoneme_items(phonemes: &str, mapping: &[MappedItem], durations: &[i32]) -> Vec<AlignmentItem> {
    let spans = mapping.iter().flat_map(|mapped| std::iter::repeat_n(mapped.original_start..mapped.original_end, mapped.phoneme_count));
    let mut start_ms = 0;
    phonemes
        .chars()
        .zip(spans)
        .zip(durations.iter().skip(1))
        .map(|((character, span), duration)| {
            let end_ms = start_ms + (*duration).max(0) as u64 * 25;
            let item = AlignmentItem { item: character.to_string(), span, start_ms, end_ms };
            start_ms = end_ms;
            item
        })
        .collect()
}

fn word_items(text: &str, mapping: &[MappedItem], phonemes: &[AlignmentItem]) -> Vec<AlignmentItem> {
    let mut index = 0;
    let mut last_time = 0;
    mapping
        .iter()
        .filter_map(|mapped| {
            let segment = &phonemes[index..index + mapped.phoneme_count];
            index += mapped.phoneme_count;
            let (start_ms, end_ms) = segment.first().zip(segment.last()).map_or((last_time, last_time), |(first, last)| {
                last_time = last.end_ms;
                (first.start_ms, last.end_ms)
            });
            (mapped.original_start < mapped.original_end).then(|| AlignmentItem {
                item: text[mapped.original_start..mapped.original_end].to_owned(),
                span: mapped.original_start..mapped.original_end,
                start_ms,
                end_ms,
            })
        })
        .collect()
}

fn character_items(text: &str, mapping: &[MappedItem], phonemes: &[AlignmentItem]) -> Vec<AlignmentItem> {
    word_items(text, mapping, phonemes)
        .into_iter()
        .flat_map(|word| {
            let characters = word.item.char_indices().collect::<Vec<_>>();
            let count = characters.len().max(1) as u64;
            let duration = word.end_ms - word.start_ms;
            characters.into_iter().enumerate().map(move |(index, (offset, character))| AlignmentItem {
                item: character.to_string(),
                span: word.span.start + offset..word.span.start + offset + character.len_utf8(),
                start_ms: word.start_ms + duration * index as u64 / count,
                end_ms: word.start_ms + duration * (index as u64 + 1) / count,
            })
        })
        .collect()
}
