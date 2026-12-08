//! StyleTTS2's tokens are phonemes, each sourced from the word the phonemizer produced it for.
//! These convert the phonemizer's output to tokens, and tokens back to the phonemes and word
//! mapping that alignment reads.

use std::collections::HashMap;
use std::sync::Mutex;

use espeak_align_core::Engine;

use super::text::{MappedItem, PreparedText, prepare_texts, threads};
use crate::{Error, Result};
use crate::models::{Token, TokenizeInput};
use crate::text::{Boundary, boundary_before};

/// How a stream's text becomes phonemes, from its settings.
#[derive(Clone)]
pub(super) struct TextSettings {
    /// The client writes phonemes; they bypass the phonemizer.
    pub phonemized: bool,
    pub normalization: String,
}

/// Text to tokens for every stream: espeak per language, the symbol table, and each open
/// stream's settings, kept apart from the sessions a step holds.
pub(super) struct Tokenizer {
    pub vocabulary: Vocabulary,
    symbols: Vec<String>,
    /// One engine per supported language, its workers started and warmed at load.
    phonemizers: HashMap<String, Engine>,
    streams: Mutex<HashMap<u64, TextSettings>>,
}

impl Tokenizer {
    pub fn new(symbols: &[String], languages: &[String]) -> Result<Self> {
        let phonemizers = languages
            .iter()
            .map(|language| Ok((language.clone(), Engine::new(language, true, threads()).map_err(|error| Error::Validation(error.to_string()))?)))
            .collect::<Result<_>>()?;
        Ok(Self { vocabulary: Vocabulary::new(symbols), symbols: symbols.to_vec(), phonemizers, streams: Mutex::new(HashMap::new()) })
    }

    pub fn open(&self, stream: u64, settings: TextSettings) {
        self.streams.lock().expect("StyleTTS2 tokenizer lock poisoned").insert(stream, settings);
    }

    pub fn close(&self, stream: u64) {
        self.streams.lock().expect("StyleTTS2 tokenizer lock poisoned").remove(&stream);
    }

    /// Phonemizes the spoken inputs in one batch; phonemes the client wrote are mapped directly.
    pub fn tokenize(&self, inputs: &[TokenizeInput]) -> Vec<Result<Vec<Token>>> {
        // Copied out so the lock is not held while phonemizing: opening a stream takes it. The
        // engine tokenizes beside the stream, which may close meanwhile; its result is dropped.
        let settings = {
            let streams = self.streams.lock().expect("StyleTTS2 tokenizer lock poisoned");
            let closed = TextSettings { phonemized: true, normalization: String::new() };
            inputs.iter().map(|input| streams.get(&input.stream).unwrap_or(&closed).clone()).collect::<Vec<_>>()
        };
        let spoken = (0..inputs.len()).filter(|index| !settings[*index].phonemized).collect::<Vec<_>>();
        let texts = spoken.iter().map(|index| inputs[*index].text).collect::<Vec<_>>();
        let languages = spoken.iter().map(|index| inputs[*index].scope.language.as_str()).collect::<Vec<_>>();
        let normalization = spoken.iter().map(|index| settings[*index].normalization.as_str()).collect::<Vec<_>>();
        let mut results = inputs
            .iter()
            .zip(&settings)
            .map(|(input, settings)| settings.phonemized.then(|| Ok(from_symbols(input.text, &self.vocabulary))))
            .collect::<Vec<_>>();
        let prepared = prepare_texts(&texts, &languages, &normalization, &self.symbols, &self.phonemizers);
        for (index, text) in spoken.iter().zip(prepared) {
            results[*index] = Some(Ok(from_phonemes(inputs[*index].text, &text, &self.vocabulary)));
        }
        results.into_iter().map(|result| result.expect("every input is tokenized")).collect()
    }
}

/// Phoneme symbols: the first character of each symbol table entry, and its id.
pub(super) struct Vocabulary {
    ids: HashMap<char, u32>,
    /// By id; empty table entries name no symbol.
    symbols: Vec<Option<char>>,
}

impl Vocabulary {
    pub fn new(symbols: &[String]) -> Self {
        let symbols = symbols.iter().map(|symbol| symbol.chars().next()).collect::<Vec<_>>();
        let ids = symbols.iter().enumerate().filter_map(|(id, symbol)| symbol.map(|symbol| (symbol, id as u32))).collect();
        Self { ids, symbols }
    }
}

/// One token per phoneme; a word's phonemes share its source, and the first carries the break
/// before the word.
pub(super) fn from_phonemes(original: &str, prepared: &PreparedText, vocabulary: &Vocabulary) -> Vec<Token> {
    let mut phonemes = prepared.phonemes.chars();
    let mut tokens = Vec::with_capacity(prepared.phonemes.len());
    for item in &prepared.mapping {
        for (index, phoneme) in phonemes.by_ref().take(item.phoneme_count).enumerate() {
            tokens.push(Token {
                id: vocabulary.ids[&phoneme],
                source: item.original_start..item.original_end,
                boundary: if index == 0 { boundary_before(original, item.original_start) } else { Boundary::None },
            });
        }
    }
    tokens
}

/// Text the client already wrote in phonemes: one token per known symbol, surrounding
/// whitespace dropped, each sourced from its own character.
pub(super) fn from_symbols(text: &str, vocabulary: &Vocabulary) -> Vec<Token> {
    let start = text.len() - text.trim_start().len();
    let end = text.trim_end().len();
    text[start..end]
        .char_indices()
        .filter_map(|(offset, character)| {
            let at = start + offset;
            vocabulary.ids.get(&character).map(|id| Token {
                id: *id,
                source: at..at + character.len_utf8(),
                boundary: boundary_before(text, at),
            })
        })
        .collect()
}

/// The phonemes of `tokens` and their mapping onto the unit's `length` bytes of text; text no
/// token renders, such as whitespace, maps to no phonemes.
pub(super) fn to_prepared(length: usize, tokens: &[Token], vocabulary: &Vocabulary) -> PreparedText {
    let phonemes = tokens.iter().map(|token| vocabulary.symbols[token.id as usize].expect("token ids name symbols")).collect();
    let mut mapping: Vec<MappedItem> = Vec::new();
    let mut consumed = 0;
    for token in tokens {
        let (start, end) = (token.source.start, token.source.end);
        match mapping.last_mut() {
            Some(last) if last.phoneme_count > 0 && (last.original_start, last.original_end) == (start, end) => last.phoneme_count += 1,
            _ => {
                if consumed < start {
                    mapping.push(MappedItem { original_start: consumed, original_end: start, phoneme_count: 0 });
                }
                mapping.push(MappedItem { original_start: start, original_end: end, phoneme_count: 1 });
                consumed = consumed.max(end);
            }
        }
    }
    if consumed < length {
        mapping.push(MappedItem { original_start: consumed, original_end: length, phoneme_count: 0 });
    }
    PreparedText { phonemes, mapping }
}
