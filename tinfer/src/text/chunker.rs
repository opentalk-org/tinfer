use std::ops::Range;

use pysbd::{Options, Segmenter};

use super::boundary::{CLAUSE_END, SENTENCE_END};
use crate::{Error, Result};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PreparedChunk {
    pub text: String,
    /// UTF-8 byte range of the input; it starts where `text` starts and also covers the
    /// whitespace up to the next chunk.
    pub source: Range<usize>,
    /// It is more text of the chunk before it, which an incremental model takes piece by
    /// piece; a chunk the chunker makes starts one.
    pub continues: bool,
}

/// A chunk shorter than this takes the next sentence too: a short sentence rendered alone
/// loses the intonation of its neighbours.
const MERGE_BELOW: usize = 120;
/// A sentence longer than this is cut, at a comma where one fits and at a space otherwise.
const SENTENCE_MAX: usize = 400;

/// How much more of the text may still arrive.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Input {
    /// The client is still sending.
    Open,
    /// The client has gone quiet without ending the text.
    Paused,
    /// Nothing more follows this text.
    Ended,
}

pub(crate) struct Chunker {
    segmenter: Segmenter,
}

impl Chunker {
    pub fn new(language: &str) -> Result<Self> {
        let code = language.split(['-', '_']).next().expect("language is non-empty");
        let segmenter =
            Segmenter::new(code, Options { clean: false, doc_type: None }).map_err(|error| Error::Validation(error.to_string()))?;
        Ok(Self { segmenter })
    }

    /// The chunks of `text` that are ready to render; `offset` is the byte position of `text`
    /// in the stream input. Sentences stay whole and short ones are joined. Open input holds
    /// back its last sentence, which may be unfinished, and a short last chunk, which the next
    /// sentence may join. A pause gives up the short chunk, and the last sentence too when it
    /// ends in sentence punctuation; a sentence cut off mid-way waits for its rest. So the
    /// result covers a prefix of `text` and may be empty.
    pub fn prepare(&self, text: &str, offset: usize, input: Input) -> Vec<PreparedChunk> {
        let mut sentences = self.sentence_chunks(text);
        let finished = input == Input::Ended || (input == Input::Paused && text.trim_end().ends_with(|last| SENTENCE_END.contains(last)));
        let open = if finished { None } else { sentences.pop() };
        let mut pieces = sentences.iter().flat_map(|sentence| cut(sentence)).collect::<Vec<_>>();
        if let Some(open) = open {
            // Only an overlong open sentence gives up text early; its last piece is still growing.
            let mut closed = cut(&open);
            closed.pop();
            pieces.extend(closed);
        }
        let mut chunks = join_short(pieces);
        if input == Input::Open && chunks.last().is_some_and(|chunk| is_short(chunk)) {
            chunks.pop();
        }
        let mut start = offset;
        chunks
            .into_iter()
            .map(|text| {
                let source = start..start + text.len();
                start = source.end;
                PreparedChunk { text, source, continues: false }
            })
            .collect()
    }

    fn sentence_chunks(&self, text: &str) -> Vec<String> {
        let Ok(sentences) = self.segmenter.segment(text) else {
            return vec![text.to_owned()];
        };
        let mut chunks = Vec::new();
        let mut cursor = 0;
        for sentence in sentences {
            let Some(relative) = text[cursor..].find(&sentence) else {
                return vec![text.to_owned()];
            };
            let start = cursor + relative;
            if start > cursor {
                chunks.push(text[cursor..start].to_owned());
            }
            cursor = start + sentence.len();
            chunks.push(text[start..cursor].to_owned());
        }
        if cursor < text.len() {
            chunks.push(text[cursor..].to_owned());
        }
        chunks.into_iter().filter(|chunk| !chunk.is_empty()).collect()
    }
}

fn split_after(text: &str, punctuation: &str) -> Vec<String> {
    let mut output = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((_, character)) = chars.next() {
        if !punctuation.contains(character) || !chars.peek().is_some_and(|(_, next)| next.is_whitespace()) {
            continue;
        }
        let mut end = chars.peek().map_or(text.len(), |(byte, _)| *byte);
        while let Some((byte, next)) = chars.peek().copied() {
            if !next.is_whitespace() {
                break;
            }
            chars.next();
            end = byte + next.len_utf8();
        }
        output.push(text[start..end].to_owned());
        start = end;
    }
    if start < text.len() {
        output.push(text[start..].to_owned());
    }
    output
}

fn split_words(text: &str) -> Vec<String> {
    let mut output = Vec::new();
    let mut start = 0;
    let mut in_space = false;
    for (byte, character) in text.char_indices() {
        if in_space && !character.is_whitespace() {
            output.push(text[start..byte].to_owned());
            start = byte;
        }
        in_space = character.is_whitespace();
    }
    if start < text.len() {
        output.push(text[start..].to_owned());
    }
    output
}

/// The pieces of one sentence: itself when it fits, else whole clauses up to the limit, with
/// a clause that is itself too long given up word by word.
fn cut(sentence: &str) -> Vec<String> {
    if sentence.chars().count() <= SENTENCE_MAX {
        return vec![sentence.to_owned()];
    }
    let mut parts = Vec::new();
    for clause in split_after(sentence, CLAUSE_END) {
        if clause.chars().count() <= SENTENCE_MAX {
            parts.push(clause);
        } else {
            parts.extend(split_words(&clause).iter().flat_map(|word| cut_word(word)));
        }
    }
    let mut pieces: Vec<String> = Vec::new();
    for part in parts {
        match pieces.last_mut() {
            Some(last) if last.chars().count() + part.chars().count() <= SENTENCE_MAX => last.push_str(&part),
            _ => pieces.push(part),
        }
    }
    pieces
}

/// A word with no space to cut at, such as a long URL, in pieces of the limit.
fn cut_word(word: &str) -> Vec<String> {
    let characters = word.chars().collect::<Vec<_>>();
    characters.chunks(SENTENCE_MAX).map(|piece| piece.iter().collect()).collect()
}

fn is_short(chunk: &str) -> bool {
    chunk.trim().chars().count() < MERGE_BELOW
}

/// Joins each piece onto the chunk before it while that chunk is still short.
fn join_short(pieces: Vec<String>) -> Vec<String> {
    let mut chunks: Vec<String> = Vec::new();
    for piece in pieces {
        match chunks.last_mut() {
            Some(last) if is_short(last) || piece.trim().is_empty() => last.push_str(&piece),
            _ => chunks.push(piece),
        }
    }
    chunks
}
