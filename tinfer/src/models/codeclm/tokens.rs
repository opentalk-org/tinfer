//! The model's text tokens: a byte-pair vocabulary with control tags, `<|category:tag|>`,
//! which steer how the text after them is said and are single tokens of their own.

use std::collections::HashSet;
use std::ops::Range;
use std::path::Path;

use tokenizers::Tokenizer;

use crate::models::Token;
use crate::text::{Boundary, boundary_before};
use crate::{Error, Result};

/// The tokens that frame a request: the text to say, then the audio to generate.
const TEXT: &str = "<|text|>";
const AUDIO: &str = "<|audio|>";

pub(super) struct Vocabulary {
    tokenizer: Tokenizer,
    text: u32,
    audio: u32,
    tags: HashSet<u32>,
    /// Special tokens that are not tags: they frame a prompt, so text may not contain them.
    framing: HashSet<u32>,
}

fn invalid(message: String) -> Error {
    Error::Validation(format!("codeclm tokenizer: {message}"))
}

impl Vocabulary {
    pub fn load(path: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(path).map_err(|error| invalid(format!("{}: {error}", path.display())))?;
        let id = |token: &str| tokenizer.token_to_id(token).ok_or_else(|| invalid(format!("no {token} token")));
        let (text, audio) = (id(TEXT)?, id(AUDIO)?);
        let special = tokenizer.get_added_tokens_decoder().into_iter().filter(|(_, token)| token.special);
        let (tags, framing): (Vec<_>, Vec<_>) = special.partition(|(_, token)| token.content.contains(':'));
        Ok(Self {
            text,
            audio,
            tags: tags.into_iter().map(|(id, _)| id).collect(),
            framing: framing.into_iter().map(|(id, _)| id).collect(),
            tokenizer,
        })
    }

    /// The tokens of `text`, each with the span of the word it belongs to: tokens that touch
    /// form one word, and the break before a word falls on its first token.
    pub fn tokenize(&self, text: &str) -> Result<Vec<Token>> {
        let encoding = self.tokenizer.encode(text, false).map_err(|error| invalid(error.to_string()))?;
        let (ids, offsets) = (encoding.get_ids(), encoding.get_offsets());
        if let Some(index) = ids.iter().position(|id| self.framing.contains(id)) {
            let (start, end) = offsets[index];
            return Err(Error::Validation(format!("the text contains the reserved token {}", &text[start..end])));
        }
        let mut tokens = Vec::<Token>::with_capacity(ids.len());
        let mut word = 0;
        for (index, (id, (start, end))) in ids.iter().zip(offsets).enumerate() {
            let joined = index > 0 && offsets[index - 1].1 == *start && !self.tags.contains(id) && !self.tags.contains(&ids[index - 1]);
            if !joined {
                word = index;
            }
            for earlier in &mut tokens[word..] {
                earlier.source.end = *end;
            }
            let boundary = if joined { Boundary::None } else { boundary_before(text, *start) };
            tokens.push(Token { id: *id, source: tokens.get(word).map_or(*start, |first| first.source.start)..*end, boundary });
        }
        Ok(tokens)
    }

    /// The words of `text`, runs of letters outside tags, each with the index of its last
    /// token: the last token that ends after the word starts and before the next word does.
    /// None when `text` does not tokenize to `ids`, as a piece cut from a longer text may
    /// not, or when a word has no token of its own.
    pub fn words(&self, text: &str, ids: &[u32]) -> Option<Vec<(Range<usize>, usize)>> {
        let encoding = self.tokenizer.encode(text, false).ok()?;
        if encoding.get_ids() != ids {
            return None;
        }
        let offsets = encoding.get_offsets();
        let tagged = |at: usize| ids.iter().zip(offsets).any(|(id, (start, end))| self.tags.contains(id) && (*start..*end).contains(&at));
        let mut words = Vec::<Range<usize>>::new();
        let mut open = false;
        for (at, character) in text.char_indices() {
            let letter = character.is_alphabetic() && !tagged(at);
            match (letter, open) {
                (true, true) => words.last_mut().expect("a word is open").end = at + character.len_utf8(),
                (true, false) => words.push(at..at + character.len_utf8()),
                (false, _) => {}
            }
            open = letter;
        }
        let mut last = vec![None; words.len()];
        for (index, (id, (_, end))) in ids.iter().zip(offsets).enumerate() {
            let started = words.partition_point(|word| word.start < *end);
            if started > 0 && !self.tags.contains(id) {
                last[started - 1] = Some(index);
            }
        }
        words.into_iter().zip(last).map(|(word, last)| last.map(|last| (word, last))).collect()
    }

    pub fn is_tag(&self, id: u32) -> bool {
        self.tags.contains(&id)
    }

    /// A request's prompt: the text token, the text's tokens, the audio token.
    pub fn request(&self, tokens: impl Iterator<Item = u32>) -> Vec<i32> {
        [self.text].into_iter().chain(tokens).chain([self.audio]).map(|id| id as i32).collect()
    }
}
