//! The model's text tokens: a byte-pair vocabulary with control tags, `<|category:tag|>`,
//! which steer how the text after them is said and are single tokens of their own.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use tokenizers::Tokenizer;

use crate::{Error, Result};

/// The tokens that frame a request: the text to say, then the audio to generate.
const TEXT: &str = "<|text|>";
const AUDIO: &str = "<|audio|>";

/// The tokens around a unit's text in its prompt.
#[derive(Clone)]
pub(super) struct Frame {
    text: i32,
    audio: i32,
    /// What stands between the text carried from the unit before and the unit's own.
    space: Vec<i32>,
}

impl Frame {
    /// A unit's prompt: the text token, the text carried from the unit before it if any,
    /// its own text, the audio token.
    pub fn prompt(&self, carried: Option<&[i32]>, ids: &[i32]) -> Vec<i32> {
        let before = carried.into_iter().flat_map(|carried| carried.iter().chain(&self.space));
        [self.text].into_iter().chain(before.copied()).chain(ids.iter().copied()).chain([self.audio]).collect()
    }

    /// Prompt tokens a carried text of `carried` tokens puts before the unit's own.
    pub fn shift(&self, carried: usize) -> usize {
        carried + self.space.len()
    }
}

pub(super) struct Vocabulary {
    pub(super) tokenizer: Tokenizer,
    text: u32,
    audio: u32,
    pub(super) tags: HashSet<u32>,
    /// Special tokens that are not tags: they frame a prompt, so text may not contain them.
    pub(super) framing: HashSet<u32>,
    /// The tags a style asks for by name: how the text after them is said.
    pub(super) styles: BTreeMap<String, u32>,
    /// The tags an action asks for by kind: a sound made where they stand.
    pub(super) actions: BTreeMap<String, u32>,
}

/// The categories of tags that are delivery styles, and the one that is sounds.
const STYLE_TAGS: [&str; 2] = ["emotion", "style"];
const ACTION_TAGS: &str = "sfx";

/// A tag's category and name, from `<|category:name|>`.
fn tag_parts(content: &str) -> Option<(&str, &str)> {
    content.strip_prefix("<|")?.strip_suffix("|>")?.split_once(':')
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
        let named = |wanted: &[&str]| {
            let parts = tags.iter().filter_map(|(id, token)| tag_parts(&token.content).map(|(category, name)| (category, name, *id)));
            parts.filter(|(category, _, _)| wanted.contains(category)).map(|(_, name, id)| (name.to_owned(), id)).collect::<BTreeMap<_, _>>()
        };
        Ok(Self {
            text,
            audio,
            styles: named(&STYLE_TAGS),
            actions: named(&[ACTION_TAGS]),
            tags: tags.into_iter().map(|(id, _)| id).collect(),
            framing: framing.into_iter().map(|(id, _)| id).collect(),
            tokenizer,
        })
    }

    pub fn is_tag(&self, id: u32) -> bool {
        self.tags.contains(&id)
    }

    pub fn frame(&self) -> Result<Frame> {
        let space = self.tokenizer.encode(" ", false).map_err(|error| invalid(error.to_string()))?;
        Ok(Frame { text: self.text as i32, audio: self.audio as i32, space: space.get_ids().iter().map(|id| *id as i32).collect() })
    }
}

#[cfg(test)]
mod tests {
    use super::Frame;

    #[test]
    fn a_carried_text_comes_before_the_units_own_inside_one_text() {
        let frame = Frame { text: 1, audio: 2, space: vec![9] };
        assert_eq!(frame.prompt(None, &[5, 6]), [1, 5, 6, 2]);
        assert_eq!(frame.prompt(Some(&[3, 4]), &[5, 6]), [1, 3, 4, 9, 5, 6, 2]);
        assert_eq!(frame.shift(2), 3);
    }
}
