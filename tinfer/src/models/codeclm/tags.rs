//! A unit's tokens: its text in the byte-pair vocabulary, with the control tags its markup
//! asks for. A style's tag opens the unit; an action's tag stands where the action is.

use std::ops::Range;

use super::tokens::Vocabulary;
use crate::models::{Controls, Cue, Mark, Styling, Token, Unit};
use crate::text::{Boundary, boundary_before};
use crate::{Error, Result};

/// How hard a unit's tags steer its sampling: `start` from its first row, then each entry of
/// `later` once so many of its words are said.
pub(super) struct Steering {
    pub start: f32,
    pub later: Vec<(usize, f32)>,
}

impl Steering {
    /// Whether the unit needs its twin without the tags: some stretch is not sampled as the
    /// model renders the tags by itself.
    pub fn guided(&self) -> bool {
        std::iter::once(self.start).chain(self.later.iter().map(|(_, guidance)| *guidance)).any(|guidance| guidance != 1.0)
    }
}

/// Tag guidance at a style strength of 1: strength is a fraction, and one half is the model's
/// own rendering of a tag, guidance 1.
const STRENGTH_GUIDANCE: f64 = 2.0;

/// The guidance while `styles` are open: none when none is, so the text is said as without
/// tags; else the innermost style's strength, or `default` when it gives none.
/// The bare element tags in `text`, as the `<speak>` a text may come wrapped in: the model
/// reads them and says nothing, so no word is in them.
fn elements(text: &str) -> Vec<Range<usize>> {
    let element = |(at, _): (usize, &str)| {
        let end = at + text[at..].find('>')?;
        let name = text[at + 1..end].trim_start_matches('/');
        let named = name.starts_with(|first: char| first.is_ascii_alphabetic()) && name.chars().all(|character| character.is_ascii_alphanumeric());
        named.then_some(at..end + 1)
    };
    text.match_indices('<').filter_map(element).collect()
}

fn guidance(styles: &[Styling], default: f32) -> f32 {
    match styles.last() {
        None => 0.0,
        Some(_) => styles.iter().rev().find_map(|style| style.strength).map_or(default, |strength| (STRENGTH_GUIDANCE * strength) as f32),
    }
}

impl Vocabulary {
    /// The steering of `unit`, whose guidance is `default` where its styles give no strength.
    /// A unit without styles is steered by `default` throughout, for its sounds. A rate or a
    /// pitch needs a guidance of its own to be what was asked: the unit is steered at least
    /// that hard throughout, and exactly so where no style is open. A style
    /// that opens or closes inside the unit changes the steering once the words before that
    /// point are said, which takes `words`, the unit's words; without them the unit is
    /// steered throughout as where its first style is open.
    pub fn steering(&self, unit: &Unit, default: f32, words: Option<&[(Range<usize>, usize)]>) -> Steering {
        let changes = unit.cues.iter().filter_map(|cue| match &cue.mark {
            Mark::Styles(styles) => Some((cue.at, styles)),
            Mark::Action(_) => None,
        });
        let sets = std::iter::once((0, &unit.styles)).chain(changes).collect::<Vec<_>>();
        let asked = self.prosody(&unit.scope.controls).iter().map(|tag| tag.guidance).reduce(f32::max);
        let guidance = |styles: &[Styling]| guidance(styles, default).max(asked.unwrap_or(0.0));
        match (sets.iter().find(|(_, styles)| !styles.is_empty()), words) {
            (None, _) => Steering { start: asked.unwrap_or(default), later: Vec::new() },
            (Some((_, styles)), None) => Steering { start: guidance(styles), later: Vec::new() },
            (Some(_), Some(words)) => Steering {
                start: guidance(&unit.styles),
                later: sets[1..].iter().map(|(at, styles)| (words.partition_point(|(word, _)| word.start < *at), guidance(styles))).collect(),
            },
        }
    }

    /// The unit's tokens without the tags that are steered: its style, speed and pitch tags
    /// when it has any, so its sounds stay where no style is open; else its sound tags.
    pub fn plain(&self, ids: &[u32]) -> Vec<i32> {
        let style = |id: &u32| self.is_steered(*id);
        let steered = |id: &u32| if ids.iter().any(style) { style(id) } else { self.tags.contains(id) };
        ids.iter().filter(|id| !steered(id)).map(|id| *id as i32).collect()
    }

    /// The tokens of `text` with the tags its markup asks for: a style's tag where the style
    /// opens, or at the start for one open already, and an action's tag where it stands. A
    /// style tag says how the text after it is said, so none is written where no text
    /// follows. A tag from the markup has an empty source, as no text renders it. The tags
    /// for the rate and pitch of `controls` come first.
    pub fn tokenize(&self, text: &str, controls: &Controls, styles: &[Styling], cues: &[Cue]) -> Result<Vec<Token>> {
        let tag = |id: u32, at: usize| Token { id, source: at..at, boundary: Boundary::None };
        let spoken = |from: usize| !text[from..].trim().is_empty();
        let mut tokens = Vec::new();
        if spoken(0) {
            tokens.extend(self.prosody(controls).into_iter().map(|prosody| tag(prosody.id, 0)));
            tokens.extend(styles.iter().map(|style| tag(self.styles[&style.name], 0)));
        }
        let (mut start, mut open) = (0, styles);
        for cue in cues {
            let tags = match &cue.mark {
                Mark::Action(kind) => vec![self.actions[kind]],
                Mark::Styles(next) => {
                    let opened = next.iter().filter(|style| !open.contains(style) && spoken(cue.at)).map(|style| self.styles[&style.name]).collect();
                    open = next;
                    opened
                }
            };
            // The text is tokenized whole between tags, so a style that closes cuts no word.
            if !tags.is_empty() {
                tokens.extend(self.piece(text, start..cue.at)?);
                tokens.extend(tags.into_iter().map(|id| tag(id, cue.at)));
                start = cue.at;
            }
        }
        tokens.extend(self.piece(text, start..text.len())?);
        Ok(tokens)
    }

    /// The tokens of a piece of `text`, each with the span of the word it belongs to: tokens
    /// that touch form one word, and the break before a word falls on its first token.
    fn piece(&self, text: &str, piece: Range<usize>) -> Result<Vec<Token>> {
        let encoding = self.tokenizer.encode(&text[piece.clone()], false).map_err(|error| Error::Validation(format!("codeclm tokenizer: {error}")))?;
        let (ids, offsets) = (encoding.get_ids(), encoding.get_offsets());
        if let Some(index) = ids.iter().position(|id| self.framing.contains(id)) {
            let (start, end) = offsets[index];
            return Err(Error::Validation(format!("the text contains the reserved token {}", &text[piece.start + start..piece.start + end])));
        }
        let mut tokens = Vec::<Token>::with_capacity(ids.len());
        let mut word = 0;
        for (index, (id, (start, end))) in ids.iter().zip(offsets).enumerate() {
            let (start, end) = (piece.start + start, piece.start + end);
            let joined = index > 0 && piece.start + offsets[index - 1].1 == start && !self.tags.contains(id) && !self.tags.contains(&ids[index - 1]);
            if !joined {
                word = index;
            }
            for earlier in &mut tokens[word..] {
                earlier.source.end = end;
            }
            let boundary = if joined { Boundary::None } else { boundary_before(text, start) };
            tokens.push(Token { id: *id, source: tokens.get(word).map_or(start, |first| first.source.start)..end, boundary });
        }
        Ok(tokens)
    }

    /// The words of `text`: every piece between spaces or tags that has a letter or a digit
    /// in it, from its first letter or digit to its end, each with the index in `tokens` of
    /// its last token: the last token that ends after the word starts and before the next
    /// word does. None when `text` does not tokenize to `tokens`, as a piece cut from a
    /// longer text may not, or when a word has no token of its own.
    pub fn words(&self, text: &str, tokens: &[Token]) -> Option<Vec<(Range<usize>, usize)>> {
        // The text between the markup's tags was tokenized piece by piece; so it is here.
        let from_markup = |token: &Token| token.source.is_empty() && self.tags.contains(&token.id);
        let cuts = tokens.iter().enumerate().filter(|(_, token)| from_markup(token)).map(|(index, token)| (index, token.source.start));
        let (mut first, mut start) = (0, 0);
        // Each text token: its index in `tokens`, its id and its own span of `text`.
        let mut spans = Vec::<(usize, u32, usize, usize)>::new();
        for (index, at) in cuts.chain([(tokens.len(), text.len())]) {
            let encoding = self.tokenizer.encode(text.get(start..at)?, false).ok()?;
            if !encoding.get_ids().iter().eq(tokens[first..index].iter().map(|token| &token.id)) {
                return None;
            }
            let own = encoding.get_ids().iter().zip(encoding.get_offsets()).enumerate();
            spans.extend(own.map(|(offset, (id, (from, to)))| (first + offset, *id, start + from, start + to)));
            (first, start) = (index + 1, at);
        }
        let elements = elements(text);
        let tagged = |at: usize| spans.iter().any(|(_, id, start, end)| self.tags.contains(id) && (*start..*end).contains(&at)) || elements.iter().any(|element| element.contains(&at));
        // All that the model says is in a word, so the pointer never stands still while it
        // speaks: a number, a time or an address is one word however it is written, and what
        // has no letter or digit is not said. The head was trained on words cut this way.
        let apart = |from: usize, to: usize| text[from..to].char_indices().any(|(offset, character)| character.is_whitespace() || tagged(from + offset));
        let mut words = Vec::<Range<usize>>::new();
        for (at, character) in text.char_indices().filter(|(at, character)| character.is_alphanumeric() && !tagged(*at)) {
            let end = at + character.len_utf8();
            match words.last_mut() {
                Some(word) if !apart(word.end, at) => word.end = end,
                _ => words.push(at..end),
            }
        }
        // What is written against a word, as the mark that ends a sentence is, is reported
        // with it: the word goes on to the next space, tag or word.
        let starts = words.iter().skip(1).map(|word| word.start).chain([text.len()]).collect::<Vec<_>>();
        for (word, next) in words.iter_mut().zip(starts) {
            let attached = text[word.end..next].char_indices().find(|(at, character)| character.is_whitespace() || tagged(word.end + at));
            word.end = attached.map_or(next, |(at, _)| word.end + at);
        }
        let mut last = vec![None; words.len()];
        for (index, id, _, end) in &spans {
            let started = words.partition_point(|word| word.start < *end);
            if started > 0 && !self.tags.contains(id) {
                last[started - 1] = Some(*index);
            }
        }
        words.into_iter().zip(last).map(|(word, last)| last.map(|last| (word, last))).collect()
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::Vocabulary;
    use crate::models::{Controls, Cue, Mark, Scope, Styling, Unit};

    fn vocabulary() -> Vocabulary {
        let weights = PathBuf::from(std::env::var("TINFER_CODECLM_WEIGHTS").expect("TINFER_CODECLM_WEIGHTS names weights.safetensors"));
        Vocabulary::load(&weights.parent().unwrap().parent().unwrap().join("tokenizer.json")).unwrap()
    }

    #[test]
    #[ignore = "needs TINFER_CODECLM_WEIGHTS beside a tokenizer.json"]
    fn tags_stand_where_the_markup_asks_and_steering_follows_the_words() {
        let vocabulary = vocabulary();
        let text = "Ala ma kota i psa.";
        let whisper = vec![Styling { name: "whispering".into(), strength: Some(1.0) }];
        let cues = vec![
            Cue { at: 7, mark: Mark::Styles(whisper.clone()) },
            Cue { at: 12, mark: Mark::Action("laughter".into()) },
            Cue { at: 14, mark: Mark::Styles(Vec::new()) },
        ];
        let tokens = vocabulary.tokenize(text, &Controls::NEUTRAL, &[], &cues).unwrap();
        let tags = tokens.iter().filter(|token| token.source.is_empty()).map(|token| (token.id, token.source.start)).collect::<Vec<_>>();
        assert_eq!(tags, [(vocabulary.styles["whispering"], 7), (vocabulary.actions["laughter"], 12)]);
        let words = vocabulary.words(text, &tokens).expect("the pieces tokenize as they did");
        assert_eq!(words.iter().map(|(word, _)| &text[word.clone()]).collect::<Vec<_>>(), ["Ala", "ma", "kota", "i", "psa."]);
        assert!(words.iter().all(|(_, last)| !tokens[*last].source.is_empty()));

        let scope = Scope { voice: String::new(), language: String::new(), controls: crate::models::Controls::NEUTRAL, gain: 1.0 };
        let unit = Unit { id: 0, text: text.into(), scope, continues: false, styles: Vec::new(), cues, tokens: tokens.clone() };
        let steering = vocabulary.steering(&unit, 1.0, Some(&words));
        assert_eq!((steering.start, steering.later.as_slice()), (0.0, [(2, 2.0), (4, 0.0)].as_slice()));
        let ids = tokens.iter().map(|token| token.id).collect::<Vec<_>>();
        let plain = vocabulary.plain(&ids);
        assert!(plain.contains(&(vocabulary.actions["laughter"] as i32)) && !plain.contains(&(vocabulary.styles["whispering"] as i32)));

        assert!(vocabulary.tokenize("  ", &Controls::NEUTRAL, &whisper, &[]).unwrap().iter().all(|token| !vocabulary.is_tag(token.id)));
    }
}
