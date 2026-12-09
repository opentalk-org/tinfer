//! The model's text tokens: a byte-pair vocabulary with control tags, `<|category:tag|>`,
//! which steer how the text after them is said and are single tokens of their own.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use tokenizers::Tokenizer;

use crate::models::Controls;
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
    /// The speed and pitch tags, which a unit's rate and pitch ask for.
    controlled: BTreeMap<&'static str, u32>,
}

/// The categories of tags that are delivery styles, and the one that is sounds.
const STYLE_TAGS: [&str; 4] = ["emotion", "style", "prosody", "env"];
const ACTION_TAGS: &str = "sfx";

/// The speed and pitch tags, which a rate or a pitch asks for, so they are no styles.
const CONTROLLED: [&str; 6] = ["speed_very_slow", "speed_slow", "speed_fast", "speed_very_fast", "pitch_low", "pitch_high"];

/// A tag and what it does at each tag guidance, weakest first. Measured as the median over
/// twelve sentences in the `best` voice, two or three takes each; guidance 0 is no tag and
/// 10 the most a stream may ask for.
pub(super) struct Curve {
    tag: &'static str,
    points: &'static [(f32, f64)],
}

/// The speaking rate as a multiple of the rate without a tag. `speed_very_slow` slows less
/// than `speed_slow` and `speed_fast` speeds less than `speed_very_fast`, so they are not used.
const SLOWER: Curve = Curve {
    tag: "speed_slow",
    points: &[(0.0, 1.0), (1.0, 0.95), (1.5, 0.92), (2.0, 0.87), (3.0, 0.84), (4.0, 0.78), (6.0, 0.67), (8.0, 0.61), (10.0, 0.52)],
};
const FASTER: Curve = Curve {
    tag: "speed_very_fast",
    points: &[(0.0, 1.0), (1.0, 1.07), (1.5, 1.10), (2.0, 1.13), (4.0, 1.26), (6.0, 1.39), (8.0, 1.49), (10.0, 1.72)],
};

/// The shift of the median pitch in semitones. Past guidance 1 `pitch_low` drops the voice
/// by an octave, so it stops there.
const LOWER: Curve = Curve { tag: "pitch_low", points: &[(0.0, 0.0), (0.5, -1.1), (1.0, -3.6)] };
const HIGHER: Curve = Curve { tag: "pitch_high", points: &[(0.0, 0.0), (0.5, 1.0), (1.0, 2.4), (1.5, 5.6), (2.0, 8.4)] };

impl Curve {
    /// The guidance at which the tag does `wanted`, between the measured points; past the
    /// last point its guidance, which is as far as the tag goes.
    fn guidance(&self, wanted: f64) -> f32 {
        let reach = |effect: f64| (effect - self.points[0].1).abs();
        let above = self.points.iter().position(|(_, effect)| reach(*effect) >= reach(wanted));
        match above {
            None => self.points[self.points.len() - 1].0,
            Some(0) => self.points[0].0,
            Some(index) => {
                let ((low, from), (high, to)) = (self.points[index - 1], self.points[index]);
                low + (high - low) * ((reach(wanted) - reach(from)) / (reach(to) - reach(from))) as f32
            }
        }
    }
}

/// A speed or pitch tag a unit is said with.
pub(super) struct Prosody {
    pub name: &'static str,
    pub id: u32,
    /// The tag guidance at which the tag gives what was asked.
    pub guidance: f32,
}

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
        let controlled = CONTROLLED.iter().map(|name| Ok((*name, id(&format!("<|prosody:{name}|>"))?))).collect::<Result<BTreeMap<_, _>>>()?;
        Ok(Self {
            text,
            audio,
            styles: named(&STYLE_TAGS).into_iter().filter(|(name, _)| !controlled.contains_key(name.as_str())).collect(),
            controlled,
            actions: named(&[ACTION_TAGS]),
            tags: tags.into_iter().map(|(id, _)| id).collect(),
            framing: framing.into_iter().map(|(id, _)| id).collect(),
            tokenizer,
        })
    }

    /// The tags that say a unit at `controls`: a speed tag for a rate other than the model's
    /// own and a pitch tag for a shift, each at the guidance that gives what is asked, as
    /// far as the tag goes.
    pub fn prosody(&self, controls: &Controls) -> Vec<Prosody> {
        let rate = [(controls.rate < 1.0, &SLOWER), (controls.rate > 1.0, &FASTER)].into_iter().map(|(asked, curve)| (asked, curve, controls.rate));
        let pitch = [(controls.pitch < 0.0, &LOWER), (controls.pitch > 0.0, &HIGHER)].into_iter().map(|(asked, curve)| (asked, curve, controls.pitch));
        let asked = rate.chain(pitch).filter(|(asked, _, _)| *asked);
        asked.map(|(_, curve, wanted)| Prosody { name: curve.tag, id: self.controlled[curve.tag], guidance: curve.guidance(wanted) }).collect()
    }

    /// Whether `id` is a tag the markup's styles, rate or pitch put in a unit.
    pub fn is_steered(&self, id: u32) -> bool {
        self.styles.values().chain(self.controlled.values()).any(|tag| *tag == id)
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
    use super::{FASTER, Frame, HIGHER, SLOWER};

    #[test]
    fn a_curve_gives_the_guidance_for_what_is_asked_and_stops_at_its_end() {
        assert_eq!(SLOWER.guidance(0.95), 1.0);
        assert!((SLOWER.guidance(0.9) - 1.7).abs() < 1e-3);
        assert_eq!(SLOWER.guidance(0.5), 10.0);
        assert!((SLOWER.guidance(0.64) - 7.0).abs() < 1e-3);
        assert!((FASTER.guidance(1.035) - 0.5).abs() < 1e-3);
        assert_eq!(HIGHER.guidance(12.0), 2.0);
        assert!((HIGHER.guidance(4.0) - 1.25).abs() < 1e-3);
    }

    #[test]
    fn a_carried_text_comes_before_the_units_own_inside_one_text() {
        let frame = Frame { text: 1, audio: 2, space: vec![9] };
        assert_eq!(frame.prompt(None, &[5, 6]), [1, 5, 6, 2]);
        assert_eq!(frame.prompt(Some(&[3, 4]), &[5, 6]), [1, 3, 4, 9, 5, 6, 2]);
        assert_eq!(frame.shift(2), 3);
    }
}
