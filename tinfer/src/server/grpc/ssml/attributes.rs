use super::profile::Scope;
use super::lexer::Attribute;
use super::values;
use super::{Code, SsmlError};
use crate::markup::{Action, Control, DateOrder, Event, Language, Level, Mode, Normalize, Prosody, Strength, Style};

pub(super) enum Element {
    Scope(Scope),
    Event(Event),
}

/// The attributes of one start tag. Each element takes the ones it defines; any left over
/// is not in the profile.
pub(super) struct Attributes(pub Vec<Attribute>);

impl Attributes {
    pub fn take(&mut self, name: &str) -> Option<Attribute> {
        let index = self.0.iter().position(|attribute| attribute.name == name)?;
        Some(self.0.remove(index))
    }

    fn text(&mut self, name: &str) -> Option<String> {
        self.take(name).map(|attribute| attribute.value)
    }

    fn parse<T>(&mut self, name: &str, parse: impl Fn(&str) -> Option<T>, expected: &str) -> Result<Option<T>, SsmlError> {
        let Some(attribute) = self.take(name) else { return Ok(None) };
        parse(&attribute.value).map(Some).ok_or_else(|| {
            let message = format!("invalid {name} {:?}: expected {expected}", attribute.value);
            SsmlError::new(Code::InvalidArgument, attribute.offset, message)
        })
    }

    fn check(&mut self, name: &str, valid: fn(&str) -> bool, expected: &str) -> Result<Option<String>, SsmlError> {
        self.parse(name, |value| valid(value).then(|| value.to_owned()), expected)
    }

    fn nonempty(&mut self, name: &str) -> Result<Option<String>, SsmlError> {
        self.check(name, |value| !value.is_empty(), "a nonempty value")
    }

    fn finish(self) -> Result<(), SsmlError> {
        match self.0.into_iter().next() {
            Some(attribute) => {
                Err(SsmlError::new(Code::InvalidArgument, attribute.offset, format!("attribute is not allowed here: {}", attribute.name)))
            }
            None => Ok(()),
        }
    }
}

/// Reads one element's attributes. `id` is its `xml:id`, which every element may carry.
pub(super) fn element(name: &str, mut attributes: Attributes, id: Option<String>, offset: usize) -> Result<Element, SsmlError> {
    let invalid = |message: String| SsmlError::new(Code::InvalidArgument, offset, message);
    let language = |attributes: &mut Attributes| attributes.parse("xml:lang", values::language, "a BCP-47 tag or und");
    let element = match name {
        "speak" => Element::Scope(Scope::Speak { language: language(&mut attributes)? }),
        "p" => Element::Scope(Scope::Paragraph),
        "s" => Element::Scope(Scope::Sentence),
        "voice" => Element::Scope(Scope::Voice {
            name: required(attributes.nonempty("name")?, "name", offset)?,
            stability: attributes.parse("stability", values::fraction, "a number in [0, 1]")?,
        }),
        "lang" => Element::Scope(Scope::Control(Control::Language(required(language(&mut attributes)?, "xml:lang", offset)?))),
        "prosody" => Element::Scope(Scope::Control(Control::Prosody(prosody(&mut attributes, offset)?))),
        "emphasis" => Element::Scope(Scope::Control(Control::Emphasis(
            attributes.parse("level", level, "strong, moderate, none or reduced")?.unwrap_or(Level::Moderate),
        ))),
        "break" => Element::Event(Event::Break {
            time: attributes.parse("time", values::time, "a nonnegative time in ms or s")?,
            strength: attributes.parse("strength", strength, "none, x-weak, weak, medium, strong or x-strong")?,
        }),
        "mark" => Element::Event(Event::Mark(required(attributes.nonempty("name")?, "name", offset)?)),
        "say-as" => Element::Scope(Scope::Control(Control::SayAs {
            interpret_as: required(attributes.nonempty("interpret-as")?, "interpret-as", offset)?,
            format: attributes.nonempty("format")?,
            detail: attributes.nonempty("detail")?,
        })),
        "sub" => Element::Scope(Scope::Control(Control::Substitute(required(attributes.text("alias"), "alias", offset)?))),
        "phoneme" => Element::Scope(Scope::Control(Control::Phoneme {
            alphabet: required(attributes.nonempty("alphabet")?, "alphabet", offset)?,
            ph: required(attributes.nonempty("ph")?, "ph", offset)?,
        })),
        "lexicon" => {
            let uri = required(attributes.check("uri", values::lexicon_uri, "an asset: or request:lexicon/ URI")?, "uri", offset)?;
            attributes.check("type", |kind| kind == "application/pls+xml", "application/pls+xml")?;
            Element::Event(Event::Lexicon { id: required(id, "xml:id", offset)?, uri })
        }
        "lookup" => Element::Scope(Scope::Control(Control::Lookup(required(attributes.nonempty("ref")?, "ref", offset)?))),
        "audio" => Element::Event(Event::Audio(required(attributes.check("src", values::asset, "an asset: URI")?, "src", offset)?)),
        "style" => Element::Scope(Scope::Control(Control::Style(style(&mut attributes, offset)?))),
        "normalize" => Element::Scope(Scope::Control(Control::Normalize(normalize(&mut attributes, offset)?))),
        "turn" => Element::Scope(Scope::Turn {
            speaker: required(attributes.check("speaker", values::alias, "a speaker alias")?, "speaker", offset)?,
        }),
        "do" => Element::Event(Event::Action(action(&mut attributes, offset)?)),
        "pause" => {
            let min = required(attributes.parse("min", values::time, "a nonnegative time in ms or s")?, "min", offset)?;
            let max = required(attributes.parse("max", values::time, "a nonnegative time in ms or s")?, "max", offset)?;
            if min > max {
                return Err(invalid("pause min exceeds max".into()));
            }
            Element::Event(Event::Pause { min, max })
        }
        "options" => {
            let schema = required(attributes.check("schema", values::urn, "a provider namespace URN")?, "schema", offset)?;
            let value = required(attributes.take("value"), "value", offset)?;
            let value = values::json_object(&value.value)
                .map_err(|error| SsmlError::new(Code::InvalidArgument, value.offset, format!("invalid options value: {error}")))?;
            Element::Scope(Scope::Control(Control::Options { schema, value }))
        }
        "native" => Element::Scope(Scope::Control(Control::Native(required(attributes.nonempty("dialect")?, "dialect", offset)?))),
        name => return Err(invalid(format!("element is not in the profile: {name}"))),
    };
    attributes.finish()?;
    Ok(element)
}

fn required<T>(value: Option<T>, name: &str, offset: usize) -> Result<T, SsmlError> {
    value.ok_or_else(|| SsmlError::new(Code::InvalidArgument, offset, format!("missing required attribute: {name}")))
}

fn prosody(attributes: &mut Attributes, offset: usize) -> Result<Prosody, SsmlError> {
    let time = "a positive time in ms or s";
    let prosody = Prosody {
        rate: attributes.parse("rate", values::rate, "a positive percentage or default")?,
        pitch: attributes.parse("pitch", values::pitch, "signed semitones such as -2st, or default")?,
        volume: attributes.parse("volume", values::volume, "signed decibels such as -6dB, silent or default")?,
        duration: attributes.parse("duration", values::positive_time, time)?,
        tolerance: attributes.parse("tolerance", values::time, "a nonnegative time in ms or s")?,
    };
    let invalid = |message: &str| Err(SsmlError::new(Code::InvalidArgument, offset, message));
    match prosody {
        Prosody { rate: None, pitch: None, volume: None, duration: None, .. } => {
            invalid("prosody requires rate, pitch, volume or duration")
        }
        Prosody { rate: Some(_), duration: Some(_), .. } => invalid("prosody rate and duration are mutually exclusive"),
        Prosody { duration: None, tolerance: Some(_), .. } => invalid("tolerance requires duration"),
        prosody => Ok(prosody),
    }
}

fn style(attributes: &mut Attributes, offset: usize) -> Result<Style, SsmlError> {
    let style = Style {
        name: attributes.nonempty("name")?,
        strength: attributes.parse("strength", values::fraction, "a number in [0, 1]")?,
        prompt: attributes.text("prompt"),
        preset: attributes.nonempty("preset")?,
        reference: attributes.check("reference", values::asset, "an asset: URI")?,
    };
    match (&style.name, &style.prompt, &style.preset, &style.reference) {
        (None, None, None, None) => {
            Err(SsmlError::new(Code::InvalidArgument, offset, "style requires name, prompt, preset or reference"))
        }
        _ => Ok(style),
    }
}

fn normalize(attributes: &mut Attributes, offset: usize) -> Result<Normalize, SsmlError> {
    let normalize = Normalize {
        mode: attributes.parse("mode", mode, "auto or verbatim")?.unwrap_or(Mode::Auto),
        profile: attributes.check("profile", values::profile_id, "a registered profile such as general/1")?,
        locale: attributes.parse("locale", locale, "a BCP-47 tag")?,
        date_order: attributes.parse("date-order", date_order, "dmy, mdy or ymd")?,
        time_zone: attributes.check("time-zone", values::time_zone, "an IANA time zone")?,
        reference_date: attributes.check("reference-date", values::date, "a YYYY-MM-DD date")?,
    };
    let automatic = normalize.profile.is_some()
        || normalize.date_order.is_some()
        || normalize.time_zone.is_some()
        || normalize.reference_date.is_some();
    match normalize.mode == Mode::Verbatim && automatic {
        true => Err(SsmlError::new(Code::InvalidArgument, offset, "verbatim normalization conflicts with automatic rules")),
        false => Ok(normalize),
    }
}

fn action(attributes: &mut Attributes, offset: usize) -> Result<Action, SsmlError> {
    let kind =
        attributes.nonempty("kind")?.ok_or_else(|| SsmlError::new(Code::InvalidArgument, offset, "missing required attribute: kind"))?;
    let (prompt, text) = (attributes.text("prompt"), attributes.nonempty("text")?);
    let phonemes = match (attributes.nonempty("alphabet")?, attributes.nonempty("ph")?) {
        (Some(alphabet), Some(ph)) => Some((alphabet, ph)),
        (None, None) => None,
        _ => return Err(SsmlError::new(Code::InvalidArgument, offset, "do alphabet and ph must appear together")),
    };
    Ok(Action { kind, prompt, text, phonemes })
}

fn locale(text: &str) -> Option<String> {
    match values::language(text)? {
        Language::Tag(tag) => Some(tag),
        Language::Detect => None,
    }
}

fn level(text: &str) -> Option<Level> {
    Some(match text {
        "strong" => Level::Strong,
        "moderate" => Level::Moderate,
        "none" => Level::None,
        "reduced" => Level::Reduced,
        _ => return None,
    })
}

fn strength(text: &str) -> Option<Strength> {
    Some(match text {
        "none" => Strength::None,
        "x-weak" => Strength::ExtraWeak,
        "weak" => Strength::Weak,
        "medium" => Strength::Medium,
        "strong" => Strength::Strong,
        "x-strong" => Strength::ExtraStrong,
        _ => return None,
    })
}

fn mode(text: &str) -> Option<Mode> {
    Some(match text {
        "auto" => Mode::Auto,
        "verbatim" => Mode::Verbatim,
        _ => return None,
    })
}

fn date_order(text: &str) -> Option<DateOrder> {
    Some(match text {
        "dmy" => DateOrder::Dmy,
        "mdy" => DateOrder::Mdy,
        "ymd" => DateOrder::Ymd,
        _ => return None,
    })
}
