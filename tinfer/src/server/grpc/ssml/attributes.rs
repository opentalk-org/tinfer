use super::profile::Scope;
use super::lexer::Attribute;
use super::values;
use super::{Code, SsmlError};
use crate::markup::{Action, Control, DateOrder, Event, Language, Mode, Normalize, Prosody, Source, Style};

const INTERPRETATIONS: &str = "cardinal, ordinal, digits, date, time, telephone or currency";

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

/// Reads one element's attributes.
pub(super) fn element(name: &str, mut attributes: Attributes, offset: usize) -> Result<Element, SsmlError> {
    let invalid = |message: String| SsmlError::new(Code::InvalidArgument, offset, message);
    let language = |attributes: &mut Attributes| attributes.parse("xml:lang", values::language, "a BCP-47 tag or und");
    let element = match name {
        "speak" => Element::Scope(Scope::Speak { language: language(&mut attributes)? }),
        "lang" => Element::Scope(Scope::Control(Control::Language(required(language(&mut attributes)?, "xml:lang", offset)?))),
        "prosody" => Element::Scope(Scope::Control(Control::Prosody(prosody(&mut attributes, offset)?))),
        "emphasis" => Element::Scope(Scope::Control(Control::Emphasis(required(
            attributes.parse("strength", values::fraction, "a number in [0, 1]")?,
            "strength",
            offset,
        )?))),
        "break" => Element::Event(match attributes.parse("time", values::time_range, "a time in ms or s, or a range such as 300ms-500ms")? {
            None => Event::Break { time: None },
            Some((min, max)) if min == max => Event::Break { time: Some(min) },
            Some((min, max)) => Event::Pause { min, max },
        }),
        "mark" => Element::Event(Event::Mark(required(attributes.nonempty("name")?, "name", offset)?)),
        "say-as" => Element::Scope(Scope::Control(Control::SayAs {
            interpret_as: required(attributes.check("interpret-as", values::interpretation, INTERPRETATIONS)?, "interpret-as", offset)?,
            format: attributes.nonempty("format")?,
            detail: attributes.nonempty("detail")?,
        })),
        "spell" => Element::Scope(Scope::Control(Control::Spell)),
        "sub" => Element::Scope(Scope::Control(Control::Substitute(required(attributes.text("alias"), "alias", offset)?))),
        "phoneme" => Element::Scope(Scope::Control(Control::Phoneme {
            alphabet: required(attributes.nonempty("alphabet")?, "alphabet", offset)?,
            ph: required(attributes.nonempty("ph")?, "ph", offset)?,
        })),
        "lookup" => Element::Scope(Scope::Control(Control::Lookup(required(attributes.nonempty("ref")?, "ref", offset)?))),
        "style" => Element::Scope(Scope::Control(Control::Style(Style {
            source: source(&mut attributes, "name", "style", offset)?,
            strength: attributes.parse("strength", values::fraction, "a number in [0, 1]")?,
        }))),
        "normalize" => Element::Scope(Scope::Control(Control::Normalize(normalize(&mut attributes, offset)?))),
        "turn" => Element::Scope(Scope::Turn {
            voice: source(&mut attributes, "voice", "turn", offset)?,
            stability: attributes.parse("stability", values::fraction, "a number in [0, 1]")?,
        }),
        "do" => Element::Event(Event::Action(action(&mut attributes, offset)?)),
        "options" => {
            let schema = required(attributes.check("schema", values::urn, "a provider namespace URN")?, "schema", offset)?;
            let value = required(attributes.take("value"), "value", offset)?;
            let value = values::json_object(&value.value)
                .map_err(|error| SsmlError::new(Code::InvalidArgument, value.offset, format!("invalid options value: {error}")))?;
            Element::Scope(Scope::Control(Control::Options { schema, value }))
        }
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
    };
    let invalid = |message: &str| Err(SsmlError::new(Code::InvalidArgument, offset, message));
    match prosody {
        Prosody { rate: None, pitch: None, volume: None, duration: None, .. } => {
            invalid("prosody requires rate, pitch, volume or duration")
        }
        Prosody { rate: Some(_), duration: Some(_), .. } => invalid("prosody rate and duration are mutually exclusive"),
        prosody => Ok(prosody),
    }
}

/// What a turn's voice or a style is asked for by: its listed name in the attribute `named`,
/// a prompt or a reference recording, and exactly one of them.
fn source(attributes: &mut Attributes, named: &str, element: &str, offset: usize) -> Result<Source, SsmlError> {
    let name = attributes.nonempty(named)?;
    let prompt = attributes.nonempty("prompt")?;
    let reference = attributes.check("reference", values::asset, "an asset: URI")?;
    match (name, prompt, reference) {
        (Some(name), None, None) => Ok(Source::Name(name)),
        (None, Some(prompt), None) => Ok(Source::Prompt(prompt)),
        (None, None, Some(reference)) => Ok(Source::Reference(reference)),
        _ => Err(SsmlError::new(Code::InvalidArgument, offset, format!("{element} requires exactly one of {named}, prompt and reference"))),
    }
}

fn normalize(attributes: &mut Attributes, offset: usize) -> Result<Normalize, SsmlError> {
    let normalize = Normalize {
        mode: attributes.parse("mode", mode, "auto or verbatim")?.unwrap_or(Mode::Auto),
        profile: attributes.check("profile", values::profile_id, "a registered profile such as general/1")?,
        locale: attributes.parse("xml:lang", locale, "a BCP-47 tag")?,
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
    let invalid = |message: &str| Err(SsmlError::new(Code::InvalidArgument, offset, message));
    let (name, prompt, text) = (attributes.nonempty("name")?, attributes.nonempty("prompt")?, attributes.nonempty("text")?);
    match (name, prompt, text, attributes.nonempty("alphabet")?, attributes.nonempty("ph")?) {
        (Some(name), None, None, None, None) => Ok(Action::Name(name)),
        (None, Some(prompt), None, None, None) => Ok(Action::Prompt(prompt)),
        (None, None, Some(text), None, None) => Ok(Action::Text(text)),
        (None, None, None, Some(alphabet), Some(ph)) => Ok(Action::Phonemes { alphabet, ph }),
        (None, None, None, Some(_), None) | (None, None, None, None, Some(_)) => invalid("do alphabet and ph must appear together"),
        _ => invalid("do requires exactly one of name, prompt, text and ph"),
    }
}

fn locale(text: &str) -> Option<String> {
    match values::language(text)? {
        Language::Tag(tag) => Some(tag),
        Language::Detect => None,
    }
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
