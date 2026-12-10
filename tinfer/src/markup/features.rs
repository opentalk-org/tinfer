use std::time::Duration;

use super::{Action, Control, Event, Input, Language, Source};
use crate::{Error, ModelInfo, Result};

/// Longest silence one break or pause may ask for; the engine renders it as one buffer.
pub const MAX_BREAK: Duration = Duration::from_secs(30);

/// Everything an input can ask for. See `docs/development/features.md`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Feature {
    Voice,
    Language,
    LanguageDetection,
    Substitution,
    SayAs,
    Spell,
    Normalization,
    Lexicon,
    Phoneme,
    Rate,
    Pitch,
    Volume,
    Duration,
    Emphasis,
    Style,
    Stability,
    Options,
    Break,
    Mark,
    Action,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Handling {
    /// The model renders it.
    Model,
    /// The engine renders it exactly, for any model.
    Engine,
}

impl Feature {
    pub const ALL: [Feature; 20] = [
        Self::Voice,
        Self::Language,
        Self::LanguageDetection,
        Self::Substitution,
        Self::SayAs,
        Self::Spell,
        Self::Normalization,
        Self::Lexicon,
        Self::Phoneme,
        Self::Rate,
        Self::Pitch,
        Self::Volume,
        Self::Duration,
        Self::Emphasis,
        Self::Style,
        Self::Stability,
        Self::Options,
        Self::Break,
        Self::Mark,
        Self::Action,
    ];

    /// The speech.v1 feature id: the protocol's own where it defines one, otherwise its
    /// element-based naming.
    pub fn id(self) -> &'static str {
        match self {
            Self::Voice => "tts.turn",
            Self::Language => "ssml.lang",
            Self::LanguageDetection => "ssml.lang.und",
            Self::Substitution => "ssml.sub",
            Self::SayAs => "ssml.say-as",
            Self::Spell => "tts.spell",
            Self::Normalization => "tts.normalize",
            Self::Lexicon => "ssml.lexicon",
            Self::Phoneme => "ssml.phoneme",
            Self::Rate => "ssml.prosody.rate",
            Self::Pitch => "ssml.prosody.pitch",
            Self::Volume => "ssml.prosody.volume",
            Self::Duration => "ssml.prosody.duration",
            Self::Emphasis => "ssml.emphasis",
            Self::Style => "tts.style",
            Self::Stability => "tts.turn.stability",
            Self::Options => "tts.options",
            Self::Break => "ssml.break",
            Self::Mark => "ssml.mark",
            Self::Action => "tts.do",
        }
    }

    /// Whether the engine renders the feature exactly for any model.
    fn engine(self) -> bool {
        matches!(
            self,
            Self::Voice | Self::Language | Self::Substitution | Self::Volume | Self::Break | Self::Mark
        )
    }
}

impl Input {
    /// The features this input uses.
    pub fn features(&self) -> Vec<Feature> {
        match self {
            Input::Text(_) | Input::Close => Vec::new(),
            Input::Open(control) => match control {
                Control::Voice(_) => vec![Feature::Voice],
                Control::Language(Language::Tag(_)) => vec![Feature::Language],
                Control::Language(Language::Detect) => vec![Feature::LanguageDetection],
                Control::Substitute(_) => vec![Feature::Substitution],
                Control::SayAs { .. } => vec![Feature::SayAs],
                Control::Spell => vec![Feature::Spell],
                Control::Phoneme { .. } => vec![Feature::Phoneme],
                Control::Lookup(_) => vec![Feature::Lexicon],
                Control::Normalize(_) => vec![Feature::Normalization],
                Control::Prosody(prosody) => [
                    (prosody.rate.is_some(), Feature::Rate),
                    (prosody.pitch.is_some(), Feature::Pitch),
                    (prosody.volume.is_some(), Feature::Volume),
                    (prosody.duration.is_some(), Feature::Duration),
                ]
                .into_iter()
                .filter_map(|(used, feature)| used.then_some(feature))
                .collect(),
                Control::Emphasis(_) => vec![Feature::Emphasis],
                Control::Style(_) => vec![Feature::Style],
                Control::Stability(_) => vec![Feature::Stability],
                Control::Options { .. } => vec![Feature::Options],
            },
            Input::Event(event) => match event {
                Event::Break { .. } | Event::Pause { .. } => vec![Feature::Break],
                Event::Mark(_) => vec![Feature::Mark],
                Event::Action(_) => vec![Feature::Action],
            },
        }
    }
}

/// The model language for a BCP-47 tag: matched case-insensitively, and a model language
/// without a region serves every region of it, as it does not distinguish them.
pub fn match_language(languages: &[String], tag: &str) -> Option<String> {
    let primary = tag.split('-').next().expect("split yields one item");
    let matching = |wanted: &str| languages.iter().find(|language| language.eq_ignore_ascii_case(wanted));
    matching(tag).or_else(|| matching(primary)).cloned()
}

/// How one model's streams render each feature, and which voices and languages they accept.
#[derive(Clone, Debug)]
pub struct Resolution {
    model: String,
    native: Vec<Feature>,
    voices: Vec<String>,
    languages: Vec<String>,
    styles: Vec<String>,
    actions: Vec<String>,
}

impl Resolution {
    pub fn new(info: &ModelInfo, voices: &[String]) -> Self {
        Self {
            model: info.model_id.clone(),
            native: info.features.clone(),
            voices: voices.to_vec(),
            languages: info.supported_languages.clone(),
            styles: info.styles.clone(),
            actions: info.actions.clone(),
        }
    }

    /// The model renders what it declares; otherwise the engine renders what it can.
    pub fn handling(&self, feature: Feature) -> Option<Handling> {
        match (self.native.contains(&feature), feature.engine()) {
            (true, _) => Some(Handling::Model),
            (false, true) => Some(Handling::Engine),
            (false, false) => None,
        }
    }

    pub fn supported(&self) -> impl Iterator<Item = Feature> + '_ {
        Feature::ALL.into_iter().filter(|feature| self.handling(*feature).is_some())
    }

    /// The style names a `style` may ask for.
    pub fn styles(&self) -> &[String] {
        &self.styles
    }

    /// The languages the model speaks.
    pub fn languages(&self) -> &[String] {
        &self.languages
    }

    /// The sounds a `do` may ask for by name.
    pub fn actions(&self) -> &[String] {
        &self.actions
    }

    pub fn language(&self, tag: &str) -> Option<String> {
        match_language(&self.languages, tag)
    }

    /// Accepts the inputs only if every feature and value they use can be rendered.
    pub fn check(&self, inputs: &[Input]) -> Result<()> {
        for (index, input) in inputs.iter().enumerate() {
            let unsupported = |message: String| Err(Error::Unsupported { input: index, message });
            let features = input.features();
            if let Some(feature) = features.iter().find(|feature| self.handling(**feature).is_none()) {
                return unsupported(format!("{}: not supported by model {}", feature.id(), self.model));
            }
            match input {
                Input::Open(_) if features.is_empty() => {
                    return Err(Error::Validation(format!("input {index} opens a control that asks for nothing")));
                }
                Input::Event(Event::Pause { min, max }) if min > max => {
                    return Err(Error::Validation(format!("input {index} is a pause whose minimum exceeds its maximum")));
                }
                Input::Event(Event::Break { time: Some(longest) } | Event::Pause { max: longest, .. }) if *longest > MAX_BREAK => {
                    return unsupported(format!("ssml.break: breaks are limited to {}s", MAX_BREAK.as_secs()));
                }
                Input::Open(Control::Language(Language::Tag(tag))) if self.language(tag).is_none() => {
                    return unsupported(format!("ssml.lang: model {} does not support language {tag}", self.model));
                }
                Input::Open(Control::Style(style)) => match &style.source {
                    Source::Name(name) if self.styles.contains(name) => {}
                    Source::Name(_) => {
                        return unsupported(format!("tts.style: model {} renders the styles {}", self.model, self.styles.join(", ")));
                    }
                    Source::Prompt(_) | Source::Reference(_) => {
                        return unsupported(format!("tts.style: model {} renders styles by name only", self.model));
                    }
                },
                Input::Event(Event::Action(action)) => match action {
                    Action::Name(name) if self.actions.contains(name) => {}
                    Action::Name(_) => {
                        return unsupported(format!("tts.do: model {} renders the sounds {}", self.model, self.actions.join(", ")));
                    }
                    Action::Prompt(_) | Action::Text(_) | Action::Phonemes { .. } => {
                        return unsupported(format!("tts.do: model {} renders sounds by name only", self.model));
                    }
                },
                Input::Open(Control::Voice(voice)) => match voice {
                    Source::Name(voice) if self.voices.contains(voice) => {}
                    Source::Name(voice) => return Err(Error::Catalog(format!("voice not found: {voice}"))),
                    Source::Prompt(_) | Source::Reference(_) => {
                        return unsupported(format!("tts.turn: model {} speaks saved voices only", self.model));
                    }
                },
                _ => {}
            }
        }
        Ok(())
    }
}
