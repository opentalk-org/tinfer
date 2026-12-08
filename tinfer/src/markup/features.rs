use std::time::Duration;

use super::{Control, Event, Input, Language};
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
    Native,
    Break,
    BreakStrength,
    Pause,
    Mark,
    Action,
    Audio,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Handling {
    /// The model renders it.
    Model,
    /// The engine renders it exactly, for any model.
    Engine,
}

impl Feature {
    pub const ALL: [Feature; 23] = [
        Self::Voice,
        Self::Language,
        Self::LanguageDetection,
        Self::Substitution,
        Self::SayAs,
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
        Self::Native,
        Self::Break,
        Self::BreakStrength,
        Self::Pause,
        Self::Mark,
        Self::Action,
        Self::Audio,
    ];

    /// The speech.v1 feature id: the protocol's own where it defines one, otherwise its
    /// element-based naming.
    pub fn id(self) -> &'static str {
        match self {
            Self::Voice => "ssml.voice",
            Self::Language => "ssml.lang",
            Self::LanguageDetection => "ssml.lang.und",
            Self::Substitution => "ssml.sub",
            Self::SayAs => "ssml.say-as",
            Self::Normalization => "tts.normalize",
            Self::Lexicon => "ssml.lexicon",
            Self::Phoneme => "ssml.phoneme",
            Self::Rate => "ssml.prosody.rate",
            Self::Pitch => "ssml.prosody.pitch",
            Self::Volume => "ssml.prosody.volume",
            Self::Duration => "ssml.prosody.duration",
            Self::Emphasis => "ssml.emphasis",
            Self::Style => "tts.style",
            Self::Stability => "ssml.voice.stability",
            Self::Options => "tts.options",
            Self::Native => "tts.native",
            Self::Break => "ssml.break",
            Self::BreakStrength => "ssml.break.strength",
            Self::Pause => "tts.pause",
            Self::Mark => "ssml.mark",
            Self::Action => "tts.do",
            Self::Audio => "ssml.audio",
        }
    }

    /// Whether the engine renders the feature exactly for any model.
    fn engine(self) -> bool {
        matches!(
            self,
            Self::Voice | Self::Language | Self::Substitution | Self::Volume | Self::Break | Self::BreakStrength | Self::Pause | Self::Mark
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
                Control::Native(_) => vec![Feature::Native],
            },
            Input::Event(event) => match event {
                Event::Break { time: Some(_), strength: None } => vec![Feature::Break],
                Event::Break { time: Some(_), strength: Some(_) } => vec![Feature::Break, Feature::BreakStrength],
                Event::Break { time: None, .. } => vec![Feature::BreakStrength],
                Event::Pause { .. } => vec![Feature::Pause],
                Event::Mark(_) => vec![Feature::Mark],
                Event::Action(_) => vec![Feature::Action],
                Event::Audio(_) => vec![Feature::Audio],
                Event::Lexicon { .. } => vec![Feature::Lexicon],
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

    /// The style names a `tts:style` may ask for.
    pub fn styles(&self) -> &[String] {
        &self.styles
    }

    /// The kinds a `tts:do` may ask for.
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
                Input::Event(Event::Break { time: Some(time), .. }) if *time > MAX_BREAK => {
                    return unsupported(format!("ssml.break: breaks are limited to {}s", MAX_BREAK.as_secs()));
                }
                Input::Event(Event::Pause { max, .. }) if *max > MAX_BREAK => {
                    return unsupported(format!("tts.pause: pauses are limited to {}s", MAX_BREAK.as_secs()));
                }
                Input::Open(Control::Language(Language::Tag(tag))) if self.language(tag).is_none() => {
                    return unsupported(format!("ssml.lang: model {} does not support language {tag}", self.model));
                }
                Input::Open(Control::Style(style)) => {
                    if style.prompt.is_some() || style.preset.is_some() || style.reference.is_some() {
                        return unsupported(format!("tts.style: model {} renders styles by name only", self.model));
                    }
                    if !style.name.as_ref().is_some_and(|name| self.styles.contains(name)) {
                        return unsupported(format!("tts.style: model {} renders the styles {}", self.model, self.styles.join(", ")));
                    }
                }
                Input::Event(Event::Action(action)) => {
                    if action.prompt.is_some() || action.text.is_some() || action.phonemes.is_some() {
                        return unsupported(format!("tts.do: model {} renders actions by kind only", self.model));
                    }
                    if !self.actions.contains(&action.kind) {
                        return unsupported(format!("tts.do: model {} renders the kinds {}", self.model, self.actions.join(", ")));
                    }
                }
                Input::Open(Control::Voice(voice)) if !self.voices.contains(voice) => {
                    return Err(Error::Catalog(format!("voice not found: {voice}")));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Feature, Resolution, match_language};
    use crate::markup::{Action, Control, Event, Input, Style};
    use crate::{Error, ModelInfo};

    fn styled(name: &str) -> Input {
        Input::Open(Control::Style(Style { name: Some(name.into()), strength: None, prompt: None, preset: None, reference: None }))
    }

    #[test]
    fn a_style_or_an_action_must_be_one_the_model_lists() {
        let info = ModelInfo {
            model_id: "m".into(),
            supported_languages: vec!["pl".into()],
            default_language: "pl".into(),
            sample_rate: 24_000,
            features: vec![Feature::Style, Feature::Action],
            styles: vec!["whispering".into()],
            actions: vec!["laughter".into()],
        };
        let resolution = Resolution::new(&info, &[]);
        let action = |kind: &str| Input::Event(Event::Action(Action { kind: kind.into(), prompt: None, text: None, phonemes: None }));
        assert!(resolution.check(&[styled("whispering"), Input::Close, action("laughter")]).is_ok());
        let refused = |input: Input| matches!(resolution.check(&[input]), Err(Error::Unsupported { message, .. }) if message.contains("renders the"));
        assert!(refused(styled("cheerful")) && refused(action("laugh")));
    }

    #[test]
    fn tags_match_model_languages_by_case_and_primary_subtag() {
        let languages = ["en-us".to_owned(), "pl".to_owned()];
        assert_eq!(match_language(&languages, "en-US").as_deref(), Some("en-us"));
        assert_eq!(match_language(&languages, "pl-PL").as_deref(), Some("pl"));
        assert_eq!(match_language(&languages, "en-GB"), None);
        assert_eq!(match_language(&languages, "de"), None);
    }
}
