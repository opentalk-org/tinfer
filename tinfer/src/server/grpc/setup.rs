use std::collections::HashMap;

use tonic::Status;

use super::pb;
use super::pb::voice::Source;
use crate::{AlignmentType, AsyncEngine, ModelInfo};

/// Prefix of qualified model and saved-voice identifiers served here.
pub(super) const PROVIDER: &str = "tinfer/";

/// Features this server implements natively; any other required feature is rejected.
pub(super) const FEATURES: [&str; 18] = [
    "stream.input",
    "stream.flush",
    "ssml.speak",
    "ssml.p",
    "ssml.s",
    "ssml.voice",
    "ssml.lang",
    "ssml.break",
    "ssml.mark",
    "ssml.sub",
    "tts.turn",
    "tts.pause",
    "voice.id",
    "annotation.word",
    "annotation.phoneme",
    "annotation.mark",
    "annotation.break",
    "completion.generated",
];

#[derive(Clone, Copy)]
pub(super) struct Timing {
    pub alignment: AlignmentType,
    pub kind: &'static str,
    pub provenance: &'static str,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Container {
    Raw,
    /// Needs final lengths in its header, so only complete unary results use it.
    Wav,
}

/// A validated Config: everything a synthesis needs, resolved against the loaded model.
pub(super) struct Setup {
    pub model: String,
    pub info: ModelInfo,
    pub voices: Vec<String>,
    pub speakers: HashMap<String, String>,
    pub default_voice: String,
    pub timing: Option<Timing>,
    pub breaks: bool,
    pub container: Container,
    pub manual_flush: bool,
    pub effective: pb::Config,
}

fn unsupported(message: impl Into<String>) -> Status {
    Status::unimplemented(message)
}

pub(super) async fn resolve(engine: &AsyncEngine, config: pb::Config, unary: bool) -> Result<Setup, Status> {
    let model = config.model.strip_prefix(PROVIDER).ok_or_else(|| Status::not_found(format!("unknown model: {}", config.model)))?;
    let infos = engine.get_model_infos().await.map_err(super::status)?;
    let info = infos
        .into_iter()
        .find(|info| info.model_id == model)
        .ok_or_else(|| Status::not_found(format!("unknown model: {}", config.model)))?;
    let voices = engine.get_voice_ids(model).await.map_err(super::status)?;
    let saved = |id: &str, field: &str| {
        id.strip_prefix(PROVIDER)
            .filter(|voice| voices.iter().any(|known| known == voice))
            .map(str::to_owned)
            .ok_or_else(|| Status::not_found(format!("{field}: unknown voice {id}")))
    };
    let mut speakers = HashMap::new();
    for (alias, voice) in &config.speakers {
        let field = format!("config.speakers[{alias}]");
        if !valid_alias(alias) {
            return Err(Status::invalid_argument(format!("{field}: invalid alias")));
        }
        if voice.extensions.is_some() || voice.conditioning.is_some() {
            return Err(unsupported(format!("{field}: voice extensions and conditioning are not supported")));
        }
        let id = match &voice.source {
            Some(Source::Id(id)) => saved(id, &field)?,
            Some(_) => return Err(unsupported(format!("{field}: only saved voice ids are supported"))),
            None => return Err(Status::invalid_argument(format!("{field}: voice source is required"))),
        };
        speakers.insert(alias.clone(), id);
    }
    let default_voice = match config.default_voice.as_deref() {
        Some(name) if speakers.contains_key(name) => speakers[name].clone(),
        Some(name) => saved(name, "config.default_voice")?,
        None => return Err(Status::invalid_argument("config.default_voice is required: no default voice is advertised")),
    };
    let unused_context = |context: &Option<pb::Context>| {
        context.as_ref().is_none_or(|context| context.ssml.is_none() && context.audio.is_empty() && context.generation_ids.is_empty())
    };
    if !unused_context(&config.previous) || !unused_context(&config.next) {
        return Err(unsupported("config.previous/next: conditioning context is not supported"));
    }
    if config.seed.is_some() {
        return Err(unsupported("config.seed: seeded generation is not supported"));
    }
    if config.extensions.as_ref().is_some_and(|extensions| !extensions.fields.is_empty()) || !config.lexicons.is_empty() {
        return Err(unsupported("config.extensions/lexicons are not supported"));
    }
    if let Some(feature) = config.required_features.iter().find(|feature| !FEATURES.contains(&feature.as_str())) {
        return Err(unsupported(format!("config.required_features: {feature} is not supported")));
    }
    let (timing, breaks) = annotations(&config.annotations, config.allow_approximation)?;
    let (output, container) = output(config.output.as_ref(), info.sample_rate, unary)?;
    let effective = pb::Config { output: Some(output), ..config.clone() };
    Ok(Setup {
        model: model.to_owned(),
        info,
        voices,
        speakers,
        default_voice,
        timing,
        breaks,
        container,
        manual_flush: config.manual_flush,
        effective,
    })
}

impl Setup {
    /// A `voice` name is a configured alias or a qualified saved-voice id.
    pub fn voice(&self, name: &str) -> Option<String> {
        match self.speakers.get(name) {
            Some(voice) => Some(voice.clone()),
            None => name.strip_prefix(PROVIDER).filter(|voice| self.voices.iter().any(|known| known == voice)).map(str::to_owned),
        }
    }

    /// Model languages are matched case-insensitively; a model language without a region
    /// serves every region of that language, as it does not distinguish them.
    pub fn language(&self, tag: &str) -> Option<String> {
        let languages = &self.info.supported_languages;
        let primary = tag.split('-').next().expect("split yields one item");
        languages
            .iter()
            .find(|language| language.eq_ignore_ascii_case(tag))
            .or_else(|| languages.iter().find(|language| language.eq_ignore_ascii_case(primary)))
            .cloned()
    }
}

fn valid_alias(alias: &str) -> bool {
    let mut characters = alias.chars();
    characters.next().is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
        && characters.all(|character| character.is_ascii_alphanumeric() || "_.-".contains(character))
}

fn annotations(kinds: &[String], allow_approximation: bool) -> Result<(Option<Timing>, bool), Status> {
    let mut timing = None;
    let mut breaks = false;
    for kind in kinds {
        let requested = match kind.as_str() {
            "word" => Timing { alignment: AlignmentType::Word, kind: "word", provenance: "native" },
            "phoneme" => Timing { alignment: AlignmentType::Phoneme, kind: "phoneme", provenance: "native" },
            "mark" => continue,
            "break" => {
                breaks = true;
                continue;
            }
            // Character timings are interpolated within words, not predicted.
            "character" if allow_approximation => Timing { alignment: AlignmentType::Char, kind: "character", provenance: "estimated" },
            "character" => return Err(unsupported("config.annotations: character timing is estimated and needs allow_approximation")),
            "viseme" | "action" => return Err(unsupported(format!("config.annotations: {kind} timing is not supported"))),
            _ => return Err(Status::invalid_argument(format!("config.annotations: unknown kind {kind}"))),
        };
        if timing.replace(requested).is_some() {
            return Err(unsupported("config.annotations: only one of word, character or phoneme timing per request"));
        }
    }
    Ok((timing, breaks))
}

/// Resolves every output field. Audio is produced at the model rate, so the requested rate must match it.
fn output(requested: Option<&pb::AudioFormat>, sample_rate: u32, unary: bool) -> Result<(pb::AudioFormat, Container), Status> {
    let requested = requested.cloned().unwrap_or(pb::AudioFormat { codec: "pcm".into(), container: "raw".into(), ..Default::default() });
    let container = match (requested.codec.as_str(), requested.container.as_str()) {
        ("pcm", "raw") => Container::Raw,
        ("pcm", "wav") if unary => Container::Wav,
        ("pcm", "wav") => return Err(unsupported("config.output: streaming WAV needs final lengths; use raw PCM")),
        _ => return Err(unsupported(format!("config.output: {}/{} is not supported", requested.codec, requested.container))),
    };
    let checks = [
        (requested.sample_rate_hz.is_none_or(|rate| rate == sample_rate), format!("sample_rate_hz must be the model rate {sample_rate}")),
        (requested.channels.is_none_or(|channels| channels == 1), "channels must be 1".into()),
        (requested.sample_format.as_deref().is_none_or(|format| format == "s16le"), "sample_format must be s16le".into()),
        (requested.bit_rate_bps.is_none(), "PCM has no selectable bit rate".into()),
        (["", "byte_stream"].contains(&requested.framing.as_str()), "framing must be byte_stream".into()),
    ];
    if let Some((_, message)) = checks.iter().find(|(valid, _)| !valid) {
        return Err(unsupported(format!("config.output: {message}")));
    }
    let resolved = pb::AudioFormat {
        sample_rate_hz: Some(sample_rate),
        channels: Some(1),
        sample_format: Some("s16le".into()),
        framing: "byte_stream".into(),
        ..requested
    };
    Ok((resolved, container))
}
