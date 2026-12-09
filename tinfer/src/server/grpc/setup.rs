use std::collections::HashMap;

use prost_types::value::Kind;
use serde_json::{Map, Value, json};
use tonic::Status;

use super::pb;
use super::pb::voice::Source;
use crate::markup::{Feature, Resolution};
use crate::audio::{AudioEncoding, AudioFormat};
use crate::{AlignmentType, AsyncEngine, ModelInfo};

/// Prefix of qualified model and saved-voice identifiers served here.
pub(super) const PROVIDER: &str = "tinfer/";

/// Features of the protocol frontend itself; rendering features come from the model's `Resolution`.
const FRONTEND: [&str; 10] = [
    "stream.input",
    "stream.flush",
    "ssml.speak",
    "tts.turn",
    "voice.id",
    "annotation.word",
    "annotation.phoneme",
    "annotation.mark",
    "annotation.break",
    "completion.generated",
];

/// Every feature implemented natively for a model.
pub(super) fn native(resolution: &Resolution) -> Vec<&'static str> {
    FRONTEND.into_iter().chain(resolution.supported().map(Feature::id)).collect()
}

#[derive(Clone, Copy)]
pub(super) struct Timing {
    pub alignment: AlignmentType,
    pub kind: &'static str,
    pub provenance: &'static str,
}

/// A validated Config: everything a synthesis needs, resolved against the loaded model.
pub(super) struct Setup {
    pub model: String,
    pub info: ModelInfo,
    pub resolution: Resolution,
    pub voices: Vec<String>,
    pub speakers: HashMap<String, String>,
    pub default_voice: String,
    pub timing: Option<Timing>,
    pub breaks: bool,
    pub format: AudioFormat,
    pub manual_flush: bool,
    /// The model settings the stream sets over the model's own.
    pub settings: Map<String, Value>,
    pub effective: pb::Config,
}

/// The extension namespace whose object is the stream's model settings.
pub(super) const MODEL_SETTINGS: &str = "tinfer.model.v1";

/// A protobuf value as JSON; None when it or a value in it holds nothing, which no JSON says.
/// A protobuf number is a double, and a setting that counts is read as an integer, so a
/// whole number becomes one.
fn plain(value: &prost_types::Value) -> Option<Value> {
    Some(match value.kind.as_ref()? {
        Kind::NullValue(_) => Value::Null,
        Kind::BoolValue(value) => json!(value),
        Kind::NumberValue(number) if number.fract() == 0.0 && number.abs() < 9e15 => json!(*number as i64),
        Kind::NumberValue(number) => json!(number),
        Kind::StringValue(text) => json!(text),
        Kind::ListValue(list) => Value::Array(list.values.iter().map(plain).collect::<Option<_>>()?),
        Kind::StructValue(fields) => Value::Object(fields.fields.iter().map(|(name, value)| Some((name.clone(), plain(value)?))).collect::<Option<_>>()?),
    })
}

/// The model settings a config asks for: its seed, and the object under `MODEL_SETTINGS`
/// in its extensions. The model checks their names and values when the stream opens.
pub(super) fn settings(config: &pb::Config) -> Result<Map<String, Value>, Status> {
    let mut settings = Map::new();
    if let Some(seed) = config.seed {
        settings.insert("seed".into(), json!(seed));
    }
    for (namespace, value) in config.extensions.iter().flat_map(|extensions| &extensions.fields) {
        if namespace != MODEL_SETTINGS {
            return Err(unsupported(format!("config.extensions: {namespace} is not supported")));
        }
        let Some(Value::Object(fields)) = plain(value) else {
            return Err(Status::invalid_argument(format!("config.extensions: {namespace} must be an object of values")));
        };
        settings.extend(fields);
    }
    Ok(settings)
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
    if !config.lexicons.is_empty() {
        return Err(unsupported("config.lexicons are not supported"));
    }
    let settings = settings(&config)?;
    let resolution = Resolution::new(&info, &voices);
    if let Some(feature) = config.required_features.iter().find(|feature| !native(&resolution).contains(&feature.as_str())) {
        return Err(unsupported(format!("config.required_features: {feature} is not supported")));
    }
    let (timing, breaks) = annotations(&config.annotations, config.allow_approximation)?;
    let (output, format) = output(config.output.as_ref(), info.sample_rate, unary)?;
    let effective = pb::Config { output: Some(output), ..config.clone() };
    Ok(Setup {
        model: model.to_owned(),
        info,
        resolution,
        voices,
        speakers,
        default_voice,
        timing,
        breaks,
        format,
        manual_flush: config.manual_flush,
        settings,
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

/// Resolves every output field. The formats are the ones every frontend offers; audio is
/// resampled from the model rate, which is also the rate when the request names none.
fn output(requested: Option<&pb::AudioFormat>, sample_rate: u32, unary: bool) -> Result<(pb::AudioFormat, AudioFormat), Status> {
    let requested = requested.cloned().unwrap_or(pb::AudioFormat { codec: "pcm".into(), container: "raw".into(), ..Default::default() });
    let named = format!("config.output: {}/{}", requested.codec, requested.container);
    let encoding = match (requested.codec.as_str(), requested.container.as_str()) {
        ("pcm", "raw") => AudioEncoding::Pcm16,
        ("pcm", "wav") if unary => AudioEncoding::WavPcm16,
        ("pcm", "wav") => return Err(unsupported("config.output: streaming WAV needs final lengths; use raw PCM")),
        ("ulaw", "raw") => AudioEncoding::MuLaw,
        ("alaw", "raw") => AudioEncoding::ALaw,
        ("mp3", "mp3") => AudioEncoding::Mp3,
        ("opus", "ogg") => AudioEncoding::Opus,
        _ => return Err(unsupported(format!("{named} is not supported"))),
    };
    let linear = matches!(encoding, AudioEncoding::Pcm16 | AudioEncoding::WavPcm16);
    let rate = requested.sample_rate_hz.unwrap_or(sample_rate);
    let kbps = requested.bit_rate_bps.map(|bps| u16::try_from(bps / 1_000).unwrap_or(u16::MAX));
    let checks = [
        (requested.channels.is_none_or(|channels| channels == 1), "channels must be 1"),
        (requested.sample_format.as_deref().is_none_or(|format| linear && format == "s16le"), "sample_format is s16le, for PCM only"),
        (requested.bit_rate_bps.is_none_or(|bps| bps % 1_000 == 0), "bit_rate_bps must be whole kbit/s"),
        (["", "byte_stream"].contains(&requested.framing.as_str()), "framing must be byte_stream"),
    ];
    if let Some((_, message)) = checks.iter().find(|(valid, _)| !valid) {
        return Err(unsupported(format!("config.output: {message}")));
    }
    let format = AudioFormat::resolve(encoding, rate, kbps).ok_or_else(|| {
        let bit_rate = requested.bit_rate_bps.map_or("no bit rate".to_owned(), |bps| format!("{bps} bit/s"));
        unsupported(format!("{named} is not produced at {rate} Hz with {bit_rate}"))
    })?;
    let resolved = pb::AudioFormat {
        sample_rate_hz: Some(rate),
        channels: Some(1),
        sample_format: linear.then(|| "s16le".into()),
        framing: "byte_stream".into(),
        ..requested
    };
    Ok((resolved, format))
}
